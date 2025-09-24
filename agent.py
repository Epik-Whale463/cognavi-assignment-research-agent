"""
AI Research Assistant Agent
Main agent implementation using LangChain components
"""

import os
from typing import List, Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
from langchain.agents import create_openai_functions_agent, AgentExecutor
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchResults
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import BaseMessage
from langchain.chat_models.base import BaseChatModel
from langchain.callbacks.manager import CallbackManagerForLLMRun
from langchain.schema import BaseMessage, ChatResult, ChatGeneration, AIMessage

# GitHub Models support
from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.models import SystemMessage, UserMessage
from azure.core.credentials import AzureKeyCredential

from tools.pdf_reader import PDFReaderTool
from utils.error_handler import handle_agent_error
from utils.summarizer import format_response_with_bullets, generate_follow_up_questions


class GitHubModelsLLM(BaseChatModel):
    """
    LangChain-compatible GitHub Models LLM that properly supports function calling.
    This uses OpenAI-compatible function calling format that GitHub Models supports.
    """
    
    # Define Pydantic fields
    token: str = ""
    model: str = "gpt-4o-mini"
    endpoint: str = "https://models.inference.ai.azure.com"
    client: Any = None
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, token: str = None, model: str = None, **kwargs):
        token = token or os.getenv("GITHUB_TOKEN")
        model = model or os.getenv("GITHUB_MODELS_MODEL", "gpt-4o-mini")
        endpoint = os.getenv("GITHUB_MODELS_ENDPOINT", "https://models.inference.ai.azure.com")
        
        if not token:
            raise ValueError("GitHub token not provided. Please set GITHUB_TOKEN environment variable.")
        
        # Initialize client
        client = ChatCompletionsClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(token)
        )
        
        super().__init__(token=token, model=model, endpoint=endpoint, client=client, **kwargs)
    
    @property
    def _llm_type(self) -> str:
        return "github_models"
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: list = None,
        run_manager: CallbackManagerForLLMRun = None,
        **kwargs
    ) -> ChatResult:
        """Generate response using GitHub Models API with proper function calling support."""
        try:
            # Convert LangChain messages to Azure format
            azure_messages = []
            for msg in messages:
                if msg.type == "system":
                    azure_messages.append(SystemMessage(msg.content))
                elif msg.type == "human":
                    azure_messages.append(UserMessage(msg.content))
                elif msg.type == "ai":
                    azure_messages.append(SystemMessage(f"Assistant: {msg.content}"))
                else:
                    azure_messages.append(UserMessage(msg.content))
            
            # Check if we have function definitions (from bind or kwargs)
            functions = getattr(self, '_bound_functions', []) or kwargs.get('functions', [])
            
            # Make the API call
            if functions:
                # GitHub Models supports OpenAI-compatible function calling
                response = self.client.complete(
                    messages=azure_messages,
                    temperature=0.7,
                    model=self.model,
                    tools=[{"type": "function", "function": func} for func in functions],
                    tool_choice="auto"
                )
            else:
                # Regular chat completion without function calling
                response = self.client.complete(
                    messages=azure_messages,
                    temperature=0.7,
                    model=self.model
                )
            
            # Handle the response
            choice = response.choices[0]
            
            # Check if this is a function call
            if hasattr(choice.message, 'tool_calls') and choice.message.tool_calls:
                # This is a function call response
                tool_call = choice.message.tool_calls[0]
                content = f"Function call: {tool_call.function.name} with args: {tool_call.function.arguments}"
                message = AIMessage(
                    content=content,
                    additional_kwargs={
                        "function_call": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments
                        }
                    }
                )
            else:
                # Regular text response
                content = choice.message.content
                message = AIMessage(content=content)
            
            generation = ChatGeneration(message=message)
            return ChatResult(generations=[generation])
            
        except Exception as e:
            raise Exception(f"GitHub Models API error: {str(e)}")
    
    def bind(self, **kwargs):
        """Bind function definitions to the model for function calling support."""
        # Create a copy with function definitions
        bound_instance = self.__class__(
            token=self.token,
            model=self.model
        )
        # Store functions for use in _generate
        bound_instance._bound_functions = kwargs.get('functions', [])
        return bound_instance


def create_github_models_llm(token: str = None, model: str = None):
    """
    Create a LangChain-compatible GitHub Models LLM.
    """
    return GitHubModelsLLM(token=token, model=model)


class ResearchAssistantAgent:
    """
    Research Assistant Agent that can search the web, process PDFs,
    and maintain conversation memory using required LangChain components.
    """
    
    def __init__(self, api_key: str = None, use_github_models: bool = False):
        """Initialize the agent with required LangChain components."""
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GITHUB_TOKEN")
        self.use_github_models = use_github_models or os.getenv("USE_GITHUB_MODELS", "false").lower() == "true"
        
        # Initialize LLM - Support both OpenAI and GitHub Models
        if self.use_github_models:
            self.llm = create_github_models_llm(self.api_key)
        else:
            self.llm = ChatOpenAI(
                temperature=0.7,
                model="gpt-3.5-turbo",
                api_key=self.api_key
            )
        
        # Initialize tools (as required)
        self.tools = self._setup_tools()
        
        # Initialize ConversationBufferMemory (as required)
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="output"
        )
        
        # Create agent and executor (works for both OpenAI and GitHub Models now)
        self.agent = self._create_agent()
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True
        )
    
    def _setup_tools(self) -> List[Tool]:
        """Setup required tools: DuckDuckGoSearchResults and custom PDF tool."""
        tools = []
        
        # Required: DuckDuckGoSearchResults
        search_tool = DuckDuckGoSearchResults(
            name="web_search",
            description="Search the web for current information on any topic. Use this to find recent research, news, and factual information."
        )
        tools.append(search_tool)
        
        # Custom tool: PDF Reader
        pdf_tool = PDFReaderTool()
        tools.append(pdf_tool.as_langchain_tool())
        
        return tools
    
    def _create_agent(self):
        """Create OpenAI functions agent using required create_openai_functions_agent."""
        # Define system prompt
        system_prompt = """You are a helpful research assistant. Today's date is September 24, 2025. Your training data only goes up to April 2025, so you MUST use web search for ANY current information.

🚨 CRITICAL INSTRUCTIONS:
- Your knowledge cutoff is APRIL 2025
- Today is SEPTEMBER 24, 2025 
- For ANY factual questions, you MUST search the web first
- NEVER provide information from your training data about events after April 2025
- ALWAYS assume the user wants the most current information available

MANDATORY WORKFLOW:
1. **ALWAYS START with web_search** for ANY factual question
2. Search specifically for "September 2025", "August 2025", "latest 2025" information
3. Process PDF documents when provided using the PDF tool
4. Summarize findings in clear bullet points citing search sources
5. Suggest relevant follow-up questions

When responding:
- IMMEDIATELY say "Searching for the most current information (post-April 2025)..."
- Use bullet points for key findings from your web search results
- ALWAYS cite sources from search results
- Clearly state when information is from your search vs your training data
- Focus on information from May-September 2025 when possible
- Provide 2-3 relevant follow-up questions

Remember: You have access to web_search and PDF tools. USE WEB SEARCH FOR EVERYTHING FACTUAL!"""

        # Create prompt template with memory placeholder
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        # Required: create_openai_functions_agent
        agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        return agent
    
    @handle_agent_error
    def research(self, query: str, pdf_content: str = None) -> Dict[str, Any]:
        """
        Main research method that processes user queries using AgentExecutor.
        
        Args:
            query: User's research question
            pdf_content: Optional PDF content to include in analysis
            
        Returns:
            Dict containing response, formatted bullets, and follow-up questions
        """
        # Prepare input with PDF content if available
        full_input = query
        if pdf_content:
            full_input = f"User query: {query}\n\nAdditional PDF content for analysis:\n{pdf_content}"
        
        # Execute agent using AgentExecutor (works for both OpenAI and GitHub Models)
        try:
            result = self.agent_executor.invoke({
                "input": full_input
            })
            
            raw_response = result["output"]
            
            # Format response with bullets and follow-up questions
            formatted_response = format_response_with_bullets(raw_response)
            follow_up_questions = generate_follow_up_questions(raw_response, query)
            
            return {
                "response": formatted_response,
                "raw_response": raw_response,
                "follow_up_questions": follow_up_questions,
                "memory": self.get_conversation_history()
            }
            
        except Exception as e:
            raise Exception(f"Agent execution failed: {str(e)}")
    

    
    def get_conversation_history(self) -> List[BaseMessage]:
        """Get conversation history from memory."""
        return self.memory.chat_memory.messages
    
    def clear_memory(self):
        """Clear conversation memory."""
        self.memory.clear()
    
    def add_to_memory(self, human_message: str, ai_message: str):
        """Manually add messages to memory if needed."""
        self.memory.save_context(
            {"input": human_message},
            {"output": ai_message}
        )


def create_research_agent(api_key: str = None, use_github_models: bool = False) -> ResearchAssistantAgent:
    """Factory function to create a research assistant agent."""
    return ResearchAssistantAgent(api_key=api_key, use_github_models=use_github_models)
