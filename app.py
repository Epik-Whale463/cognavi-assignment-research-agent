"""
AI Research Assistant - Streamlit Interface
Main application with chat interface, PDF upload, and conversation memory
"""

import streamlit as st
import os
from typing import Dict, List
from dotenv import load_dotenv
from agent import create_research_agent
from tools.pdf_reader import PDFProcessor
from utils.error_handler import handle_streamlit_error

# Load environment variables
load_dotenv()


# Page configuration
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a full light theme
st.markdown("""
<style>
    /* Page background */
    .stApp, .main, .block-container {
        background-color: #ffffff !important;
        color: #0b0b0b !important;
    }

    /* Header */
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1e3a8a !important;
        text-align: center;
        margin-bottom: 2rem;
    }

    /* Chat message bubbles */
    .chat-message {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
        color: #0b0b0b !important;
        border: 1px solid #e6e6e6 !important;
        background-clip: padding-box;
    }

    .user-message {
        background-color: #f0f7ff !important;
        border-left: 4px solid #1976d2 !important;
        color: #0b0b0b !important;
    }

    .assistant-message {
        background-color: #fff0fb !important;
        border-left: 4px solid #7b1fa2 !important;
        color: #0b0b0b !important;
    }

    .follow-up-questions {
        background-color: #fff9ec !important;
        border: 1px solid #ffecb3 !important;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
        color: #0b0b0b !important;
    }

    /* Sidebar */
    .css-1d391kg, .css-1lcbmhc, .css-1offfwp, .css-1a32fsj {
        background-color: #ffffff !important;
        color: #0b0b0b !important;
    }

    /* Buttons and inputs */
    .stButton > button, .stTextInput > div > input, .stTextArea > div > textarea, .stSelectbox > div {
        color: #0b0b0b !important;
        background-color: #ffffff !important;
        border: 1px solid #e6e6e6 !important;
    }

    /* Links */
    a {
        color: #1565c0 !important;
    }

    /* Ensure markdown text is dark */
    .stMarkdown, .stText, .stWrite, .markdown-text-container {
        color: #0b0b0b !important;
    }

    /* Reduce header/footer shadows that may look dark */
    header, footer, .css-hzx4vl {
        background-color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize Streamlit session state for conversation memory."""
    if "agent" not in st.session_state:
        st.session_state.agent = None
    
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []
    
    if "pdf_content" not in st.session_state:
        st.session_state.pdf_content = None
    
    if "pdf_filename" not in st.session_state:
        st.session_state.pdf_filename = None
    
    if "api_provider" not in st.session_state:
        # Check if GitHub Models is configured in environment
        if os.getenv("USE_GITHUB_MODELS", "false").lower() == "true":
            st.session_state.api_provider = "github"
        else:
            st.session_state.api_provider = "openai"
    
    # Initialize API key from environment if available
    if "api_key" not in st.session_state:
        if st.session_state.api_provider == "github":
            st.session_state.api_key = os.getenv("GITHUB_TOKEN", "")
        else:
            st.session_state.api_key = os.getenv("OPENAI_API_KEY", "")


def setup_agent():
    """Initialize the research agent with API key."""
    if st.session_state.agent is None:
        api_key = st.session_state.get("api_key")
        use_github = st.session_state.get("api_provider") == "github"
        
        if api_key:
            try:
                st.session_state.agent = create_research_agent(
                    api_key=api_key, 
                    use_github_models=use_github
                )
                return True
            except Exception as e:
                st.error(f"Failed to initialize agent: {str(e)}")
                return False
    return st.session_state.agent is not None


def render_sidebar():
    """Render the sidebar with API key input and PDF upload."""
    with st.sidebar:
        st.header("🔑 Configuration")
        
        # API Provider Selection
        provider = st.selectbox(
            "🤖 AI Provider",
            ["openai", "github"],
            format_func=lambda x: "OpenAI API" if x == "openai" else "GitHub Models (FREE)",
            help="Choose your AI provider. GitHub Models offers free access to GPT models!"
        )
        
        if provider != st.session_state.get("api_provider"):
            st.session_state.api_provider = provider
            st.session_state.agent = None  # Reset agent with new provider
        
        # API Key input with dynamic labels
        key_label = "OpenAI API Key" if provider == "openai" else "GitHub Personal Access Token"
        key_help = (
            "Enter your OpenAI API key" if provider == "openai" 
            else "Get free access at: https://github.com/marketplace/models"
        )
        
        api_key = st.text_input(
            key_label,
            type="password",
            help=key_help,
            placeholder="Enter your API key here..."
        )
        
        # Update API key in session state if provided
        if api_key:
            if api_key != st.session_state.get("api_key", ""):
                st.session_state.api_key = api_key
                st.session_state.agent = None  # Reset agent with new key
        elif not st.session_state.get("api_key"):
            # Use environment variable if no key entered and none in session
            env_key = os.getenv("GITHUB_TOKEN") if provider == "github" else os.getenv("OPENAI_API_KEY")
            if env_key:
                st.session_state.api_key = env_key
        
        # Show API key status (without revealing the key)
        current_key = st.session_state.get("api_key", "")
        if current_key and len(current_key) > 10:
            st.success("✅ API Key Configured")
        elif current_key:
            st.warning("⚠️ API Key too short")
        else:
            st.error("❌ No API Key provided")
        
        # Show provider-specific info
        if provider == "github":
            st.info("🆓 **GitHub Models is FREE!**\n\n1. Go to [GitHub Models](https://github.com/marketplace/models)\n2. Generate a Personal Access Token\n3. Paste it above")
        
        st.divider()
        
        # PDF Upload section
        st.header("📄 PDF Upload")
        uploaded_file = st.file_uploader(
            "Upload a PDF for analysis",
            type="pdf",
            help="Upload a PDF document to include in your research queries"
        )
        
        if uploaded_file is not None:
            # Validate PDF
            is_valid, message = PDFProcessor.validate_pdf_file(uploaded_file)
            
            if is_valid:
                if st.session_state.pdf_filename != uploaded_file.name:
                    with st.spinner("Processing PDF..."):
                        try:
                            pdf_text = PDFProcessor.extract_text_from_uploaded_file(uploaded_file)
                            st.session_state.pdf_content = pdf_text
                            st.session_state.pdf_filename = uploaded_file.name
                            st.success(f"✅ PDF '{uploaded_file.name}' processed successfully!")
                        except Exception as e:
                            st.error(f"❌ Error processing PDF: {str(e)}")
                            st.session_state.pdf_content = None
                            st.session_state.pdf_filename = None
                else:
                    st.success(f"✅ PDF '{uploaded_file.name}' is ready")
            else:
                st.error(f"❌ {message}")
        
        # Show current PDF status
        if st.session_state.pdf_content:
            st.info(f"📄 Current PDF: {st.session_state.pdf_filename}")
            if st.button("🗑️ Remove PDF"):
                st.session_state.pdf_content = None
                st.session_state.pdf_filename = None
                st.rerun()
        
        st.divider()
        
        # Memory management
        st.header("🧠 Memory")
        if st.button("🗑️ Clear Conversation"):
            st.session_state.conversation_history = []
            if st.session_state.agent:
                st.session_state.agent.clear_memory()
            st.rerun()
        
        # Show conversation count
        conv_count = len(st.session_state.conversation_history)
        st.caption(f"Messages in history: {conv_count}")


def render_conversation_history():
    """Render the conversation history."""
    if st.session_state.conversation_history:
        st.subheader("💬 Conversation History")
        
        for i, exchange in enumerate(st.session_state.conversation_history):
            # User message
            st.markdown(
                f'<div class="chat-message user-message"><strong>You:</strong> {exchange["user"]}</div>',
                unsafe_allow_html=True
            )
            
            # Assistant message
            st.markdown(
                f'<div class="chat-message assistant-message"><strong>Assistant:</strong> {exchange["assistant"]}</div>',
                unsafe_allow_html=True
            )
            
            # Follow-up questions
            if exchange.get("follow_up_questions"):
                questions_html = "<br>".join([f"• {q}" for q in exchange["follow_up_questions"]])
                st.markdown(
                    f'<div class="follow-up-questions"><strong>💡 Follow-up Questions:</strong><br>{questions_html}</div>',
                    unsafe_allow_html=True
                )
            
            if i < len(st.session_state.conversation_history) - 1:
                st.divider()


def render_follow_up_buttons(follow_up_questions: List[str]):
    """Render clickable buttons for follow-up questions."""
    if follow_up_questions:
        st.subheader("💡 Suggested Follow-up Questions")
        
        cols = st.columns(min(len(follow_up_questions), 3))
        
        for i, question in enumerate(follow_up_questions):
            with cols[i % 3]:
                if st.button(
                    question,
                    key=f"follow_up_{len(st.session_state.conversation_history)}_{i}",
                    use_container_width=True
                ):
                    return question
    return None


@handle_streamlit_error
def process_user_query(user_input: str) -> Dict:
    """Process user query with the research agent."""
    if not st.session_state.agent:
        raise Exception("Agent not initialized. Please provide a valid OpenAI API key.")
    
    # Include PDF content if available
    pdf_content = st.session_state.pdf_content if st.session_state.pdf_content else None
    
    # Process with agent
    result = st.session_state.agent.research(user_input, pdf_content)
    
    return result


def main():
    """Main application function."""
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">🔍 AI Research Assistant</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Render sidebar
    render_sidebar()
    
    # Check if agent is ready
    agent_ready = setup_agent()
    
    if not agent_ready:
        st.warning("⚠️ Please provide your OpenAI API key in the sidebar to start using the research assistant.")
        st.info("📝 This assistant can search the web, analyze PDFs, and maintain conversation context to help with your research queries.")
        return
    
    # Main chat interface
    st.subheader("💬 Ask me anything for research!")
    
    # User input
    user_input = st.text_area(
        "Enter your research question:",
        height=100,
        placeholder="e.g., What are the latest developments in artificial intelligence?"
    )
    
    # Submit button
    col1, col2 = st.columns([1, 4])
    with col1:
        submit_clicked = st.button("🔍 Research", type="primary", use_container_width=True)
    
    # Process query
    if submit_clicked and user_input.strip():
        with st.spinner("🔍 Researching your question..."):
            try:
                result = process_user_query(user_input.strip())
                
                # Add to conversation history
                exchange = {
                    "user": user_input.strip(),
                    "assistant": result["response"],
                    "follow_up_questions": result.get("follow_up_questions", [])
                }
                st.session_state.conversation_history.append(exchange)
                
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    # Render conversation history
    if st.session_state.conversation_history:
        st.divider()
        render_conversation_history()
        
        # Show follow-up questions from latest exchange
        latest_exchange = st.session_state.conversation_history[-1]
        selected_question = render_follow_up_buttons(latest_exchange.get("follow_up_questions", []))
        
        # If user clicks a follow-up question
        if selected_question:
            with st.spinner("🔍 Researching follow-up question..."):
                try:
                    result = process_user_query(selected_question)
                    
                    # Add to conversation history
                    exchange = {
                        "user": selected_question,
                        "assistant": result["response"],
                        "follow_up_questions": result.get("follow_up_questions", [])
                    }
                    st.session_state.conversation_history.append(exchange)
                    
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    
    # Instructions
    if not st.session_state.conversation_history:
        st.markdown("---")
        st.info("""
        **How to use this Research Assistant:**
        
        1. 🔑 **Enter your OpenAI API key** in the sidebar
        2. 📄 **Optionally upload a PDF** for document analysis
        3. 💬 **Ask research questions** - the assistant will search the web and provide summarized findings
        4. 🔗 **Use follow-up questions** to dive deeper into topics
        5. 🧠 **Conversation context** is maintained throughout your session
        
        **Example queries:**
        - "What are the latest AI research trends in 2024?"
        - "Explain quantum computing developments"
        - "Analyze this PDF and summarize key findings" (with PDF uploaded)
        """)


if __name__ == "__main__":
    main()
