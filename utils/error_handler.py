"""
Error handling utilities for the AI Research Assistant
Provides robust error handling for API failures, network issues, and graceful degradation
"""

import logging
import functools
import streamlit as st
from typing import Any, Callable, Optional
from openai import OpenAIError
import requests.exceptions


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ResearchAssistantError(Exception):
    """Base exception class for Research Assistant errors."""
    pass


class APIError(ResearchAssistantError):
    """Exception for API-related errors."""
    pass


class NetworkError(ResearchAssistantError):
    """Exception for network-related errors."""
    pass


class FileProcessingError(ResearchAssistantError):
    """Exception for file processing errors."""
    pass


class ConfigurationError(ResearchAssistantError):
    """Exception for configuration-related errors."""
    pass


def handle_agent_error(func: Callable) -> Callable:
    """
    Decorator for handling agent-level errors with graceful degradation.
    
    Args:
        func: Function to wrap with error handling
        
    Returns:
        Wrapped function with error handling
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        try:
            return func(*args, **kwargs)
            
        except OpenAIError as e:
            logger.error(f"OpenAI API error in {func.__name__}: {str(e)}")
            error_msg = handle_openai_error(e)
            raise APIError(error_msg)
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Network error in {func.__name__}: {str(e)}")
            error_msg = handle_network_error(e)
            raise NetworkError(error_msg)
            
        except FileNotFoundError as e:
            logger.error(f"File not found in {func.__name__}: {str(e)}")
            raise FileProcessingError(f"Required file not found: {str(e)}")
            
        except PermissionError as e:
            logger.error(f"Permission error in {func.__name__}: {str(e)}")
            raise FileProcessingError(f"Permission denied: {str(e)}")
            
        except ValueError as e:
            logger.error(f"Value error in {func.__name__}: {str(e)}")
            if "API key" in str(e).lower():
                raise ConfigurationError("Invalid API key provided")
            raise ResearchAssistantError(f"Invalid input: {str(e)}")
            
        except Exception as e:
            logger.error(f"Unexpected error in {func.__name__}: {str(e)}")
            raise ResearchAssistantError(f"An unexpected error occurred: {str(e)}")
    
    return wrapper


def handle_streamlit_error(func: Callable) -> Callable:
    """
    Decorator for handling Streamlit-specific errors with user-friendly messages.
    
    Args:
        func: Function to wrap with error handling
        
    Returns:
        Wrapped function with Streamlit error handling
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        try:
            return func(*args, **kwargs)
            
        except APIError as e:
            st.error(f"🚫 API Error: {str(e)}")
            st.info("💡 Please check your API key and try again.")
            return None
            
        except NetworkError as e:
            st.error(f"🌐 Network Error: {str(e)}")
            st.info("💡 Please check your internet connection and try again.")
            return None
            
        except FileProcessingError as e:
            st.error(f"📄 File Processing Error: {str(e)}")
            st.info("💡 Please try uploading a different file or check file permissions.")
            return None
            
        except ConfigurationError as e:
            st.error(f"⚙️ Configuration Error: {str(e)}")
            st.info("💡 Please check your settings and API key configuration.")
            return None
            
        except ResearchAssistantError as e:
            st.error(f"🤖 Assistant Error: {str(e)}")
            st.info("💡 Please try rephrasing your question or contact support.")
            return None
            
        except Exception as e:
            logger.error(f"Unexpected error in Streamlit function {func.__name__}: {str(e)}")
            st.error("❌ An unexpected error occurred. Please try again.")
            st.info("💡 If the problem persists, please refresh the page.")
            return None
    
    return wrapper


def handle_openai_error(error: OpenAIError) -> str:
    """
    Handle specific OpenAI API errors with appropriate messages.
    
    Args:
        error: OpenAI API error
        
    Returns:
        User-friendly error message
    """
    error_str = str(error).lower()
    
    if "api key" in error_str or "authentication" in error_str:
        return "Invalid or missing OpenAI API key. Please check your API key."
    
    elif "rate limit" in error_str or "quota" in error_str:
        return "API rate limit exceeded. Please wait a moment and try again."
    
    elif "insufficient funds" in error_str or "billing" in error_str:
        return "Insufficient OpenAI credits. Please check your billing settings."
    
    elif "model" in error_str and "not found" in error_str:
        return "The requested AI model is not available. Please try again."
    
    elif "timeout" in error_str:
        return "Request timed out. Please try again with a shorter query."
    
    elif "content filter" in error_str or "policy" in error_str:
        return "Content filtered by OpenAI policy. Please rephrase your query."
    
    else:
        return f"OpenAI API error: {str(error)}"


def handle_network_error(error: requests.exceptions.RequestException) -> str:
    """
    Handle network-related errors with appropriate messages.
    
    Args:
        error: Network-related error
        
    Returns:
        User-friendly error message
    """
    if isinstance(error, requests.exceptions.ConnectionError):
        return "Unable to connect to the service. Please check your internet connection."
    
    elif isinstance(error, requests.exceptions.Timeout):
        return "Request timed out. Please try again."
    
    elif isinstance(error, requests.exceptions.HTTPError):
        if error.response.status_code == 429:
            return "Too many requests. Please wait a moment and try again."
        elif error.response.status_code >= 500:
            return "Service temporarily unavailable. Please try again later."
        else:
            return f"HTTP error {error.response.status_code}. Please try again."
    
    else:
        return f"Network error: {str(error)}"


def validate_api_key(api_key: str) -> tuple[bool, Optional[str]]:
    """
    Validate OpenAI API key format and basic functionality.
    
    Args:
        api_key: API key to validate
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not api_key:
        return False, "API key is required"
    
    if not api_key.startswith('sk-'):
        return False, "Invalid API key format (should start with 'sk-')"
    
    if len(api_key) < 20:
        return False, "API key appears to be too short"
    
    # Additional validation could include a test API call
    # For now, just check format
    return True, None


def validate_file_upload(uploaded_file) -> tuple[bool, Optional[str]]:
    """
    Validate uploaded file for security and compatibility.
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if uploaded_file is None:
        return False, "No file uploaded"
    
    # Check file type
    if uploaded_file.type != "application/pdf":
        return False, f"Unsupported file type: {uploaded_file.type}. Only PDF files are supported."
    
    # Check file size (limit to 10MB)
    max_size = 10 * 1024 * 1024  # 10MB in bytes
    file_size = len(uploaded_file.getvalue())
    
    if file_size > max_size:
        size_mb = file_size / (1024 * 1024)
        return False, f"File too large ({size_mb:.1f}MB). Maximum size is 10MB."
    
    if file_size == 0:
        return False, "File appears to be empty"
    
    return True, None


def safe_execute_with_fallback(primary_func: Callable, fallback_func: Callable = None, 
                              default_return: Any = None) -> Any:
    """
    Safely execute a function with optional fallback and default return.
    
    Args:
        primary_func: Primary function to execute
        fallback_func: Optional fallback function
        default_return: Default return value if all functions fail
        
    Returns:
        Result from primary function, fallback, or default
    """
    try:
        return primary_func()
    except Exception as e:
        logger.warning(f"Primary function failed: {str(e)}")
        
        if fallback_func:
            try:
                logger.info("Attempting fallback function")
                return fallback_func()
            except Exception as fallback_error:
                logger.error(f"Fallback function also failed: {str(fallback_error)}")
        
        logger.info(f"Returning default value: {default_return}")
        return default_return


class ErrorRecovery:
    """Class for managing error recovery strategies."""
    
    @staticmethod
    def recover_from_api_error(error: APIError, context: dict = None) -> dict:
        """
        Provide recovery suggestions for API errors.
        
        Args:
            error: API error that occurred
            context: Additional context about the error
            
        Returns:
            Recovery suggestions and actions
        """
        recovery = {
            "suggestions": [],
            "actions": [],
            "retry_recommended": False
        }
        
        error_str = str(error).lower()
        
        if "api key" in error_str:
            recovery["suggestions"].append("Verify your OpenAI API key is correct")
            recovery["suggestions"].append("Check if your API key has sufficient permissions")
            recovery["actions"].append("update_api_key")
            
        elif "rate limit" in error_str:
            recovery["suggestions"].append("Wait a few minutes before trying again")
            recovery["suggestions"].append("Consider upgrading your OpenAI plan")
            recovery["retry_recommended"] = True
            recovery["actions"].append("retry_after_delay")
            
        elif "quota" in error_str or "billing" in error_str:
            recovery["suggestions"].append("Check your OpenAI billing and add credits")
            recovery["suggestions"].append("Verify your payment method")
            recovery["actions"].append("check_billing")
            
        else:
            recovery["suggestions"].append("Try again with a different query")
            recovery["retry_recommended"] = True
            recovery["actions"].append("retry")
        
        return recovery
    
    @staticmethod
    def get_graceful_degradation_message(error_type: str) -> str:
        """
        Get user-friendly message for graceful degradation.
        
        Args:
            error_type: Type of error that occurred
            
        Returns:
            User-friendly degradation message
        """
        messages = {
            "api_error": "I'm experiencing some technical difficulties. You can still upload PDFs for local processing, or try again in a few minutes.",
            "network_error": "I'm having trouble connecting to external services. PDF analysis is still available offline.",
            "file_error": "There was an issue processing your file. You can still ask questions without file upload.",
            "general": "I'm experiencing some issues, but I'm working on it. Please try a simpler query or refresh the page."
        }
        
        return messages.get(error_type, messages["general"])
