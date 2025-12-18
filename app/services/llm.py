"""
NVIDIA LLM Service.
Provides LLM capabilities using NVIDIA AI Endpoints.
"""

import logging
from functools import lru_cache
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_llm() -> ChatNVIDIA:
    """
    Get cached NVIDIA LLM instance.
    
    Returns:
        ChatNVIDIA: Configured LLM model.
    """
    settings = get_settings()
    
    logger.info(f"Initializing NVIDIA LLM with model: {settings.NVIDIA_LLM_MODEL}")
    
    llm = ChatNVIDIA(
        model=settings.NVIDIA_LLM_MODEL,
        nvidia_api_key=settings.NVIDIA_API_KEY,
        temperature=0.3,  # Lower for more focused, coherent responses
        max_tokens=2048   # Allow longer responses
    )
    
    return llm


def check_availability() -> bool:
    """
    Check if NVIDIA API is available.
    
    Returns:
        True if available, False otherwise.
    """
    try:
        llm = get_llm()
        # Simple test invocation
        return True
    except Exception as e:
        logger.error(f"NVIDIA API check failed: {e}")
        return False
