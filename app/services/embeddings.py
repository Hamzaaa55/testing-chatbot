"""
NVIDIA Embeddings Service.
Provides embedding generation using NVIDIA AI Endpoints.
"""

import logging
from functools import lru_cache
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_embeddings() -> NVIDIAEmbeddings:
    """
    Get cached NVIDIA embeddings instance.
    
    Returns:
        NVIDIAEmbeddings: Configured embedding model.
    """
    settings = get_settings()
    
    logger.info(f"Initializing NVIDIA embeddings with model: {settings.NVIDIA_EMBEDDING_MODEL}")
    
    embeddings = NVIDIAEmbeddings(
        model=settings.NVIDIA_EMBEDDING_MODEL,
        nvidia_api_key=settings.NVIDIA_API_KEY,
        truncate="END"  # Truncate long texts from end
    )
    
    return embeddings


async def embed_query(text: str) -> list[float]:
    """
    Generate embedding for a single query text.
    
    Args:
        text: The text to embed.
        
    Returns:
        List of floats representing the embedding vector.
    """
    embeddings = get_embeddings()
    return await embeddings.aembed_query(text)


async def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for multiple documents.
    
    Args:
        texts: List of texts to embed.
        
    Returns:
        List of embedding vectors.
    """
    embeddings = get_embeddings()
    return await embeddings.aembed_documents(texts)
