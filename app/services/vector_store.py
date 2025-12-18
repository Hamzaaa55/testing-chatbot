"""
Qdrant Vector Store Service.
Manages vector storage and retrieval using Qdrant.
"""

import logging
from functools import lru_cache
from typing import Optional

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from langchain_core.documents import Document

from config import get_settings
from services.embeddings import get_embeddings

logger = logging.getLogger(__name__)


@lru_cache
def get_qdrant_client() -> QdrantClient:
    """
    Get cached Qdrant client instance.
    
    Returns:
        QdrantClient: Configured Qdrant client.
    """
    settings = get_settings()
    
    logger.info(f"Connecting to Qdrant at: {settings.QDRANT_URL}")
    
    client = QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
        timeout=30
    )
    
    return client


def ensure_collection_exists() -> bool:
    """
    Ensure the Qdrant collection exists with correct dimensions, recreate if needed.
    
    Returns:
        True if collection exists or was created.
    """
    from qdrant_client.http.models import Distance, VectorParams
    
    settings = get_settings()
    client = get_qdrant_client()
    collection_name = settings.QDRANT_COLLECTION_NAME
    
    # nvidia/llama-3.2-nemoretriever-300m-embed-v2 has 2048 dimensions
    EMBEDDING_DIM = 2048
    
    try:
        # Check if collection exists
        collections = client.get_collections().collections
        existing = next((c for c in collections if c.name == collection_name), None)
        
        if existing:
            # Check if dimensions match
            collection_info = client.get_collection(collection_name)
            current_dim = collection_info.config.params.vectors.size
            
            if current_dim != EMBEDDING_DIM:
                logger.warning(f"Collection has {current_dim} dims, need {EMBEDDING_DIM}. Recreating...")
                client.delete_collection(collection_name)
                existing = None
        
        if not existing:
            logger.info(f"Creating collection: {collection_name} with {EMBEDDING_DIM} dimensions")
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIM,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"✓ Collection '{collection_name}' created")
        
        return True
    except Exception as e:
        logger.error(f"Failed to ensure collection: {e}")
        return False


def get_vector_store() -> QdrantVectorStore:
    """
    Get Qdrant vector store instance with NVIDIA embeddings.
    
    Returns:
        QdrantVectorStore: Configured vector store.
    """
    settings = get_settings()
    client = get_qdrant_client()
    embeddings = get_embeddings()
    
    # Ensure collection exists before using
    ensure_collection_exists()
    
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=settings.QDRANT_COLLECTION_NAME,
        embedding=embeddings
    )
    
    return vector_store


def get_retriever(top_k: Optional[int] = None):
    """
    Get a retriever from the vector store.
    
    Args:
        top_k: Number of documents to retrieve (default from settings).
        
    Returns:
        VectorStoreRetriever: Configured retriever.
    """
    settings = get_settings()
    vector_store = get_vector_store()
    
    k = top_k or settings.TOP_K_RESULTS
    
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    
    return retriever


async def add_documents(documents: list[Document]) -> list[str]:
    """
    Add documents to the vector store.
    
    Args:
        documents: List of LangChain Document objects.
        
    Returns:
        List of document IDs.
    """
    vector_store = get_vector_store()
    
    logger.info(f"Adding {len(documents)} documents to vector store")
    
    ids = await vector_store.aadd_documents(documents)
    
    logger.info(f"Successfully added {len(ids)} documents")
    
    return ids


async def similarity_search(
    query: str,
    top_k: Optional[int] = None
) -> list[tuple[Document, float]]:
    """
    Perform similarity search with scores.
    
    Args:
        query: Search query text.
        top_k: Number of results to return.
        
    Returns:
        List of (Document, score) tuples.
    """
    settings = get_settings()
    vector_store = get_vector_store()
    
    k = top_k or settings.TOP_K_RESULTS
    
    results = await vector_store.asimilarity_search_with_score(query, k=k)
    
    return results


def check_connection() -> bool:
    """
    Check if Qdrant connection is healthy.
    
    Returns:
        True if connected, False otherwise.
    """
    try:
        client = get_qdrant_client()
        client.get_collections()
        return True
    except ResponseHandlingException as e:
        logger.error(f"Qdrant connection failed: {e}")
        return False
    except Exception as e:
        logger.error(f"Qdrant health check failed: {e}")
        return False
