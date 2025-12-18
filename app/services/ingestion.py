"""
Document Ingestion Service.
Handles loading, chunking, and indexing documents into Qdrant.
"""

import logging
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)

from config import get_settings
from services.vector_store import add_documents

logger = logging.getLogger(__name__)


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    Get configured text splitter for document chunking.
    
    Returns:
        RecursiveCharacterTextSplitter: Configured splitter.
    """
    settings = get_settings()
    
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )


def load_document(file_path: str) -> list[Document]:
    """
    Load a document from file path based on extension.
    
    Args:
        file_path: Path to the document file.
        
    Returns:
        List of Document objects.
        
    Raises:
        ValueError: If file type is not supported.
    """
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    extension = path.suffix.lower()
    
    loaders = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".md": TextLoader  # Use TextLoader for markdown (no unstructured dependency)
    }
    
    if extension not in loaders:
        raise ValueError(f"Unsupported file type: {extension}. Supported: {list(loaders.keys())}")
    
    loader_class = loaders[extension]
    loader = loader_class(str(path))
    
    logger.info(f"Loading document: {file_path}")
    
    return loader.load()


def create_documents_from_texts(
    texts: list[str],
    metadata: Optional[dict] = None
) -> list[Document]:
    """
    Create Document objects from raw text strings.
    
    Args:
        texts: List of text content.
        metadata: Optional metadata to attach to all documents.
        
    Returns:
        List of Document objects.
    """
    base_metadata = metadata or {}
    
    documents = []
    for i, text in enumerate(texts):
        doc_metadata = {**base_metadata, "source": f"text_{i}", "index": i}
        documents.append(Document(page_content=text, metadata=doc_metadata))
    
    return documents


async def ingest_texts(
    texts: list[str],
    metadata: Optional[dict] = None
) -> tuple[int, int]:
    """
    Ingest raw text content into the vector store.
    
    Args:
        texts: List of text content to ingest.
        metadata: Optional metadata for all documents.
        
    Returns:
        Tuple of (documents_processed, chunks_created).
    """
    logger.info(f"Ingesting {len(texts)} text documents")
    
    # Create documents
    documents = create_documents_from_texts(texts, metadata)
    
    # Split into chunks
    splitter = get_text_splitter()
    chunks = splitter.split_documents(documents)
    
    logger.info(f"Created {len(chunks)} chunks from {len(texts)} documents")
    
    # Add to vector store
    await add_documents(chunks)
    
    return len(texts), len(chunks)


async def ingest_files(
    file_paths: list[str],
    metadata: Optional[dict] = None
) -> tuple[int, int]:
    """
    Ingest files into the vector store.
    
    Args:
        file_paths: List of file paths to ingest.
        metadata: Optional additional metadata.
        
    Returns:
        Tuple of (documents_processed, chunks_created).
    """
    logger.info(f"Ingesting {len(file_paths)} files")
    
    all_documents = []
    
    for file_path in file_paths:
        try:
            docs = load_document(file_path)
            
            # Add extra metadata
            if metadata:
                for doc in docs:
                    doc.metadata.update(metadata)
            
            all_documents.extend(docs)
            logger.info(f"Loaded {len(docs)} pages from {file_path}")
            
        except Exception as e:
            logger.error(f"Failed to load {file_path}: {e}")
            raise
    
    # Split into chunks
    splitter = get_text_splitter()
    chunks = splitter.split_documents(all_documents)
    
    logger.info(f"Created {len(chunks)} chunks from {len(file_paths)} files")
    
    # Add to vector store
    await add_documents(chunks)
    
    return len(file_paths), len(chunks)
