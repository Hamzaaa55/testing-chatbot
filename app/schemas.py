"""
Pydantic schemas for API request/response models.
"""

from pydantic import BaseModel, Field
from typing import Optional


class Message(BaseModel):
    """A single chat message."""
    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Request schema for chat endpoint."""
    query: str = Field(..., description="User's question", min_length=1, max_length=2000)
    chat_history: Optional[list[Message]] = Field(
        default=None,
        description="Optional conversation history for context"
    )
    top_k: int = Field(
        default=5,
        description="Number of documents to retrieve",
        ge=1,
        le=20
    )
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "What is the main topic of this book?",
                    "top_k": 3
                }
            ]
        }
    }


class Source(BaseModel):
    """A source document reference."""
    content: str = Field(..., description="Relevant text excerpt")
    metadata: dict = Field(default_factory=dict, description="Document metadata")
    score: Optional[float] = Field(None, description="Relevance score")


class ChatResponse(BaseModel):
    """Response schema for chat endpoint."""
    answer: str = Field(..., description="Generated answer from LLM")
    sources: list[Source] = Field(
        default_factory=list,
        description="Retrieved source documents"
    )
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "answer": "This book covers the fundamentals of physical AI systems...",
                    "sources": [
                        {
                            "content": "Chapter 1 introduces physical AI...",
                            "metadata": {"source": "chapter1.pdf", "page": 1},
                            "score": 0.92
                        }
                    ]
                }
            ]
        }
    }


class IngestRequest(BaseModel):
    """Request schema for document ingestion."""
    texts: Optional[list[str]] = Field(
        default=None,
        description="List of text content to ingest"
    )
    file_paths: Optional[list[str]] = Field(
        default=None,
        description="List of file paths to ingest (PDF, TXT, MD)"
    )
    metadata: Optional[dict] = Field(
        default=None,
        description="Additional metadata for all documents"
    )


class IngestResponse(BaseModel):
    """Response schema for document ingestion."""
    success: bool = Field(..., description="Whether ingestion succeeded")
    documents_processed: int = Field(..., description="Number of documents processed")
    chunks_created: int = Field(..., description="Number of chunks indexed")
    message: str = Field(..., description="Status message")


class HealthResponse(BaseModel):
    """Response schema for health check."""
    status: str = Field(..., description="Service status")
    qdrant_connected: bool = Field(..., description="Qdrant connection status")
    nvidia_available: bool = Field(..., description="NVIDIA API availability")
