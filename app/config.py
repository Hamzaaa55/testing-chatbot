"""
Configuration module for RAG Chatbot.
Loads and validates environment variables using Pydantic Settings.
"""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


def find_env_file() -> str:
    """Find .env file by searching up the directory tree."""
    current = Path(__file__).resolve().parent
    
    # Search paths: current dir, backend/, project root
    search_paths = [
        current / ".env",           # backend/app/.env
        current.parent / ".env",    # backend/.env
        current.parent.parent / ".env",  # project root/.env
    ]
    
    for path in search_paths:
        if path.exists():
            return str(path)
    
    # Default to parent .env (will show clear error if missing)
    return str(current.parent / ".env")


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=find_env_file(),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )
    
    # Qdrant Configuration
    QDRANT_URL: str = Field(..., description="Qdrant Cloud endpoint URL")
    QDRANT_API_KEY: str = Field(..., description="Qdrant API key")
    QDRANT_COLLECTION_NAME: str = Field(
        default="book_collection",
        description="Name of the Qdrant collection"
    )
    
    # NVIDIA AI Configuration
    NVIDIA_API_KEY: str = Field(..., description="NVIDIA AI Endpoints API key")
    
    # Model Configuration
    NVIDIA_EMBEDDING_MODEL: str = Field(
        default="nvidia/llama-3.2-nemoretriever-300m-embed-v2",
        description="NVIDIA embedding model name"
    )
    NVIDIA_LLM_MODEL: str = Field(
        default="meta/llama-4-maverick-17b-128e-instruct",
        description="NVIDIA LLM model name"
    )
    
    # RAG Configuration
    CHUNK_SIZE: int = Field(default=1000, description="Text chunk size for splitting")
    CHUNK_OVERLAP: int = Field(default=200, description="Overlap between chunks")
    TOP_K_RESULTS: int = Field(default=5, description="Number of documents to retrieve")
    
    # API Configuration
    API_HOST: str = Field(default="0.0.0.0", description="API host")
    API_PORT: int = Field(default=8000, description="API port")
    CORS_ORIGINS: str = Field(
        default="http://localhost:3000,http://localhost:3001",
        description="Comma-separated CORS origins"
    )
    
    @property
    def cors_origins_list(self) -> list[str]:
        """Parse CORS origins into a list."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.
    Uses lru_cache to avoid re-reading environment on every request.
    """
    return Settings()
