"""
RAG Chatbot - FastAPI Application.
Production-ready RAG chatbot using NVIDIA AI and Qdrant.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import get_settings
from schemas import HealthResponse
from routes import chat, ingest
from services.vector_store import check_connection as check_qdrant
from services.llm import check_availability as check_nvidia

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown events."""
    # Startup
    logger.info("Starting RAG Chatbot API...")
    settings = get_settings()
    logger.info(f"Qdrant collection: {settings.QDRANT_COLLECTION_NAME}")
    logger.info(f"NVIDIA LLM model: {settings.NVIDIA_LLM_MODEL}")
    logger.info(f"NVIDIA embedding model: {settings.NVIDIA_EMBEDDING_MODEL}")
    
    # Validate connections
    if check_qdrant():
        logger.info("✓ Qdrant connection verified")
    else:
        logger.warning("⚠ Qdrant connection failed - check configuration")
    
    yield
    
    # Shutdown
    logger.info("Shutting down RAG Chatbot API...")


# Create FastAPI application
app = FastAPI(
    title="RAG Chatbot API",
    description="Production-ready RAG chatbot using NVIDIA AI and Qdrant vector store",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(chat.router)
app.include_router(ingest.router)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    
    Verifies connectivity to Qdrant and NVIDIA services.
    
    Returns:
        HealthResponse with service status.
    """
    qdrant_ok = check_qdrant()
    nvidia_ok = check_nvidia()
    
    status = "healthy" if (qdrant_ok and nvidia_ok) else "degraded"
    
    return HealthResponse(
        status=status,
        qdrant_connected=qdrant_ok,
        nvidia_available=nvidia_ok
    )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "RAG Chatbot API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


if __name__ == "__main__":
    import uvicorn
    
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True
    )
