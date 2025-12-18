"""
Document Ingestion API Routes.
Provides endpoints for adding documents to the vector store.
"""

import logging
from fastapi import APIRouter, HTTPException

from schemas import IngestRequest, IngestResponse
from services.ingestion import ingest_texts, ingest_files

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/ingest", tags=["Ingestion"])


@router.post("", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest) -> IngestResponse:
    """
    Ingest documents into the vector store.
    
    Accepts either raw text content or file paths (PDF, TXT, MD).
    Documents are chunked and embedded before indexing.
    
    Args:
        request: Ingestion request with texts or file paths.
        
    Returns:
        IngestResponse with processing statistics.
    """
    try:
        if not request.texts and not request.file_paths:
            raise HTTPException(
                status_code=400,
                detail="Either 'texts' or 'file_paths' must be provided"
            )
        
        total_docs = 0
        total_chunks = 0
        
        # Process raw texts
        if request.texts:
            logger.info(f"Ingesting {len(request.texts)} text documents")
            docs, chunks = await ingest_texts(
                texts=request.texts,
                metadata=request.metadata
            )
            total_docs += docs
            total_chunks += chunks
        
        # Process files
        if request.file_paths:
            logger.info(f"Ingesting {len(request.file_paths)} files")
            docs, chunks = await ingest_files(
                file_paths=request.file_paths,
                metadata=request.metadata
            )
            total_docs += docs
            total_chunks += chunks
        
        return IngestResponse(
            success=True,
            documents_processed=total_docs,
            chunks_created=total_chunks,
            message=f"Successfully ingested {total_docs} documents into {total_chunks} chunks"
        )
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise HTTPException(status_code=404, detail=str(e))
        
    except ValueError as e:
        logger.error(f"Invalid input: {e}")
        raise HTTPException(status_code=400, detail=str(e))
        
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during ingestion: {str(e)}"
        )
