"""
Chat API Routes.
Provides endpoints for RAG-based chat interactions.
"""

import logging
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from schemas import ChatRequest, ChatResponse, Source
from services.rag_chain import get_rag_response, stream_rag_response

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Send a query to the RAG chatbot and receive a complete response.
    
    This endpoint retrieves relevant documents from the vector store
    and generates a grounded response using the LLM.
    
    Args:
        request: Chat request containing query and optional history.
        
    Returns:
        ChatResponse with answer and source documents.
    """
    try:
        logger.info(f"Chat request received: {request.query[:50]}...")
        
        answer, sources = await get_rag_response(
            query=request.query,
            chat_history=request.chat_history,
            top_k=request.top_k
        )
        
        return ChatResponse(answer=answer, sources=sources)
        
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing your request: {str(e)}"
        )


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """
    Send a query to the RAG chatbot and receive a streaming response.
    
    This endpoint streams the response token by token using Server-Sent Events (SSE).
    Useful for real-time UI updates as the response is generated.
    
    Args:
        request: Chat request containing query and optional history.
        
    Returns:
        SSE stream of response tokens.
    """
    async def generate():
        try:
            logger.info(f"Stream request received: {request.query[:50]}...")
            
            async for chunk in stream_rag_response(
                query=request.query,
                chat_history=request.chat_history,
                top_k=request.top_k
            ):
                yield {"event": "message", "data": chunk}
            
            yield {"event": "done", "data": "[DONE]"}
            
        except Exception as e:
            logger.error(f"Stream error: {e}", exc_info=True)
            yield {"event": "error", "data": str(e)}
    
    return EventSourceResponse(generate())
