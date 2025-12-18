"""
RAG Chain Service.
Combines retrieval and generation into a complete RAG pipeline using LCEL.
"""

import logging
import re
from pathlib import Path
from typing import AsyncIterator, Optional

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage

from services.vector_store import get_retriever, similarity_search
from services.llm import get_llm
from schemas import Message, Source

logger = logging.getLogger(__name__)

# RAG System Prompt - Clean, professional responses
RAG_SYSTEM_PROMPT = """You are a knowledgeable AI assistant for the "Physical AI & Humanoid Robotics" course. 
Your role is to help students understand the course material by providing clear, well-structured answers.

Use the following course content to answer the question:

{context}

IMPORTANT RESPONSE GUIDELINES:
1. Write in a natural, conversational tone - like a helpful tutor
2. DO NOT include source references like "[Source 1]" or file paths in your response
3. Structure your answers clearly with proper formatting:
   - Use bullet points for lists
   - Use numbered lists for sequences/steps
   - Use **bold** for important terms
   - Use headings when covering multiple topics
4. Keep responses focused and well-organized
5. If the information isn't in the context, honestly say you don't have that information
6. Be encouraging and supportive in your tone"""


def get_clean_source_name(source_path: str) -> str:
    """Extract a clean, readable source name from file path."""
    try:
        path = Path(source_path)
        # Get the parent folder (week-01, intro, etc.) and filename
        parent = path.parent.name
        name = path.stem  # filename without extension
        
        # Format nicely
        if parent.startswith("week-"):
            week_num = parent.replace("week-", "Week ")
            return f"{week_num}: {name.replace('-', ' ').title()}"
        else:
            return f"{parent.title()}: {name.replace('-', ' ').title()}"
    except:
        return "Course Material"


def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents into clean context (no source headers for LLM)."""
    formatted = []
    for doc in docs:
        # Just include the content, no source labels
        # The LLM doesn't need to know about sources
        content = doc.page_content.strip()
        formatted.append(content)
    return "\n\n---\n\n".join(formatted)


def convert_chat_history(messages: Optional[list[Message]]) -> list:
    """Convert chat history to LangChain message format."""
    if not messages:
        return []
    
    result = []
    for msg in messages:
        if msg.role == "user":
            result.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            result.append(AIMessage(content=msg.content))
    return result


async def get_rag_response(
    query: str,
    chat_history: Optional[list[Message]] = None,
    top_k: int = 5
) -> tuple[str, list[Source]]:
    """
    Get a RAG response for the given query.
    
    Args:
        query: User's question.
        chat_history: Optional conversation history.
        top_k: Number of documents to retrieve.
        
    Returns:
        Tuple of (answer, sources).
    """
    logger.info(f"Processing RAG query: {query[:100]}...")
    
    # Retrieve relevant documents with scores
    results = await similarity_search(query, top_k=top_k)
    
    # Extract documents and create clean sources for API response
    docs = [doc for doc, _ in results]
    sources = [
        Source(
            content=doc.page_content[:300],  # Brief excerpt
            metadata={
                "source": get_clean_source_name(doc.metadata.get("source", "Unknown")),
                "relevance": round(float(score) * 100, 1)
            },
            score=float(score)
        )
        for doc, score in results
    ]
    
    # Format context (clean, no source labels)
    context = format_docs(docs)
    
    # Create prompt template
    if chat_history:
        prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}")
        ])
        history_messages = convert_chat_history(chat_history)
    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{question}")
        ])
        history_messages = None
    
    # Get LLM
    llm = get_llm()
    
    # Create chain
    chain = prompt | llm | StrOutputParser()
    
    # Invoke chain
    if history_messages:
        answer = await chain.ainvoke({
            "context": context,
            "question": query,
            "chat_history": history_messages
        })
    else:
        answer = await chain.ainvoke({
            "context": context,
            "question": query
        })
    
    logger.info(f"Generated answer with {len(sources)} sources")
    
    return answer, sources


async def stream_rag_response(
    query: str,
    chat_history: Optional[list[Message]] = None,
    top_k: int = 5
) -> AsyncIterator[str]:
    """
    Stream a RAG response for the given query.
    
    Args:
        query: User's question.
        chat_history: Optional conversation history.
        top_k: Number of documents to retrieve.
        
    Yields:
        Chunks of the generated response.
    """
    logger.info(f"Streaming RAG query: {query[:100]}...")
    
    # Retrieve relevant documents
    results = await similarity_search(query, top_k=top_k)
    docs = [doc for doc, _ in results]
    
    # Format context (clean, no source labels)
    context = format_docs(docs)
    
    # Create prompt template
    if chat_history:
        prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}")
        ])
        history_messages = convert_chat_history(chat_history)
    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{question}")
        ])
        history_messages = None
    
    # Get LLM
    llm = get_llm()
    
    # Create chain
    chain = prompt | llm | StrOutputParser()
    
    # Stream response
    if history_messages:
        async for chunk in chain.astream({
            "context": context,
            "question": query,
            "chat_history": history_messages
        }):
            yield chunk
    else:
        async for chunk in chain.astream({
            "context": context,
            "question": query
        }):
            yield chunk
