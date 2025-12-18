# RAG Chatbot: Complete Code Explanation & Learning Guide

This document explains every component of the Qdrant RAG Chatbot, teaching you the concepts, architecture decisions, and code patterns used to build a production-ready AI chatbot.

---

## Table of Contents

1. [What is RAG?](#1-what-is-rag)
2. [System Architecture](#2-system-architecture)
3. [Backend Structure](#3-backend-structure)
4. [Configuration Management](#4-configuration-management)
5. [NVIDIA Embeddings](#5-nvidia-embeddings)
6. [Qdrant Vector Store](#6-qdrant-vector-store)
7. [LLM Integration](#7-llm-integration)
8. [The RAG Chain](#8-the-rag-chain)
9. [Document Ingestion](#9-document-ingestion)
10. [API Endpoints](#10-api-endpoints)
11. [Frontend Integration](#11-frontend-integration)
12. [Best Practices](#12-best-practices)

---

## 1. What is RAG?

**RAG (Retrieval-Augmented Generation)** is a technique that enhances Large Language Models by giving them access to external knowledge.

### The Problem with Pure LLMs

```
User: "What topics are covered in Week 10 of the course?"
LLM:  "I don't have information about your specific course..."
```

The LLM was trained on general data, not YOUR specific book/documents.

### The RAG Solution

```
1. User asks: "What topics are covered in Week 10?"
2. System RETRIEVES relevant chunks from your documents
3. System AUGMENTS the prompt with this context
4. LLM GENERATES an answer grounded in YOUR data
```

### Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG PIPELINE                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   User Query ──► Embedding ──► Vector Search ──► Top-K Docs     │
│       │              │              │                │          │
│       │              ▼              ▼                ▼          │
│       │         [1024-dim]     [Qdrant]      [Relevant Chunks]  │
│       │                                              │          │
│       └──────────────────────┐                       │          │
│                              ▼                       ▼          │
│                    ┌─────────────────────────────────┐          │
│                    │    PROMPT TEMPLATE               │          │
│                    │    Context: {retrieved_docs}    │          │
│                    │    Question: {user_query}       │          │
│                    └─────────────────────────────────┘          │
│                              │                                   │
│                              ▼                                   │
│                         [LLM Model]                              │
│                              │                                   │
│                              ▼                                   │
│                    Grounded Response                             │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. System Architecture

### Why These Technology Choices?

| Technology | Purpose | Why We Chose It |
|------------|---------|-----------------|
| **FastAPI** | Backend API | Async support, auto-docs, type hints |
| **LangChain** | RAG orchestration | Modular, well-documented, community support |
| **Qdrant** | Vector database | Fast, scalable, cloud-hosted option |
| **NVIDIA AI** | Embeddings + LLM | High-quality models, API access |

### Folder Structure Explained

```
backend/
├── app/
│   ├── __init__.py          # Makes 'app' a Python package
│   ├── main.py              # FastAPI app entry point
│   ├── config.py            # Environment variable management
│   ├── schemas.py           # Request/Response data models
│   ├── routes/
│   │   ├── chat.py          # Chat API endpoints
│   │   └── ingest.py        # Document ingestion endpoint
│   └── services/
│       ├── embeddings.py    # NVIDIA embedding service
│       ├── vector_store.py  # Qdrant operations
│       ├── llm.py           # NVIDIA LLM service
│       ├── rag_chain.py     # Core RAG logic
│       └── ingestion.py     # Document processing
├── requirements.txt
└── README.md
```

**Why separate `routes/` and `services/`?**

This follows the **Clean Architecture** principle:
- `routes/` = HTTP layer (handles requests/responses)
- `services/` = Business logic (reusable, testable)

---

## 3. Backend Structure

### `main.py` - The Application Entry Point

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Create the FastAPI app
app = FastAPI(
    title="RAG Chatbot API",
    description="Production-ready RAG chatbot",
    version="1.0.0"
)

# Configure CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,  # ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include route modules
app.include_router(chat.router)
app.include_router(ingest.router)
```

**Key Concepts:**

1. **CORS (Cross-Origin Resource Sharing)**: Browsers block requests from different origins by default. We allow `localhost:3000` (frontend) to call `localhost:8000` (backend).

2. **Routers**: FastAPI routers group related endpoints. `chat.router` handles `/api/chat/*`, `ingest.router` handles `/api/ingest/*`.

3. **Lifespan Events**: We use `@asynccontextmanager` to run code on startup (validate connections) and shutdown (cleanup).

---

## 4. Configuration Management

### `config.py` - Environment Variables Done Right

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=find_env_file(),  # Find .env file
        case_sensitive=True
    )
    
    # Required variables (no default = must be set)
    QDRANT_URL: str
    QDRANT_API_KEY: str
    NVIDIA_API_KEY: str
    
    # Optional with defaults
    QDRANT_COLLECTION_NAME: str = "book_collection"
    CHUNK_SIZE: int = 1000
```

**Why Pydantic Settings?**

1. **Type Validation**: If `CHUNK_SIZE` isn't an integer, you get a clear error
2. **Documentation**: Field descriptions appear in IDE hints
3. **Caching**: `@lru_cache` ensures settings are loaded once

```python
@lru_cache
def get_settings() -> Settings:
    return Settings()  # Cached after first call
```

**The `find_env_file()` Function:**

```python
def find_env_file() -> str:
    """Find .env file by searching up the directory tree."""
    current = Path(__file__).resolve().parent
    
    search_paths = [
        current / ".env",           # backend/app/.env
        current.parent / ".env",    # backend/.env
        current.parent.parent / ".env",  # project root/.env
    ]
    
    for path in search_paths:
        if path.exists():
            return str(path)
```

This allows running from different directories without changing paths.

---

## 5. NVIDIA Embeddings

### `embeddings.py` - Converting Text to Vectors

**What are Embeddings?**

Embeddings convert text into numerical vectors that capture semantic meaning.

```
"robot perception"  →  [0.12, -0.45, 0.89, ...]  (2048 dimensions)
"sensors and cameras" →  [0.11, -0.43, 0.91, ...]  (similar!)
"pizza recipe"       →  [-0.87, 0.23, -0.15, ...]  (very different)
```

**The Code:**

```python
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

@lru_cache  # Cache the embeddings model
def get_embeddings() -> NVIDIAEmbeddings:
    settings = get_settings()
    
    return NVIDIAEmbeddings(
        model="nvidia/llama-3.2-nemoretriever-300m-embed-v2",
        nvidia_api_key=settings.NVIDIA_API_KEY,
        truncate="END"  # If text too long, cut from end
    )
```

**Key Concepts:**

1. **Model Choice**: `nvidia/llama-3.2-nemoretriever-300m-embed-v2` outputs 2048-dimensional vectors
2. **Caching**: `@lru_cache` ensures we don't re-initialize the model every request
3. **Truncation**: Long documents get truncated to fit model's context window

---

## 6. Qdrant Vector Store

### `vector_store.py` - Storing and Searching Vectors

**What is a Vector Database?**

Regular databases: `SELECT * FROM docs WHERE title = 'Week 10'`
Vector databases: `SELECT * FROM docs ORDER BY similarity(embedding, query_embedding) LIMIT 5`

**Connecting to Qdrant:**

```python
from qdrant_client import QdrantClient

@lru_cache
def get_qdrant_client() -> QdrantClient:
    settings = get_settings()
    
    return QdrantClient(
        url=settings.QDRANT_URL,      # Cloud endpoint
        api_key=settings.QDRANT_API_KEY,
        timeout=30
    )
```

**Auto-Creating Collections:**

```python
def ensure_collection_exists() -> bool:
    """Create collection if it doesn't exist."""
    from qdrant_client.http.models import Distance, VectorParams
    
    client = get_qdrant_client()
    
    # Check if exists
    collections = client.get_collections().collections
    exists = any(c.name == collection_name for c in collections)
    
    if not exists:
        # Create with correct dimensions!
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=2048,  # Must match embedding model output!
                distance=Distance.COSINE  # Similarity metric
            )
        )
```

**Critical**: The `size` parameter MUST match your embedding model's output dimension. We use 2048 for NemoRetriever.

**Similarity Search:**

```python
async def similarity_search(query: str, top_k: int = 5):
    """Find most similar documents to query."""
    vector_store = get_vector_store()
    
    # This internally:
    # 1. Embeds the query using NVIDIA
    # 2. Searches Qdrant for similar vectors
    # 3. Returns documents with scores
    results = await vector_store.asimilarity_search_with_score(query, k=top_k)
    
    return results  # [(Document, score), ...]
```

---

## 7. LLM Integration

### `llm.py` - The Language Model

```python
from langchain_nvidia_ai_endpoints import ChatNVIDIA

@lru_cache
def get_llm() -> ChatNVIDIA:
    settings = get_settings()
    
    return ChatNVIDIA(
        model="meta/llama-4-maverick-17b-128e-instruct",
        nvidia_api_key=settings.NVIDIA_API_KEY,
        temperature=0.7,   # Creativity (0=deterministic, 1=creative)
        max_tokens=1024    # Max response length
    )
```

**Parameters Explained:**

- `temperature`: Lower = more focused/deterministic, Higher = more creative/varied
- `max_tokens`: Limits response length (1 token ≈ 4 characters)

---

## 8. The RAG Chain

### `rag_chain.py` - Where Magic Happens

This is the core logic that combines retrieval and generation.

**The System Prompt:**

```python
RAG_SYSTEM_PROMPT = """You are a helpful AI assistant for answering questions about a book. 
Use the following retrieved context to answer the user's question. 
If you cannot find the answer in the context, say so clearly.

Context:
{context}

Important guidelines:
- Only answer based on the provided context
- If the context doesn't contain the answer, acknowledge this
- Be helpful and conversational
- Provide specific references when possible"""
```

**Why this prompt structure?**

1. **Role definition**: "You are a helpful AI assistant..."
2. **Context injection**: `{context}` gets replaced with retrieved docs
3. **Grounding rules**: "Only answer based on the provided context"

**Formatting Retrieved Documents:**

```python
def format_docs(docs: list[Document]) -> str:
    """Format documents into readable context."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        header = f"[Source {i}: {source}]"
        formatted.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)
```

This creates:
```
[Source 1: week-10/rl-gr00t.md]
Week 10 covers reinforcement learning...

---

[Source 2: intro/overview.md]
The course spans 13 weeks...
```

**The Complete RAG Flow:**

```python
async def get_rag_response(query: str, top_k: int = 5):
    # Step 1: Retrieve relevant documents
    results = await similarity_search(query, top_k=top_k)
    docs = [doc for doc, score in results]
    
    # Step 2: Format context
    context = format_docs(docs)
    
    # Step 3: Create prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    
    # Step 4: Get LLM
    llm = get_llm()
    
    # Step 5: Create chain and invoke
    chain = prompt | llm | StrOutputParser()
    answer = await chain.ainvoke({
        "context": context,
        "question": query
    })
    
    return answer, sources
```

**Streaming Response:**

```python
async def stream_rag_response(query: str):
    """Stream response token by token."""
    # ... setup same as above ...
    
    async for chunk in chain.astream({...}):
        yield chunk  # Send each token immediately
```

Streaming provides better UX - users see the response being generated in real-time.

---

## 9. Document Ingestion

### `ingestion.py` - Preparing Documents for RAG

**The Chunking Strategy:**

Large documents must be split into smaller pieces because:
1. Embeddings have context limits
2. Smaller chunks = more precise retrieval

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_text_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=1000,      # Characters per chunk
        chunk_overlap=200,    # Overlap for context continuity
        separators=["\n\n", "\n", ". ", " ", ""]
    )
```

**Why these settings?**

- `chunk_size=1000`: ~250 words, enough context but not too broad
- `chunk_overlap=200`: Prevents losing context at chunk boundaries
- `separators`: Try to split at paragraphs first, then sentences, then words

**Example:**

```
Original: "Paragraph 1... [1000 chars] ...Paragraph 2... [1000 chars]"

After chunking:
Chunk 1: "Paragraph 1... [1000 chars]"
Chunk 2: "[last 200 chars of P1]...Paragraph 2... [800 chars]"
          ^--- overlap preserves context
```

**Loading Documents:**

```python
def load_document(file_path: str) -> list[Document]:
    extension = Path(file_path).suffix.lower()
    
    loaders = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".md": TextLoader
    }
    
    loader = loaders[extension](file_path)
    return loader.load()
```

**The Ingestion Pipeline:**

```python
async def ingest_files(file_paths: list[str]):
    all_docs = []
    
    # Load all files
    for path in file_paths:
        docs = load_document(path)
        all_docs.extend(docs)
    
    # Split into chunks
    splitter = get_text_splitter()
    chunks = splitter.split_documents(all_docs)
    
    # Add to vector store (embeds + stores)
    await add_documents(chunks)
    
    return len(file_paths), len(chunks)
```

---

## 10. API Endpoints

### `routes/chat.py` - Handling Chat Requests

**Request/Response Models (schemas.py):**

```python
from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    chat_history: list[Message] | None = None
    top_k: int = Field(default=5, ge=1, le=20)

class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
```

**Pydantic provides:**
- Automatic validation (`min_length=1` rejects empty queries)
- Type coercion (string "5" → int 5)
- OpenAPI documentation

**The Chat Endpoint:**

```python
@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        answer, sources = await get_rag_response(
            query=request.query,
            chat_history=request.chat_history,
            top_k=request.top_k
        )
        return ChatResponse(answer=answer, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

**Streaming Endpoint (SSE):**

```python
@router.post("/stream")
async def chat_stream(request: ChatRequest):
    async def generate():
        async for chunk in stream_rag_response(request.query):
            yield {"event": "message", "data": chunk}
        yield {"event": "done", "data": "[DONE]"}
    
    return EventSourceResponse(generate())
```

**Server-Sent Events (SSE)** allow the server to push data to the client in real-time.

---

## 11. Frontend Integration

### `ChatBot.tsx` - The React Component

**Message State:**

```typescript
interface Message {
    role: 'user' | 'assistant';
    content: string;
    isStreaming?: boolean;
}

const [messages, setMessages] = useState<Message[]>([]);
```

**Streaming SSE Client:**

```typescript
const sendMessageStreaming = async (query: string) => {
    const response = await fetch(`${apiUrl}/api/chat/stream`, {
        method: 'POST',
        body: JSON.stringify({ query })
    });
    
    const reader = response.body.getReader();
    
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        
        // Parse SSE format: "data: {chunk}\n"
        const text = decoder.decode(value);
        for (const line of text.split('\n')) {
            if (line.startsWith('data: ')) {
                const chunk = line.slice(6);
                // Append to last message
                setMessages(prev => {
                    const updated = [...prev];
                    updated[updated.length - 1].content += chunk;
                    return updated;
                });
            }
        }
    }
};
```

**Markdown Rendering:**

```typescript
function renderMarkdown(text: string): JSX.Element {
    // Handle code blocks
    if (text.includes('```')) {
        // Extract and render as <pre><code>
    }
    
    // Handle headers
    if (line.startsWith('# ')) {
        return <h2>{line.slice(2)}</h2>;
    }
    
    // Handle lists
    if (line.startsWith('* ')) {
        return <li>{line.slice(2)}</li>;
    }
    
    // Handle inline code, bold, italic...
}
```

---

## 12. Best Practices

### Error Handling

```python
try:
    result = await some_operation()
except SpecificError as e:
    logger.error(f"Specific error: {e}")
    raise HTTPException(status_code=400, detail="User-friendly message")
except Exception as e:
    logger.error(f"Unexpected error: {e}", exc_info=True)
    raise HTTPException(status_code=500, detail="Something went wrong")
```

### Logging

```python
import logging
logger = logging.getLogger(__name__)

logger.info("Processing query...")      # Normal operation
logger.warning("Collection missing")    # Potential issue
logger.error("API call failed", exc_info=True)  # With stack trace
```

### Caching

```python
from functools import lru_cache

@lru_cache  # Cache result forever
def get_settings():
    return Settings()

@lru_cache(maxsize=100)  # Cache last 100 results
def expensive_computation(key):
    ...
```

### Async Pattern

```python
# Bad: Blocking in async context
def sync_call():
    return requests.get(url)  # Blocks event loop!

# Good: Async all the way
async def async_call():
    async with httpx.AsyncClient() as client:
        return await client.get(url)
```

### Security

1. **Never hardcode secrets** - Use environment variables
2. **Validate all inputs** - Pydantic handles this
3. **Limit response sizes** - `max_tokens`, `top_k` limits
4. **CORS configuration** - Only allow known origins

---

## Summary

You've learned how to build a production-ready RAG chatbot:

1. **Configuration**: Pydantic Settings for env vars
2. **Embeddings**: Convert text to vectors with NVIDIA
3. **Vector Store**: Store and search with Qdrant
4. **RAG Chain**: Combine retrieval + generation
5. **Ingestion**: Chunk and index documents
6. **API**: FastAPI endpoints with streaming
7. **Frontend**: React component with markdown

**Next Steps:**
- Add authentication
- Implement conversation memory
- Add source highlighting
- Deploy to cloud
