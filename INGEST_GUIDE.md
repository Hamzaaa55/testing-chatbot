# Example: Ingest Book Content into Qdrant

This script demonstrates how to ingest book documents into the Qdrant vector store.

## Prerequisites

1. Ensure the backend is running:
   ```bash
   cd backend
   pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```

2. Have your documents ready (PDF, TXT, or MD files)

## Option 1: Using the API

### Ingest Text Content
```bash
curl -X POST http://localhost:8000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Chapter 1: Introduction to Physical AI. This book explores the intersection of...",
      "Chapter 2: Robot Perception. Robots perceive the world through various sensors..."
    ],
    "metadata": {"source": "manual", "book": "Physical AI Guide"}
  }'
```

### Ingest Files
```bash
curl -X POST http://localhost:8000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "file_paths": [
      "/path/to/chapter1.pdf",
      "/path/to/chapter2.md"
    ]
  }'
```

## Option 2: Python Script

Create a file `ingest_book.py`:

```python
"""
Batch Ingestion Script for Book Content
"""
import asyncio
from pathlib import Path
import sys

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent / "backend"))

from app.services.ingestion import ingest_files, ingest_texts
from app.services.vector_store import get_vector_store

async def ingest_book_content():
    """Ingest all book content into Qdrant."""
    
    # Option 1: Ingest from markdown docs folder
    docs_folder = Path("physical-ai-book/docs")
    
    md_files = list(docs_folder.glob("**/*.md"))
    print(f"Found {len(md_files)} markdown files")
    
    if md_files:
        file_paths = [str(f) for f in md_files]
        docs_processed, chunks_created = await ingest_files(file_paths)
        print(f"✓ Ingested {docs_processed} files → {chunks_created} chunks")
    
    # Option 2: Ingest sample content directly
    sample_texts = [
        """
        Physical AI refers to AI systems that interact with the physical world 
        through sensors and actuators. Unlike purely digital AI, physical AI 
        must deal with real-world constraints like physics, uncertainty, and 
        real-time processing requirements.
        """,
        """
        Robot perception involves processing sensor data to understand the 
        environment. Common sensors include cameras (RGB and depth), LiDAR, 
        IMUs, and tactile sensors. Modern approaches use deep learning for 
        object detection, segmentation, and scene understanding.
        """
    ]
    
    docs, chunks = await ingest_texts(
        sample_texts,
        metadata={"source": "sample", "type": "introduction"}
    )
    print(f"✓ Ingested {docs} sample texts → {chunks} chunks")


if __name__ == "__main__":
    asyncio.run(ingest_book_content())
```

Run it:
```bash
python ingest_book.py
```

## Option 3: Interactive Python

```python
import asyncio
from app.services.ingestion import ingest_texts

async def quick_ingest():
    content = [
        "Your book content here...",
        "Another chapter or section..."
    ]
    docs, chunks = await ingest_texts(content)
    print(f"Created {chunks} chunks")

asyncio.run(quick_ingest())
```

## Verifying Ingestion

Check the collection status:
```python
from app.services.vector_store import get_qdrant_client, get_settings

client = get_qdrant_client()
settings = get_settings()

info = client.get_collection(settings.QDRANT_COLLECTION_NAME)
print(f"Collection: {info.points_count} vectors")
```

## Chunking Strategy

The default configuration uses:
- **Chunk Size**: 1000 characters
- **Overlap**: 200 characters  
- **Separators**: `["\n\n", "\n", ". ", " ", ""]`

This ensures semantic coherence while maintaining retrieval precision.

Adjust in `.env`:
```env
CHUNK_SIZE=1500
CHUNK_OVERLAP=300
```
