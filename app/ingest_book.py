"""
Script to ingest all book markdown files into Qdrant.
Run this from the backend/app directory.
"""
import asyncio
import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from services.ingestion import ingest_files


async def main():
    """Ingest all markdown files from the book docs folder."""
    
    # Find all markdown files in the docs folder
    docs_path = Path(__file__).parent.parent.parent / "physical-ai-book" / "docs"
    
    if not docs_path.exists():
        print(f"❌ Docs folder not found: {docs_path}")
        return
    
    md_files = list(docs_path.glob("**/*.md"))
    
    if not md_files:
        print("❌ No markdown files found")
        return
    
    print(f"📚 Found {len(md_files)} markdown files:")
    for f in md_files:
        print(f"   - {f.relative_to(docs_path)}")
    
    print("\n⏳ Ingesting documents...")
    
    try:
        file_paths = [str(f) for f in md_files]
        docs_processed, chunks_created = await ingest_files(file_paths)
        
        print(f"\n✅ Success!")
        print(f"   Documents processed: {docs_processed}")
        print(f"   Chunks created: {chunks_created}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
