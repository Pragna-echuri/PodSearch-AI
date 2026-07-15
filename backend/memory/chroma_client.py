"""
ARIA ChromaDB Client — persistent vector database initialization.
Uses cosine similarity with HNSW index.
"""
import chromadb
from chromadb.config import Settings
from core.config import CHROMA_PERSIST_PATH, CHROMA_COLLECTION_NAME
from typing import Optional

_client: Optional[chromadb.PersistentClient] = None
_collection: Optional[chromadb.Collection] = None

def get_client() -> chromadb.PersistentClient:
    """Get or create the ChromaDB persistent client."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def get_collection() -> chromadb.Collection:
    """Get or create the ARIA memory collection with cosine distance."""
    global _collection
    if _collection is None:
        client = get_client()
        _collection = client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def reset_collection() -> None:
    """Reset the collection (useful for testing)."""
    global _collection
    client = get_client()
    try:
        client.delete_collection(CHROMA_COLLECTION_NAME)
    except Exception:
        pass
    _collection = None
    get_collection()
