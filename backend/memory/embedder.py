"""
ARIA Embedder — Gemini Embedding 2 wrapper for text and multimodal embeddings.

Uses `models/gemini-embedding-exp-03-07` (3072-dimensional vectors).
- RETRIEVAL_DOCUMENT for storage
- RETRIEVAL_QUERY for search

Uses google-generativeai SDK (stable).
"""
import logging
import google.generativeai as genai
from core.config import GEMINI_API_KEY, GEMINI_EMBEDDING_MODEL

genai.configure(api_key=GEMINI_API_KEY)
logger = logging.getLogger(__name__)


def embed_text(text: str) -> list[float]:
    """Embed text for document storage (RETRIEVAL_DOCUMENT task type)."""
    result = genai.embed_content(
        model=GEMINI_EMBEDDING_MODEL,
        content=text,
        task_type="retrieval_document",
    )
    return result["embedding"]


def embed_query(text: str) -> list[float]:
    """Embed text for query/search (RETRIEVAL_QUERY task type)."""
    result = genai.embed_content(
        model=GEMINI_EMBEDDING_MODEL,
        content=text,
        task_type="retrieval_query",
    )
    return result["embedding"]


def embed_multimodal(image_bytes: bytes, caption: str) -> list[float]:
    """
    Embed image + text together.
    Falls back to text-only embedding since google-generativeai
    embed_content doesn't support raw image bytes directly.
    """
    try:
        # Try text-only embedding with descriptive caption
        return embed_text(f"[Image] {caption}")
    except Exception as e:
        logger.warning(f"Multimodal embedding fallback: {e}")
        return embed_text(caption)
