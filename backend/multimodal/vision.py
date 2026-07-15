"""
ARIA Vision — Gemini 2.5 Flash image analysis.

Provides structured visual analysis with sections:
[OVERVIEW] [DATA POINTS] [TRENDS] [ANOMALIES] [RELEVANCE TO QUERY]

Uses google-generativeai SDK (stable).
"""
from __future__ import annotations

import base64
import google.generativeai as genai
from core.config import GEMINI_API_KEY, GEMINI_VISION_MODEL

genai.configure(api_key=GEMINI_API_KEY)

VISION_SYSTEM_PROMPT = """You are a precise visual analyst. Analyse the provided image in the context of the user's query. Extract: all visible data points and values, trends and patterns, labels, titles, axes, legends, anomalies, and any text in the image.

Structure your response as:
[OVERVIEW]
Brief description of what the image contains.

[DATA POINTS]
All visible data points, values, numbers, and measurements.

[TRENDS]
Patterns, trends, comparisons, and relationships visible in the image.

[ANOMALIES]
Any unusual elements, outliers, or unexpected observations.

[RELEVANCE TO QUERY]
How the image content relates to the user's specific question."""


def analyze_image(image_bytes: bytes, query: str, mime_type: str = "image/jpeg") -> str:
    """
    Analyze an image using Gemini 2.5 Flash vision capabilities.

    Args:
        image_bytes: Raw image bytes
        query: User's question about the image
        mime_type: Image MIME type (default: image/jpeg)

    Returns:
        Structured analysis string
    """
    model = genai.GenerativeModel(
        model_name=GEMINI_VISION_MODEL,
        system_instruction=VISION_SYSTEM_PROMPT,
        generation_config=genai.types.GenerationConfig(
            temperature=0.3,
            max_output_tokens=2000,
        ),
    )

    # Build image part using the stable SDK format
    image_part = {
        "mime_type": mime_type,
        "data": image_bytes,
    }

    try:
        response = model.generate_content(
            [image_part, f"User's question: {query}"]
        )
        return response.text or "No analysis generated."

    except Exception as e:
        raise RuntimeError(f"Vision analysis failed: {e}") from e


def get_image_mime_type(filename: str) -> str:
    """Determine MIME type from filename extension."""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "jpg"
    mime_map = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp",
        "bmp": "image/bmp",
    }
    return mime_map.get(ext, "image/jpeg")
