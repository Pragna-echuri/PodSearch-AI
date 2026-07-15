"""
ARIA PDF Parser — PyMuPDF text + image extraction.

Extracts text page by page, chunks at 500 tokens with 50-token overlap.
Extracts embedded images for vision analysis.
"""
from __future__ import annotations

import io
from typing import Optional

import fitz  # PyMuPDF


def extract_text_chunks(
    pdf_bytes: bytes,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """
    Extract text from PDF and chunk it.

    Args:
        pdf_bytes: Raw PDF file bytes
        chunk_size: Target token count per chunk (approximate using words)
        overlap: Token overlap between chunks

    Returns:
        List of text chunks
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = ""

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_text = page.get_text("text")
        if page_text.strip():
            full_text += f"\n[Page {page_num + 1}]\n{page_text}"

    doc.close()

    if not full_text.strip():
        return []

    # Chunk by approximate word count (rough token estimate)
    words = full_text.split()
    chunks: list[str] = []
    i = 0

    while i < len(words):
        chunk_words = words[i : i + chunk_size]
        chunks.append(" ".join(chunk_words))
        i += chunk_size - overlap

    return chunks


def extract_images(pdf_bytes: bytes, max_images: int = 10) -> list[dict]:
    """
    Extract embedded images from a PDF.

    Args:
        pdf_bytes: Raw PDF file bytes
        max_images: Maximum number of images to extract

    Returns:
        List of dicts with image_bytes, page, and mime_type
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images: list[dict] = []

    for page_num in range(len(doc)):
        if len(images) >= max_images:
            break

        page = doc[page_num]
        image_list = page.get_images(full=True)

        for img_info in image_list:
            if len(images) >= max_images:
                break

            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
                if base_image:
                    images.append({
                        "image_bytes": base_image["image"],
                        "page": page_num + 1,
                        "mime_type": f"image/{base_image['ext']}",
                        "width": base_image.get("width", 0),
                        "height": base_image.get("height", 0),
                    })
            except Exception:
                continue

    doc.close()
    return images


def parse_pdf(pdf_bytes: bytes) -> dict:
    """
    Full PDF parsing — extract text chunks and images.

    Returns:
        dict with 'chunks' (list[str]) and 'images' (list[dict])
    """
    chunks = extract_text_chunks(pdf_bytes)
    images = extract_images(pdf_bytes)

    return {
        "chunks": chunks,
        "images": images,
        "total_chunks": len(chunks),
        "total_images": len(images),
    }
