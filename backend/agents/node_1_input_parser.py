"""
PodSearch AI — Node 1: Input Parser & Threshold Checker.

Sanitizes strings, validates MIME types via bytes inspection,
enforces structural limits (1 image or 3-page PDF max).
"""
from __future__ import annotations

from core.context import PipelineState
from core.utils import sanitize_text
from core.config import logger
from core.memory_db import update_job


def input_parser_node(state: PipelineState) -> dict:
    """
    Node 1: Sanitize text, validate files, enforce caps.
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="input_parser", progress_pct=5)

    user_text = state.get("user_text", "")
    image_bytes = state.get("image_bytes")
    pdf_bytes = state.get("pdf_bytes")

    # Sanitize user text against injection
    validated_text = sanitize_text(user_text)
    if not validated_text:
        return {
            "error": "No valid text input after sanitization.",
            "agent_trace": [{
                "agent": "input_parser",
                "status": "error",
                "summary": "Empty input after sanitization",
            }],
        }

    # Validate image if present
    if image_bytes:
        try:
            from core.file_validator import validate_image
            validate_image(image_bytes, state.get("image_filename", "upload"))
        except Exception as e:
            return {
                "error": str(e),
                "agent_trace": [{
                    "agent": "input_parser",
                    "status": "error",
                    "summary": f"Image validation failed: {e}",
                }],
            }

    # Validate PDF if present
    document_chunks = []
    if pdf_bytes:
        try:
            from core.file_validator import validate_pdf
            validate_pdf(pdf_bytes, state.get("pdf_filename", "upload.pdf"))

            # Parse PDF into text chunks
            import fitz
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            for page in doc:
                text = page.get_text("text").strip()
                if text:
                    document_chunks.append(text)
            doc.close()

        except Exception as e:
            return {
                "error": str(e),
                "agent_trace": [{
                    "agent": "input_parser",
                    "status": "error",
                    "summary": f"PDF validation failed: {e}",
                }],
            }

    # Enforce: only 1 image or 1 PDF, not both
    if image_bytes and pdf_bytes:
        logger.warning("Both image and PDF provided. Using image only.")
        document_chunks = []

    update_job(job_id, current_node="input_parser", progress_pct=10)

    return {
        "validated_text": validated_text,
        "document_chunks": document_chunks,
        "current_node": "input_parser",
        "agent_trace": [{
            "agent": "input_parser",
            "status": "done",
            "summary": f"Validated: {len(validated_text)} chars, "
                       f"image={'yes' if image_bytes else 'no'}, "
                       f"pdf_chunks={len(document_chunks)}",
        }],
    }
