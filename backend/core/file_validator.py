"""
PodSearch AI — File Validation via python-magic.

Inspects raw file bytes to detect true MIME types, blocking
executables disguised as images/PDFs. Enforces structural limits.
"""
from __future__ import annotations

import magic
from core.config import MAX_PDF_PAGES, logger

ALLOWED_IMAGE_MIMES = {
    "image/jpeg", "image/png", "image/gif", "image/webp", "image/bmp",
}
ALLOWED_PDF_MIME = "application/pdf"
BLOCKED_MIMES = {
    "application/x-executable", "application/x-dosexec",
    "application/x-mach-binary", "application/x-sharedlib",
    "application/x-msdownload", "application/x-elf",
}


class FileValidationError(Exception):
    """Raised when file validation fails."""
    pass


def validate_image(file_bytes: bytes, filename: str = "upload") -> str:
    """
    Validate an image file by inspecting raw bytes.

    Returns the detected MIME type if valid.
    Raises FileValidationError if invalid or dangerous.
    """
    detected = magic.from_buffer(file_bytes[:2048], mime=True)

    if detected in BLOCKED_MIMES:
        raise FileValidationError(
            f"Blocked: '{filename}' detected as executable ({detected})"
        )

    if detected not in ALLOWED_IMAGE_MIMES:
        raise FileValidationError(
            f"Invalid image: '{filename}' detected as {detected}, "
            f"expected one of {ALLOWED_IMAGE_MIMES}"
        )

    logger.info(f"Image validated: {filename} → {detected}")
    return detected


def validate_pdf(file_bytes: bytes, filename: str = "upload.pdf") -> str:
    """
    Validate a PDF file by inspecting raw bytes and enforcing page limit.

    Returns the detected MIME type if valid.
    Raises FileValidationError if invalid or exceeds page limit.
    """
    detected = magic.from_buffer(file_bytes[:2048], mime=True)

    if detected in BLOCKED_MIMES:
        raise FileValidationError(
            f"Blocked: '{filename}' detected as executable ({detected})"
        )

    if detected != ALLOWED_PDF_MIME:
        raise FileValidationError(
            f"Invalid PDF: '{filename}' detected as {detected}"
        )

    # Check page count using PyMuPDF
    try:
        import fitz
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        page_count = len(doc)
        doc.close()

        if page_count > MAX_PDF_PAGES:
            raise FileValidationError(
                f"PDF exceeds {MAX_PDF_PAGES}-page limit: '{filename}' has {page_count} pages"
            )
    except FileValidationError:
        raise
    except Exception as e:
        raise FileValidationError(f"PDF parsing error: {e}")

    logger.info(f"PDF validated: {filename} → {detected}, pages within limit")
    return detected
