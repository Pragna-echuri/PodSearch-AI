"""
ARIA Speech-to-Text — Groq Whisper transcription.

Model: whisper-large-v3 via Groq API
Input: raw audio bytes (WAV or WebM)
Output: transcript string
"""
from __future__ import annotations

import io
import groq
from core.config import GROQ_API_KEY


def transcribe_audio(
    audio_bytes: bytes,
    language: str = "en",
    filename: str = "audio.wav",
) -> str:
    """
    Transcribe audio bytes using Groq Whisper.

    Args:
        audio_bytes: Raw audio file bytes (WAV, WebM, MP3, etc.)
        language: Language code (default: "en" for speed, None for auto-detection)
        filename: Original filename for MIME type detection

    Returns:
        Transcribed text string
    """
    client = groq.Groq(api_key=GROQ_API_KEY)

    # Create a file-like object from bytes
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = filename

    kwargs = {
        "model": "whisper-large-v3",
        "file": audio_file,
        "response_format": "text",
    }

    if language:
        kwargs["language"] = language

    try:
        transcript = client.audio.transcriptions.create(**kwargs)
        return transcript.strip() if isinstance(transcript, str) else str(transcript).strip()
    except Exception as e:
        raise RuntimeError(f"STT transcription failed: {e}") from e
