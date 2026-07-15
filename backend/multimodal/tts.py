"""
ARIA Text-to-Speech — Gemini 2.5 Flash Preview TTS.

Model: gemini-2.5-flash-preview-tts via google-generativeai SDK
Voice: Configurable (default: Kore)
Output: Base64-encoded WAV audio

NOTE: TTS via google-generativeai uses the Live API / streaming approach.
If the model or SDK doesn't support TTS natively, we gracefully return None
so the system continues without audio.
"""
from __future__ import annotations

import base64
import io
import logging

import google.generativeai as genai
from core.config import GEMINI_API_KEY, GEMINI_TTS_MODEL, TTS_VOICE

genai.configure(api_key=GEMINI_API_KEY)
logger = logging.getLogger(__name__)


def synthesize_speech(
    text: str,
    voice: str | None = None,
    style_instructions: str = "Speak clearly and professionally at a moderate pace.",
) -> str | None:
    """
    Convert text to speech using Gemini TTS.

    Args:
        text: Text to convert to speech
        voice: Voice name (default: from config, typically "Kore")
        style_instructions: Speaking style instructions

    Returns:
        Base64-encoded WAV audio string, or None if TTS unavailable
    """
    selected_voice = voice or TTS_VOICE

    try:
        model = genai.GenerativeModel(GEMINI_TTS_MODEL)

        response = model.generate_content(
            f"{style_instructions}\n\n{text}",
            generation_config=genai.types.GenerationConfig(
                response_mime_type="audio/wav",
            ),
        )

        # Try to extract audio data
        if response.candidates and response.candidates[0].content.parts:
            part = response.candidates[0].content.parts[0]
            if hasattr(part, "inline_data") and part.inline_data:
                audio_data = part.inline_data.data
                return base64.b64encode(audio_data).decode("utf-8")

        # If the above didn't work, try the text-based fallback
        logger.warning("TTS response did not contain audio data")
        return None

    except Exception as e:
        # TTS is optional — log but don't crash
        logger.warning(f"TTS synthesis unavailable: {e}")
        return None
