"""
PodSearch AI — Node 9: Podcast Compiler.

Two sub-nodes:
  9a. Condenser: Formats synthesis into a strict 250-word dialogue script
  9b. Audio Exporter: edge-tts compiles script asynchronously into .mp3
"""
from __future__ import annotations

import asyncio
import os
import uuid

from core.context import PipelineState
from core.groq_client import create_groq_client, groq_chat_with_backoff
from core.config import (
    GROQ_SYNTHESIS_MODEL, TTS_VOICE,
    STATIC_AUDIO_DIR, PODCAST_WORD_LIMIT, logger,
)
from core.memory_db import update_job


CONDENSER_PROMPT = f"""You are a podcast script writer. Convert the following research document 
into a natural, engaging podcast dialogue script.

STRICT RULES:
1. Maximum {PODCAST_WORD_LIMIT} words — this is a hard limit to protect TTS buffer
2. Write as a single narrator monologue (no host/guest format)
3. Start with a compelling hook
4. Use conversational, clear language  
5. End with a memorable takeaway
6. Do NOT include stage directions, sound effects, or [brackets]
7. Do NOT exceed the word limit under any circumstances"""


def podcast_condenser_node(state: PipelineState) -> dict:
    """
    Node 9a: Condense synthesis into a 250-word podcast script.
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="podcast_condenser", progress_pct=92)

    synthesis = state.get("synthesis_markdown", "")
    api_key = state.get("groq_api_key")

    if not synthesis:
        return {
            "podcast_script": "",
            "current_node": "podcast_condenser",
            "agent_trace": [{
                "agent": "podcast_condenser",
                "status": "skipped",
                "summary": "No synthesis to condense",
            }],
        }

    try:
        client = create_groq_client(api_key)
        response = groq_chat_with_backoff(
            client=client,
            model=GROQ_SYNTHESIS_MODEL,
            messages=[
                {"role": "system", "content": CONDENSER_PROMPT},
                {
                    "role": "user",
                    "content": f"Convert this research document into a podcast script:\n\n{synthesis}",
                },
            ],
            temperature=0.6,
            max_tokens=600,
        )

        script = response.choices[0].message.content or ""

        # Enforce word limit
        words = script.split()
        if len(words) > PODCAST_WORD_LIMIT:
            script = " ".join(words[:PODCAST_WORD_LIMIT])
            # Find last sentence boundary
            for i in range(len(script) - 1, max(0, len(script) - 50), -1):
                if script[i] in '.!?':
                    script = script[:i + 1]
                    break

        return {
            "podcast_script": script,
            "current_node": "podcast_condenser",
            "agent_trace": [{
                "agent": "podcast_condenser",
                "status": "done",
                "summary": f"Script: {len(script.split())} words",
            }],
        }

    except Exception as e:
        logger.error(f"Podcast condenser error: {e}")
        return {
            "podcast_script": "",
            "current_node": "podcast_condenser",
            "agent_trace": [{
                "agent": "podcast_condenser",
                "status": "error",
                "summary": f"Error: {e}",
            }],
        }


def podcast_audio_node(state: PipelineState) -> dict:
    """
    Node 9b: Compile podcast script into .mp3.
    Cascade: edge-tts (primary) → gTTS (fallback).
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="podcast_audio", progress_pct=95)

    script = state.get("podcast_script", "")

    if not script:
        return {
            "audio_file_path": "",
            "current_node": "podcast_audio",
            "agent_trace": [{
                "agent": "podcast_audio",
                "status": "skipped",
                "summary": "No script to synthesize",
            }],
        }

    try:
        # Ensure output directory exists
        os.makedirs(STATIC_AUDIO_DIR, exist_ok=True)

        filename = f"podcast_{uuid.uuid4().hex[:8]}.mp3"
        filepath = os.path.join(STATIC_AUDIO_DIR, filename)

        # Try edge-tts first, fall back to gTTS
        tts_engine = _generate_audio_with_fallback(script, filepath)

        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            update_job(job_id, current_node="podcast_audio", progress_pct=100)
            return {
                "audio_file_path": filepath,
                "current_node": "podcast_audio",
                "agent_trace": [{
                    "agent": "podcast_audio",
                    "status": "done",
                    "summary": f"Audio generated via {tts_engine}: {filename}",
                }],
            }
        else:
            raise RuntimeError("TTS produced empty file")

    except Exception as e:
        logger.error(f"Podcast audio error: {e}")
        return {
            "audio_file_path": "",
            "current_node": "podcast_audio",
            "agent_trace": [{
                "agent": "podcast_audio",
                "status": "error",
                "summary": f"TTS error: {e}",
            }],
        }


def _generate_audio_with_fallback(text: str, output_path: str) -> str:
    """
    Generate MP3 audio with fallback cascade:
      1. edge-tts (high quality, Microsoft Edge backend)
      2. gTTS (Google Translate TTS, reliable fallback)
    Returns the name of the engine that succeeded.
    """
    # ── Attempt 1: edge-tts ──
    try:
        import edge_tts
        asyncio.run(
            edge_tts.Communicate(text, TTS_VOICE).save(output_path)
        )
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            logger.info("TTS: edge-tts succeeded")
            return "edge-tts"
    except Exception as e:
        logger.warning(f"edge-tts failed ({e}), trying gTTS fallback...")

    # ── Attempt 2: gTTS ──
    try:
        from gtts import gTTS as GoogleTTS
        tts = GoogleTTS(text=text, lang="en", slow=False)
        tts.save(output_path)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            logger.info("TTS: gTTS fallback succeeded")
            return "gTTS"
    except Exception as e:
        logger.error(f"gTTS also failed: {e}")

    raise RuntimeError("All TTS engines failed (edge-tts + gTTS)")

