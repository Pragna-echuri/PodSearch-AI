"""
PodSearch AI — Node 2: Async Local Vision Node (Ollama/Moondream).

Processes images via local CPU using moondream model through Ollama.
Returns raw text description into the state payload.
"""
from __future__ import annotations

import httpx
from core.context import PipelineState
from core.config import OLLAMA_BASE_URL, OLLAMA_VISION_MODEL, logger
from core.memory_db import update_job
import base64


def _check_ollama_status() -> dict:
    """Check if Ollama is running and moondream is available."""
    try:
        resp = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            model_names = [m.get("name", "").split(":")[0] for m in models]
            return {
                "online": True,
                "models": model_names,
                "has_moondream": OLLAMA_VISION_MODEL in model_names,
            }
    except Exception:
        pass
    return {"online": False, "models": [], "has_moondream": False}


def vision_node(state: PipelineState) -> dict:
    """
    Node 2: Process image through Ollama/moondream for CPU-based vision.
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="vision", progress_pct=15)

    image_bytes = state.get("image_bytes")
    user_text = state.get("validated_text", state.get("user_text", ""))

    if not image_bytes:
        return {
            "vision_description": "",
            "current_node": "vision",
            "agent_trace": [{
                "agent": "vision",
                "status": "skipped",
                "summary": "No image provided",
            }],
        }

    # Check Ollama availability
    status = _check_ollama_status()
    if not status["online"]:
        return {
            "vision_description": "[Vision unavailable: Ollama is not running. Start with 'ollama serve']",
            "current_node": "vision",
            "agent_trace": [{
                "agent": "vision",
                "status": "error",
                "summary": "Ollama offline — cannot process image",
            }],
        }

    if not status["has_moondream"]:
        return {
            "vision_description": f"[Vision unavailable: moondream model not found. Run 'ollama pull {OLLAMA_VISION_MODEL}']",
            "current_node": "vision",
            "agent_trace": [{
                "agent": "vision",
                "status": "error",
                "summary": f"Model '{OLLAMA_VISION_MODEL}' not available",
            }],
        }

    try:
        # Encode image as base64 for Ollama API
        img_b64 = base64.b64encode(image_bytes).decode("utf-8")

        prompt = (
            f"Describe this image in detail. Focus on: content, text, data, "
            f"structure, and anything relevant to: {user_text}"
        )

        # Call Ollama vision endpoint
        resp = httpx.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_VISION_MODEL,
                "prompt": prompt,
                "images": [img_b64],
                "stream": False,
                "options": {"num_ctx": 2048},
            },
            timeout=120.0,  # CPU inference can be slow
        )

        if resp.status_code != 200:
            raise RuntimeError(f"Ollama returned {resp.status_code}: {resp.text[:200]}")

        description = resp.json().get("response", "").strip()
        if not description:
            description = "[Vision model returned empty response]"

        update_job(job_id, current_node="vision", progress_pct=25)

        return {
            "vision_description": description,
            "current_node": "vision",
            "agent_trace": [{
                "agent": "vision",
                "status": "done",
                "summary": f"Image analyzed: {description[:100]}...",
            }],
        }

    except Exception as e:
        logger.error(f"Vision node error: {e}")
        return {
            "vision_description": f"[Vision analysis failed: {e}]",
            "current_node": "vision",
            "agent_trace": [{
                "agent": "vision",
                "status": "error",
                "summary": f"Error: {e}",
            }],
        }


def get_ollama_status() -> dict:
    """Public helper for health checks and UI status."""
    return _check_ollama_status()
