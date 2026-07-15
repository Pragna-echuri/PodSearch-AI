"""
ARIA Vision Agent — Gemini 2.5 Flash image analysis node.

Analyzes uploaded images and stores the description as a memory.
"""
from __future__ import annotations

from core.context import GraphState
from multimodal.vision import analyze_image
from memory.store import store_memory
from memory.embedder import embed_multimodal


def vision_agent_node(state: GraphState) -> dict:
    """
    Vision agent LangGraph node.
    Analyzes the image, stores description as memory, returns results.
    """
    image_bytes = state.get("image_bytes")
    user_text = state.get("user_text", "")
    session_id = state.get("session_id", "")
    workspace_id = state.get("workspace_id", "default")

    if not image_bytes:
        return {
            "agent_results": {"vision": "No image provided"},
            "agent_trace": [{
                "agent": "vision_agent",
                "status": "skipped",
                "summary": "No image to analyze",
            }],
        }

    try:
        # Analyze image with Gemini Vision
        description = analyze_image(image_bytes, user_text)

        # Store image description as a memory
        store_memory(
            content=f"[Image Analysis] {description[:500]}",
            session_id=session_id,
            workspace_id=workspace_id,
            author="system",
            scope="personal",
            extra_metadata={"type": "image_memory"},
        )

        return {
            "image_description": description,
            "agent_results": {"vision": description},
            "agent_trace": [{
                "agent": "vision_agent",
                "status": "done",
                "summary": f"Analyzed image: {description[:100]}...",
            }],
        }

    except Exception as e:
        return {
            "agent_results": {"vision": f"Vision analysis failed: {e}"},
            "agent_trace": [{
                "agent": "vision_agent",
                "status": "error",
                "summary": f"Error: {e}",
            }],
        }
