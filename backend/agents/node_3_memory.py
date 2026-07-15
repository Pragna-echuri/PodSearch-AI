"""
PodSearch AI — Node 3: SQLite Memory Engine.

Searches local SQLite FTS5 for conversational context,
detects contradictions by comparing new input against history.
"""
from __future__ import annotations

from core.context import PipelineState
from core.memory_db import search_memories, store_memory, get_session_history, update_job
from core.groq_client import create_groq_client, groq_chat_with_backoff
from core.config import GROQ_ROUTING_MODEL, logger
from core.utils import repair_json


def memory_node(state: PipelineState) -> dict:
    """
    Node 3: Search memory, detect contradictions, store new entry.
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="memory", progress_pct=30)

    user_text = state.get("validated_text", state.get("user_text", ""))
    session_id = state.get("session_id", "default")
    api_key = state.get("groq_api_key")

    if not user_text:
        return {
            "memory_context": "",
            "contradictions": [],
            "current_node": "memory",
            "agent_trace": [{
                "agent": "memory",
                "status": "skipped",
                "summary": "No text to search",
            }],
        }

    try:
        # Search existing memories
        memories = search_memories(session_id, user_text, top_k=5)

        # Build memory context string
        memory_parts = []
        for m in memories:
            memory_parts.append(f"[{m['author']}] {m['content']}")
        memory_context = "\n".join(memory_parts) if memory_parts else "No relevant memories found."

        # Detect contradictions if we have history
        contradictions = []
        if memories:
            contradictions = _check_contradictions(user_text, memories, api_key)

        # Store current query as new memory
        store_memory(session_id, user_text, author="user")

        update_job(job_id, current_node="memory", progress_pct=35)

        return {
            "memory_context": memory_context,
            "contradictions": contradictions,
            "current_node": "memory",
            "agent_trace": [{
                "agent": "memory",
                "status": "done",
                "summary": f"Found {len(memories)} memories, {len(contradictions)} contradictions",
            }],
        }

    except Exception as e:
        logger.error(f"Memory node error: {e}")
        return {
            "memory_context": "Memory search unavailable.",
            "contradictions": [],
            "current_node": "memory",
            "agent_trace": [{
                "agent": "memory",
                "status": "error",
                "summary": f"Error: {e}",
            }],
        }


def _check_contradictions(
    new_text: str,
    existing_memories: list[dict],
    api_key: str | None = None,
) -> list[dict]:
    """Check if new input contradicts any existing memories."""
    contradictions = []

    # Only check the top 3 most relevant memories
    for mem in existing_memories[:3]:
        if mem["content"].strip() == new_text.strip():
            continue

        try:
            client = create_groq_client(api_key)
            response = groq_chat_with_backoff(
                client=client,
                model=GROQ_ROUTING_MODEL,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Compare for factual contradiction (NOT mere difference):\n"
                        f"EXISTING: {mem['content']}\n"
                        f"NEW: {new_text}\n\n"
                        f"Reply JSON only: "
                        f'{{"contradicts": true/false, "explanation": "one sentence"}}'
                    ),
                }],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=150,
            )

            result = repair_json(response.choices[0].message.content)
            if result.get("contradicts", False):
                contradictions.append({
                    "existing_id": mem["id"],
                    "existing": mem["content"],
                    "new": new_text,
                    "explanation": result.get("explanation", ""),
                })

        except Exception:
            continue

    return contradictions
