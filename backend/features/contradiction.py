"""
ARIA Contradiction Engine — flags conflicting memories before answering.

Called from store_memory() every time a new memory is added.
Uses Groq llama-3.3-70b-versatile for fast contradiction detection.
"""
from __future__ import annotations

import json
import groq
from core.config import GROQ_API_KEY, GROQ_FAST_MODEL, CONTRADICTION_SCORE_THRESHOLD


def check_for_contradictions(new_content: str, session_id: str) -> list[dict]:
    """
    Check if new content contradicts any existing memories in the session.

    Args:
        new_content: The new memory content to check
        session_id: Session to search within

    Returns:
        List of contradiction dicts with existing/new content and severity
    """
    from memory.store import search_memories_raw

    similar = search_memories_raw(
        query=new_content,
        session_id=session_id,
        top_k=3,
        score_threshold=CONTRADICTION_SCORE_THRESHOLD,
    )

    if not similar:
        return []

    client = groq.Groq(api_key=GROQ_API_KEY)
    contradictions: list[dict] = []

    for memory in similar:
        # Skip if comparing with itself (same content)
        if memory["content"].strip() == new_content.strip():
            continue

        try:
            response = client.chat.completions.create(
                model=GROQ_FAST_MODEL,
                messages=[{
                    "role": "user",
                    "content": f"""Compare these two statements for factual contradiction.
EXISTING MEMORY: {memory['content']}
NEW INFORMATION: {new_content}

A contradiction means they cannot both be true at the same time.
Differences in detail or perspective are NOT contradictions.

Reply as valid JSON only:
{{"contradicts": true or false, "explanation": "one sentence max", "severity": "low|medium|high"}}""",
                }],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=200,
            )

            result = json.loads(response.choices[0].message.content)
            if result.get("contradicts", False):
                contradictions.append({
                    "existing_id": memory["memory_id"],
                    "existing": memory["content"],
                    "new": new_content,
                    "explanation": result.get("explanation", ""),
                    "severity": result.get("severity", "medium"),
                })

        except Exception:
            # Don't fail the memory store if contradiction check fails
            continue

    return contradictions
