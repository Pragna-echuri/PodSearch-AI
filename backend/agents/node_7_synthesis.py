"""
PodSearch AI — Node 7: Synthesis Engine (Llama 3.3 via Groq).

Builds clean, source-attributed markdown text from all pipeline outputs.
"""
from __future__ import annotations

from core.context import PipelineState
from core.groq_client import create_groq_client, groq_chat_with_backoff
from core.config import GROQ_SYNTHESIS_MODEL, logger
from core.memory_db import update_job


SYNTHESIS_PROMPT = """You are PodSearch AI's synthesis engine. Generate a comprehensive, 
well-structured markdown document based on ALL available inputs.

Requirements:
1. Synthesize all sources into a unified, coherent response
2. Use markdown formatting: headers, bullet points, bold for key terms
3. Attribute claims to sources inline (e.g., "According to [Source]...")
4. If sources conflict, note the discrepancy clearly with ⚠️
5. Structure: Brief Overview → Key Findings → Deep Analysis → Conclusion
6. Be thorough yet concise — aim for 400-600 words
7. End with 2-3 actionable takeaways

Do NOT mention internal pipeline nodes or agent names."""


def synthesis_node(state: PipelineState) -> dict:
    """
    Node 7: Build source-attributed markdown synthesis.
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="synthesis", progress_pct=80)

    user_text = state.get("validated_text", state.get("user_text", ""))
    api_key = state.get("groq_api_key")

    # Gather all context
    context_parts = []
    if state.get("vision_description"):
        context_parts.append(f"[VISUAL ANALYSIS]\n{state['vision_description']}")
    if state.get("memory_context") and state["memory_context"] != "No relevant memories found.":
        context_parts.append(f"[MEMORY/HISTORY]\n{state['memory_context']}")
    if state.get("research_results"):
        context_parts.append(f"[WEB RESEARCH]\n{state['research_results']}")
    if state.get("reasoning_output"):
        context_parts.append(f"[DEEP ANALYSIS]\n{state['reasoning_output']}")
    if state.get("document_chunks"):
        context_parts.append(f"[DOCUMENT]\n{' '.join(state['document_chunks'][:2])}")

    if not context_parts:
        return {
            "synthesis_markdown": "I couldn't gather enough information to provide a meaningful response. Please try rephrasing your query.",
            "current_node": "synthesis",
            "agent_trace": [{
                "agent": "synthesis",
                "status": "done",
                "summary": "No context to synthesize",
            }],
        }

    context = "\n\n---\n\n".join(context_parts)

    # Add contradiction notes
    contradictions = state.get("contradictions", [])
    contradiction_note = ""
    if contradictions:
        notes = []
        for c in contradictions:
            notes.append(f"⚠️ CONFLICT: \"{c.get('existing', '')}\" vs \"{c.get('new', '')}\" — {c.get('explanation', '')}")
        contradiction_note = f"\n\nDETECTED CONTRADICTIONS:\n" + "\n".join(notes)

    # Web availability note
    web_note = ""
    if not state.get("web_available", True):
        web_note = "\n\nNOTE: Web search was unavailable. Mark web-dependent claims appropriately."

    try:
        client = create_groq_client(api_key)
        response = groq_chat_with_backoff(
            client=client,
            model=GROQ_SYNTHESIS_MODEL,
            messages=[
                {"role": "system", "content": SYNTHESIS_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"User Query: {user_text}\n\n"
                        f"All Available Context:\n{context}"
                        f"{contradiction_note}{web_note}"
                    ),
                },
            ],
            temperature=0.4,
            max_tokens=2500,
        )

        synthesis = response.choices[0].message.content or ""

        # Store synthesis as a system memory for future reference
        from core.memory_db import store_memory
        store_memory(
            state.get("session_id", "default"),
            f"[PodSearch Result] {synthesis[:300]}",
            author="system",
        )

        update_job(job_id, current_node="synthesis", progress_pct=85)

        return {
            "synthesis_markdown": synthesis,
            "current_node": "synthesis",
            "agent_trace": [{
                "agent": "synthesis",
                "status": "done",
                "summary": f"Generated {len(synthesis)} char markdown document",
            }],
        }

    except Exception as e:
        logger.error(f"Synthesis node error: {e}")
        return {
            "synthesis_markdown": f"Synthesis failed: {e}",
            "current_node": "synthesis",
            "agent_trace": [{
                "agent": "synthesis",
                "status": "error",
                "summary": f"Error: {e}",
            }],
        }
