"""
ARIA Reasoning Agent — DeepSeek R1 via Groq for deep analysis.

Uses deepseek-r1-distill-llama-70b for reasoning-heavy tasks.
Supports streaming output that feeds into the SSE queue.
"""
from __future__ import annotations

import asyncio
from typing import Optional

import groq
from core.config import GROQ_API_KEY, GROQ_REASONING_MODEL
from core.context import GraphState

# Global streaming queue registry — keyed by query_id
_stream_queues: dict[str, asyncio.Queue] = {}


def get_stream_queue(query_id: str) -> asyncio.Queue:
    """Get or create a streaming queue for a query."""
    if query_id not in _stream_queues:
        _stream_queues[query_id] = asyncio.Queue()
    return _stream_queues[query_id]


def remove_stream_queue(query_id: str) -> None:
    """Clean up a streaming queue after use."""
    _stream_queues.pop(query_id, None)


REASONING_PROMPT = """You are a deep reasoning AI assistant called ARIA. You excel at complex analysis, synthesis, and critical thinking.

Given the following context from various sources, provide a thorough, well-reasoned analysis of the user's query. Consider:
- Multiple perspectives and potential biases
- Logical connections between disparate information
- Gaps in the available evidence
- Confidence levels for your conclusions

Be analytical, precise, and insightful. Identify non-obvious connections."""


def reasoning_agent_node(state: GraphState) -> dict:
    """
    Reasoning agent LangGraph node.
    Uses DeepSeek R1 via Groq for deep analysis with streaming.
    """
    user_text = state.get("user_text", "")
    agent_results = state.get("agent_results", {})
    query_id = state.get("query_id", "")

    # Build context from other agents' results
    context_parts = []
    if agent_results.get("memory"):
        context_parts.append(f"MEMORY CONTEXT:\n{agent_results['memory']}")
    if agent_results.get("research"):
        context_parts.append(f"RESEARCH FINDINGS:\n{agent_results['research']}")
    if agent_results.get("vision"):
        context_parts.append(f"VISUAL ANALYSIS:\n{agent_results['vision']}")
    if state.get("document_chunks"):
        context_parts.append(f"DOCUMENT CONTENT:\n{' '.join(state['document_chunks'][:3])}")

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No additional context available."

    try:
        client = groq.Groq(api_key=GROQ_API_KEY)

        # Stream the response
        stream = client.chat.completions.create(
            model=GROQ_REASONING_MODEL,
            messages=[
                {"role": "system", "content": REASONING_PROMPT},
                {
                    "role": "user",
                    "content": f"User Query: {user_text}\n\nAvailable Context:\n{context}",
                },
            ],
            temperature=0.5,
            max_tokens=2000,
            stream=True,
        )

        full_response = []
        for chunk in stream:
            if chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_response.append(token)
                # Push to SSE queue if available
                if query_id and query_id in _stream_queues:
                    try:
                        _stream_queues[query_id].put_nowait(token)
                    except Exception:
                        pass

        reasoning_output = "".join(full_response)

        # Signal end of stream
        if query_id and query_id in _stream_queues:
            try:
                _stream_queues[query_id].put_nowait(None)  # sentinel
            except Exception:
                pass

        return {
            "agent_results": {"reasoning": reasoning_output},
            "agent_trace": [{
                "agent": "reasoning_agent",
                "status": "done",
                "summary": f"Deep analysis complete ({len(reasoning_output)} chars)",
            }],
        }

    except Exception as e:
        if query_id and query_id in _stream_queues:
            try:
                _stream_queues[query_id].put_nowait(None)
            except Exception:
                pass

        return {
            "agent_results": {"reasoning": f"Reasoning failed: {e}"},
            "agent_trace": [{
                "agent": "reasoning_agent",
                "status": "error",
                "summary": f"Error: {e}",
            }],
        }
