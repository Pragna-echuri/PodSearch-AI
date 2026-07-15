"""
ARIA Synthesis Agent — final answer generation with Llama 3.3 via Groq.

Combines all agent results into a coherent final answer.
Triggers attribution after answer generation.
"""
from __future__ import annotations

import groq
from core.config import GROQ_API_KEY, GROQ_FAST_MODEL
from core.context import GraphState
from features.attribution import attribute_answer

SYNTHESIS_PROMPT = """You are ARIA, an intelligent research assistant. Generate a comprehensive, well-structured final answer based on ALL available agent results.

Guidelines:
1. Synthesize information from all sources into a unified, coherent response
2. Prioritize accuracy — prefer grounded facts over speculation
3. If sources conflict, note the discrepancy clearly
4. Structure your response with clear paragraphs
5. Be thorough but concise — aim for 3-5 paragraphs
6. Use natural, professional language
7. If visual analysis is available, integrate those insights naturally
8. End with a brief conclusion or key takeaway

Do NOT mention the agents or sources by name (don't say "the research agent found...").
Speak as a unified assistant presenting its findings."""


def synthesis_node(state: GraphState) -> dict:
    """
    Synthesis LangGraph node — combines all agent outputs into final answer.
    Also triggers confidence attribution on the generated answer.
    """
    user_text = state.get("user_text", "")
    agent_results = state.get("agent_results", {})
    contradictions = state.get("contradictions", [])

    # Build agent results context
    context_parts = []
    for agent_name, result in agent_results.items():
        if result and not str(result).startswith(f"{agent_name.title()} failed"):
            context_parts.append(f"[{agent_name.upper()}]\n{result}")

    if not context_parts:
        return {
            "final_answer": "I apologize, but I wasn't able to gather sufficient information to answer your query. Please try rephrasing or providing more context.",
            "attributed_answer": [],
            "agent_trace": [{
                "agent": "synthesis",
                "status": "done",
                "summary": "No agent results to synthesize",
            }],
        }

    context = "\n\n---\n\n".join(context_parts)

    # Add contradiction context if present
    contradiction_note = ""
    if contradictions:
        conflict_msgs = []
        for c in contradictions:
            conflict_msgs.append(
                f"CONFLICT: \"{c.get('existing', '')}\" vs \"{c.get('new', '')}\" — {c.get('explanation', '')}"
            )
        contradiction_note = f"\n\n⚠️ DETECTED CONTRADICTIONS:\n" + "\n".join(conflict_msgs)

    try:
        client = groq.Groq(api_key=GROQ_API_KEY)

        response = client.chat.completions.create(
            model=GROQ_FAST_MODEL,
            messages=[
                {"role": "system", "content": SYNTHESIS_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"User Query: {user_text}\n\n"
                        f"Agent Results:\n{context}"
                        f"{contradiction_note}"
                    ),
                },
            ],
            temperature=0.4,
            max_tokens=2000,
        )

        final_answer = response.choices[0].message.content

        # Run confidence attribution on the answer
        try:
            attributed = attribute_answer(final_answer, agent_results)
        except Exception:
            attributed = []

        return {
            "final_answer": final_answer,
            "attributed_answer": attributed,
            "agent_trace": [{
                "agent": "synthesis",
                "status": "done",
                "summary": f"Generated {len(final_answer)} char answer with {len(attributed)} attributed sentences",
            }],
        }

    except Exception as e:
        return {
            "final_answer": f"I encountered an error while synthesizing the response: {e}",
            "attributed_answer": [],
            "agent_trace": [{
                "agent": "synthesis",
                "status": "error",
                "summary": f"Synthesis error: {e}",
            }],
        }
