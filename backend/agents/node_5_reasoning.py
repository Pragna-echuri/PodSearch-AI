"""
PodSearch AI — Node 5: Reasoning Engine (Llama 3.3 70B via Groq).

Deep reasoning analysis using Llama 3.3 70B Versatile on Groq Free Tier.
Parses web data to extract architectural deep insights.
"""
from __future__ import annotations

import re
from core.context import PipelineState
from core.groq_client import create_groq_client, groq_chat_with_backoff
from core.config import GROQ_REASONING_MODEL, logger
from core.memory_db import update_job


REASONING_PROMPT = """You are a deep reasoning AI. Analyze all available context 
to extract non-obvious insights, logical connections, and architectural patterns.

Focus on:
- Cross-referencing web sources against memory for consistency
- Identifying gaps in the available evidence  
- Drawing conclusions that aren't immediately obvious
- Assessing confidence levels for each claim

Structure your output with clear sections:
## Key Insights
## Evidence Assessment
## Gaps & Limitations
## Confidence Summary"""


def reasoning_node(state: PipelineState) -> dict:
    """
    Node 5: Deep reasoning via Llama 3.3 70B on Groq Free Tier.
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="reasoning", progress_pct=55)

    user_text = state.get("validated_text", state.get("user_text", ""))
    api_key = state.get("groq_api_key")

    # Build context from previous nodes
    context_parts = []
    if state.get("vision_description"):
        context_parts.append(f"VISUAL ANALYSIS:\n{state['vision_description']}")
    if state.get("memory_context"):
        context_parts.append(f"MEMORY CONTEXT:\n{state['memory_context']}")
    if state.get("research_results"):
        context_parts.append(f"WEB RESEARCH:\n{state['research_results']}")
    if state.get("document_chunks"):
        context_parts.append(f"DOCUMENT CONTENT:\n{' '.join(state['document_chunks'][:3])}")

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No additional context."

    web_note = ""
    if not state.get("web_available", True):
        web_note = "\n\nNOTE: Web search was unavailable. Rely on your parametric knowledge."

    try:
        client = create_groq_client(api_key)
        response = groq_chat_with_backoff(
            client=client,
            model=GROQ_REASONING_MODEL,
            messages=[
                {"role": "system", "content": REASONING_PROMPT},
                {
                    "role": "user",
                    "content": f"User Query: {user_text}\n\nAvailable Context:\n{context}{web_note}",
                },
            ],
            temperature=0.5,
            max_tokens=2000,
        )

        reasoning_output = response.choices[0].message.content or ""

        # Strip any <think>...</think> tags (some models emit these)
        reasoning_output = re.sub(
            r'<think>.*?</think>', '', reasoning_output, flags=re.DOTALL
        ).strip()

        update_job(job_id, current_node="reasoning", progress_pct=65)

        return {
            "reasoning_output": reasoning_output,
            "current_node": "reasoning",
            "agent_trace": [{
                "agent": "reasoning",
                "status": "done",
                "summary": f"Deep analysis: {len(reasoning_output)} chars",
            }],
        }

    except Exception as e:
        logger.error(f"Reasoning node error: {e}")
        return {
            "reasoning_output": f"[Reasoning failed: {e}]",
            "current_node": "reasoning",
            "agent_trace": [{
                "agent": "reasoning",
                "status": "error",
                "summary": f"Error: {e}",
            }],
        }
