"""
PodSearch AI — Node 6: Structured Critic Node (Llama 3.3 via Groq).

Enforces structured output via Pydantic schema. Routes conditionally:
  - On failure → back to Node 5 (reasoning) for retry
  - On approval → forward to Node 7 (synthesis)

Uses Groq's native JSON mode with Pydantic validation + regex fallback.
"""
from __future__ import annotations

from pydantic import BaseModel, Field
from typing import List

from core.context import PipelineState
from core.groq_client import create_groq_client, groq_chat_with_backoff
from core.config import GROQ_CRITIC_MODEL, MAX_CRITIC_RETRIES, logger
from core.utils import repair_json
from core.memory_db import update_job


class CriticEvaluation(BaseModel):
    """Pydantic schema for structured critic output."""
    is_approved: bool = Field(description="Whether the reasoning passes quality check")
    missing_gaps: List[str] = Field(default_factory=list, description="Information gaps found")
    logical_fallacies: List[str] = Field(default_factory=list, description="Logical errors found")
    retry_instructions: str = Field(default="", description="Instructions for re-reasoning if rejected")


CRITIC_PROMPT = """You are a strict quality critic for AI-generated reasoning.
Evaluate the reasoning output against the original query and available context.

Check for:
1. Factual accuracy against provided sources
2. Logical consistency (no contradictions or fallacies)
3. Completeness (key aspects of the query addressed)
4. Source grounding (claims backed by evidence, not hallucinated)

You MUST respond with ONLY valid JSON matching this exact schema:
{
    "is_approved": true/false,
    "missing_gaps": ["list of missing information"],
    "logical_fallacies": ["list of logical errors found"],
    "retry_instructions": "specific instructions if rejected, empty string if approved"
}"""


def critic_node(state: PipelineState) -> dict:
    """
    Node 6: Evaluate reasoning output with Pydantic schema enforcement.
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="critic", progress_pct=70)

    reasoning_output = state.get("reasoning_output", "")
    user_text = state.get("validated_text", state.get("user_text", ""))
    api_key = state.get("groq_api_key")
    retry_count = state.get("critic_retry_count", 0)

    if not reasoning_output or reasoning_output.startswith("[Reasoning failed"):
        # If reasoning failed, auto-approve to let synthesis handle gracefully
        return {
            "critic_result": {
                "is_approved": True,
                "missing_gaps": ["Reasoning was unavailable"],
                "logical_fallacies": [],
                "retry_instructions": "",
            },
            "current_node": "critic",
            "agent_trace": [{
                "agent": "critic",
                "status": "done",
                "summary": "Auto-approved (reasoning unavailable)",
            }],
        }

    try:
        client = create_groq_client(api_key)

        # Build context summary
        context_summary = []
        if state.get("research_results"):
            context_summary.append(f"Research: {state['research_results'][:300]}")
        if state.get("memory_context"):
            context_summary.append(f"Memory: {state['memory_context'][:300]}")

        response = groq_chat_with_backoff(
            client=client,
            model=GROQ_CRITIC_MODEL,
            messages=[
                {"role": "system", "content": CRITIC_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"ORIGINAL QUERY: {user_text}\n\n"
                        f"CONTEXT SOURCES:\n{chr(10).join(context_summary)}\n\n"
                        f"REASONING TO EVALUATE:\n{reasoning_output}"
                    ),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=500,
        )

        raw_content = response.choices[0].message.content or "{}"

        # Parse with Pydantic → regex fallback
        try:
            parsed = repair_json(raw_content)
            evaluation = CriticEvaluation(**parsed)
        except Exception as parse_err:
            logger.warning(f"Critic JSON parse failed, using fallback: {parse_err}")
            evaluation = CriticEvaluation(
                is_approved=True,
                missing_gaps=["Critic parse error — auto-approved"],
                logical_fallacies=[],
                retry_instructions="",
            )

        critic_result = evaluation.model_dump()

        update_job(job_id, current_node="critic", progress_pct=75)

        return {
            "critic_result": critic_result,
            "critic_retry_count": retry_count + (0 if evaluation.is_approved else 1),
            "current_node": "critic",
            "agent_trace": [{
                "agent": "critic",
                "status": "done",
                "summary": (
                    f"{'APPROVED' if evaluation.is_approved else 'REJECTED'} "
                    f"(retry {retry_count}/{MAX_CRITIC_RETRIES})"
                    + (f" — gaps: {evaluation.missing_gaps}" if not evaluation.is_approved else "")
                ),
            }],
        }

    except Exception as e:
        logger.error(f"Critic node error: {e}")
        # On error, auto-approve to prevent pipeline stall
        return {
            "critic_result": {
                "is_approved": True,
                "missing_gaps": [f"Critic error: {e}"],
                "logical_fallacies": [],
                "retry_instructions": "",
            },
            "current_node": "critic",
            "agent_trace": [{
                "agent": "critic",
                "status": "error",
                "summary": f"Error, auto-approved: {e}",
            }],
        }


def should_retry_reasoning(state: PipelineState) -> str:
    """
    Conditional edge function for LangGraph.
    Returns 'reasoning' to retry or 'synthesis' to proceed.
    """
    critic = state.get("critic_result", {})
    retry_count = state.get("critic_retry_count", 0)

    if not critic.get("is_approved", True) and retry_count <= MAX_CRITIC_RETRIES:
        return "reasoning"
    return "synthesis"
