"""
PodSearch AI — LangGraph State Definition.

TypedDict state that flows through all 9 pipeline nodes.
"""
from __future__ import annotations

from typing import Optional, Any, TypedDict, Annotated
import operator


def _merge_dicts(a: dict, b: dict) -> dict:
    """Merge two dicts — b overwrites a for same keys."""
    merged = {**a}
    merged.update(b)
    return merged


class CriticResult(TypedDict, total=False):
    is_approved: bool
    missing_gaps: list[str]
    logical_fallacies: list[str]
    retry_instructions: str


class PipelineState(TypedDict, total=False):
    """LangGraph state that flows through all 9 nodes."""

    # ── Input ──
    user_text: str
    session_id: str
    image_bytes: Optional[bytes]
    image_filename: Optional[str]
    pdf_bytes: Optional[bytes]
    pdf_filename: Optional[str]
    document_chunks: list[str]
    groq_api_key: str            # per-request override

    # ── Job tracking ──
    job_id: str
    timestamp: float

    # ── Node outputs ──
    validated_text: str           # Node 1 output
    vision_description: str       # Node 2 output
    memory_context: str           # Node 3 output
    contradictions: list[dict]    # Node 3 output
    research_results: str         # Node 4 output
    research_sources: list[dict]  # Node 4 output
    web_available: bool           # Node 4 flag
    reasoning_output: str         # Node 5 output
    critic_result: CriticResult   # Node 6 output
    critic_retry_count: int       # Node 6 counter
    synthesis_markdown: str       # Node 7 output
    image_urls: list[str]         # Node 8 output
    podcast_script: str           # Node 9a output
    audio_file_path: str          # Node 9b output

    # ── Trace ──
    agent_trace: Annotated[list[dict], operator.add]
    current_node: str             # for UI progress
    error: str                    # pipeline error
