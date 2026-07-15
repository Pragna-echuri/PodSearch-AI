"""
PodSearch AI — LangGraph Pipeline.

9-node stateful graph with conditional critic→reasoning retry loop.

Flow:
  input_parser → vision → memory → research → reasoning → critic
    ↳ (rejected, retries left) → reasoning (loop back)
    ↳ (approved or max retries) → synthesis → image_match → podcast_condenser → podcast_audio → END
"""
from __future__ import annotations

from langgraph.graph import StateGraph, END
from core.context import PipelineState

from agents.node_1_input_parser import input_parser_node
from agents.node_2_vision import vision_node
from agents.node_3_memory import memory_node
from agents.node_4_research import research_node
from agents.node_5_reasoning import reasoning_node
from agents.node_6_critic import critic_node, should_retry_reasoning
from agents.node_7_synthesis import synthesis_node
from agents.node_8_image_match import image_match_node
from agents.node_9_podcast import podcast_condenser_node, podcast_audio_node


def build_graph() -> StateGraph:
    """Build and compile the PodSearch AI 9-node pipeline."""
    graph = StateGraph(PipelineState)

    # ── Register all 9 nodes ──
    graph.add_node("input_parser", input_parser_node)        # Node 1
    graph.add_node("vision", vision_node)                     # Node 2
    graph.add_node("memory", memory_node)                     # Node 3
    graph.add_node("research", research_node)                 # Node 4
    graph.add_node("reasoning", reasoning_node)               # Node 5
    graph.add_node("critic", critic_node)                     # Node 6
    graph.add_node("synthesis", synthesis_node)                # Node 7
    graph.add_node("image_match", image_match_node)           # Node 8
    graph.add_node("podcast_condenser", podcast_condenser_node)  # Node 9a
    graph.add_node("podcast_audio", podcast_audio_node)       # Node 9b

    # ── Linear flow: 1 → 2 → 3 → 4 → 5 → 6 ──
    graph.set_entry_point("input_parser")
    graph.add_edge("input_parser", "vision")
    graph.add_edge("vision", "memory")
    graph.add_edge("memory", "research")
    graph.add_edge("research", "reasoning")
    graph.add_edge("reasoning", "critic")

    # ── Conditional edge at critic: retry reasoning or proceed ──
    graph.add_conditional_edges(
        "critic",
        should_retry_reasoning,
        {
            "reasoning": "reasoning",   # Loop back for re-analysis
            "synthesis": "synthesis",    # Proceed to synthesis
        },
    )

    # ── Continue: 7 → 8 → 9a → 9b → END ──
    graph.add_edge("synthesis", "image_match")
    graph.add_edge("image_match", "podcast_condenser")
    graph.add_edge("podcast_condenser", "podcast_audio")
    graph.add_edge("podcast_audio", END)

    return graph.compile()


# ── Singleton compiled graph ──
_compiled_graph = None


def get_graph():
    """Get or create the compiled graph singleton."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
