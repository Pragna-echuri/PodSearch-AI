"""
ARIA Orchestrator Agent — routing logic that decides which agents fire.

Uses Groq llama-3.3-70b-versatile for fast JSON-based routing (~200ms).
Always includes memory_agent regardless of route.
"""
from __future__ import annotations

import json
import groq
from core.config import GROQ_API_KEY, GROQ_FAST_MODEL
from core.context import GraphState

ROUTING_PROMPT = """You are a query router for a multimodal research agent. Analyze the user's query and determine which processing agents are needed.

The available agents are:
- vision: Needed when an image is provided and needs analysis
- research: Needed when the query requires current/factual information from the web
- reasoning: Needed when the query requires deep analysis, opinion, synthesis, or complex reasoning

Rules:
1. If an image is attached, always include "vision"
2. If the query asks about current events, recent developments, statistics, or factual claims that need verification, include "research"
3. If the query asks for analysis, comparison, opinion, creative thinking, or synthesis, include "reasoning"
4. Memory agent is ALWAYS included automatically — do not include it in your response

Respond with ONLY valid JSON:
{"needs_vision": boolean, "needs_research": boolean, "needs_reasoning": boolean, "rationale": "one sentence"}"""


def orchestrator_node(state: GraphState) -> dict:
    """
    Orchestrator node — determines which agents to activate.
    Makes a single fast Groq call with JSON response format.
    """
    has_image = state.get("image_bytes") is not None
    user_text = state.get("user_text", "")

    # Fast routing decision via Groq
    client = groq.Groq(api_key=GROQ_API_KEY)

    context_info = f"Has image: {has_image}\nHas document chunks: {bool(state.get('document_chunks'))}"

    try:
        response = client.chat.completions.create(
            model=GROQ_FAST_MODEL,
            messages=[
                {"role": "system", "content": ROUTING_PROMPT},
                {"role": "user", "content": f"Query: {user_text}\n{context_info}"},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=200,
        )

        decision = json.loads(response.choices[0].message.content)
        needs_vision = decision.get("needs_vision", False) or has_image
        needs_research = decision.get("needs_research", False)
        needs_reasoning = decision.get("needs_reasoning", False)
        rationale = decision.get("rationale", "")

    except Exception:
        # Fallback: conservative routing
        needs_vision = has_image
        needs_research = True
        needs_reasoning = True
        rationale = "Fallback: routing all agents due to classification error"

    # Determine route key
    if needs_vision and needs_research:
        route = "all" if needs_reasoning else "vision_research"
    elif needs_vision:
        route = "vision_only"
    elif needs_research:
        route = "research_only"
    elif needs_reasoning:
        route = "memory_reasoning"
    else:
        route = "all"  # Default to all

    return {
        "route": route,
        "agent_trace": [{
            "agent": "orchestrator",
            "status": "done",
            "summary": f"Route: {route}. {rationale}",
        }],
    }


def route_agents(state: GraphState) -> str:
    """
    Conditional routing function for LangGraph.
    Returns the route key that maps to the set of agents to activate.
    """
    return state.get("route", "all")
