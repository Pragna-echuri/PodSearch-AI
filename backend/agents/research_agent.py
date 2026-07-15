"""
ARIA Research Agent — Tavily web search via Groq for summarization.

Uses Tavily API for web search and Groq llama-3.3-70b-versatile
to synthesize search results into a coherent research summary.
"""
from __future__ import annotations

import json
import groq
from tavily import TavilyClient
from core.config import GROQ_API_KEY, TAVILY_API_KEY, GROQ_FAST_MODEL
from core.context import GraphState

RESEARCH_SYNTHESIS_PROMPT = """You are a research assistant. Synthesize the following web search results into a coherent, factual summary that directly addresses the user's query.

Focus on:
- Key facts and data points
- Multiple perspectives if they exist
- Recent developments
- Source attribution (mention which sources support each claim)

Be concise but comprehensive. Cite sources inline."""


def research_agent_node(state: GraphState) -> dict:
    """
    Research agent LangGraph node.
    Searches the web via Tavily and synthesizes results via Groq.
    """
    user_text = state.get("user_text", "")

    if not user_text:
        return {
            "agent_results": {"research": "No query provided for research"},
            "agent_trace": [{
                "agent": "research_agent",
                "status": "skipped",
                "summary": "No query to research",
            }],
        }

    try:
        # Step 1: Tavily web search
        tavily = TavilyClient(api_key=TAVILY_API_KEY)
        search_results = tavily.search(
            query=user_text,
            search_depth="advanced",
            max_results=5,
            include_answer=True,
        )

        # Format search results for LLM
        formatted_results = []
        for i, result in enumerate(search_results.get("results", []), 1):
            formatted_results.append(
                f"[{i}] {result.get('title', 'No title')}\n"
                f"URL: {result.get('url', '')}\n"
                f"Content: {result.get('content', '')}\n"
            )

        search_context = "\n---\n".join(formatted_results)
        tavily_answer = search_results.get("answer", "")

        # Step 2: Synthesize with Groq LLM
        client = groq.Groq(api_key=GROQ_API_KEY)

        response = client.chat.completions.create(
            model=GROQ_FAST_MODEL,
            messages=[
                {"role": "system", "content": RESEARCH_SYNTHESIS_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"User Query: {user_text}\n\n"
                        f"Tavily Quick Answer: {tavily_answer}\n\n"
                        f"Detailed Search Results:\n{search_context}"
                    ),
                },
            ],
            temperature=0.3,
            max_tokens=1500,
        )

        research_summary = response.choices[0].message.content

        return {
            "agent_results": {"research": research_summary},
            "agent_trace": [{
                "agent": "research_agent",
                "status": "done",
                "summary": f"Found {len(search_results.get('results', []))} sources, synthesized research",
            }],
        }

    except Exception as e:
        return {
            "agent_results": {"research": f"Research failed: {e}"},
            "agent_trace": [{
                "agent": "research_agent",
                "status": "error",
                "summary": f"Error: {e}",
            }],
        }
