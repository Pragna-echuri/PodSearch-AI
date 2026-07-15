"""
PodSearch AI — Node 4: Research Engine (DuckDuckGo).

Programmatic web search with retry logic and try/catch fallback
to parametric knowledge. No API key required.
"""
from __future__ import annotations

import time
from core.context import PipelineState
from core.config import logger
from core.memory_db import update_job

_DDG_MAX_RETRIES = 3
_DDG_RETRY_DELAYS = [2, 4, 8]  # seconds between retries


def _try_ddg_search(query: str, max_results: int = 5) -> list[dict]:
    """Attempt DDG search with retries on rate limit."""
    from duckduckgo_search import DDGS

    last_error = None
    for attempt in range(_DDG_MAX_RETRIES):
        try:
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=max_results))
        except Exception as e:
            last_error = e
            err_str = str(e).lower()
            if "ratelimit" in err_str or "202" in err_str or "403" in err_str:
                delay = _DDG_RETRY_DELAYS[min(attempt, len(_DDG_RETRY_DELAYS) - 1)]
                logger.info(f"DDG rate-limited (attempt {attempt + 1}), waiting {delay}s...")
                time.sleep(delay)
            else:
                raise  # Non-rate-limit error, don't retry

    raise last_error  # All retries exhausted


def research_node(state: PipelineState) -> dict:
    """
    Node 4: Search the web via DuckDuckGo with retry logic.
    Falls back to parametric knowledge if DDG blocks the IP.
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="research", progress_pct=40)

    user_text = state.get("validated_text", state.get("user_text", ""))
    if not user_text:
        return {
            "research_results": "",
            "research_sources": [],
            "web_available": False,
            "current_node": "research",
            "agent_trace": [{
                "agent": "research",
                "status": "skipped",
                "summary": "No query for research",
            }],
        }

    try:
        search_results = _try_ddg_search(user_text, max_results=5)

        results = []
        sources = []
        for i, r in enumerate(search_results, 1):
            title = r.get("title", "")
            body = r.get("body", "")
            href = r.get("href", "")
            results.append(f"[{i}] {title}\nURL: {href}\n{body}")
            sources.append({"title": title, "url": href, "snippet": body})

        research_text = "\n\n---\n\n".join(results) if results else "No results found."

        update_job(job_id, current_node="research", progress_pct=50)

        return {
            "research_results": research_text,
            "research_sources": sources,
            "web_available": True,
            "current_node": "research",
            "agent_trace": [{
                "agent": "research",
                "status": "done",
                "summary": f"Found {len(sources)} web sources",
            }],
        }

    except Exception as e:
        # ── Web Degradation Maneuver ──
        logger.warning(f"DuckDuckGo search failed after retries: {e}")
        fallback_msg = (
            "⚠️ Warning: Live Web Sourcing Unavailable "
            "(Falling back to static parametric knowledge)"
        )

        update_job(job_id, current_node="research", progress_pct=50)

        return {
            "research_results": fallback_msg,
            "research_sources": [],
            "web_available": False,
            "current_node": "research",
            "agent_trace": [{
                "agent": "research",
                "status": "done",
                "summary": f"DDG blocked/failed after {_DDG_MAX_RETRIES} retries: {e}",
            }],
        }

