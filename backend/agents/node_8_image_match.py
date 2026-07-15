"""
PodSearch AI — Node 8: Image Match Engine.

Scrapes DuckDuckGo Images for contextual image URLs using
high-signal nouns extracted from the synthesis output.
Includes retry logic for DDG rate limits.
"""
from __future__ import annotations

import re
import time
from core.context import PipelineState
from core.config import logger
from core.memory_db import update_job

_IMG_MAX_RETRIES = 2
_IMG_RETRY_DELAYS = [3, 6]


def _extract_key_nouns(text: str, max_words: int = 5) -> str:
    """Extract high-signal words from text for image search."""
    # Remove markdown formatting
    clean = re.sub(r'[#*_\[\]\(\)`>]', ' ', text)
    clean = re.sub(r'\s+', ' ', clean).strip()

    # Take significant words (skip common stop words)
    stop_words = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
        'would', 'could', 'should', 'may', 'might', 'can', 'shall',
        'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
        'as', 'into', 'through', 'during', 'before', 'after', 'and',
        'but', 'or', 'nor', 'not', 'so', 'yet', 'both', 'either',
        'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them',
    }

    words = clean.split()
    key_words = [
        w for w in words
        if w.lower() not in stop_words
        and len(w) > 2
        and not w.isdigit()
    ]

    # Prefer capitalized words (proper nouns / key terms)
    capitalized = [w for w in key_words if w[0].isupper()]
    if len(capitalized) >= 2:
        return " ".join(capitalized[:max_words])

    return " ".join(key_words[:max_words])


def image_match_node(state: PipelineState) -> dict:
    """
    Node 8: Search DuckDuckGo Images for contextual visuals.
    Skips if web was already unavailable from Node 4.
    """
    job_id = state.get("job_id", "")
    update_job(job_id, current_node="image_match", progress_pct=88)

    # Skip if DDG was already rate-limited in Node 4
    if not state.get("web_available", True):
        return {
            "image_urls": [],
            "current_node": "image_match",
            "agent_trace": [{
                "agent": "image_match",
                "status": "skipped",
                "summary": "Skipped — web was unavailable (DDG rate-limited)",
            }],
        }

    synthesis = state.get("synthesis_markdown", "")
    user_text = state.get("validated_text", state.get("user_text", ""))

    if not synthesis:
        return {
            "image_urls": [],
            "current_node": "image_match",
            "agent_trace": [{
                "agent": "image_match",
                "status": "skipped",
                "summary": "No synthesis to extract image keywords from",
            }],
        }

    # Extract key nouns from synthesis for image search
    search_query = _extract_key_nouns(synthesis)
    if not search_query:
        search_query = _extract_key_nouns(user_text)

    if not search_query:
        return {
            "image_urls": [],
            "current_node": "image_match",
            "agent_trace": [{
                "agent": "image_match",
                "status": "skipped",
                "summary": "Could not extract meaningful search terms",
            }],
        }

    try:
        from duckduckgo_search import DDGS

        image_urls = []
        last_error = None

        for attempt in range(_IMG_MAX_RETRIES):
            try:
                with DDGS() as ddgs:
                    results = list(ddgs.images(search_query, max_results=3))
                for r in results:
                    url = r.get("image", "")
                    if url and url.startswith("http"):
                        image_urls.append(url)
                break  # success
            except Exception as e:
                last_error = e
                err_str = str(e).lower()
                if "ratelimit" in err_str or "403" in err_str or "202" in err_str:
                    delay = _IMG_RETRY_DELAYS[min(attempt, len(_IMG_RETRY_DELAYS) - 1)]
                    logger.info(f"DDG Images rate-limited (attempt {attempt + 1}), waiting {delay}s...")
                    time.sleep(delay)
                else:
                    raise

        update_job(job_id, current_node="image_match", progress_pct=90)

        return {
            "image_urls": image_urls,
            "current_node": "image_match",
            "agent_trace": [{
                "agent": "image_match",
                "status": "done",
                "summary": f"Found {len(image_urls)} images for '{search_query}'",
            }],
        }

    except Exception as e:
        logger.warning(f"Image search failed after retries: {e}")
        return {
            "image_urls": [],
            "current_node": "image_match",
            "agent_trace": [{
                "agent": "image_match",
                "status": "error",
                "summary": f"Image search failed: {e}",
            }],
        }

