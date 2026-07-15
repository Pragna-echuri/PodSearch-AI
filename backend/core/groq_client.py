"""
PodSearch AI — Groq Client Factory with Exponential Backoff.

Stateless per-request client instantiation to prevent multi-user leaks.
Tenacity-based retry with 429 handling and state notification.
"""
from __future__ import annotations

from typing import Any
import groq
from tenacity import (
    retry, stop_after_attempt, wait_exponential,
    retry_if_exception_type, before_sleep_log,
)
from core.config import GROQ_API_KEY, logger


class RateLimitNotification:
    """Thread-safe rate-limit state tracker for UI notifications."""
    _current: str = ""

    @classmethod
    def set(cls, msg: str):
        cls._current = msg
        logger.warning(f"Rate limit: {msg}")

    @classmethod
    def get(cls) -> str:
        return cls._current

    @classmethod
    def clear(cls):
        cls._current = ""


def _is_rate_limit(exc: BaseException) -> bool:
    """Check if exception is a Groq 429 rate limit error."""
    if isinstance(exc, groq.RateLimitError):
        return True
    if isinstance(exc, groq.APIStatusError) and exc.status_code == 429:
        return True
    return False


def create_groq_client(api_key_override: str | None = None) -> groq.Groq:
    """
    Create a stateless Groq client instance.

    Priority cascade:
      1. api_key_override (from request header)
      2. os.getenv GROQ_API_KEY (from .env)
    """
    key = api_key_override or GROQ_API_KEY
    if not key:
        raise ValueError("No Groq API key available. Set GROQ_API_KEY or provide via header.")
    return groq.Groq(api_key=key)


@retry(
    retry=retry_if_exception_type((groq.RateLimitError, groq.APIStatusError)),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    stop=stop_after_attempt(5),
    before_sleep=before_sleep_log(logger, log_level=30),  # WARNING
    reraise=True,
)
def groq_chat_with_backoff(
    client: groq.Groq,
    model: str,
    messages: list[dict],
    temperature: float = 0.3,
    max_tokens: int = 2000,
    response_format: dict | None = None,
    stream: bool = False,
) -> Any:
    """
    Call Groq chat.completions.create with exponential backoff on 429.

    On rate limit, notifies the UI state tracker before retrying.
    """
    try:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if response_format:
            kwargs["response_format"] = response_format

        result = client.chat.completions.create(**kwargs)
        RateLimitNotification.clear()
        return result

    except (groq.RateLimitError, groq.APIStatusError) as e:
        if hasattr(e, 'status_code') and e.status_code == 429:
            RateLimitNotification.set(
                "Groq API rate limit hit. Backing off and retrying..."
            )
        raise
