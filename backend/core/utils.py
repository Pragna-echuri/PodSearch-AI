"""
PodSearch AI — Utility functions.

JSON repair parser, input sanitization, storage cleanup.
"""
from __future__ import annotations

import json
import os
import re
import time
import threading
from pathlib import Path
from typing import Any

from core.config import (
    STATIC_AUDIO_DIR, TMP_UPLOADS_DIR,
    MAX_AUDIO_FILES, MAX_STORAGE_MB, logger,
)


# ─────────────────────────────────────────────────────────
#  Regex-based JSON Repair Parser
# ─────────────────────────────────────────────────────────
def repair_json(raw: str) -> dict[str, Any]:
    """
    Attempt to parse JSON from an LLM response that may contain
    markdown wrappers, trailing commas, or single-quoted keys.

    Returns a dict on success; raises ValueError on total failure.
    """
    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
    cleaned = re.sub(r"```\s*$", "", cleaned).strip()

    # Strip leading prose before first { or [
    match = re.search(r'[\{\[]', cleaned)
    if match:
        cleaned = cleaned[match.start():]

    # Strip trailing text after last } or ]
    for i in range(len(cleaned) - 1, -1, -1):
        if cleaned[i] in '}]':
            cleaned = cleaned[:i + 1]
            break

    # Attempt 1: direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt 2: fix trailing commas
    fixed = re.sub(r',\s*([}\]])', r'\1', cleaned)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # Attempt 3: single quotes → double quotes
    sq_fixed = fixed.replace("'", '"')
    try:
        return json.loads(sq_fixed)
    except json.JSONDecodeError:
        pass

    # Attempt 4: extract first JSON object via regex
    obj_match = re.search(r'\{[^{}]*\}', raw, re.DOTALL)
    if obj_match:
        try:
            return json.loads(obj_match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(f"JSON repair failed for input: {raw[:200]}...")


# ─────────────────────────────────────────────────────────
#  Input Sanitization — Strip Prompt Injection Vectors
# ─────────────────────────────────────────────────────────
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions?", re.I),
    re.compile(r"you\s+are\s+now\s+a", re.I),
    re.compile(r"system\s*:\s*", re.I),
    re.compile(r"\[INST\]", re.I),
    re.compile(r"<\|im_start\|>", re.I),
    re.compile(r"<\|system\|>", re.I),
    re.compile(r"###\s*Instruction", re.I),
]


def sanitize_text(text: str) -> str:
    """Strip known prompt injection vectors from user text."""
    sanitized = text
    for pattern in _INJECTION_PATTERNS:
        sanitized = pattern.sub("", sanitized)
    return sanitized.strip()


# ─────────────────────────────────────────────────────────
#  FIFO Storage Cleanup
# ─────────────────────────────────────────────────────────
def _get_dir_size_mb(directory: str) -> float:
    """Get total size of a directory in MB."""
    total = 0
    for dirpath, _, filenames in os.walk(directory):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return total / (1024 * 1024)


def _fifo_evict(directory: str, max_files: int, max_mb: float) -> int:
    """
    Enforce FIFO eviction: delete oldest files when limits breached.
    Returns number of files deleted.
    """
    if not os.path.isdir(directory):
        return 0

    files = []
    for f in os.listdir(directory):
        fp = os.path.join(directory, f)
        if os.path.isfile(fp):
            files.append((fp, os.path.getmtime(fp)))

    files.sort(key=lambda x: x[1])  # oldest first
    deleted = 0

    # Evict by count
    while len(files) - deleted > max_files:
        try:
            os.remove(files[deleted][0])
            deleted += 1
        except OSError:
            deleted += 1

    # Evict by size
    while _get_dir_size_mb(directory) > max_mb and deleted < len(files):
        try:
            os.remove(files[deleted][0])
            deleted += 1
        except OSError:
            deleted += 1

    return deleted


def run_storage_cleanup() -> dict:
    """Run FIFO cleanup on audio and upload directories."""
    os.makedirs(STATIC_AUDIO_DIR, exist_ok=True)
    os.makedirs(TMP_UPLOADS_DIR, exist_ok=True)

    audio_deleted = _fifo_evict(STATIC_AUDIO_DIR, MAX_AUDIO_FILES, MAX_STORAGE_MB)
    upload_deleted = _fifo_evict(TMP_UPLOADS_DIR, MAX_AUDIO_FILES, MAX_STORAGE_MB)

    if audio_deleted or upload_deleted:
        logger.info(f"Storage cleanup: {audio_deleted} audio, {upload_deleted} uploads evicted")

    return {"audio_evicted": audio_deleted, "uploads_evicted": upload_deleted}


def start_cleanup_thread(interval_seconds: int = 300) -> threading.Thread:
    """Start a background daemon thread for periodic storage cleanup."""
    def _loop():
        while True:
            try:
                run_storage_cleanup()
            except Exception as e:
                logger.warning(f"Cleanup thread error: {e}")
            time.sleep(interval_seconds)

    t = threading.Thread(target=_loop, daemon=True, name="storage-cleanup")
    t.start()
    logger.info(f"Storage cleanup thread started (interval={interval_seconds}s)")
    return t
