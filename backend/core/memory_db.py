"""
PodSearch AI — SQLite Memory Engine.

Lightweight local memory store replacing vector DBs.
Stores conversation history and enables contradiction detection
via text-similarity search using SQLite FTS5 (Full-Text Search).
"""
from __future__ import annotations

import sqlite3
import time
import uuid
import threading
from typing import Optional

from core.config import SQLITE_DB_PATH, logger

_local = threading.local()


def _get_conn() -> sqlite3.Connection:
    """Get a thread-local SQLite connection."""
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(SQLITE_DB_PATH, check_same_thread=False)
        _local.conn.row_factory = sqlite3.Row
        _init_tables(_local.conn)
    return _local.conn


def _init_tables(conn: sqlite3.Connection):
    """Create tables if they don't exist."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            content TEXT NOT NULL,
            author TEXT DEFAULT 'user',
            timestamp REAL NOT NULL,
            access_count INTEGER DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_memories_session
            ON memories(session_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
            USING fts5(content, content='memories', content_rowid='rowid');

        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content)
            VALUES (new.rowid, new.content);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content)
            VALUES('delete', old.rowid, old.content);
        END;

        CREATE TABLE IF NOT EXISTS pipeline_state (
            job_id TEXT PRIMARY KEY,
            status TEXT DEFAULT 'pending',
            current_node TEXT DEFAULT '',
            progress_pct INTEGER DEFAULT 0,
            result_json TEXT DEFAULT '{}',
            error TEXT DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
    """)
    conn.commit()


def store_memory(session_id: str, content: str, author: str = "user") -> str:
    """Store a new memory entry. Returns the memory ID."""
    conn = _get_conn()
    mem_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO memories (id, session_id, content, author, timestamp) VALUES (?, ?, ?, ?, ?)",
        (mem_id, session_id, content, author, time.time()),
    )
    conn.commit()
    return mem_id


def search_memories(session_id: str, query: str, top_k: int = 5) -> list[dict]:
    """
    Search session memories using FTS5 full-text search.
    Returns memories ranked by relevance.
    """
    conn = _get_conn()

    # Sanitize query for FTS5 — escape special characters
    safe_query = query.replace('"', '""')
    words = safe_query.split()
    if not words:
        return []

    # Use OR-based matching for better recall
    fts_query = " OR ".join(f'"{w}"' for w in words[:10])

    try:
        rows = conn.execute("""
            SELECT m.id, m.session_id, m.content, m.author, m.timestamp, m.access_count
            FROM memories m
            JOIN memories_fts fts ON m.rowid = fts.rowid
            WHERE memories_fts MATCH ?
              AND m.session_id = ?
            ORDER BY rank
            LIMIT ?
        """, (fts_query, session_id, top_k)).fetchall()

        results = []
        for row in rows:
            results.append({
                "id": row["id"],
                "session_id": row["session_id"],
                "content": row["content"],
                "author": row["author"],
                "timestamp": row["timestamp"],
                "access_count": row["access_count"],
            })
            # Reinforce accessed memory
            conn.execute(
                "UPDATE memories SET access_count = access_count + 1 WHERE id = ?",
                (row["id"],)
            )

        conn.commit()
        return results

    except Exception as e:
        logger.warning(f"FTS search failed, falling back to LIKE: {e}")
        # Fallback: simple LIKE search
        like_pattern = f"%{words[0]}%"
        rows = conn.execute(
            "SELECT * FROM memories WHERE session_id = ? AND content LIKE ? LIMIT ?",
            (session_id, like_pattern, top_k),
        ).fetchall()
        return [dict(row) for row in rows]


def get_session_history(session_id: str, limit: int = 20) -> list[dict]:
    """Get recent memory history for a session."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM memories WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
        (session_id, limit),
    ).fetchall()
    return [dict(row) for row in rows]


def find_similar_memories(session_id: str, content: str, top_k: int = 3) -> list[dict]:
    """Find memories similar to given content for contradiction checking."""
    return search_memories(session_id, content, top_k)


# ─────────────────────────────────────────────────────────
#  Pipeline State Tracking (for Streamlit polling)
# ─────────────────────────────────────────────────────────
def create_job(job_id: str) -> None:
    """Create a new pipeline job entry."""
    conn = _get_conn()
    now = time.time()
    conn.execute(
        "INSERT OR REPLACE INTO pipeline_state (job_id, status, created_at, updated_at) VALUES (?, 'pending', ?, ?)",
        (job_id, now, now),
    )
    conn.commit()


def update_job(
    job_id: str,
    status: str | None = None,
    current_node: str | None = None,
    progress_pct: int | None = None,
    result_json: str | None = None,
    error: str | None = None,
) -> None:
    """Update a pipeline job's state."""
    conn = _get_conn()
    updates = []
    params = []

    if status is not None:
        updates.append("status = ?")
        params.append(status)
    if current_node is not None:
        updates.append("current_node = ?")
        params.append(current_node)
    if progress_pct is not None:
        updates.append("progress_pct = ?")
        params.append(progress_pct)
    if result_json is not None:
        updates.append("result_json = ?")
        params.append(result_json)
    if error is not None:
        updates.append("error = ?")
        params.append(error)

    updates.append("updated_at = ?")
    params.append(time.time())
    params.append(job_id)

    conn.execute(
        f"UPDATE pipeline_state SET {', '.join(updates)} WHERE job_id = ?",
        params,
    )
    conn.commit()


def get_job(job_id: str) -> dict | None:
    """Get current pipeline job state."""
    conn = _get_conn()
    row = conn.execute(
        "SELECT * FROM pipeline_state WHERE job_id = ?", (job_id,)
    ).fetchone()
    return dict(row) if row else None


def init_db():
    """Initialize the database (call at startup)."""
    _get_conn()
    logger.info(f"SQLite memory initialized at {SQLITE_DB_PATH}")
