"""
ARIA Memory Store — upsert, search, reinforce, promote operations on ChromaDB.
Every memory write triggers the contradiction engine.
"""
from __future__ import annotations

import time
import uuid
import logging
from typing import Optional

from memory.chroma_client import get_collection
from memory.embedder import embed_text, embed_query

logger = logging.getLogger(__name__)


def store_memory(
    content: str,
    session_id: str,
    workspace_id: str = "default",
    author: str = "user",
    memory_id: Optional[str] = None,
    scope: str = "personal",
    extra_metadata: Optional[dict] = None,
) -> dict:
    """
    Store a new memory in ChromaDB.
    Returns dict with memory_id and any contradictions found.
    """
    from features.contradiction import check_for_contradictions

    collection = get_collection()
    mid = memory_id or str(uuid.uuid4())

    embedding = embed_text(content)

    metadata = {
        "session_id": session_id,
        "workspace_id": workspace_id,
        "author": author,
        "scope": scope,
        "timestamp": time.time(),
        "weight": 1.0,
        "retrieval_count": 0,
        "has_conflict": "false",      # ChromaDB stores as string
        "avg_confidence": 100,
    }
    if extra_metadata:
        # Ensure all metadata values are Chroma-compatible (str, int, float)
        for k, v in extra_metadata.items():
            if isinstance(v, bool):
                metadata[k] = str(v).lower()
            else:
                metadata[k] = v

    collection.upsert(
        ids=[mid],
        embeddings=[embedding],
        documents=[content],
        metadatas=[metadata],
    )

    # Contradiction check — non-negotiable per spec
    try:
        contradictions = check_for_contradictions(content, session_id)
    except Exception as e:
        logger.warning(f"Contradiction check failed: {e}")
        contradictions = []

    if contradictions:
        metadata["has_conflict"] = "true"
        collection.update(ids=[mid], metadatas=[metadata])

    return {
        "memory_id": mid,
        "contradictions": contradictions,
    }


def search_memories(
    query: str,
    session_id: str,
    workspace_id: str = "default",
    top_k: int = 6,
) -> list[dict]:
    """
    Search memories across personal and workspace scopes.
    Re-ranks by cosine_score × weight with scope multiplier.
    """
    collection = get_collection()
    query_embedding = embed_query(query)

    combined: list[dict] = []

    # Personal memories (session-scoped)
    try:
        personal = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"session_id": session_id},
            include=["documents", "metadatas", "distances"],
        )
        for i in range(len(personal["ids"][0])):
            meta = personal["metadatas"][0][i]
            cosine_score = 1.0 - personal["distances"][0][i]
            weight = float(meta.get("weight", 1.0))
            combined.append({
                "content": personal["documents"][0][i],
                "score": cosine_score,
                "weighted_score": cosine_score * weight * 1.0,
                "scope": meta.get("scope", "personal"),
                "author": meta.get("author", "unknown"),
                "memory_id": personal["ids"][0][i],
                "weight": weight,
                "retrieval_count": int(meta.get("retrieval_count", 0)),
                "timestamp": float(meta.get("timestamp", 0)),
            })
    except Exception as e:
        logger.debug(f"Personal memory search: {e}")

    # Workspace memories — use $and for compound filter
    try:
        workspace = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={
                "$and": [
                    {"workspace_id": workspace_id},
                    {"scope": "workspace"},
                ]
            },
            include=["documents", "metadatas", "distances"],
        )
        for i in range(len(workspace["ids"][0])):
            mid = workspace["ids"][0][i]
            if any(m["memory_id"] == mid for m in combined):
                continue
            meta = workspace["metadatas"][0][i]
            cosine_score = 1.0 - workspace["distances"][0][i]
            weight = float(meta.get("weight", 1.0))
            combined.append({
                "content": workspace["documents"][0][i],
                "score": cosine_score,
                "weighted_score": cosine_score * weight * 0.75,
                "scope": "workspace",
                "author": meta.get("author", "unknown"),
                "memory_id": mid,
                "weight": weight,
                "retrieval_count": int(meta.get("retrieval_count", 0)),
                "timestamp": float(meta.get("timestamp", 0)),
            })
    except Exception as e:
        logger.debug(f"Workspace memory search: {e}")

    combined.sort(key=lambda x: x["weighted_score"], reverse=True)
    return combined[:top_k]


def search_memories_raw(
    query: str,
    session_id: str,
    top_k: int = 3,
    score_threshold: float = 0.82,
) -> list[dict]:
    """
    Raw search without weight multipliers. Used by contradiction engine.
    Only returns results above score_threshold.
    """
    collection = get_collection()
    query_embedding = embed_query(query)

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"session_id": session_id},
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return []

    if not results["ids"] or not results["ids"][0]:
        return []

    memories = []
    for i in range(len(results["ids"][0])):
        cosine_score = 1.0 - results["distances"][0][i]
        if cosine_score >= score_threshold:
            memories.append({
                "content": results["documents"][0][i],
                "score": cosine_score,
                "memory_id": results["ids"][0][i],
                "metadata": results["metadatas"][0][i],
            })
    return memories


def reinforce_memory(memory_id: str) -> dict:
    """Reinforce a memory — increases weight and retrieval count."""
    collection = get_collection()
    try:
        result = collection.get(ids=[memory_id], include=["metadatas"])
        if not result["ids"]:
            return {"error": "Memory not found"}

        meta = result["metadatas"][0]
        meta["weight"] = min(float(meta.get("weight", 1.0)) * 1.15, 3.0)
        meta["retrieval_count"] = int(meta.get("retrieval_count", 0)) + 1

        collection.update(ids=[memory_id], metadatas=[meta])
        return {"memory_id": memory_id, "new_weight": meta["weight"]}
    except Exception as e:
        return {"error": str(e)}


def promote_to_workspace(memory_id: str, workspace_id: str) -> dict:
    """Promote a personal memory to workspace scope."""
    collection = get_collection()
    try:
        result = collection.get(ids=[memory_id], include=["metadatas"])
        if not result["ids"]:
            return {"error": "Memory not found"}

        meta = result["metadatas"][0]
        meta["scope"] = "workspace"
        meta["workspace_id"] = workspace_id

        collection.update(ids=[memory_id], metadatas=[meta])
        return {"memory_id": memory_id, "scope": "workspace"}
    except Exception as e:
        return {"error": str(e)}


def delete_memory(memory_id: str) -> dict:
    """Delete a memory from ChromaDB."""
    collection = get_collection()
    try:
        collection.delete(ids=[memory_id])
        return {"deleted": memory_id}
    except Exception as e:
        return {"error": str(e)}


def get_session_memories(session_id: str) -> list[dict]:
    """Get all memories for a session with full metadata."""
    collection = get_collection()
    try:
        results = collection.get(
            where={"session_id": session_id},
            include=["documents", "metadatas"],
        )
        memories = []
        for i in range(len(results["ids"])):
            meta = results["metadatas"][i]
            memories.append({
                "memory_id": results["ids"][i],
                "content": results["documents"][i],
                "weight": float(meta.get("weight", 1.0)),
                "scope": meta.get("scope", "personal"),
                "author": meta.get("author", "unknown"),
                "retrieval_count": int(meta.get("retrieval_count", 0)),
                "timestamp": float(meta.get("timestamp", 0)),
            })
        return memories
    except Exception:
        return []


def get_workspace_memories(workspace_id: str) -> list[dict]:
    """Get all workspace-scoped memories for a workspace."""
    collection = get_collection()
    try:
        results = collection.get(
            where={
                "$and": [
                    {"workspace_id": workspace_id},
                    {"scope": "workspace"},
                ]
            },
            include=["documents", "metadatas"],
        )
        memories = []
        for i in range(len(results["ids"])):
            meta = results["metadatas"][i]
            memories.append({
                "memory_id": results["ids"][i],
                "content": results["documents"][i],
                "weight": float(meta.get("weight", 1.0)),
                "author": meta.get("author", "unknown"),
                "retrieval_count": int(meta.get("retrieval_count", 0)),
                "timestamp": float(meta.get("timestamp", 0)),
            })
        return memories
    except Exception:
        return []
