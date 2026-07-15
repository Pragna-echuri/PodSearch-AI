"""
ARIA Memory Decay — Ebbinghaus forgetting curve applied to vector memory weights.

Runs as a background task every DECAY_TRIGGER_INTERVAL queries.
Protects memories created less than 7 days ago from pruning.
"""
import math
import time
import logging

from memory.chroma_client import get_collection
from core.config import MEMORY_HALF_LIFE_DAYS, MEMORY_PRUNE_THRESHOLD

FRESH_MEMORY_PROTECTION_DAYS = 7
logger = logging.getLogger(__name__)


def run_decay_pass() -> dict:
    """
    Apply exponential decay to all memories. Prune below threshold.
    Memories created < 7 days ago are never pruned regardless of weight.
    """
    collection = get_collection()

    try:
        results = collection.get(include=["metadatas"])
    except Exception as e:
        return {"decayed": 0, "pruned": 0, "error": str(e)}

    if not results["ids"]:
        return {"decayed": 0, "pruned": 0}

    ids_to_delete: list[str] = []
    updates_ids: list[str] = []
    updates_metas: list[dict] = []
    now = time.time()

    for i, memory_id in enumerate(results["ids"]):
        meta = results["metadatas"][i]
        timestamp = float(meta.get("timestamp", now))
        age_days = (now - timestamp) / 86400
        current_weight = float(meta.get("weight", 1.0))
        retrieval_count = int(meta.get("retrieval_count", 0))

        # Recently retrieved memories decay slower
        effective_half_life = MEMORY_HALF_LIFE_DAYS * (1 + retrieval_count * 0.1)
        decay_factor = math.exp(-0.693 * age_days / effective_half_life)
        new_weight = current_weight * decay_factor

        # Fresh memory protection — never prune memories less than 7 days old
        is_fresh = age_days < FRESH_MEMORY_PROTECTION_DAYS

        if new_weight < MEMORY_PRUNE_THRESHOLD and not is_fresh:
            ids_to_delete.append(memory_id)
        else:
            new_weight = max(new_weight, MEMORY_PRUNE_THRESHOLD) if is_fresh else new_weight
            updated_meta = {**meta, "weight": round(new_weight, 4)}
            updates_ids.append(memory_id)
            updates_metas.append(updated_meta)

    # Batch delete pruned memories
    if ids_to_delete:
        try:
            collection.delete(ids=ids_to_delete)
        except Exception as e:
            logger.warning(f"Decay delete failed: {e}")

    # Batch update decayed weights
    if updates_ids:
        try:
            collection.update(ids=updates_ids, metadatas=updates_metas)
        except Exception as e:
            logger.warning(f"Decay update failed: {e}")

    return {"decayed": len(updates_ids), "pruned": len(ids_to_delete)}
