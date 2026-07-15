"""
ARIA Memory Clustering — KMeans over session vectors for proactive insight generation.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from memory.chroma_client import get_collection


def cluster_session_memories(session_id: str, n_clusters: int = 3) -> list[dict]:
    """
    Cluster all memories in a session using KMeans.

    Returns:
        List of cluster dicts with representative documents and centroids.
    """
    collection = get_collection()

    try:
        results = collection.get(
            where={"session_id": session_id},
            include=["embeddings", "documents", "metadatas"],
        )
    except Exception:
        return []

    if not results["ids"] or len(results["ids"]) < 3:
        return []

    vectors = np.array(results["embeddings"])
    documents = results["documents"]
    n_docs = len(documents)

    # Clamp cluster count
    k = min(n_clusters, n_docs // 2)
    if k < 2:
        k = 2

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(vectors)

    clusters = []
    for cluster_id in range(k):
        indices = np.where(kmeans.labels_ == cluster_id)[0]
        if len(indices) == 0:
            continue

        # Find the representative document closest to centroid
        centroid = kmeans.cluster_centers_[cluster_id]
        distances = [np.linalg.norm(vectors[idx] - centroid) for idx in indices]
        rep_idx = indices[int(np.argmin(distances))]

        clusters.append({
            "cluster_id": cluster_id,
            "representative": documents[rep_idx],
            "size": len(indices),
            "member_docs": [documents[idx] for idx in indices[:5]],  # top 5
        })

    return clusters
