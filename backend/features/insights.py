"""
ARIA Proactive Insight Push — unsupervised clustering reveals patterns.

Triggered automatically after every 10th query in a session.
Uses KMeans over session vectors + DeepSeek R1 for insight generation.
"""
from __future__ import annotations

import numpy as np
import groq
from sklearn.cluster import KMeans

from memory.chroma_client import get_collection
from core.config import GROQ_API_KEY, GROQ_REASONING_MODEL


def generate_proactive_insight(session_id: str) -> str | None:
    """
    Cluster session memories and generate a proactive insight.

    Args:
        session_id: The current session to analyze

    Returns:
        Insight string starting with "ARIA noticed:" or None if insufficient data
    """
    collection = get_collection()

    try:
        results = collection.get(
            where={"session_id": session_id},
            include=["embeddings", "documents", "metadatas"],
        )
    except Exception:
        return None

    if not results["ids"] or len(results["ids"]) < 6:
        return None

    vectors = np.array(results["embeddings"])
    documents = results["documents"]

    # Determine cluster count
    k = min(3, len(documents) // 2)
    if k < 2:
        return None

    # Run KMeans clustering
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(vectors)

    # Find representative document for each cluster (closest to centroid)
    cluster_reps: list[str] = []
    for cluster_id in range(k):
        indices = np.where(kmeans.labels_ == cluster_id)[0]
        if len(indices) == 0:
            continue
        centroid = kmeans.cluster_centers_[cluster_id]
        distances = [np.linalg.norm(vectors[i] - centroid) for i in indices]
        rep_idx = indices[int(np.argmin(distances))]
        cluster_reps.append(documents[rep_idx])

    if len(cluster_reps) < 2:
        return None

    # Generate insight using DeepSeek R1
    client = groq.Groq(api_key=GROQ_API_KEY)

    themes = "\n".join([
        f"Theme {i+1}: {rep}" for i, rep in enumerate(cluster_reps)
    ])

    try:
        response = client.chat.completions.create(
            model=GROQ_REASONING_MODEL,
            messages=[{
                "role": "user",
                "content": f"""You are analysing a researcher's session patterns.
These are the core themes from their recent research:

{themes}

Generate ONE proactive insight (2–3 sentences) the researcher has NOT explicitly asked for
but would find genuinely valuable. Focus on non-obvious connections between themes,
emerging patterns, or potential blind spots. Do not summarise what they already know.
Start with "ARIA noticed:" """,
            }],
            temperature=0.7,
            max_tokens=300,
        )

        insight = response.choices[0].message.content
        return insight.strip() if insight else None

    except Exception:
        return None
