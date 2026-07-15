"""
ARIA Confidence Attribution Map — sentence-level source tagging.

Called inside synthesis_node after final_answer is generated.
Uses Groq llama-3.3-70b-versatile for fast attribution.
"""
from __future__ import annotations

import json
import groq
from core.config import GROQ_API_KEY, GROQ_FAST_MODEL


def attribute_answer(final_answer: str, agent_results: dict) -> list[dict]:
    """
    Attribute each sentence in the final answer to its source.

    Args:
        final_answer: The complete generated answer
        agent_results: Dict of agent name → result string

    Returns:
        List of attribution dicts with text, source, confidence, and grounded flag
    """
    # Split into sentences
    sentences = _split_sentences(final_answer)
    if not sentences:
        return []

    # Truncate source contexts to avoid token limits
    sources_context = {
        "memory": str(agent_results.get("memory", ""))[:500],
        "research": str(agent_results.get("research", ""))[:500],
        "vision": str(agent_results.get("vision", ""))[:500],
        "reasoning": "Internal reasoning from DeepSeek R1 (no external source)",
    }

    client = groq.Groq(api_key=GROQ_API_KEY)
    attributed: list[dict] = []

    # Batch sentences for efficiency (5 at a time)
    for batch_start in range(0, len(sentences), 5):
        batch = sentences[batch_start:batch_start + 5]
        batch_text = "\n".join([f"{i+1}. \"{s}\"" for i, s in enumerate(batch)])

        try:
            response = client.chat.completions.create(
                model=GROQ_FAST_MODEL,
                messages=[{
                    "role": "user",
                    "content": f"""For each sentence below, determine which source best supports it.

SENTENCES:
{batch_text}

AVAILABLE SOURCES:
- memory: {sources_context['memory']}
- research: {sources_context['research']}
- vision: {sources_context['vision']}
- reasoning: Internal AI reasoning (no external source)

Reply as valid JSON array only. Each element must have:
{{"source": "memory|research|vision|reasoning", "confidence": integer_0_to_100, "grounded": boolean}}

grounded=true means the sentence is directly supported by an external source.
grounded=false means it is inferred or generated without direct evidence.

Return exactly {len(batch)} objects in the array.""",
                }],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=500,
            )

            result = json.loads(response.choices[0].message.content)

            # Handle both array and object-with-array formats
            if isinstance(result, list):
                attrs = result
            elif isinstance(result, dict):
                # Try common wrapper keys
                attrs = (
                    result.get("attributions")
                    or result.get("results")
                    or result.get("sentences")
                    or list(result.values())[0] if result else []
                )
                if not isinstance(attrs, list):
                    attrs = [result]
            else:
                attrs = []

            for i, sentence in enumerate(batch):
                if i < len(attrs):
                    attr = attrs[i]
                    attributed.append({
                        "text": sentence,
                        "source": attr.get("source", "reasoning"),
                        "confidence": min(max(attr.get("confidence", 50), 0), 100),
                        "grounded": attr.get("grounded", False),
                    })
                else:
                    attributed.append({
                        "text": sentence,
                        "source": "reasoning",
                        "confidence": 50,
                        "grounded": False,
                    })

        except Exception:
            # Fallback: mark all as reasoning with low confidence
            for sentence in batch:
                attributed.append({
                    "text": sentence,
                    "source": "reasoning",
                    "confidence": 50,
                    "grounded": False,
                })

    return attributed


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, handling common edge cases."""
    import re

    # Replace newlines with spaces for sentence splitting
    text = text.replace("\n", " ").strip()

    # Split on sentence boundaries
    raw = re.split(r'(?<=[.!?])\s+', text)

    sentences = [s.strip() for s in raw if s.strip() and len(s.strip()) > 10]
    return sentences
