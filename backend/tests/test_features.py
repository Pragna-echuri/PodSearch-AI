"""
ARIA Feature Tests

Tests for:
- Contradiction engine detection
- Attribution with required keys
- Insight generation for 6+ memories
- Report generation with required sections
"""
import os
import sys
import json
import time
import pytest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestContradictionEngine:
    """Tests for the contradiction detection feature."""

    @patch("features.contradiction.groq")
    @patch("features.contradiction.search_memories_raw")
    def test_detects_clear_contradiction(self, mock_search, mock_groq):
        """Should detect contradiction between conflicting statements."""
        mock_search.return_value = [{
            "content": "AI agents are growing rapidly in 2025",
            "score": 0.90,
            "memory_id": "mem-existing",
            "metadata": {},
        }]

        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(
                content='{"contradicts": true, "explanation": "One says growing, other says declining", "severity": "high"}'
            ))]
        )

        from features.contradiction import check_for_contradictions

        result = check_for_contradictions(
            "AI agents are declining in popularity in 2025",
            "test-session",
        )

        assert len(result) == 1
        assert result[0]["severity"] == "high"
        assert "existing" in result[0]
        assert "new" in result[0]

    @patch("features.contradiction.search_memories_raw")
    def test_no_contradiction_when_no_similar_memories(self, mock_search):
        """Should return empty list when no similar memories exist."""
        mock_search.return_value = []

        from features.contradiction import check_for_contradictions

        result = check_for_contradictions(
            "A completely new topic",
            "test-session",
        )

        assert result == []


class TestAttribution:
    """Tests for the confidence attribution feature."""

    @patch("features.attribution.groq")
    def test_attribution_produces_required_keys(self, mock_groq):
        """Each attribution entry should have text, source, confidence, grounded."""
        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(
                content='{"attributions": [{"source": "research", "confidence": 85, "grounded": true}, {"source": "reasoning", "confidence": 60, "grounded": false}]}'
            ))]
        )

        from features.attribution import attribute_answer

        result = attribute_answer(
            "AI is growing rapidly. The future is uncertain.",
            {"research": "AI growth statistics", "memory": "Previous findings"},
        )

        assert len(result) >= 1
        for attr in result:
            assert "text" in attr
            assert "source" in attr
            assert "confidence" in attr
            assert "grounded" in attr
            assert attr["source"] in ("memory", "research", "vision", "reasoning")
            assert 0 <= attr["confidence"] <= 100

    @patch("features.attribution.groq")
    def test_attribution_handles_empty_answer(self, mock_groq):
        """Should return empty list for empty answer."""
        from features.attribution import attribute_answer

        result = attribute_answer("", {})
        assert result == []


class TestInsights:
    """Tests for the proactive insight feature."""

    @patch("features.insights.groq")
    @patch("features.insights.get_collection")
    def test_insight_generation_with_enough_data(self, mock_collection, mock_groq):
        """Should generate insight when 6+ memories exist."""
        import numpy as np

        mock_col = MagicMock()
        mock_col.get.return_value = {
            "ids": [f"mem-{i}" for i in range(8)],
            "embeddings": np.random.rand(8, 3072).tolist(),
            "documents": [
                "AI agents are transforming software development",
                "Vector databases enable semantic search capabilities",
                "LangGraph provides stateful agent orchestration",
                "Multimodal models can analyze images and text",
                "ChromaDB is a popular local vector database",
                "Research agents can search the web for information",
                "Memory decay helps manage information relevance",
                "Proactive insights emerge from pattern recognition",
            ],
            "metadatas": [{"session_id": "test"} for _ in range(8)],
        }
        mock_collection.return_value = mock_col

        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(
                content="ARIA noticed: Your research on AI agents and vector databases suggests an emerging pattern in retrieval-augmented generation systems."
            ))]
        )

        from features.insights import generate_proactive_insight

        result = generate_proactive_insight("test-session")
        assert result is not None
        assert len(result) > 0
        assert "ARIA noticed" in result

    @patch("features.insights.get_collection")
    def test_insight_returns_none_with_few_memories(self, mock_collection):
        """Should return None when fewer than 6 memories exist."""
        mock_col = MagicMock()
        mock_col.get.return_value = {
            "ids": ["mem-1", "mem-2"],
            "embeddings": [[0.1] * 3072, [0.2] * 3072],
            "documents": ["doc1", "doc2"],
            "metadatas": [{}, {}],
        }
        mock_collection.return_value = mock_col

        from features.insights import generate_proactive_insight

        result = generate_proactive_insight("test-session")
        assert result is None


class TestReport:
    """Tests for the session report feature."""

    @patch("features.report.groq")
    @patch("features.report.get_collection")
    def test_report_contains_required_sections(self, mock_collection, mock_groq):
        """Report should contain all required markdown sections."""
        mock_col = MagicMock()
        mock_col.get.return_value = {
            "ids": ["mem-1", "mem-2"],
            "documents": ["Research on AI agents", "Vector memory systems"],
            "metadatas": [
                {"timestamp": time.time() - 3600, "has_conflict": False, "avg_confidence": 90},
                {"timestamp": time.time(), "has_conflict": False, "avg_confidence": 75},
            ],
        }
        mock_collection.return_value = mock_col

        report_text = """## Executive Summary
This session explored AI agents and memory systems.

## Key Findings
- AI agents are evolving (HIGH)
- Vector memory is essential (MEDIUM)

## Open Questions
- Best memory architecture?

## Contradictions Found
None detected

## Recommended Next Steps
1. Research RAG architectures
2. Test different embedding models
3. Evaluate decay parameters

---
*Report generated by ARIA*"""

        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=report_text))]
        )

        from features.report import generate_session_report

        result = generate_session_report("test-session")
        assert "Executive Summary" in result
        assert "Key Findings" in result
        assert "Open Questions" in result
        assert "Contradictions Found" in result
        assert "Recommended Next Steps" in result

    @patch("features.report.get_collection")
    def test_report_empty_session(self, mock_collection):
        """Should return message for empty session."""
        mock_col = MagicMock()
        mock_col.get.return_value = {"ids": [], "documents": [], "metadatas": []}
        mock_collection.return_value = mock_col

        from features.report import generate_session_report

        result = generate_session_report("empty-session")
        assert "No memories found" in result
