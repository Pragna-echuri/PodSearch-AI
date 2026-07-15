"""
ARIA Agent Tests

Tests for:
- Orchestrator routing decisions
- Vision agent structured output
- Research agent Tavily integration
- Synthesis node non-empty output
"""
import os
import sys
import json
import pytest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestOrchestrator:
    """Tests for orchestrator routing logic."""

    @patch("agents.orchestrator.groq")
    def test_routes_vision_when_image_present(self, mock_groq):
        """Orchestrator should route to vision when image bytes are present."""
        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(
                content='{"needs_vision": true, "needs_research": false, "needs_reasoning": false, "rationale": "Image provided"}'
            ))]
        )

        from agents.orchestrator import orchestrator_node

        state = {
            "user_text": "What does this chart show?",
            "image_bytes": b"fake_image",
            "document_chunks": [],
        }
        result = orchestrator_node(state)
        assert result["route"] in ("vision_only", "vision_research", "all")

    @patch("agents.orchestrator.groq")
    def test_routes_research_for_factual_query(self, mock_groq):
        """Orchestrator should route to research for factual queries."""
        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(
                content='{"needs_vision": false, "needs_research": true, "needs_reasoning": false, "rationale": "Factual query"}'
            ))]
        )

        from agents.orchestrator import orchestrator_node

        state = {
            "user_text": "What are the latest AI trends in 2025?",
            "image_bytes": None,
            "document_chunks": [],
        }
        result = orchestrator_node(state)
        assert result["route"] == "research_only"

    @patch("agents.orchestrator.groq")
    def test_routes_reasoning_for_analysis(self, mock_groq):
        """Orchestrator should route to reasoning for analytical queries."""
        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(
                content='{"needs_vision": false, "needs_research": false, "needs_reasoning": true, "rationale": "Analysis needed"}'
            ))]
        )

        from agents.orchestrator import orchestrator_node

        state = {
            "user_text": "Compare the pros and cons of microservices vs monolith",
            "image_bytes": None,
            "document_chunks": [],
        }
        result = orchestrator_node(state)
        assert result["route"] == "memory_reasoning"

    @patch("agents.orchestrator.groq")
    def test_fallback_on_classification_error(self, mock_groq):
        """Orchestrator should fallback to 'all' on classification error."""
        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception("API Error")

        from agents.orchestrator import orchestrator_node

        state = {
            "user_text": "test query",
            "image_bytes": None,
            "document_chunks": [],
        }
        result = orchestrator_node(state)
        assert result["route"] == "all"  # Default fallback

    @patch("agents.orchestrator.groq")
    def test_always_includes_trace(self, mock_groq):
        """Orchestrator node should always include agent_trace."""
        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(
                content='{"needs_vision": false, "needs_research": true, "needs_reasoning": true, "rationale": "Full analysis"}'
            ))]
        )

        from agents.orchestrator import orchestrator_node

        state = {
            "user_text": "test",
            "image_bytes": None,
            "document_chunks": [],
        }
        result = orchestrator_node(state)
        assert "agent_trace" in result
        assert len(result["agent_trace"]) == 1
        assert result["agent_trace"][0]["agent"] == "orchestrator"


class TestVisionAgent:
    """Tests for the vision agent."""

    @patch("agents.vision_agent.store_memory")
    @patch("agents.vision_agent.analyze_image")
    def test_vision_returns_structured_output(self, mock_analyze, mock_store):
        """Vision agent should return structured analysis."""
        mock_analyze.return_value = """[OVERVIEW] A bar chart showing revenue growth.
[DATA POINTS] Q1: $10M, Q2: $15M, Q3: $18M.
[TRENDS] Consistent upward trend.
[ANOMALIES] None detected.
[RELEVANCE TO QUERY] Shows quarterly revenue as requested."""
        mock_store.return_value = {"memory_id": "test", "contradictions": []}

        from agents.vision_agent import vision_agent_node

        state = {
            "image_bytes": b"fake_image",
            "user_text": "Analyze this chart",
            "session_id": "test-session",
            "workspace_id": "default",
        }
        result = vision_agent_node(state)

        assert "agent_results" in result
        assert "vision" in result["agent_results"]
        assert "[OVERVIEW]" in result["agent_results"]["vision"]

    def test_vision_skips_without_image(self):
        """Vision agent should skip when no image provided."""
        from agents.vision_agent import vision_agent_node

        state = {
            "image_bytes": None,
            "user_text": "test",
            "session_id": "test-session",
            "workspace_id": "default",
        }
        result = vision_agent_node(state)
        assert result["agent_trace"][0]["status"] == "skipped"


class TestSynthesis:
    """Tests for the synthesis agent."""

    @patch("agents.synthesis_agent.attribute_answer")
    @patch("agents.synthesis_agent.groq")
    def test_synthesis_produces_non_empty_answer(self, mock_groq, mock_attr):
        """Synthesis should produce a non-empty final_answer."""
        mock_client = MagicMock()
        mock_groq.Groq.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(
                content="Based on the available research, AI agents are rapidly evolving."
            ))]
        )
        mock_attr.return_value = [
            {"text": "Based on the available research, AI agents are rapidly evolving.", "source": "research", "confidence": 85, "grounded": True}
        ]

        from agents.synthesis_agent import synthesis_node

        state = {
            "user_text": "What are AI agent trends?",
            "agent_results": {"research": "AI agents are growing fast."},
            "contradictions": [],
        }
        result = synthesis_node(state)

        assert result["final_answer"]
        assert len(result["final_answer"]) > 0
        assert result["agent_trace"][0]["status"] == "done"
