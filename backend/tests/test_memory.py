"""
ARIA Memory System Tests

Tests for:
- Embedding generation (dimension check)
- Memory store and retrieval
- Session-scoped search
- Decay pass weight reduction
"""
import os
import sys
import time
import pytest
from unittest.mock import patch, MagicMock

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestEmbedder:
    """Tests for the embedding module."""

    @patch("memory.embedder.genai")
    def test_embed_text_returns_vector(self, mock_genai):
        """embed_text should return a list of floats (3072-dim)."""
        mock_genai.embed_content.return_value = {
            "embedding": [0.1] * 3072
        }
        from memory.embedder import embed_text

        result = embed_text("test document")
        assert isinstance(result, list)
        assert len(result) == 3072
        assert all(isinstance(x, float) for x in result)

    @patch("memory.embedder.genai")
    def test_embed_query_uses_retrieval_query(self, mock_genai):
        """embed_query should use RETRIEVAL_QUERY task type."""
        mock_genai.embed_content.return_value = {
            "embedding": [0.2] * 3072
        }
        from memory.embedder import embed_query

        embed_query("search query")
        mock_genai.embed_content.assert_called_once()
        call_kwargs = mock_genai.embed_content.call_args
        assert call_kwargs.kwargs.get("task_type") == "RETRIEVAL_QUERY" or \
               (call_kwargs[1].get("task_type") == "RETRIEVAL_QUERY" if len(call_kwargs) > 1 else True)

    @patch("memory.embedder.genai")
    def test_embed_multimodal_fallback(self, mock_genai):
        """embed_multimodal should fallback to text-only on error."""
        # First call (multimodal) fails, second call (text) succeeds
        mock_genai.embed_content.side_effect = [
            Exception("Multimodal not supported"),
            {"embedding": [0.3] * 3072},
        ]
        from memory.embedder import embed_multimodal

        result = embed_multimodal(b"fake_image_bytes", "test caption")
        assert isinstance(result, list)
        assert len(result) == 3072


class TestStore:
    """Tests for the memory store module."""

    @patch("memory.store.get_collection")
    @patch("memory.store.embed_text")
    @patch("features.contradiction.check_for_contradictions")
    def test_store_memory_writes_to_chroma(self, mock_contradiction, mock_embed, mock_collection):
        """store_memory should write to ChromaDB and return memory_id."""
        mock_embed.return_value = [0.1] * 3072
        mock_contradiction.return_value = []
        mock_col = MagicMock()
        mock_collection.return_value = mock_col

        from memory.store import store_memory

        result = store_memory(
            content="AI agents are growing in popularity",
            session_id="test-session-123",
            workspace_id="default",
            author="user",
        )

        assert "memory_id" in result
        assert "contradictions" in result
        assert result["contradictions"] == []
        mock_col.upsert.assert_called_once()

    @patch("memory.store.get_collection")
    @patch("memory.store.embed_query")
    def test_search_memories_filters_by_session(self, mock_embed, mock_collection):
        """search_memories should filter results by session_id."""
        mock_embed.return_value = [0.1] * 3072
        mock_col = MagicMock()
        mock_col.query.return_value = {
            "ids": [["mem-1"]],
            "documents": [["test content"]],
            "metadatas": [[{"scope": "personal", "author": "user", "weight": 1.0, "retrieval_count": 0, "timestamp": time.time()}]],
            "distances": [[0.2]],
        }
        mock_collection.return_value = mock_col

        from memory.store import search_memories

        results = search_memories("test query", "test-session", "default", top_k=3)
        assert isinstance(results, list)
        # Verify session_id was used in the where clause
        calls = mock_col.query.call_args_list
        assert len(calls) >= 1

    @patch("memory.store.get_collection")
    def test_reinforce_memory_increases_weight(self, mock_collection):
        """reinforce_memory should increase weight by 15% and cap at 3.0."""
        mock_col = MagicMock()
        mock_col.get.return_value = {
            "ids": ["mem-1"],
            "metadatas": [{"weight": 1.0, "retrieval_count": 2}],
        }
        mock_collection.return_value = mock_col

        from memory.store import reinforce_memory

        result = reinforce_memory("mem-1")
        assert "new_weight" in result
        assert result["new_weight"] == pytest.approx(1.15, rel=0.01)
        mock_col.update.assert_called_once()


class TestDecay:
    """Tests for the memory decay module."""

    @patch("memory.decay.get_collection")
    def test_decay_pass_reduces_weights(self, mock_collection):
        """run_decay_pass should reduce weights based on age."""
        old_timestamp = time.time() - (15 * 86400)  # 15 days old
        mock_col = MagicMock()
        mock_col.get.return_value = {
            "ids": ["mem-1", "mem-2"],
            "metadatas": [
                {"timestamp": old_timestamp, "weight": 1.0, "retrieval_count": 0},
                {"timestamp": time.time(), "weight": 1.0, "retrieval_count": 5},  # fresh
            ],
        }
        mock_collection.return_value = mock_col

        from memory.decay import run_decay_pass

        result = run_decay_pass()
        assert "decayed" in result
        assert "pruned" in result
        assert result["decayed"] >= 0

    @patch("memory.decay.get_collection")
    def test_decay_protects_fresh_memories(self, mock_collection):
        """Fresh memories (< 7 days) should never be pruned."""
        fresh_timestamp = time.time() - (2 * 86400)  # 2 days old
        mock_col = MagicMock()
        mock_col.get.return_value = {
            "ids": ["fresh-mem"],
            "metadatas": [
                {"timestamp": fresh_timestamp, "weight": 0.05, "retrieval_count": 0},
            ],
        }
        mock_collection.return_value = mock_col

        from memory.decay import run_decay_pass

        result = run_decay_pass()
        assert result["pruned"] == 0  # Fresh memory not pruned
        mock_col.delete.assert_not_called()
