"""
ARIA Memory Agent — ChromaDB search + weighted retrieval.

Searches both personal and workspace memories, reinforces used memories,
and stores the query as a new memory for future retrieval.
"""
from __future__ import annotations

from core.context import GraphState
from memory.store import search_memories, store_memory, reinforce_memory


def memory_agent_node(state: GraphState) -> dict:
    """
    Memory agent LangGraph node.
    1. Search for relevant memories (personal + workspace)
    2. Reinforce retrieved memories
    3. Store the current query as a new memory
    """
    user_text = state.get("user_text", "")
    session_id = state.get("session_id", "")
    workspace_id = state.get("workspace_id", "default")

    if not user_text:
        return {
            "agent_results": {"memory": "No query for memory search"},
            "agent_trace": [{
                "agent": "memory_agent",
                "status": "skipped",
                "summary": "No query provided",
            }],
        }

    try:
        # Step 1: Search for relevant memories
        memories = search_memories(
            query=user_text,
            session_id=session_id,
            workspace_id=workspace_id,
            top_k=6,
        )

        # Step 2: Reinforce retrieved memories (they're being used)
        for mem in memories:
            reinforce_memory(mem["memory_id"])

        # Step 3: Store the current query as a new memory
        store_result = store_memory(
            content=user_text,
            session_id=session_id,
            workspace_id=workspace_id,
            author="user",
            scope="personal",
        )

        # Build memory context string for other agents
        memory_context = ""
        if memories:
            memory_parts = []
            for m in memories:
                scope_tag = "🏢" if m["scope"] == "workspace" else "👤"
                memory_parts.append(
                    f"{scope_tag} [weight={m['weight']:.2f}] {m['content']}"
                )
            memory_context = "\n".join(memory_parts)
        else:
            memory_context = "No relevant memories found."

        # Collect contradictions from the store operation
        contradictions = store_result.get("contradictions", [])

        result = {
            "retrieved_memories": memories,
            "agent_results": {"memory": memory_context},
            "agent_trace": [{
                "agent": "memory_agent",
                "status": "done",
                "summary": f"Retrieved {len(memories)} memories, stored query",
            }],
        }

        if contradictions:
            result["contradictions"] = contradictions

        return result

    except Exception as e:
        return {
            "agent_results": {"memory": f"Memory search failed: {e}"},
            "agent_trace": [{
                "agent": "memory_agent",
                "status": "error",
                "summary": f"Error: {e}",
            }],
        }
