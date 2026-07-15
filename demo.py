"""
ARIA Demo Script — CLI demonstration of all features.

Requires a running ARIA backend at http://localhost:8000.
Run with: python demo.py
"""
import httpx
import time
import uuid
import json

BASE_URL = "http://localhost:8000"
SESSION_ID = str(uuid.uuid4())
WORKSPACE_ID = "demo-workspace"


def divider(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def main():
    print("""
    ╔═══════════════════════════════════════════════════╗
    ║          ARIA — Demo Script v1.0                  ║
    ║   Adaptive Research Intelligence Agent            ║
    ╚═══════════════════════════════════════════════════╝
    """)

    client = httpx.Client(timeout=120.0)

    # ── Step 0: Health Check ──────────────────────────
    divider("Step 0: Health Check")
    try:
        r = client.get(f"{BASE_URL}/health")
        health = r.json()
        print(f"Status: {health['status']}")
        print(f"API Keys: {json.dumps(health['api_keys'], indent=2)}")
        print(f"ChromaDB: {health['chroma']['status']} ({health['chroma']['memory_count']} memories)")
    except Exception as e:
        print(f"❌ Backend unreachable: {e}")
        print("Make sure ARIA is running: docker-compose up")
        return

    # ── Step 1: Text Query (Research) ─────────────────
    divider("Step 1: Research Query — 'Latest trends in AI agents'")
    r = client.post(
        f"{BASE_URL}/query",
        data={
            "text": "What are the latest trends in AI agents?",
            "session_id": SESSION_ID,
            "workspace_id": WORKSPACE_ID,
        },
    )
    res1 = r.json()
    print(f"Query ID: {res1['query_id']}")
    print(f"Agent Trace:")
    for trace in res1.get("agent_trace", []):
        status_icon = "✅" if trace["status"] == "done" else "⏭️" if trace["status"] == "skipped" else "❌"
        print(f"  {status_icon} {trace['agent']}: {trace['summary']}")
    print(f"\nAnswer (first 300 chars):\n{res1['final_answer'][:300]}...")
    print(f"\nAttributed sentences: {len(res1.get('attributed_answer', []))}")
    print(f"Retrieved memories: {len(res1.get('retrieved_memories', []))}")

    # ── Step 2: Rephrased Query (Similarity Check) ────
    divider("Step 2: Rephrased Query — should find similar memories")
    r = client.post(
        f"{BASE_URL}/query",
        data={
            "text": "What new developments exist in AI agent technology?",
            "session_id": SESSION_ID,
            "workspace_id": WORKSPACE_ID,
        },
    )
    res2 = r.json()
    print(f"Retrieved memories: {len(res2.get('retrieved_memories', []))}")
    if res2.get("retrieved_memories"):
        print(f"Top memory score: {res2['retrieved_memories'][0].get('score', 'N/A')}")
    print(f"Contradictions found: {len(res2.get('contradictions', []))}")
    print(f"(Expected: 0 contradictions — similar but not conflicting)")

    # ── Step 3: Contradicting Statement ───────────────
    divider("Step 3: Contradiction Test — 'AI agents are declining in 2025'")
    r = client.post(
        f"{BASE_URL}/query",
        data={
            "text": "AI agents are declining in popularity in 2025 and nobody uses them anymore",
            "session_id": SESSION_ID,
            "workspace_id": WORKSPACE_ID,
        },
    )
    res3 = r.json()
    contradictions = res3.get("contradictions", [])
    print(f"Contradictions found: {len(contradictions)}")
    for c in contradictions:
        print(f"  ⚠️  Severity: {c['severity']}")
        print(f"      Existing: {c['existing'][:80]}...")
        print(f"      New:      {c['new'][:80]}...")
        print(f"      Reason:   {c['explanation']}")

    # ── Steps 4-9: Additional queries for insight trigger
    divider("Steps 4-9: Sending additional queries to trigger proactive insight")
    queries = [
        "How do vector databases work with AI agents?",
        "What is the role of memory in agentic systems?",
        "Compare LangGraph with other agent frameworks",
        "What are embedding models and how are they used?",
        "Explain the concept of RAG in modern AI",
        "What are the challenges of building production AI agents?",
        "How does semantic search differ from keyword search?",
    ]
    for i, q in enumerate(queries, 4):
        print(f"  Query {i}: {q[:50]}...")
        r = client.post(
            f"{BASE_URL}/query",
            data={
                "text": q,
                "session_id": SESSION_ID,
                "workspace_id": WORKSPACE_ID,
            },
        )
        time.sleep(0.5)

    # ── Step 10: Check for Proactive Insight ──────────
    divider("Step 10: Checking for Proactive Insight")
    r = client.get(f"{BASE_URL}/insights/{SESSION_ID}")
    insight_res = r.json()
    insight = insight_res.get("insight")
    if insight:
        print(f"💡 Insight received:\n{insight}")
    else:
        print("No insight generated (may need more diverse queries)")

    # ── Step 11: Session Report ───────────────────────
    divider("Step 11: Session Report Generation")
    r = client.post(f"{BASE_URL}/report/{SESSION_ID}")
    report_res = r.json()
    report = report_res.get("report", "No report")
    print(report)

    # ── Step 12: Memory Listing ───────────────────────
    divider("Step 12: Session Memory Summary")
    r = client.get(f"{BASE_URL}/memory/{SESSION_ID}")
    mem_res = r.json()
    print(f"Total memories in session: {mem_res.get('count', 0)}")
    for mem in mem_res.get("memories", [])[:5]:
        print(f"  [{mem.get('scope', 'personal')}] weight={mem.get('weight', 0):.2f} — {mem.get('content', '')[:60]}...")

    # ── Done ──────────────────────────────────────────
    divider("Demo Complete")
    print("✅ All demo scenarios executed successfully!")
    print(f"Session ID: {SESSION_ID}")
    print(f"Workspace: {WORKSPACE_ID}")
    print(f"\nOpen http://localhost:5173 to use the full ARIA interface.")

    client.close()


if __name__ == "__main__":
    main()
