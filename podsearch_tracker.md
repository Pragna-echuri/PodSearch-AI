# PodSearch AI - Execution Tracker
*Status: Active | Architecture: Hybrid Zero-Cost CPU*

## Phase 1: Environment & Security Infrastructure
- [x] Project directory structure initialized.
- [x] Requirements specified (`fastapi`, `streamlit`, `langgraph`, `groq`, `duckduckgo_search`, `edge-tts`, `python-magic`, `tenacity`, `pydantic`).
- [x] Logging configured (LangSmith check + local redacted PII logging).
- [x] Storage cleanup background task (FIFO algorithm for `/tmp/` and `/static/`).
- [x] File validation (`python-magic` mime-type checking, 1 image / 3-page PDF limit).

## Phase 2: Core Integrations & Fallbacks
- [x] Groq API client integration with dual-auth stateless instantiation.
- [x] Exponential backoff wrapper (`tenacity`) configured for Groq (handling 429 errors).
- [x] DuckDuckGo scraping engine with retry logic + try/catch fallback state.
- [x] Local Ollama/Moondream API connection for CPU execution.
- [x] SQLite local memory initialization for context checking.
- [x] Regex-based JSON repair parser for Llama schema adherence failures.

## Phase 3: LangGraph Node Construction
- [x] `State` TypedDict defined.
- [x] Node 1: Input Parser & Threshold Checker.
- [x] Node 2: Async Local Vision Node (Ollama/Moondream).
- [x] Node 3: SQLite Memory Engine.
- [x] Node 4: Research Engine (DuckDuckGo) — with 3-retry backoff on rate limits.
- [x] Node 5: Reasoning Engine (Llama 3.3 70B via Groq). *(was DeepSeek R1, decommissioned)*
- [x] Node 6: Structured Critic Node (Llama 3.3 via Pydantic). Conditional edges implemented.
- [x] Node 7: Synthesis Engine (Llama 3.3).
- [x] Node 8: Image Match Engine (DDG Images) — with 2-retry backoff + web_available skip.
- [x] Node 9: Podcast Compiler (250-word condenser -> `edge-tts` async execution).
- [x] Graph compiled and state persistence configured.

## Phase 4: Streamlit Frontend Integration
- [x] FastAPI background task/concurrent futures bridge established.
- [x] Streamlit Sidebar (API controls, log UI, Ollama CPU monitor).
- [x] Main UI Polling Matrix (1-2s refresh reading state file).
- [x] Main UI Progress Indicators (`st.spinner`, step completion).
- [x] Output Frame: Contradiction banners & Markdown document rendering.
- [x] Output Frame: Audio Dashboard (Cover art + `st.audio`).

## Phase 5: Post-Run Hotfixes (First Pipeline Run)
- [x] **FIX:** Reasoning model swapped from `deepseek-r1-distill-llama-70b` (decommissioned) → `llama-3.3-70b-versatile`.
- [x] **FIX:** TTS voice validation added — `.env` had stale `TTS_VOICE=Kore`, config now validates against known edge-tts voices and falls back to `en-US-AriaNeural`.
- [x] **FIX:** DuckDuckGo retry logic added — Node 4 retries 3× with 2s/4s/8s delays on 202/403 rate limits before falling back.
- [x] **FIX:** DDG Image retry logic added — Node 8 retries 2× with 3s/6s delays; also skips entirely if Node 4 already flagged `web_available=False`.
- [x] **FIX:** `.env.example` updated with valid voice list and DeepSeek R1 removed from comments.
- [x] All fixes verified: graph compiles (11 nodes), reasoning=`llama-3.3-70b-versatile`, TTS=`en-US-AriaNeural`.

## Phase 6: Post-Run Hotfixes (Second Pipeline Run)
- [x] **FIX:** edge-tts 403 WebSocket error — upgraded `edge-tts` from v6.1.12 → v7.2.8 (refreshed Microsoft client token).
- [x] **FIX:** Added `gTTS` (Google Translate TTS) as automatic fallback if edge-tts fails again in future.
- [x] **FIX:** Node 9b now uses cascade: edge-tts (primary, high quality) → gTTS (fallback, reliable).
- [x] Smoke-tested: edge-tts v7.2.8 generates valid MP3 audio (11,520 bytes for test phrase).

## Current Focus / Blockers
*(Agent: Update this section dynamically after every major step)*
- **Current Task:** All hotfixes applied. Pipeline should be fully functional.
- **Next Step:** User re-runs pipeline to confirm podcast audio now generates successfully.
- **Blockers:** None.
