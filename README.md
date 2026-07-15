# 🎙️ PodSearch AI

**Multi Modal Research Intelligence System** — A production LangGraph pipeline that transforms research queries into synthesized documents and podcast audio, using only free-tier cloud APIs and local CPU models.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Frontend (app.py)              │
│  ┌──────────┐ ┌──────────────┐ ┌───────────────────────┐   │
│  │ Sidebar   │ │ Progress UI  │ │ Output: MD + Audio    │   │
│  │ API Keys  │ │ Polling 1.5s │ │ Contradictions        │   │
│  │ Ollama    │ │ Node Steps   │ │ Web Images            │   │
│  │ Logs      │ │              │ │ Podcast Dashboard     │   │
│  └──────────┘ └──────────────┘ └───────────────────────┘   │
└─────────────────────┬───────────────────────────────────────┘
                      │ HTTP POST /run → GET /status/{id}
┌─────────────────────▼───────────────────────────────────────┐
│              FastAPI Backend (main.py)                       │
│  ThreadPoolExecutor → Background Pipeline                   │
│  SQLite State Tracking → Streamlit Polling                  │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│              LangGraph 9-Node Pipeline                      │
│                                                             │
│  1. Input Parser ──► 2. Vision (Ollama/moondream)           │
│  ──► 3. Memory (SQLite FTS5)                                │
│  ──► 4. Research (DuckDuckGo)                               │
│  ──► 5. Reasoning (DeepSeek R1 via Groq)                    │
│  ──► 6. Critic (Llama 3.3 via Groq) ──┐                    │
│       ▲  rejected + retries left       │ approved           │
│       └────────────────────────────────┘                    │
│  ──► 7. Synthesis (Llama 3.3 via Groq)                      │
│  ──► 8. Image Match (DDG Images)                            │
│  ──► 9a. Podcast Condenser ──► 9b. Audio (edge-tts) ──► END│
└─────────────────────────────────────────────────────────────┘
```

## Tech Stack (100% Free)

| Component | Technology | Cost |
|-----------|-----------|------|
| Routing & Synthesis | Llama 3.3 70B via Groq | Free Tier |
| Deep Reasoning | DeepSeek-R1-Distill-Llama-70B via Groq | Free Tier |
| Local Vision | moondream (1.8B) via Ollama | Free (CPU) |
| Text-to-Speech | edge-tts (Microsoft Edge) | Free |
| Web Search | duckduckgo_search | Free |
| Memory | SQLite + FTS5 | Free |
| Pipeline | LangGraph | Free |
| Tracing | LangSmith (1k traces/month) | Free |

## Quick Start

### 1. Install Dependencies
```bash
pip install -r backend/requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 3. (Optional) Start Ollama for Vision
```bash
ollama serve
ollama pull moondream
```

### 4. Start Backend
```bash
cd backend
python main.py
```

### 5. Start Frontend
```bash
streamlit run app.py
```

### 6. Open Browser
Navigate to `http://localhost:8501`

## Security Features

- **File Validation**: python-magic byte inspection blocks executables disguised as images/PDFs
- **Input Sanitization**: Strips prompt injection vectors before LLM processing
- **PII Redaction**: Log filter strips API keys and tokens from stdout
- **Storage Cleanup**: FIFO daemon thread enforces 50-file / 100MB cap
- **Stateless Auth**: Per-request Groq client instantiation prevents memory leaks

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/run` | Launch pipeline (returns job_id) |
| GET | `/status/{job_id}` | Poll pipeline progress |
| GET | `/audio/{filename}` | Serve generated audio |
| GET | `/health` | Health check + Ollama status |
| GET | `/docs` | FastAPI auto-docs |
