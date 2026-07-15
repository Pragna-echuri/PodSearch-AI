"""
PodSearch AI — Streamlit Frontend (app.py)

Modular layout:
  Sidebar:  Dual API controls, secret-redacted log, Ollama CPU status
  Main UI:  Dynamic polling/progress, output frames, audio dashboard
"""
from __future__ import annotations

import os
import time
import json
import requests
import streamlit as st

# ── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="PodSearch AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ── Custom CSS ───────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    padding: 2rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    text-align: center;
}
.main-header h1 {
    color: #fff;
    font-size: 2.5rem;
    font-weight: 700;
    margin: 0;
    text-shadow: 0 2px 20px rgba(100, 100, 255, 0.3);
}
.main-header p {
    color: #a5b4fc;
    font-size: 1.1rem;
    margin: 0.5rem 0 0;
}

.status-card {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 12px;
    padding: 1.2rem;
    margin: 0.5rem 0;
}
.status-online { border-left: 4px solid #22c55e; }
.status-offline { border-left: 4px solid #ef4444; }
.status-processing { border-left: 4px solid #f59e0b; }

.node-progress {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0;
    font-size: 0.9rem;
}
.node-done { color: #22c55e; }
.node-active { color: #f59e0b; font-weight: 600; }
.node-pending { color: #6b7280; }

.contradiction-banner {
    background: linear-gradient(135deg, #7f1d1d 0%, #991b1b 100%);
    border: 1px solid #dc2626;
    border-radius: 10px;
    padding: 1rem;
    margin: 1rem 0;
}
.contradiction-banner h4 { color: #fca5a5; margin: 0 0 0.5rem; }
.contradiction-banner p { color: #fecaca; margin: 0.3rem 0; font-size: 0.9rem; }

.audio-dashboard {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border: 1px solid rgba(99, 102, 241, 0.4);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1.5rem 0;
    text-align: center;
}
.audio-dashboard h3 {
    color: #a5b4fc;
    font-size: 1.3rem;
    margin: 0 0 1rem;
}

.trace-log {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 0.8rem;
    max-height: 300px;
    overflow-y: auto;
    font-family: 'Fira Code', monospace;
    font-size: 0.8rem;
    color: #94a3b8;
}
.trace-done { color: #22c55e; }
.trace-error { color: #ef4444; }
.trace-active { color: #f59e0b; }

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
}
div[data-testid="stSidebar"] .stMarkdown h1,
div[data-testid="stSidebar"] .stMarkdown h2,
div[data-testid="stSidebar"] .stMarkdown h3 {
    color: #a5b4fc;
}
</style>
""", unsafe_allow_html=True)


# ── Session State Init ───────────────────────────────────
def _init_state():
    defaults = {
        "job_id": None,
        "polling": False,
        "result": None,
        "groq_key_override": "",
        "log_entries": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Helper Functions ─────────────────────────────────────
def _add_log(msg: str, level: str = "info"):
    ts = time.strftime("%H:%M:%S")
    st.session_state.log_entries.append({"ts": ts, "msg": msg, "level": level})
    # Keep last 50 entries
    if len(st.session_state.log_entries) > 50:
        st.session_state.log_entries = st.session_state.log_entries[-50:]


def _redact_key(key: str) -> str:
    if not key or len(key) < 8:
        return "****"
    return key[:4] + "*" * (len(key) - 8) + key[-4:]


def _check_health() -> dict:
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=5)
        return r.json()
    except Exception:
        return {"status": "offline"}


def _get_node_label(node: str) -> str:
    labels = {
        "starting": "⏳ Starting pipeline...",
        "input_parser": "🔍 Parsing & Validating Input",
        "vision": "👁️ Ollama: Scanning Image (CPU)",
        "memory": "🧠 SQLite: Searching Memory",
        "research": "🌐 DuckDuckGo: Web Research",
        "reasoning": "🤔 Groq: Deep Reasoning (DeepSeek R1)",
        "critic": "📝 Groq: Critiquing Quality (Llama 3.3)",
        "synthesis": "✍️ Groq: Synthesizing Document",
        "image_match": "🖼️ DuckDuckGo: Fetching Images",
        "podcast_condenser": "🎤 Condensing Podcast Script",
        "podcast_audio": "🔊 edge-tts: Generating Audio",
        "done": "✅ Pipeline Complete",
    }
    return labels.get(node, f"⚙️ {node}")


NODE_ORDER = [
    "input_parser", "vision", "memory", "research",
    "reasoning", "critic", "synthesis", "image_match",
    "podcast_condenser", "podcast_audio",
]


# ════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎙️ PodSearch AI")
    st.markdown("Multi Modal Reasearch Intelligence System")
    st.markdown("---")

    # ── API Key Controls ──
    st.markdown("### 🔑 API Configuration")

    env_key = os.getenv("GROQ_API_KEY", "")
    if env_key:
        st.success(f"Env key: {_redact_key(env_key)}")
    else:
        st.warning("⚠️ No GROQ_API_KEY in environment")

    key_override = st.text_input(
        "Groq API Key Override",
        type="password",
        value=st.session_state.groq_key_override,
        help="Priority 2: Override the environment key per-session",
        key="groq_key_input",
    )
    if key_override != st.session_state.groq_key_override:
        st.session_state.groq_key_override = key_override

    active_key = key_override or env_key
    if active_key:
        st.info(f"🔐 Active: {_redact_key(active_key)}")
    else:
        st.error("❌ No API key available")

    st.markdown("---")

    # ── Ollama CPU Status ──
    st.markdown("### 🖥️ Ollama CPU Status")
    health = _check_health()

    if health.get("status") == "ok":
        ollama = health.get("ollama", {})
        if ollama.get("online"):
            st.markdown(
                f'<div class="status-card status-online">'
                f'<strong>🟢 Ollama Online</strong><br>'
                f'Models: {", ".join(ollama.get("models", []))}<br>'
                f'Moondream: {"✅" if ollama.get("has_moondream") else "❌ (run: ollama pull moondream)"}'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-card status-offline">'
                '<strong>🔴 Ollama Offline</strong><br>'
                'Start with: <code>ollama serve</code>'
                '</div>',
                unsafe_allow_html=True,
            )

        rate_status = health.get("rate_limit_status", "ok")
        if rate_status and rate_status != "ok":
            st.markdown(
                f'<div class="status-card status-processing">'
                f'<strong>⚠️ Rate Limit</strong><br>{rate_status}'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="status-card status-offline">'
            '<strong>🔴 Backend Offline</strong><br>'
            'Start: <code>python main.py</code>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Log UI ──
    st.markdown("### 📋 Activity Log")
    if st.session_state.log_entries:
        log_html = '<div class="trace-log">'
        for entry in reversed(st.session_state.log_entries[-20:]):
            css_class = {
                "info": "", "success": "trace-done",
                "error": "trace-error", "warning": "trace-active",
            }.get(entry["level"], "")
            log_html += f'<div class="{css_class}">[{entry["ts"]}] {entry["msg"]}</div>'
        log_html += '</div>'
        st.markdown(log_html, unsafe_allow_html=True)
    else:
        st.caption("No activity yet")


# ════════════════════════════════════════════════════════
#  MAIN UI
# ════════════════════════════════════════════════════════
st.markdown(
    '<div class="main-header">'
    '<h1>🎙️ PodSearch AI</h1>'
    '<p>Research Intelligence System → Podcast Pipeline</p>'
    '</div>',
    unsafe_allow_html=True,
)

# ── Input Section ────────────────────────────────────────
col_input, col_upload = st.columns([3, 1])

with col_input:
    user_query = st.text_area(
        "🔍 What would you like to research?",
        placeholder="e.g., 'Explain the architecture of transformer models and their impact on NLP'",
        height=120,
        key="query_input",
    )

with col_upload:
    st.markdown("**📎 Attachments**")
    uploaded_image = st.file_uploader(
        "Image (optional)",
        type=["jpg", "jpeg", "png", "gif", "webp"],
        key="image_upload",
    )
    uploaded_pdf = st.file_uploader(
        "PDF (max 3 pages)",
        type=["pdf"],
        key="pdf_upload",
    )

# ── Launch Button ────────────────────────────────────────
col_btn, col_session = st.columns([1, 1])
with col_btn:
    run_clicked = st.button(
        "🚀 Launch PodSearch",
        type="primary",
        use_container_width=True,
        disabled=not user_query or not active_key,
    )
with col_session:
    session_id = st.text_input("Session ID", value="default", key="session_input")

if run_clicked and user_query and active_key:
    _add_log(f"Launching pipeline: '{user_query[:50]}...'")

    # Build multipart request
    files = {}
    data = {"text": user_query, "session_id": session_id}
    headers = {"Authorization": f"Bearer {active_key}"}

    if uploaded_image:
        files["image"] = (uploaded_image.name, uploaded_image.getvalue(), uploaded_image.type)
    if uploaded_pdf:
        files["pdf"] = (uploaded_pdf.name, uploaded_pdf.getvalue(), "application/pdf")

    try:
        r = requests.post(
            f"{BACKEND_URL}/run",
            data=data,
            files=files if files else None,
            headers=headers,
            timeout=15,
        )
        if r.status_code == 200:
            resp = r.json()
            st.session_state.job_id = resp["job_id"]
            st.session_state.polling = True
            st.session_state.result = None
            _add_log(f"Job submitted: {resp['job_id'][:8]}...", "success")
        else:
            st.error(f"Backend error: {r.status_code} — {r.text}")
            _add_log(f"Launch failed: {r.status_code}", "error")
    except requests.ConnectionError:
        st.error("❌ Cannot connect to backend. Is it running?")
        _add_log("Backend connection failed", "error")
    except Exception as e:
        st.error(f"Error: {e}")
        _add_log(f"Error: {e}", "error")

# ── Polling Loop ─────────────────────────────────────────
if st.session_state.polling and st.session_state.job_id:
    st.markdown("---")
    st.markdown("### ⚡ Pipeline Progress")

    progress_container = st.empty()
    status_text = st.empty()

    try:
        r = requests.get(
            f"{BACKEND_URL}/status/{st.session_state.job_id}",
            timeout=5,
        )
        if r.status_code == 200:
            job_status = r.json()
            current_node = job_status.get("current_node", "")
            progress = job_status.get("progress_pct", 0)
            status = job_status.get("status", "")

            # Progress bar
            if progress >= 0:
                progress_container.progress(
                    min(progress / 100.0, 1.0),
                    text=_get_node_label(current_node),
                )
            else:
                progress_container.error("Pipeline failed")

            # Node step indicators
            node_html = '<div style="margin: 1rem 0;">'
            current_found = False
            for node in NODE_ORDER:
                if node == current_node:
                    node_html += f'<div class="node-progress node-active">▶ {_get_node_label(node)}</div>'
                    current_found = True
                elif not current_found and current_node != "starting":
                    # Check if this node should be "done" based on order
                    if NODE_ORDER.index(node) < NODE_ORDER.index(current_node) if current_node in NODE_ORDER else False:
                        node_html += f'<div class="node-progress node-done">✅ {_get_node_label(node)}</div>'
                    else:
                        node_html += f'<div class="node-progress node-pending">⬜ {_get_node_label(node)}</div>'
                else:
                    node_html += f'<div class="node-progress node-pending">⬜ {_get_node_label(node)}</div>'
            node_html += '</div>'
            st.markdown(node_html, unsafe_allow_html=True)

            if status == "completed":
                st.session_state.polling = False
                st.session_state.result = job_status.get("result", {})
                _add_log("Pipeline completed!", "success")
                st.rerun()
            elif status == "failed":
                st.session_state.polling = False
                err = job_status.get("error", "Unknown error")
                st.error(f"❌ Pipeline failed: {err}")
                _add_log(f"Pipeline failed: {err}", "error")
            else:
                # Continue polling
                time.sleep(1.5)
                st.rerun()

    except Exception as e:
        st.warning(f"Polling error: {e}")
        time.sleep(2)
        st.rerun()

# ── Results Display ──────────────────────────────────────
if st.session_state.result:
    result = st.session_state.result
    st.markdown("---")

    # ── Contradiction Banners ──
    contradictions = result.get("contradictions", [])
    if contradictions:
        for c in contradictions:
            st.markdown(
                f'<div class="contradiction-banner">'
                f'<h4>⚠️ Contradiction Detected</h4>'
                f'<p><strong>Existing:</strong> {c.get("existing", "")}</p>'
                f'<p><strong>New:</strong> {c.get("new", "")}</p>'
                f'<p><em>{c.get("explanation", "")}</em></p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Markdown Document ──
    st.markdown("### 📄 Research Document")
    synthesis = result.get("synthesis_markdown", "")
    if synthesis:
        st.markdown(synthesis)
    else:
        st.info("No synthesis generated.")

    # ── Web Images ──
    image_urls = result.get("image_urls", [])
    if image_urls:
        st.markdown("### 🖼️ Related Images")
        cols = st.columns(min(len(image_urls), 3))
        for i, url in enumerate(image_urls[:3]):
            with cols[i]:
                try:
                    st.image(url, use_container_width=True)
                except Exception:
                    st.caption(f"Image unavailable: {url[:50]}...")

    # ── Audio Dashboard ──
    audio_path = result.get("audio_file_path", "")
    podcast_script = result.get("podcast_script", "")

    if audio_path or podcast_script:
        st.markdown(
            '<div class="audio-dashboard">'
            '<h3>🎙️ Podcast Dashboard</h3>'
            '</div>',
            unsafe_allow_html=True,
        )

        if podcast_script:
            with st.expander("📝 Podcast Script", expanded=False):
                st.markdown(podcast_script)

        if audio_path:
            audio_filename = os.path.basename(audio_path)
            try:
                audio_url = f"{BACKEND_URL}/audio/{audio_filename}"
                audio_resp = requests.get(audio_url, timeout=10)
                if audio_resp.status_code == 200:
                    st.audio(audio_resp.content, format="audio/mp3")
                    st.download_button(
                        "⬇️ Download Podcast",
                        audio_resp.content,
                        file_name=audio_filename,
                        mime="audio/mpeg",
                    )
                else:
                    st.warning("Audio file not available from server")
            except Exception as e:
                st.warning(f"Could not load audio: {e}")

    # ── Agent Trace ──
    trace = result.get("agent_trace", [])
    if trace:
        with st.expander("🔬 Pipeline Trace", expanded=False):
            for entry in trace:
                icon = {"done": "✅", "error": "❌", "skipped": "⏭️"}.get(
                    entry.get("status", ""), "⚙️"
                )
                st.markdown(f"{icon} **{entry.get('agent', '')}**: {entry.get('summary', '')}")

    # ── Web Availability Note ──
    if not result.get("web_available", True):
        st.warning(
            "⚠️ Web search was unavailable during this run. "
            "Results are based on parametric knowledge only."
        )

# ── Footer ───────────────────────────────────────────────
st.markdown("---")
st.caption(
    "PodSearch AI — Multi Modal Research Intelligence System | "
    "Groq (LLama model) • DuckDuckGo • edge-tts • Ollama/moondream • LangGraph"
)
