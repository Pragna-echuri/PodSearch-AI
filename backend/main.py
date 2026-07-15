"""
PodSearch AI Backend — FastAPI application.

Endpoints:
  POST /run          — launch pipeline in background
  GET  /status/{id}  — poll pipeline progress
  GET  /audio/{id}   — serve generated audio file
  GET  /health       — health check with Ollama status
"""
from __future__ import annotations

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from core.config import BACKEND_HOST, BACKEND_PORT, STATIC_AUDIO_DIR, logger
from core.memory_db import init_db, create_job, update_job, get_job
from core.utils import run_storage_cleanup, start_cleanup_thread


# ── App Setup ────────────────────────────────────────────
app = FastAPI(
    title="PodSearch AI — Zero-Cost Hybrid Intelligence",
    description="Hybrid CPU+Cloud agentic pipeline for research synthesis and podcast generation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Thread pool for background pipeline execution
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pipeline")


# ── Pipeline Runner (runs in background thread) ─────────
def _run_pipeline(
    job_id: str,
    user_text: str,
    session_id: str,
    groq_api_key: str,
    image_bytes: Optional[bytes] = None,
    image_filename: Optional[str] = None,
    pdf_bytes: Optional[bytes] = None,
    pdf_filename: Optional[str] = None,
):
    """Execute the LangGraph pipeline in a background thread."""
    from core.graph import get_graph

    try:
        update_job(job_id, status="running", current_node="starting", progress_pct=1)

        state = {
            "user_text": user_text,
            "session_id": session_id,
            "groq_api_key": groq_api_key,
            "image_bytes": image_bytes,
            "image_filename": image_filename,
            "pdf_bytes": pdf_bytes,
            "pdf_filename": pdf_filename,
            "document_chunks": [],
            "job_id": job_id,
            "timestamp": time.time(),
            "agent_trace": [],
            "critic_retry_count": 0,
            "web_available": True,
            "contradictions": [],
            "image_urls": [],
            "vision_description": "",
            "memory_context": "",
            "research_results": "",
            "reasoning_output": "",
            "synthesis_markdown": "",
            "podcast_script": "",
            "audio_file_path": "",
            "error": "",
        }

        graph = get_graph()
        result = graph.invoke(state)

        # Serialize result for storage (strip binary data)
        serializable = {
            k: v for k, v in result.items()
            if k not in ("image_bytes", "pdf_bytes", "groq_api_key")
            and not isinstance(v, bytes)
        }

        update_job(
            job_id,
            status="completed",
            current_node="done",
            progress_pct=100,
            result_json=json.dumps(serializable, default=str),
        )

    except Exception as e:
        logger.error(f"Pipeline error for job {job_id}: {e}", exc_info=True)
        update_job(
            job_id,
            status="failed",
            error=str(e),
            progress_pct=-1,
        )


# ────────────────────────────────────────────────────────
#  POST /run — Launch pipeline
# ────────────────────────────────────────────────────────
@app.post("/run")
async def launch_pipeline(
    text: str = Form(...),
    session_id: str = Form("default"),
    image: Optional[UploadFile] = File(None),
    pdf: Optional[UploadFile] = File(None),
    authorization: Optional[str] = Header(None),
):
    """Launch the PodSearch AI pipeline in the background."""
    # Dual-way API key auth: header → env
    groq_key = ""
    if authorization and authorization.startswith("Bearer "):
        groq_key = authorization[7:]
    if not groq_key:
        groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        raise HTTPException(status_code=401, detail="No Groq API key. Set env or pass via Authorization header.")

    # Read uploaded files
    image_bytes = None
    image_filename = None
    pdf_bytes = None
    pdf_filename = None

    if image:
        image_bytes = await image.read()
        image_filename = image.filename
    if pdf:
        pdf_bytes = await pdf.read()
        pdf_filename = pdf.filename

    # Create job
    job_id = str(uuid.uuid4())
    create_job(job_id)

    # Submit to thread pool
    _executor.submit(
        _run_pipeline,
        job_id, text, session_id, groq_key,
        image_bytes, image_filename,
        pdf_bytes, pdf_filename,
    )

    return {"job_id": job_id, "status": "submitted"}


# ────────────────────────────────────────────────────────
#  GET /status/{job_id} — Poll pipeline state
# ────────────────────────────────────────────────────────
@app.get("/status/{job_id}")
async def get_status(job_id: str):
    """Poll the current state of a pipeline job."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    response = {
        "job_id": job["job_id"],
        "status": job["status"],
        "current_node": job["current_node"],
        "progress_pct": job["progress_pct"],
        "error": job["error"],
    }

    # If completed, include full results
    if job["status"] == "completed" and job.get("result_json"):
        try:
            response["result"] = json.loads(job["result_json"])
        except json.JSONDecodeError:
            response["result"] = {}

    return response


# ────────────────────────────────────────────────────────
#  GET /audio/{filename} — Serve audio file
# ────────────────────────────────────────────────────────
@app.get("/audio/{filename}")
async def serve_audio(filename: str):
    """Serve a generated podcast audio file."""
    filepath = os.path.join(STATIC_AUDIO_DIR, filename)
    if not os.path.isfile(filepath):
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(filepath, media_type="audio/mpeg", filename=filename)


# ────────────────────────────────────────────────────────
#  GET /health — Health check
# ────────────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    """Health check with Ollama and service status."""
    from agents.node_2_vision import get_ollama_status
    from core.groq_client import RateLimitNotification

    ollama = get_ollama_status()

    return {
        "status": "ok",
        "timestamp": time.time(),
        "models": {
            "groq_routing": "llama-3.3-70b-versatile",
            "groq_reasoning": "deepseek-r1-distill-llama-70b",
            "groq_synthesis": "llama-3.3-70b-versatile",
            "local_vision": "moondream (Ollama)",
            "tts": "edge-tts",
            "search": "duckduckgo",
        },
        "ollama": ollama,
        "groq_api_key": "configured" if os.getenv("GROQ_API_KEY") else "missing",
        "rate_limit_status": RateLimitNotification.get() or "ok",
    }


# ── Startup & Shutdown ───────────────────────────────────
@app.on_event("startup")
async def startup():
    init_db()
    os.makedirs(STATIC_AUDIO_DIR, exist_ok=True)
    run_storage_cleanup()
    start_cleanup_thread(interval_seconds=300)
    logger.info("PodSearch AI backend started")
    logger.info("Docs: http://localhost:8000/docs")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=BACKEND_HOST, port=BACKEND_PORT, reload=True)
