"""
PodSearch AI Configuration — Zero-cost hybrid intelligence stack.

Models:
  Routing/Synthesis/Reasoning: Llama 3.3 70B via Groq (Free Tier)
  Local Vision:                moondream (1.8B) via Ollama (CPU)
  TTS:                         edge-tts (Free Microsoft Edge backend)
  Search:                      duckduckgo_search (Free scraper)
"""
import os
import logging
from dotenv import load_dotenv

load_dotenv()

# ── API Keys (cascade: env → runtime override) ──────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

# ── Ollama (Local CPU Vision) ────────────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_VISION_MODEL: str = "moondream"

# ── Groq Model Constants ────────────────────────────────
GROQ_ROUTING_MODEL = "llama-3.3-70b-versatile"
GROQ_SYNTHESIS_MODEL = "llama-3.3-70b-versatile"
GROQ_REASONING_MODEL = "llama-3.3-70b-versatile"  # was deepseek-r1 (decommissioned)
GROQ_CRITIC_MODEL = "llama-3.3-70b-versatile"

# ── Server ───────────────────────────────────────────────
BACKEND_HOST: str = os.getenv("BACKEND_HOST", "0.0.0.0")
BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8000"))

# ── TTS (edge-tts) ──────────────────────────────────────
# Valid edge-tts voices: en-US-AriaNeural, en-US-AvaNeural, en-US-BrianNeural, etc.
# If .env has an invalid voice (e.g. old 'Kore'), we force fallback.
_VALID_EDGE_VOICES = {
    "en-US-AriaNeural", "en-US-AvaNeural", "en-US-AndrewNeural",
    "en-US-EmmaNeural", "en-US-BrianNeural", "en-US-JennyNeural",
    "en-US-GuyNeural", "en-US-ChristopherNeural", "en-US-EricNeural",
    "en-US-MichelleNeural", "en-US-RogerNeural", "en-US-SteffanNeural",
    "en-US-AnaNeural",
}
_raw_voice = os.getenv("TTS_VOICE", "en-US-AriaNeural")
TTS_VOICE: str = _raw_voice if _raw_voice in _VALID_EDGE_VOICES else "en-US-AriaNeural"

# ── Storage Caps ─────────────────────────────────────────
STATIC_AUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "audio")
TMP_UPLOADS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tmp", "uploads")
MAX_AUDIO_FILES: int = int(os.getenv("MAX_AUDIO_FILES", "50"))
MAX_STORAGE_MB: int = int(os.getenv("MAX_STORAGE_MB", "100"))

# ── SQLite Memory ────────────────────────────────────────
SQLITE_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "podsearch_memory.db")

# ── LangSmith Tracing ───────────────────────────────────
LANGCHAIN_TRACING: bool = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"

# ── Pipeline Constants ───────────────────────────────────
MAX_CRITIC_RETRIES: int = 2
PODCAST_WORD_LIMIT: int = 250
MAX_PDF_PAGES: int = 3

# ── Logging Setup ────────────────────────────────────────
def setup_logging() -> logging.Logger:
    """Configure structured logging with PII redaction."""
    logger = logging.getLogger("podsearch")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.addFilter(_PIIFilter())
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


class _PIIFilter(logging.Filter):
    """Redact API keys and secrets from log output."""
    import re
    _patterns = [
        re.compile(r'(gsk_[a-zA-Z0-9]{20,})'),          # Groq keys
        re.compile(r'(sk-[a-zA-Z0-9]{20,})'),            # Generic secret keys
        re.compile(r'(Bearer\s+[a-zA-Z0-9_\-\.]+)'),     # Bearer tokens
        re.compile(r'(lsv2_[a-zA-Z0-9]{20,})'),          # LangSmith keys
    ]

    def filter(self, record: logging.LogRecord) -> bool:
        msg = str(record.msg)
        for p in self._patterns:
            msg = p.sub("[REDACTED]", msg)
        record.msg = msg
        return True


logger = setup_logging()
