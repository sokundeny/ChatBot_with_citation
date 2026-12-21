"""Settings: file locations, LLM providers, API keys and the search store."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_FOLDER = PROJECT_ROOT / "scripts"
PAGE_FOLDER = PROJECT_ROOT / "frontend" / "dist"
ENV_FILE = PROJECT_ROOT / ".env"

# Both services accept the same OpenAI-style requests, so only the address, key and model differ.
PROVIDERS = {
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_name": "GEMINI_API_KEY",
        "key_page": "https://aistudio.google.com/apikey",
        "model": "gemini-3.5-flash-lite",  # the bigger gemini-3.8-flash was overloaded for free users
    },
    "groq": {
        "url": "https://api.groq.com/openai/v1",
        "key_name": "GROQ_API_KEY",
        "key_page": "https://console.groq.com/keys",
        "model": "openai/gpt-oss-120b",
    },
}
DEFAULT_PROVIDER = "gemini"

# Where the search indexes live: "files" (data/bm25_index.json and data/dense_index.npz) or "qdrant"
SEARCH_BACKENDS = ("files", "qdrant")


def read_api_key(name: str, env_file: Path = ENV_FILE) -> str | None:
    """Find a key in the environment variables or in the .env file (lines like NAME=value)."""
    if os.environ.get(name):
        return os.environ[name].strip()
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip() == name:
                return value.strip().strip("\"'") or None
    return None


def read_setting(name: str, default: str | None = None, env_file: Path = ENV_FILE) -> str | None:
    """A setting from the environment variables or the .env file, like an API key."""
    return read_api_key(name, env_file) or default


def search_backend() -> str:
    backend = read_setting("SEARCH_BACKEND", "files").lower()
    if backend not in SEARCH_BACKENDS:
        raise ValueError(f"SEARCH_BACKEND must be one of {', '.join(SEARCH_BACKENDS)}, not {backend!r}.")
    return backend


def qdrant_settings() -> dict:
    """Without QDRANT_URL, Qdrant runs inside Python and keeps its data in QDRANT_PATH (local mode)."""
    return {
        "url": read_setting("QDRANT_URL"),
        "api_key": read_setting("QDRANT_API_KEY"),
        "path": Path(read_setting("QDRANT_PATH", str(PROJECT_ROOT / "data" / "qdrant"))),
        "collection": read_setting("QDRANT_COLLECTION", "chunks"),
        # true: compare the question with every vector (exact); false: Qdrant's faster HNSW index
        "exact": read_setting("QDRANT_EXACT", "true").lower() not in ("false", "0", "no"),
    }
