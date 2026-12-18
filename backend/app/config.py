"""Settings: file locations, LLM providers and API keys."""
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
