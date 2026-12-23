"""Settings, read from .env in the project root. Keys are never printed."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
# Keys come only from this project's .env file, never from system environment variables.
ENV = {k: v for k, v in dotenv_values(ROOT / ".env").items() if v}


def env(name: str, default: str | None = None) -> str | None:
    """Secrets (names ending in _KEY) only from .env. Plain settings may also come from the shell."""
    if name in ENV:
        return ENV[name]
    if not name.endswith("_KEY"):
        return os.environ.get(name, default)
    return default

# OpenAI-compatible endpoints, so one client (and one traceAI instrumentor) covers them all.
PROVIDERS = {
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
    "openai": ("OPENAI_API_KEY", None, "gpt-4o-mini"),
    "anthropic": ("ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/", "claude-haiku-5-5"),
}


@dataclass
class LLMSettings:
    provider: str  # one of PROVIDERS, or "mock"
    api_key: str | None
    base_url: str | None
    model: str


def llm_settings() -> LLMSettings:
    wanted = env("LLM_PROVIDER", "").strip().lower()
    order = [wanted] if wanted else list(PROVIDERS)
    if wanted == "mock":
        return LLMSettings("mock", None, None, "mock")
    for name in order:
        if name not in PROVIDERS:
            raise ValueError(f"Unknown LLM_PROVIDER '{name}'. Use one of: {', '.join(PROVIDERS)}, mock")
        env_key, base_url, model = PROVIDERS[name]
        key = env(env_key)
        if key:
            return LLMSettings(name, key, base_url, env("LLM_MODEL") or model)
    return LLMSettings("mock", None, None, "mock")


def future_agi_keys_present() -> bool:
    return bool(env("FI_API_KEY") and env("FI_SECRET_KEY"))


DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
# A swap that moves the weighted score by this many points (out of 36) or more is flagged.
SWAP_FLAG_POINTS = float(env("SWAP_FLAG_POINTS", "2"))
CONCURRENCY = int(env("CONCURRENCY", "2"))
