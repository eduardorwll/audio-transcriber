"""Centralized .env loading and provider-agnostic LLM + Whisper configuration."""

from __future__ import annotations

import json
import os
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
OPENCODE_GO_DEFAULT_MODEL = "kimi-k3"

DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_WHISPER_LANGUAGE = "auto"
DEFAULT_WHISPER_THREADS = 6

PLACEHOLDER_KEYS = frozenset(
    {"", "your_api_key_here", "your_llm_api_key_here", "your_opencode_go_api_key_here"}
)
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def is_local_endpoint(base_url: str) -> bool:
    """Return True if base_url points to a local server (e.g. Ollama, LM Studio)."""
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    return host in LOCAL_HOSTS or host.endswith(".local")


def is_opencode_endpoint(base_url: str) -> bool:
    """Return True if base_url targets opencode.ai."""
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    return host == "opencode.ai" or host.endswith(".opencode.ai")


def load_dotenv(paths: list[Path]) -> None:
    """Minimal stdlib .env loader (does not overwrite existing environment variables)."""
    for env_path in paths:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


@dataclass(frozen=True)
class AppConfig:
    whisper_model: str = DEFAULT_WHISPER_MODEL
    whisper_language: str = DEFAULT_WHISPER_LANGUAGE
    whisper_threads: int = DEFAULT_WHISPER_THREADS
    llm_api_key: str | None = None
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_model: str = DEFAULT_LLM_MODEL
    llm_extra_headers: dict[str, str] = field(default_factory=dict)

    @property
    def has_llm_api_key(self) -> bool:
        return bool(self.llm_api_key)

    @property
    def is_local_llm(self) -> bool:
        return is_local_endpoint(self.llm_base_url)

    @property
    def llm_ready(self) -> bool:
        return self.has_llm_api_key or self.is_local_llm

    def resolve_llm_api_key(self, base_url: str | None = None) -> str | None:
        """Return API key if set, allow None for local endpoints, else raise a clear error."""
        target = (base_url or self.llm_base_url).strip()
        if self.llm_api_key:
            return self.llm_api_key
        if is_local_endpoint(target):
            return None
        raise RuntimeError(
            "LLM_API_KEY is not set.\n"
            "Add LLM_API_KEY to .env (see .env.example), export LLM_API_KEY, "
            "or point LLM_BASE_URL to a local endpoint (e.g. http://localhost:11434/v1)."
        )


def _parse_positive_int(raw: str | None, fallback: int) -> int:
    if not raw:
        return fallback
    try:
        value = int(raw.strip())
        return value if value > 0 else fallback
    except ValueError:
        return fallback


def _parse_extra_headers(raw: str | None) -> dict[str, str]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"LLM_EXTRA_HEADERS must be a valid JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("LLM_EXTRA_HEADERS must be a JSON object mapping header names to strings.")
    return {str(k): str(v) for k, v in parsed.items()}


def load_config(
    dotenv_paths: list[Path] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load optional .env files and return a validated AppConfig snapshot.

    Reads provider-agnostic LLM_* variables first and falls back to legacy OPENCODE_GO_*
    variables for seamless backwards compatibility.
    """
    if dotenv_paths:
        load_dotenv(dotenv_paths)

    source = env if env is not None else os.environ

    raw_llm_key = source.get("LLM_API_KEY", "").strip()
    raw_legacy_key = source.get("OPENCODE_GO_API_KEY", "").strip()
    using_legacy_key = (raw_llm_key in PLACEHOLDER_KEYS) and (raw_legacy_key not in PLACEHOLDER_KEYS)
    raw_key = raw_legacy_key if using_legacy_key else raw_llm_key
    api_key = None if raw_key in PLACEHOLDER_KEYS else raw_key

    explicit_base_url = (
        source.get("LLM_BASE_URL", "").strip()
        or source.get("OPENCODE_GO_BASE_URL", "").strip()
    )
    if explicit_base_url:
        base_url = explicit_base_url
    elif using_legacy_key:
        base_url = OPENCODE_GO_BASE_URL
    else:
        base_url = DEFAULT_LLM_BASE_URL

    explicit_model = (
        source.get("LLM_MODEL", "").strip()
        or source.get("OPENCODE_GO_MODEL", "").strip()
    )
    if explicit_model:
        llm_model = explicit_model
    elif is_opencode_endpoint(base_url):
        llm_model = OPENCODE_GO_DEFAULT_MODEL
    else:
        llm_model = DEFAULT_LLM_MODEL

    extra_headers = _parse_extra_headers(source.get("LLM_EXTRA_HEADERS"))
    whisper_model = source.get("WHISPER_MODEL", "").strip() or DEFAULT_WHISPER_MODEL
    whisper_language = source.get("WHISPER_LANGUAGE", "").strip() or DEFAULT_WHISPER_LANGUAGE
    whisper_threads = _parse_positive_int(source.get("WHISPER_THREADS"), DEFAULT_WHISPER_THREADS)

    return AppConfig(
        whisper_model=whisper_model,
        whisper_language=whisper_language,
        whisper_threads=whisper_threads,
        llm_api_key=api_key,
        llm_base_url=base_url,
        llm_model=llm_model,
        llm_extra_headers=extra_headers,
    )
