"""Centralized .env loading and validated configuration for CLI and Web UI adapters."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LLM_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_LLM_MODEL = "kimi-k3"
DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_WHISPER_LANGUAGE = "auto"
DEFAULT_WHISPER_THREADS = 6

PLACEHOLDER_KEYS = frozenset({"", "your_opencode_go_api_key_here", "your_api_key_here"})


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

    @property
    def has_llm_api_key(self) -> bool:
        return bool(self.llm_api_key)

    def require_llm_api_key(self) -> str:
        if not self.llm_api_key:
            raise RuntimeError(
                "OPENCODE_GO_API_KEY is not set.\n"
                "Add your key to .env (copied from .env.example) or export OPENCODE_GO_API_KEY."
            )
        return self.llm_api_key


def _parse_positive_int(raw: str | None, fallback: int) -> int:
    if not raw:
        return fallback
    try:
        value = int(raw.strip())
        return value if value > 0 else fallback
    except ValueError:
        return fallback


def load_config(
    dotenv_paths: list[Path] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load optional .env files and return a validated AppConfig snapshot."""
    if dotenv_paths:
        load_dotenv(dotenv_paths)

    source = env if env is not None else os.environ

    raw_key = source.get("OPENCODE_GO_API_KEY", "").strip()
    api_key = None if raw_key in PLACEHOLDER_KEYS else raw_key

    base_url = source.get("OPENCODE_GO_BASE_URL", "").strip() or DEFAULT_LLM_BASE_URL
    llm_model = source.get("OPENCODE_GO_MODEL", "").strip() or DEFAULT_LLM_MODEL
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
    )
