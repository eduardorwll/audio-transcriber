"""Deep transcription, configuration, LLM, and job modules shared by CLI and Web UI."""

from transcriber.config import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_WHISPER_LANGUAGE,
    DEFAULT_WHISPER_MODEL,
    DEFAULT_WHISPER_THREADS,
    OPENCODE_GO_BASE_URL,
    OPENCODE_GO_DEFAULT_MODEL,
    AppConfig,
    is_local_endpoint,
    is_opencode_endpoint,
    load_config,
    load_dotenv,
)
from transcriber.jobs import JobRequest, JobStore, sanitize_stem
from transcriber.llm import (
    SUMMARY_PROMPTS,
    USER_AGENT,
    HttpTransport,
    LLMClient,
    resolve_system_prompt,
)
from transcriber.media import VIDEO_EXTENSIONS, extract_audio_to_wav, probe_audio_streams
from transcriber.pipeline import (
    CancelledError,
    PipelineHooks,
    PipelineOptions,
    PipelineResult,
    run_transcription_pipeline,
)
from transcriber.whisper import (
    AVAILABLE_WHISPER_MODELS,
    DEFAULT_CACHE_DIR,
    HF_MODEL_BASE,
    PROGRESS_RE,
    download_whisper_model,
    output_path_for,
)

__all__ = [
    "AVAILABLE_WHISPER_MODELS",
    "AppConfig",
    "CancelledError",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_LLM_BASE_URL",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_WHISPER_LANGUAGE",
    "DEFAULT_WHISPER_MODEL",
    "DEFAULT_WHISPER_THREADS",
    "HF_MODEL_BASE",
    "HttpTransport",
    "JobRequest",
    "JobStore",
    "LLMClient",
    "OPENCODE_GO_BASE_URL",
    "OPENCODE_GO_DEFAULT_MODEL",
    "PROGRESS_RE",
    "PipelineHooks",
    "PipelineOptions",
    "PipelineResult",
    "SUMMARY_PROMPTS",
    "USER_AGENT",
    "VIDEO_EXTENSIONS",
    "download_whisper_model",
    "extract_audio_to_wav",
    "is_local_endpoint",
    "is_opencode_endpoint",
    "load_config",
    "load_dotenv",
    "output_path_for",
    "probe_audio_streams",
    "resolve_system_prompt",
    "run_transcription_pipeline",
    "sanitize_stem",
]
