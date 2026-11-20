"""Deep transcription pipeline package shared by CLI and Web UI adapters."""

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
    "CancelledError",
    "DEFAULT_CACHE_DIR",
    "HF_MODEL_BASE",
    "PROGRESS_RE",
    "PipelineHooks",
    "PipelineOptions",
    "PipelineResult",
    "VIDEO_EXTENSIONS",
    "download_whisper_model",
    "extract_audio_to_wav",
    "output_path_for",
    "probe_audio_streams",
    "run_transcription_pipeline",
]
