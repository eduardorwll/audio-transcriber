"""Unified deep transcription pipeline consumed by both CLI and Web UI adapters."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from transcriber.media import extract_audio_to_wav
from transcriber.whisper import (
    DEFAULT_CACHE_DIR,
    download_whisper_model,
    output_path_for,
    transcribe_wav,
)


class CancelledError(RuntimeError):
    """Raised when an adapter cancels an in-flight transcription pipeline."""


@dataclass(frozen=True)
class PipelineOptions:
    model: str = "large-v3-turbo"
    language: str = "auto"
    threads: int = 6
    audio_track: int = 0
    mix_tracks: bool = False
    keep_audio: bool = False
    srt: bool = False
    timestamps: bool = False
    no_gpu: bool = False
    cache_dir: Path = DEFAULT_CACHE_DIR


@dataclass(frozen=True)
class PipelineResult:
    transcript_path: Path
    transcript_text: str
    srt_path: Path | None = None
    timestamps_path: Path | None = None
    kept_audio_path: Path | None = None


@dataclass
class PipelineHooks:
    on_phase: Callable[[str, str], None] | None = None
    on_progress: Callable[[int], None] | None = None
    on_log: Callable[[str], None] | None = None
    on_transcript_line: Callable[[str], None] | None = None
    register_proc: Callable[[subprocess.Popen[str] | None], None] | None = None
    is_cancelled: Callable[[], bool] | None = None
    show_download_progress: bool = False


def run_transcription_pipeline(
    media_path: Path,
    output_prefix: Path,
    options: PipelineOptions,
    hooks: PipelineHooks | None = None,
    *,
    display_name: str | None = None,
) -> PipelineResult:
    """Run the full local transcription pipeline: model -> ffmpeg -> whisper-cli."""
    h = hooks or PipelineHooks()

    def check_cancelled() -> None:
        if h.is_cancelled is not None and h.is_cancelled():
            raise CancelledError("Transcription cancelled.")

    def emit_phase(status: str, label: str) -> None:
        if h.on_phase is not None:
            h.on_phase(status, label)

    def emit_log(msg: str) -> None:
        if h.on_log is not None:
            h.on_log(msg)

    whisper_bin = shutil.which("whisper-cli")
    if not whisper_bin:
        raise RuntimeError(
            "'whisper-cli' not found in PATH.\n"
            "Install it with Vulkan GPU support on Arch/CachyOS:\n"
            "  sudo pacman -S whisper-cpp ggml-vulkan"
        )
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "'ffmpeg' not found in PATH.\n"
            "Install it with: sudo pacman -S ffmpeg"
        )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    # 1. Resolve or download whisper.cpp GGML model
    check_cancelled()
    emit_phase("downloading_model", f"Checking model ({options.model})...")
    emit_log(f"Resolving whisper.cpp model: {options.model}")
    model_path = download_whisper_model(
        options.model,
        options.cache_dir,
        on_log=emit_log,
        show_progress_bar=h.show_download_progress,
    )
    emit_log(f"Using model: {model_path}")

    # 2. Extract audio to 16 kHz mono WAV (temp dir unless keep_audio is True)
    check_cancelled()
    emit_phase("extracting", "Extracting audio via ffmpeg...")
    kept_audio_path: Path | None = None
    with tempfile.TemporaryDirectory(prefix="whispercpp_") as tmp_dir:
        if options.keep_audio:
            wav_path = output_path_for(output_prefix, ".wav")
            kept_audio_path = wav_path
        else:
            wav_path = Path(tmp_dir) / "audio_16k.wav"

        extract_audio_to_wav(
            input_path=media_path,
            wav_path=wav_path,
            audio_track=options.audio_track,
            mix_tracks=options.mix_tracks,
            display_name=display_name or media_path.name,
            on_log=emit_log,
            register_proc=h.register_proc,
            is_cancelled=h.is_cancelled,
        )
        check_cancelled()

        # 3. Transcribe WAV via whisper-cli
        emit_phase("transcribing", "Transcribing with whisper.cpp...")
        artifacts = transcribe_wav(
            whisper_bin=whisper_bin,
            wav_path=wav_path,
            output_prefix=output_prefix,
            model_path=model_path,
            language=options.language,
            threads=options.threads,
            no_gpu=options.no_gpu,
            srt=options.srt,
            timestamps=options.timestamps,
            on_log=emit_log,
            on_progress=h.on_progress,
            on_transcript_line=h.on_transcript_line,
            register_proc=h.register_proc,
            is_cancelled=h.is_cancelled,
        )
        check_cancelled()

    if not artifacts.transcript_path.is_file():
        raise RuntimeError(
            f"Expected transcript file was not created: {artifacts.transcript_path}"
        )

    transcript_text = artifacts.transcript_path.read_text(encoding="utf-8").strip()
    return PipelineResult(
        transcript_path=artifacts.transcript_path,
        transcript_text=transcript_text,
        srt_path=artifacts.srt_path,
        timestamps_path=artifacts.timestamps_path,
        kept_audio_path=kept_audio_path,
    )
