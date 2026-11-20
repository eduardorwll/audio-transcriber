"""Audio/video probing and 16 kHz mono WAV extraction via ffprobe & ffmpeg."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mkv", ".mov", ".webm", ".avi", ".flv", ".ts"}

LogFn = Callable[[str], None]
RegisterProcFn = Callable[[subprocess.Popen[str] | None], None]
IsCancelledFn = Callable[[], bool]


def probe_audio_streams(input_path: Path) -> list[dict]:
    """Inspect audio streams in an input audio/video file via ffprobe."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return []

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index,codec_name,channels,sample_rate:stream_tags=language,title",
        "-of",
        "json",
        str(input_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return []
    try:
        data = json.loads(result.stdout)
        return data.get("streams", [])
    except json.JSONDecodeError:
        return []


def extract_audio_to_wav(
    input_path: Path,
    wav_path: Path,
    *,
    audio_track: int = 0,
    mix_tracks: bool = False,
    display_name: str | None = None,
    on_log: LogFn | None = None,
    register_proc: RegisterProcFn | None = None,
    is_cancelled: IsCancelledFn | None = None,
) -> None:
    """Extract/convert audio from any video (e.g. .mp4) or audio file to 16 kHz mono WAV."""
    log = on_log or (lambda _msg: None)
    name = display_name or input_path.name
    is_video = input_path.suffix.lower() in VIDEO_EXTENSIONS
    streams = probe_audio_streams(input_path)

    if shutil.which("ffprobe") and not streams:
        raise RuntimeError(
            f"No audio stream found in '{name}'. "
            "Cannot transcribe a file with no audio track."
        )

    if len(streams) > 1:
        log(f"Detected {len(streams)} audio tracks in '{name}':")
        for idx, stream in enumerate(streams):
            tags = stream.get("tags") or {}
            codec = stream.get("codec_name", "?")
            ch = stream.get("channels", "?")
            title = tags.get("title") or tags.get("language") or ""
            label = f" ({title})" if title else ""
            log(f"  track {idx}: {codec}, {ch}ch{label}")
        if not mix_tracks:
            log(f"Using audio track {audio_track} (use --audio-track N or --mix-tracks to change).")

    if streams and not mix_tracks and not (0 <= audio_track < len(streams)):
        raise RuntimeError(
            f"Invalid audio track {audio_track}: '{name}' only has "
            f"{len(streams)} audio track(s) (0..{len(streams) - 1})."
        )

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-vn",  # ignore video stream completely for fast .mp4/.mkv extraction
    ]

    if mix_tracks and len(streams) > 1:
        inputs = "".join(f"[0:a:{i}]" for i in range(len(streams)))
        filter_expr = (
            f"{inputs}amix=inputs={len(streams)}:duration=longest:dropout_transition=0[aout]"
        )
        cmd.extend(["-filter_complex", filter_expr, "-map", "[aout]"])
        log(f"Extracting & mixing {len(streams)} audio tracks from '{name}' via ffmpeg...")
    else:
        cmd.extend(["-map", f"0:a:{audio_track}"])
        if is_video:
            log(f"Extracting audio track {audio_track} from video '{name}' via ffmpeg...")
        else:
            log(f"Converting audio '{name}' to 16 kHz mono WAV via ffmpeg...")

    cmd.extend(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)])

    try:
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc:
            if register_proc is not None:
                register_proc(proc)
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    stripped = line.rstrip("\r\n")
                    if stripped:
                        log(stripped)
                rc = proc.wait()
            except KeyboardInterrupt:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
                raise
    finally:
        if register_proc is not None:
            register_proc(None)

    if is_cancelled is not None and is_cancelled():
        return
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")
