"""whisper.cpp model caching, output path resolution, and whisper-cli execution."""

from __future__ import annotations

import re
import subprocess
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

HF_MODEL_BASE = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "whisper-cpp"
PROGRESS_RE = re.compile(r"progress\s*=\s*(\d+)%")

AVAILABLE_WHISPER_MODELS = {
    "tiny": "ggml-tiny.bin",
    "base": "ggml-base.bin",
    "small": "ggml-small.bin",
    "medium": "ggml-medium.bin",
    "large-v3": "ggml-large-v3.bin",
    "large-v3-turbo": "ggml-large-v3-turbo.bin",
    "large-v3-turbo-q8_0": "ggml-large-v3-turbo-q8_0.bin",
    "large-v3-turbo-q5_0": "ggml-large-v3-turbo-q5_0.bin",
}

LogFn = Callable[[str], None]
ProgressFn = Callable[[int], None]
RegisterProcFn = Callable[[subprocess.Popen[str] | None], None]
IsCancelledFn = Callable[[], bool]


@dataclass(frozen=True)
class WhisperArtifacts:
    transcript_path: Path
    srt_path: Path | None
    timestamps_path: Path | None


def output_path_for(output_prefix: Path, suffix: str) -> Path:
    """Append an extension to output_prefix without clobbering dots in the stem.

    Example: output_path_for(Path('/tmp/rec_19.03.33'), '.txt')
             -> Path('/tmp/rec_19.03.33.txt')
    """
    return output_prefix.with_name(f"{output_prefix.name}{suffix}")


def download_whisper_model(
    model_name: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    on_log: LogFn | None = None,
    show_progress_bar: bool = False,
) -> Path:
    """Resolve a local GGML model path or download it from Hugging Face."""
    log = on_log or (lambda _msg: None)
    candidate = Path(model_name).expanduser()
    if candidate.is_file():
        return candidate.resolve()

    filename = AVAILABLE_WHISPER_MODELS.get(model_name)
    if filename is None:
        filename = model_name if model_name.endswith(".bin") else f"ggml-{model_name}.bin"

    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / filename
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    url = f"{HF_MODEL_BASE}/{filename}"
    tmp_dest = dest.with_name(f"{dest.name}.part")
    log(f"Downloading model '{filename}' from: {url}")
    log(f"Saving to: {dest}")

    def reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if not show_progress_bar or total_size <= 0:
            return
        downloaded = block_num * block_size
        pct = min(100.0, downloaded / total_size * 100.0)
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(
            f"\r  {pct:5.1f}% ({mb_done:.1f} / {mb_total:.1f} MiB)",
            end="",
            flush=True,
        )

    try:
        urllib.request.urlretrieve(url, tmp_dest, reporthook=reporthook)
        if show_progress_bar:
            print()
        tmp_dest.rename(dest)
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise

    return dest


def transcribe_wav(
    whisper_bin: str,
    wav_path: Path,
    output_prefix: Path,
    model_path: Path,
    *,
    language: str = "auto",
    threads: int = 6,
    no_gpu: bool = False,
    srt: bool = False,
    timestamps: bool = False,
    on_log: LogFn | None = None,
    on_progress: ProgressFn | None = None,
    on_transcript_line: LogFn | None = None,
    register_proc: RegisterProcFn | None = None,
    is_cancelled: IsCancelledFn | None = None,
) -> WhisperArtifacts:
    """Invoke whisper-cli on wav_path, streaming progress/logs and returning output paths."""
    log = on_log or (lambda _msg: None)
    cmd = [
        whisper_bin,
        "-m",
        str(model_path),
        "-f",
        str(wav_path),
        "-l",
        language,
        "-t",
        str(threads),
        "-of",
        str(output_prefix),
        "-otxt",
        "-pp",
    ]
    if srt:
        cmd.append("-osrt")
    if no_gpu:
        cmd.append("-ng")

    txt_path = output_path_for(output_prefix, ".txt")
    srt_path = output_path_for(output_prefix, ".srt") if srt else None
    ts_path = output_path_for(output_prefix, ".timestamps.txt") if timestamps else None

    log(f"Running whisper-cli ({'CPU only' if no_gpu else 'GPU enabled'})...")
    log(f"Model : {model_path.name}")
    log(f"Output: {txt_path}" + (f" & {srt_path}" if srt_path else ""))

    ts_file = ts_path.open("w", encoding="utf-8") if ts_path is not None else None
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
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    match = PROGRESS_RE.search(line)
                    if match and on_progress is not None:
                        on_progress(max(0, min(100, int(match.group(1)))))

                    is_ts_line = line.lstrip().startswith("[")
                    if is_ts_line and ts_file is not None:
                        ts_file.write(line + "\n")
                        ts_file.flush()

                    if is_ts_line and on_transcript_line is not None:
                        on_transcript_line(line)
                    elif line:
                        log(line)

                rc = proc.wait()
            except KeyboardInterrupt:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
                raise
    finally:
        if ts_file is not None:
            ts_file.close()
        if register_proc is not None:
            register_proc(None)

    if is_cancelled is not None and is_cancelled():
        return WhisperArtifacts(
            transcript_path=txt_path,
            srt_path=srt_path if (srt_path and srt_path.is_file()) else None,
            timestamps_path=ts_path if (ts_path and ts_path.is_file()) else None,
        )

    if rc != 0:
        raise RuntimeError(f"whisper-cli exited with code {rc}")

    return WhisperArtifacts(
        transcript_path=txt_path,
        srt_path=srt_path if (srt_path and srt_path.is_file()) else None,
        timestamps_path=ts_path if (ts_path and ts_path.is_file()) else None,
    )
