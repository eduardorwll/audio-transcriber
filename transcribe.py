#!/usr/bin/env python3
"""Transcribe long audio files locally on GPU with whisper.cpp and optionally
summarize or clean up the transcript using the OpenCode Go API.

Zero third-party Python dependencies (Python stdlib + system `whisper-cli` & `ffmpeg`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from transcriber import (
    AVAILABLE_WHISPER_MODELS,
    DEFAULT_CACHE_DIR,
    PipelineHooks,
    PipelineOptions,
    output_path_for,
    run_transcription_pipeline,
)

DEFAULT_OPENCODE_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_OPENCODE_MODEL = "kimi-k3"
USER_AGENT = "audio-transcriber/1.0"

SUMMARY_PROMPTS = {
    "meeting": (
        "You are an expert technical note-taker. Given the raw speech-to-text transcript below, "
        "produce well-structured meeting notes in Markdown, written in the SAME language as the transcript.\n"
        "Include these sections:\n"
        "1. **Resumo Executivo** (concise overview)\n"
        "2. **Principais Decisões**\n"
        "3. **Requisitos, Pontos Levantados e Próximos Passos / Action Items**\n"
        "4. **Dúvidas em Aberto / Riscos**\n"
        "5. **Tópicos Detalhados** (grouped cleanly by theme)\n\n"
        "Fix obvious speech-to-text transcription mistakes based on context, without inventing facts "
        "that were not discussed."
    ),
    "clean": (
        "You are an expert editor. Clean up the raw speech-to-text transcript below in the SAME language "
        "as the original. Fix punctuation, paragraph breaks, filler words, and obvious transcription typos "
        "while preserving all factual content, nuances, and details faithfully."
    ),
    "bullets": (
        "Summarize the raw speech-to-text transcript below into concise, high-signal bullet points "
        "grouped by topic, written in the SAME language as the transcript. Highlight concrete decisions "
        "and next steps."
    ),
}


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


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def opencode_request(
    base_url: str,
    api_key: str | None,
    path: str,
    payload: dict | None = None,
    timeout: int = 300,
) -> dict:
    """Perform a JSON HTTP request against the OpenCode Console Inference / Go API."""
    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
    headers = {
        "User-Agent": USER_AGENT,
        "x-opencode-session": f"ses_{uuid.uuid4().hex}",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenCode Go API error ({exc.code}) on {url}:\n{body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach OpenCode Go API ({url}): {exc.reason}") from exc


def list_opencode_models(base_url: str, api_key: str | None = None) -> None:
    """Fetch and print models available on the OpenCode Go / Inference API."""
    resp = opencode_request(base_url, api_key, "/models", payload=None, timeout=30)
    models = resp.get("data", [])
    if not models:
        print("No models returned. Raw response:")
        print(json.dumps(resp, indent=2))
        return
    print(f"Available models at {base_url.rstrip('/')}/models:")
    for item in models:
        model_id = item.get("id", "<unknown>")
        print(f"  - {model_id}")


def summarize_with_opencode(
    transcript_path: Path,
    summary_path: Path,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    timeout: int = 300,
) -> Path:
    """Send transcript text to OpenCode Go chat completions and save Markdown output."""
    transcript_text = transcript_path.read_text(encoding="utf-8").strip()
    if not transcript_text:
        raise RuntimeError(f"Transcript file is empty: {transcript_path}")

    print(f"\nSending transcript ({len(transcript_text):,} chars) to OpenCode Go model '{model}'...")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Transcript:\n\n{transcript_text}"},
        ],
        "temperature": 0.2,
    }
    resp = opencode_request(
        base_url=base_url,
        api_key=api_key,
        path="/chat/completions",
        payload=payload,
        timeout=timeout,
    )

    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"Unexpected response format from OpenCode Go:\n{json.dumps(resp, indent=2)}")

    content = choices[0].get("message", {}).get("content", "").strip()
    if not content:
        raise RuntimeError("OpenCode Go returned an empty summary.")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(content + "\n", encoding="utf-8")
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local GPU audio transcription (whisper.cpp) + OpenCode Go summarization."
    )
    parser.add_argument(
        "media",
        type=Path,
        nargs="?",
        default=None,
        help="Input audio or video file (mp4, mkv, mov, mp3, m4a, wav, ogg, opus, etc.).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output file path or prefix (default: <audio_stem>.txt).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help=(
            "whisper.cpp model name or path to local .bin file. "
            f"Presets: {', '.join(AVAILABLE_WHISPER_MODELS)}. "
            "Default: $WHISPER_MODEL or large-v3-turbo."
        ),
    )
    parser.add_argument(
        "-l",
        "--language",
        default=None,
        help="Spoken language code (e.g. 'pt', 'en') or 'auto'. Default: $WHISPER_LANGUAGE or auto.",
    )
    parser.add_argument(
        "-t",
        "--threads",
        type=int,
        default=None,
        help="CPU threads used alongside GPU offloading. Default: $WHISPER_THREADS or 6.",
    )
    parser.add_argument(
        "--srt",
        action="store_true",
        help="Also generate an .srt subtitle file.",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="Also save timestamped console lines to <prefix>.timestamps.txt.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU acceleration and run whisper-cli on CPU only.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Directory for downloaded GGML models. Default: {DEFAULT_CACHE_DIR}",
    )

    # Video / audio extraction options (.mp4, .mkv, .mov, etc.)
    media_group = parser.add_argument_group("Video / audio extraction (.mp4, .mkv, etc.)")
    media_group.add_argument(
        "--audio-track",
        type=int,
        default=0,
        help="0-based audio track index to extract from multi-track videos (e.g. OBS .mp4). Default: 0.",
    )
    media_group.add_argument(
        "--mix-tracks",
        action="store_true",
        help="Mix all audio tracks together (useful for OBS recordings with separate mic + desktop tracks).",
    )
    media_group.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep the extracted 16 kHz mono WAV file at <output>.wav instead of deleting it after transcription.",
    )

    # OpenCode Go post-processing options
    llm_group = parser.add_argument_group("OpenCode Go post-processing")
    llm_group.add_argument(
        "--summarize",
        action="store_true",
        help="Send the transcript to OpenCode Go and save a structured summary (.summary.md).",
    )
    llm_group.add_argument(
        "--from-transcript",
        type=Path,
        default=None,
        help="Skip audio transcription and summarize an existing .txt transcript file.",
    )
    llm_group.add_argument(
        "--summary-style",
        choices=list(SUMMARY_PROMPTS.keys()),
        default="meeting",
        help="Prompt preset for OpenCode Go ('meeting', 'clean', 'bullets'). Default: meeting.",
    )
    llm_group.add_argument(
        "--prompt",
        default=None,
        help="Custom system prompt overriding --summary-style.",
    )
    llm_group.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Path to a text file containing a custom system prompt.",
    )
    llm_group.add_argument(
        "--llm-model",
        default=None,
        help=f"OpenCode Go model ID. Default: $OPENCODE_GO_MODEL or {DEFAULT_OPENCODE_MODEL}.",
    )
    llm_group.add_argument(
        "--list-llm-models",
        action="store_true",
        help="Query OpenCode Go /models with your API key and exit.",
    )
    llm_group.add_argument(
        "--llm-timeout",
        type=int,
        default=300,
        help="HTTP timeout in seconds for OpenCode Go API calls. Default: 300.",
    )
    return parser.parse_args()


def get_opencode_config(args: argparse.Namespace) -> tuple[str, str, str]:
    api_key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
    if not api_key or api_key == "your_opencode_go_api_key_here":
        raise RuntimeError(
            "OPENCODE_GO_API_KEY is not set.\n"
            "Add your key to .env (copied from .env.example) or export OPENCODE_GO_API_KEY."
        )
    base_url = os.environ.get("OPENCODE_GO_BASE_URL", DEFAULT_OPENCODE_BASE_URL).strip()
    llm_model = (
        args.llm_model
        or os.environ.get("OPENCODE_GO_MODEL", DEFAULT_OPENCODE_MODEL).strip()
    )
    return base_url, api_key, llm_model


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    load_dotenv([Path.cwd() / ".env", script_dir / ".env"])

    args = parse_args()

    try:
        if args.list_llm_models:
            base_url = os.environ.get("OPENCODE_GO_BASE_URL", DEFAULT_OPENCODE_BASE_URL).strip()
            raw_key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
            api_key = raw_key if (raw_key and raw_key != "your_opencode_go_api_key_here") else None
            list_opencode_models(base_url, api_key)
            return 0

        t_start = time.monotonic()

        if args.from_transcript:
            transcript_path = args.from_transcript.expanduser().resolve()
            if not transcript_path.is_file():
                print(f"Error: transcript file not found: {transcript_path}", file=sys.stderr)
                return 1
            if args.output:
                out_resolved = args.output.expanduser().resolve()
                output_prefix = (
                    out_resolved.with_suffix("")
                    if out_resolved.suffix.lower() in {".txt", ".srt", ".vtt", ".json", ".md"}
                    else out_resolved
                )
            else:
                output_prefix = transcript_path.with_suffix("")
            should_summarize = True
        else:
            if args.media is None:
                print(
                    "Error: provide an input audio/video file, --from-transcript, or --list-llm-models.",
                    file=sys.stderr,
                )
                return 2

            audio_path = args.media.expanduser().resolve()
            if not audio_path.is_file():
                print(f"Error: input file not found: {audio_path}", file=sys.stderr)
                return 1

            if args.output:
                out_resolved = args.output.expanduser().resolve()
                output_prefix = (
                    out_resolved.with_suffix("")
                    if out_resolved.suffix.lower() in {".txt", ".srt", ".vtt", ".json", ".md"}
                    else out_resolved
                )
            else:
                output_prefix = audio_path.with_suffix("")

            whisper_model = args.model or os.environ.get("WHISPER_MODEL", "large-v3-turbo")
            language = args.language or os.environ.get("WHISPER_LANGUAGE", "auto")
            threads = args.threads or int(os.environ.get("WHISPER_THREADS", "6"))

            options = PipelineOptions(
                model=whisper_model,
                language=language,
                threads=threads,
                audio_track=args.audio_track,
                mix_tracks=args.mix_tracks,
                keep_audio=args.keep_audio,
                srt=args.srt,
                timestamps=args.timestamps,
                no_gpu=args.no_gpu,
                cache_dir=args.cache_dir.expanduser().resolve(),
            )
            hooks = PipelineHooks(
                on_log=print,
                on_transcript_line=print,
                show_download_progress=True,
            )
            result = run_transcription_pipeline(
                media_path=audio_path,
                output_prefix=output_prefix,
                options=options,
                hooks=hooks,
            )
            transcript_path = result.transcript_path
            print(f"\nTranscript saved to: {transcript_path}")
            if result.kept_audio_path is not None:
                print(f"Extracted audio    : {result.kept_audio_path}")
            if result.srt_path is not None:
                print(f"Subtitles saved to : {result.srt_path}")
            if result.timestamps_path is not None:
                print(f"Timestamped copy   : {result.timestamps_path}")
            should_summarize = args.summarize

        if should_summarize:
            base_url, api_key, llm_model = get_opencode_config(args)
            if args.prompt_file:
                system_prompt = args.prompt_file.expanduser().resolve().read_text(encoding="utf-8")
            elif args.prompt:
                system_prompt = args.prompt
            else:
                system_prompt = SUMMARY_PROMPTS[args.summary_style]

            summary_path = output_path_for(output_prefix, ".summary.md")
            summarize_with_opencode(
                transcript_path=transcript_path,
                summary_path=summary_path,
                base_url=base_url,
                api_key=api_key,
                model=llm_model,
                system_prompt=system_prompt,
                timeout=args.llm_timeout,
            )
            print(f"Summary saved to   : {summary_path}")

        elapsed = format_duration(time.monotonic() - t_start)
        print(f"\nDone in {elapsed}!")
        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
