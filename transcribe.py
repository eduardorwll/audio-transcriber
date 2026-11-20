#!/usr/bin/env python3
"""Transcribe long audio/video files locally on GPU with whisper.cpp and optionally
summarize or clean up the transcript using any OpenAI-compatible LLM endpoint.

Zero third-party Python dependencies (Python stdlib + system `whisper-cli` & `ffmpeg`).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from transcriber import (
    AVAILABLE_WHISPER_MODELS,
    DEFAULT_CACHE_DIR,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    LLMClient,
    PipelineHooks,
    PipelineOptions,
    SUMMARY_PROMPTS,
    load_config,
    output_path_for,
    resolve_system_prompt,
    run_transcription_pipeline,
)


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def resolve_output_prefix(output_arg: Path | None, fallback_input: Path) -> Path:
    if output_arg is None:
        return fallback_input.with_suffix("")
    resolved = output_arg.expanduser().resolve()
    if resolved.suffix.lower() in {".txt", ".srt", ".vtt", ".json", ".md"}:
        return resolved.with_suffix("")
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local GPU audio/video transcription (whisper.cpp) + OpenAI-compatible LLM summarization."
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

    # LLM post-processing options (any OpenAI-compatible endpoint)
    llm_group = parser.add_argument_group("LLM post-processing (any OpenAI-compatible endpoint)")
    llm_group.add_argument(
        "--summarize",
        action="store_true",
        help="Send the transcript to your configured LLM endpoint and save a summary (.summary.md).",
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
        help="Prompt preset ('meeting', 'clean', 'bullets'). Default: meeting.",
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
        "--llm-base-url",
        default=None,
        help=f"OpenAI-compatible base URL. Default: $LLM_BASE_URL or {DEFAULT_LLM_BASE_URL}.",
    )
    llm_group.add_argument(
        "--llm-model",
        default=None,
        help=f"LLM model ID. Default: $LLM_MODEL or {DEFAULT_LLM_MODEL}.",
    )
    llm_group.add_argument(
        "--list-llm-models",
        action="store_true",
        help="Query GET /models on the configured LLM endpoint and exit.",
    )
    llm_group.add_argument(
        "--llm-timeout",
        type=int,
        default=300,
        help="HTTP timeout in seconds for LLM API calls. Default: 300.",
    )
    return parser.parse_args()


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    config = load_config([Path.cwd() / ".env", script_dir / ".env"])
    args = parse_args()

    try:
        if args.list_llm_models:
            base_url = (args.llm_base_url or config.llm_base_url).strip()
            client = LLMClient(
                base_url,
                config.llm_api_key,
                timeout=args.llm_timeout,
                extra_headers=config.llm_extra_headers,
            )
            models = client.list_models()
            if not models:
                print(f"No models returned from {base_url.rstrip('/')}/models.")
                return 0
            print(f"Available models at {base_url.rstrip('/')}/models:")
            for model_id in models:
                print(f"  - {model_id}")
            return 0

        t_start = time.monotonic()

        if args.from_transcript:
            transcript_path = args.from_transcript.expanduser().resolve()
            if not transcript_path.is_file():
                print(f"Error: transcript file not found: {transcript_path}", file=sys.stderr)
                return 1
            output_prefix = resolve_output_prefix(args.output, transcript_path)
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

            output_prefix = resolve_output_prefix(args.output, audio_path)
            options = PipelineOptions(
                model=args.model or config.whisper_model,
                language=args.language or config.whisper_language,
                threads=args.threads or config.whisper_threads,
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
            base_url = (args.llm_base_url or config.llm_base_url).strip()
            api_key = config.resolve_llm_api_key(base_url)
            llm_model = args.llm_model or config.llm_model
            system_prompt = resolve_system_prompt(
                style=args.summary_style,
                custom_prompt=args.prompt,
                prompt_file=args.prompt_file,
            )
            summary_path = output_path_for(output_prefix, ".summary.md")
            char_count = len(transcript_path.read_text(encoding="utf-8").strip())
            print(f"\nSending transcript ({char_count:,} chars) to LLM model '{llm_model}' ({base_url})...")
            client = LLMClient(
                base_url,
                api_key,
                timeout=args.llm_timeout,
                extra_headers=config.llm_extra_headers,
            )
            client.summarize_file(
                transcript_path=transcript_path,
                summary_path=summary_path,
                model=llm_model,
                system_prompt=system_prompt,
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
