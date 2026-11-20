"""Tests for the deep transcriber pipeline interface (no HTTP sockets or CLI parsing)."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transcriber import (  # noqa: E402
    CancelledError,
    PipelineHooks,
    PipelineOptions,
    extract_audio_to_wav,
    output_path_for,
    probe_audio_streams,
    run_transcription_pipeline,
)


def _make_mp4(dest: Path, *, audio_tracks: int = 1) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:d=1",
    ]
    for i in range(audio_tracks):
        freq = 440 * (i + 1)
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency={freq}:duration=1"])

    cmd.extend(["-map", "0:v"])
    for i in range(audio_tracks):
        cmd.extend(["-map", f"{i + 1}:a"])

    cmd.extend(["-c:v", "mpeg4"])
    if audio_tracks == 0:
        cmd.append("-an")
    else:
        cmd.extend(["-c:a", "aac"])
    cmd.append(str(dest))
    subprocess.run(cmd, check=True)


def _make_stub_whisper_cli(bin_dir: Path) -> Path:
    stub = bin_dir / "whisper-cli"
    stub.write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path

args = sys.argv[1:]
of_prefix = Path(args[args.index("-of") + 1])
want_srt = "-osrt" in args

print("whisper_print_progress_callback: progress =  50%", file=sys.stderr, flush=True)
print("[00:00:00.000 --> 00:00:01.000]   Hello from stub whisper", flush=True)
print("whisper_print_progress_callback: progress = 100%", file=sys.stderr, flush=True)

Path(f"{of_prefix}.txt").write_text("Hello from stub whisper\\n", encoding="utf-8")
if want_srt:
    Path(f"{of_prefix}.srt").write_text(
        "1\\n00:00:00,000 --> 00:00:01,000\\nHello from stub whisper\\n\\n",
        encoding="utf-8",
    )
""",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return stub


class TestPipeline(unittest.TestCase):
    def test_output_path_for_preserves_dots_in_stem(self) -> None:
        prefix = Path("/tmp/out/recording_2026-11-19_19.03.33")
        self.assertEqual(
            output_path_for(prefix, ".txt"),
            Path("/tmp/out/recording_2026-11-19_19.03.33.txt"),
        )
        self.assertEqual(
            output_path_for(prefix, ".srt"),
            Path("/tmp/out/recording_2026-11-19_19.03.33.srt"),
        )
        self.assertEqual(
            output_path_for(prefix, ".wav"),
            Path("/tmp/out/recording_2026-11-19_19.03.33.wav"),
        )
        self.assertEqual(
            output_path_for(prefix, ".timestamps.txt"),
            Path("/tmp/out/recording_2026-11-19_19.03.33.timestamps.txt"),
        )

    def test_extract_audio_from_mp4_single_multi_and_silent(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)

            mp4_1 = td / "single.mp4"
            _make_mp4(mp4_1, audio_tracks=1)
            self.assertEqual(len(probe_audio_streams(mp4_1)), 1)
            wav_1 = td / "single.wav"
            extract_audio_to_wav(mp4_1, wav_1)
            self.assertTrue(wav_1.is_file() and wav_1.stat().st_size > 1000)

            mp4_2 = td / "multi.mp4"
            _make_mp4(mp4_2, audio_tracks=2)
            self.assertEqual(len(probe_audio_streams(mp4_2)), 2)
            wav_2 = td / "mixed.wav"
            extract_audio_to_wav(mp4_2, wav_2, mix_tracks=True)
            self.assertTrue(wav_2.is_file() and wav_2.stat().st_size > 1000)

            with self.assertRaises(RuntimeError):
                extract_audio_to_wav(mp4_2, td / "bad_track.wav", audio_track=5)

            mp4_silent = td / "silent.mp4"
            _make_mp4(mp4_silent, audio_tracks=0)
            with self.assertRaisesRegex(RuntimeError, "No audio stream"):
                extract_audio_to_wav(mp4_silent, td / "silent.wav")

    def test_run_transcription_pipeline_end_to_end_with_dotted_name(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            bin_dir = td / "bin"
            bin_dir.mkdir()
            _make_stub_whisper_cli(bin_dir)

            dummy_model = td / "ggml-dummy.bin"
            dummy_model.write_bytes(b"fake-ggml")

            media = td / "recording_2026-11-19_19.03.33.mp4"
            _make_mp4(media, audio_tracks=1)

            output_prefix = td / "out" / "recording_2026-11-19_19.03.33"
            phases: list[str] = []
            progresses: list[int] = []
            ts_lines: list[str] = []

            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{bin_dir}:{old_path}"
            try:
                result = run_transcription_pipeline(
                    media_path=media,
                    output_prefix=output_prefix,
                    options=PipelineOptions(
                        model=str(dummy_model),
                        language="pt",
                        keep_audio=True,
                        srt=True,
                        timestamps=True,
                    ),
                    hooks=PipelineHooks(
                        on_phase=lambda status, _label: phases.append(status),
                        on_progress=progresses.append,
                        on_transcript_line=ts_lines.append,
                    ),
                )
            finally:
                os.environ["PATH"] = old_path

            self.assertEqual(phases, ["downloading_model", "extracting", "transcribing"])
            self.assertEqual(progresses, [50, 100])
            self.assertEqual(len(ts_lines), 1)
            self.assertEqual(result.transcript_text, "Hello from stub whisper")
            self.assertEqual(
                result.transcript_path.name, "recording_2026-11-19_19.03.33.txt"
            )
            self.assertIsNotNone(result.srt_path)
            self.assertIsNotNone(result.timestamps_path)
            self.assertIsNotNone(result.kept_audio_path)
            assert result.srt_path and result.timestamps_path and result.kept_audio_path
            self.assertTrue(result.srt_path.is_file())
            self.assertTrue(result.timestamps_path.is_file())
            self.assertTrue(result.kept_audio_path.is_file())

    def test_run_transcription_pipeline_respects_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            bin_dir = td / "bin"
            bin_dir.mkdir()
            _make_stub_whisper_cli(bin_dir)

            media = td / "clip.mp4"
            _make_mp4(media, audio_tracks=1)

            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{bin_dir}:{old_path}"
            try:
                with self.assertRaises(CancelledError):
                    run_transcription_pipeline(
                        media_path=media,
                        output_prefix=td / "out" / "clip",
                        options=PipelineOptions(model="tiny"),
                        hooks=PipelineHooks(is_cancelled=lambda: True),
                    )
            finally:
                os.environ["PATH"] = old_path


if __name__ == "__main__":
    unittest.main()
