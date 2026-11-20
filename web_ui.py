#!/usr/bin/env python3
"""Local drag-and-drop Web UI for audio-transcriber (whisper.cpp GPU + OpenCode Go).

Zero third-party Python dependencies (Python stdlib ThreadingHTTPServer).
Streams large audio/video uploads (e.g., multi-GB .mp4 files) directly to disk in 1 MiB chunks
and cleans up temporary uploaded media automatically after each job finishes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import transcribe
from transcriber import (
    CancelledError,
    DEFAULT_CACHE_DIR,
    PipelineHooks,
    PipelineOptions,
    output_path_for,
    run_transcription_pipeline,
)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
OUTPUTS_DIR = APP_DIR / "outputs"


def sanitize_stem(filename: str) -> str:
    stem = Path(filename).stem or "recording"
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-")
    return cleaned[:80] or "recording"


@dataclass
class Job:
    id: str
    filename: str
    created_at: float
    output_dir: Path
    status: str = "queued"  # queued, extracting, downloading_model, transcribing, summarizing, done, error, cancelled
    phase_label: str = "Queued"
    progress: int = 0
    logs: list[str] = field(default_factory=list)
    files: dict[str, Path] = field(default_factory=dict)
    transcript_text: str = ""
    summary_text: str = ""
    error: str | None = None
    finished_at: float | None = None
    cancelled: bool = False
    active_proc: subprocess.Popen[str] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def append_log(self, line: str) -> None:
        text = line.rstrip("\r\n")
        if not text:
            return
        with self.lock:
            self.logs.append(text)
            if len(self.logs) > 400:
                self.logs = self.logs[-400:]

    def to_dict(self) -> dict:
        with self.lock:
            elapsed = (self.finished_at or time.time()) - self.created_at
            return {
                "id": self.id,
                "filename": self.filename,
                "status": self.status,
                "phase_label": self.phase_label,
                "progress": self.progress,
                "elapsed_seconds": round(elapsed, 1),
                "logs": self.logs[-150:],
                "files": [
                    {
                        "kind": kind,
                        "name": path.name,
                        "size": path.stat().st_size if path.is_file() else 0,
                        "url": f"/api/jobs/{self.id}/files/{urllib.parse.quote(path.name)}",
                    }
                    for kind, path in self.files.items()
                    if path.is_file()
                ],
                "transcript_text": self.transcript_text,
                "summary_text": self.summary_text,
                "error": self.error,
                "output_dir": str(self.output_dir),
            }


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()


def run_job_worker(job: Job, upload_path: Path, upload_tmp_dir: Path, opts: dict) -> None:
    """Execute transcription pipeline -> optional OpenCode Go summary in background."""
    try:
        output_prefix = job.output_dir / sanitize_stem(job.filename)

        def on_phase(status: str, label: str) -> None:
            with job.lock:
                job.status = status
                job.phase_label = label
                if status == "transcribing":
                    job.progress = 0

        def on_progress(pct: int) -> None:
            with job.lock:
                job.progress = pct
                job.phase_label = f"Transcribing with whisper.cpp ({pct}%)..."

        def register_proc(proc: subprocess.Popen[str] | None) -> None:
            with job.lock:
                job.active_proc = proc

        def is_cancelled() -> bool:
            with job.lock:
                return job.cancelled

        options = PipelineOptions(
            model=opts["model"],
            language=opts["language"],
            threads=int(opts["threads"]),
            audio_track=int(opts.get("audio_track", 0)),
            mix_tracks=bool(opts.get("mix_tracks")),
            keep_audio=bool(opts.get("keep_audio")),
            srt=bool(opts.get("srt")),
            timestamps=bool(opts.get("timestamps")),
            no_gpu=bool(opts.get("no_gpu")),
            cache_dir=DEFAULT_CACHE_DIR,
        )
        hooks = PipelineHooks(
            on_phase=on_phase,
            on_progress=on_progress,
            on_log=job.append_log,
            on_transcript_line=job.append_log,
            register_proc=register_proc,
            is_cancelled=is_cancelled,
        )

        result = run_transcription_pipeline(
            media_path=upload_path,
            output_prefix=output_prefix,
            options=options,
            hooks=hooks,
            display_name=job.filename,
        )

        with job.lock:
            job.progress = 100
            job.transcript_text = result.transcript_text
            job.files["transcript"] = result.transcript_path
            if result.kept_audio_path is not None:
                job.files["audio"] = result.kept_audio_path
            if result.srt_path is not None:
                job.files["srt"] = result.srt_path
            if result.timestamps_path is not None:
                job.files["timestamps"] = result.timestamps_path

        # Optional OpenCode Go summarization
        if opts.get("summarize"):
            with job.lock:
                if job.cancelled:
                    return
                job.status = "summarizing"
                job.phase_label = "Summarizing with OpenCode Go..."

            api_key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
            if not api_key or api_key == "your_opencode_go_api_key_here":
                raise RuntimeError(
                    "OPENCODE_GO_API_KEY is not configured in .env. "
                    "Transcript was saved, but summarization could not run."
                )
            base_url = os.environ.get(
                "OPENCODE_GO_BASE_URL", transcribe.DEFAULT_OPENCODE_BASE_URL
            ).strip()
            llm_model = (
                (opts.get("llm_model") or "").strip()
                or os.environ.get("OPENCODE_GO_MODEL", transcribe.DEFAULT_OPENCODE_MODEL).strip()
            )
            custom_prompt = (opts.get("custom_prompt") or "").strip()
            style = opts.get("summary_style", "meeting")
            system_prompt = custom_prompt or transcribe.SUMMARY_PROMPTS.get(
                style, transcribe.SUMMARY_PROMPTS["meeting"]
            )

            job.append_log(f"Sending transcript to OpenCode Go model '{llm_model}'...")
            summary_path = output_path_for(output_prefix, ".summary.md")
            transcribe.summarize_with_opencode(
                transcript_path=result.transcript_path,
                summary_path=summary_path,
                base_url=base_url,
                api_key=api_key,
                model=llm_model,
                system_prompt=system_prompt,
            )
            summary_text = summary_path.read_text(encoding="utf-8").strip()
            with job.lock:
                job.summary_text = summary_text
                job.files["summary"] = summary_path
            job.append_log(f"Summary saved to {summary_path.name}")

        with job.lock:
            job.status = "done"
            job.phase_label = "Completed"
            job.finished_at = time.time()

    except CancelledError:
        return
    except Exception as exc:
        with job.lock:
            if not job.cancelled:
                job.status = "error"
                job.phase_label = "Failed"
                job.error = str(exc)
                job.finished_at = time.time()
        job.append_log(f"ERROR: {exc}")
    finally:
        # Always delete the temporary uploaded audio/video file
        shutil.rmtree(upload_tmp_dir, ignore_errors=True)


class TranscriberHandler(BaseHTTPRequestHandler):
    server_version = "AudioTranscriberUI/1.0"

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        # Keep console output concise (suppress noisy polling GET logs)
        if args and isinstance(args[0], str) and args[0].startswith("GET /api/jobs"):
            return
        super().log_message(format, *args)

    def send_json(self, data: dict | list, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in {"/", "/index.html"}:
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "static/index.html not found")
                return
            content = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if path == "/api/config":
            api_key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
            has_key = bool(api_key and api_key != "your_opencode_go_api_key_here")
            self.send_json(
                {
                    "has_whisper_cli": bool(shutil.which("whisper-cli")),
                    "has_ffmpeg": bool(shutil.which("ffmpeg")),
                    "has_opencode_key": has_key,
                    "default_whisper_model": os.environ.get("WHISPER_MODEL", "large-v3-turbo"),
                    "default_language": os.environ.get("WHISPER_LANGUAGE", "auto"),
                    "default_threads": int(os.environ.get("WHISPER_THREADS", "6")),
                    "default_llm_model": os.environ.get(
                        "OPENCODE_GO_MODEL", transcribe.DEFAULT_OPENCODE_MODEL
                    ),
                    "whisper_models": list(transcribe.AVAILABLE_WHISPER_MODELS.keys()),
                    "summary_styles": list(transcribe.SUMMARY_PROMPTS.keys()),
                }
            )
            return

        if path == "/api/llm-models":
            raw_key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
            api_key = raw_key if (raw_key and raw_key != "your_opencode_go_api_key_here") else None
            base_url = os.environ.get(
                "OPENCODE_GO_BASE_URL", transcribe.DEFAULT_OPENCODE_BASE_URL
            ).strip()
            try:
                resp = transcribe.opencode_request(base_url, api_key, "/models", timeout=30)
                models = [m.get("id") for m in resp.get("data", []) if m.get("id")]
                self.send_json({"models": models})
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
            return

        if path == "/api/jobs":
            with JOBS_LOCK:
                jobs_list = [
                    j.to_dict()
                    for j in sorted(JOBS.values(), key=lambda x: x.created_at, reverse=True)
                ]
            self.send_json({"jobs": jobs_list})
            return

        # GET /api/jobs/<job_id>/files/<filename>
        parts = [p for p in path.split("/") if p]
        if len(parts) == 5 and parts[0] == "api" and parts[1] == "jobs" and parts[3] == "files":
            job_id = parts[2]
            req_name = urllib.parse.unquote(parts[4])
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                self.send_error(HTTPStatus.NOT_FOUND, "Job not found")
                return
            target: Path | None = None
            with job.lock:
                for file_path in job.files.values():
                    if file_path.name == req_name and file_path.is_file():
                        target = file_path
                        break
            if target is None:
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            ctype = "application/octet-stream"
            if target.suffix == ".txt":
                ctype = "text/plain; charset=utf-8"
            elif target.suffix == ".md":
                ctype = "text/markdown; charset=utf-8"
            elif target.suffix == ".srt":
                ctype = "application/x-subrip; charset=utf-8"
            elif target.suffix == ".wav":
                ctype = "audio/wav"

            file_size = target.stat().st_size
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
            self.end_headers()
            with target.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile, length=1024 * 1024)
            return

        # GET /api/jobs/<job_id>
        if len(parts) == 3 and parts[0] == "api" and parts[1] == "jobs":
            job_id = parts[2]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                self.send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self.send_json(job.to_dict())
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        parts = [p for p in path.split("/") if p]

        # POST /api/jobs/<job_id>/cancel
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "jobs" and parts[3] == "cancel":
            job_id = parts[2]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                self.send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                return
            with job.lock:
                job.cancelled = True
                job.status = "cancelled"
                job.phase_label = "Cancelled"
                job.finished_at = time.time()
                proc = job.active_proc
            if proc is not None and proc.poll() is None:
                proc.terminate()
            job.append_log("Job cancelled by user.")
            self.send_json({"ok": True})
            return

        # POST /api/jobs?<query_options>  (raw binary audio/video stream in request body)
        if path == "/api/jobs":
            qs = urllib.parse.parse_qs(parsed.query)

            def qstr(name: str, default: str = "") -> str:
                return qs.get(name, [default])[0]

            def qbool(name: str) -> bool:
                return qstr(name, "0").lower() in {"1", "true", "yes", "on"}

            content_length_raw = self.headers.get("Content-Length")
            if not content_length_raw:
                self.send_json(
                    {"error": "Missing Content-Length header"}, status=HTTPStatus.LENGTH_REQUIRED
                )
                return
            try:
                content_length = int(content_length_raw)
            except ValueError:
                self.send_json(
                    {"error": "Invalid Content-Length"}, status=HTTPStatus.BAD_REQUEST
                )
                return
            if content_length <= 0:
                self.send_json({"error": "Uploaded file is empty"}, status=HTTPStatus.BAD_REQUEST)
                return

            filename = Path(qstr("filename", "recording.mp4")).name
            ext = Path(filename).suffix.lower() or ".bin"
            job_id = uuid.uuid4().hex[:12]
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = OUTPUTS_DIR / f"{sanitize_stem(filename)}_{stamp}"
            upload_tmp_dir = Path(tempfile.mkdtemp(prefix=f"audio_ui_{job_id}_"))
            upload_path = upload_tmp_dir / f"input{ext}"

            # Stream file body directly to disk in 1 MiB chunks (low RAM even for multi-GB .mp4)
            remaining = content_length
            try:
                with upload_path.open("wb") as out_f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        out_f.write(chunk)
                        remaining -= len(chunk)
            except Exception as exc:
                shutil.rmtree(upload_tmp_dir, ignore_errors=True)
                self.send_json(
                    {"error": f"Upload interrupted: {exc}"}, status=HTTPStatus.BAD_REQUEST
                )
                return

            opts = {
                "model": qstr("model", os.environ.get("WHISPER_MODEL", "large-v3-turbo")),
                "language": qstr("language", os.environ.get("WHISPER_LANGUAGE", "auto")) or "auto",
                "threads": max(1, int(qstr("threads", os.environ.get("WHISPER_THREADS", "6")))),
                "audio_track": max(0, int(qstr("audio_track", "0"))),
                "mix_tracks": qbool("mix_tracks"),
                "keep_audio": qbool("keep_audio"),
                "srt": qbool("srt"),
                "timestamps": qbool("timestamps"),
                "no_gpu": qbool("no_gpu"),
                "summarize": qbool("summarize"),
                "summary_style": qstr("summary_style", "meeting"),
                "llm_model": qstr("llm_model", ""),
                "custom_prompt": qstr("custom_prompt", ""),
            }

            job = Job(
                id=job_id,
                filename=filename,
                created_at=time.time(),
                output_dir=output_dir,
            )
            with JOBS_LOCK:
                JOBS[job_id] = job

            worker = threading.Thread(
                target=run_job_worker,
                args=(job, upload_path, upload_tmp_dir, opts),
                daemon=True,
            )
            worker.start()

            self.send_json({"job_id": job_id}, status=HTTPStatus.ACCEPTED)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


def main() -> int:
    transcribe.load_dotenv([Path.cwd() / ".env", APP_DIR / ".env"])

    parser = argparse.ArgumentParser(
        description="Launch the local drag-and-drop Web UI for audio-transcriber."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host. Default: 127.0.0.1")
    parser.add_argument("--port", type=int, default=8765, help="Bind port. Default: 8765")
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the UI in your default web browser.",
    )
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    server = ThreadingHTTPServer((args.host, args.port), TranscriberHandler)
    print(f"audio-transcriber Web UI running at {url}")
    print("Press Ctrl+C to stop.")

    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Web UI...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
