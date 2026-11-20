#!/usr/bin/env python3
"""Thin local HTTP adapter for the drag-and-drop Web UI.

Streams large audio/video uploads directly to disk in 1 MiB chunks and delegates
all job concurrency, cancellation, and pipeline execution to transcriber.JobStore.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from transcriber import (
    AVAILABLE_WHISPER_MODELS,
    DEFAULT_CACHE_DIR,
    JobRequest,
    JobStore,
    LLMClient,
    PipelineOptions,
    SUMMARY_PROMPTS,
    load_config,
)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
OUTPUTS_DIR = APP_DIR / "outputs"

DOWNLOAD_CONTENT_TYPES = {
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".srt": "application/x-subrip; charset=utf-8",
    ".wav": "audio/wav",
}

STATIC_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class TranscriberServer(ThreadingHTTPServer):
    """HTTP server holding a scoped JobStore instance (no module-level mutable globals)."""

    def __init__(self, server_address: tuple[str, int], job_store: JobStore) -> None:
        self.job_store = job_store
        super().__init__(server_address, TranscriberHandler)


class TranscriberHandler(BaseHTTPRequestHandler):
    server_version = "AudioTranscriberUI/1.0"
    server: TranscriberServer

    def log_message(self, format: str, *args) -> None:  # noqa: A003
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

    def _serve_download(self, target: Path) -> None:
        ctype = DOWNLOAD_CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(target.stat().st_size))
        self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
        self.end_headers()
        with target.open("rb") as fh:
            shutil.copyfileobj(fh, self.wfile, length=1024 * 1024)

    def _serve_static(self, rel_path: str) -> None:
        static_root = STATIC_DIR.resolve()
        candidate = (static_root / rel_path.lstrip("/")).resolve()
        if not candidate.is_relative_to(static_root) or not candidate.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Static asset not found")
            return
        ctype = STATIC_CONTENT_TYPES.get(candidate.suffix.lower(), "application/octet-stream")
        content = candidate.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in {"/", "/index.html"}:
            self._serve_static("index.html")
            return

        if path.startswith("/static/"):
            self._serve_static(urllib.parse.unquote(path[len("/static/"):]))
            return

        if path == "/api/config":
            config = load_config()
            self.send_json(
                {
                    "has_whisper_cli": bool(shutil.which("whisper-cli")),
                    "has_ffmpeg": bool(shutil.which("ffmpeg")),
                    "has_llm_key": config.has_llm_api_key,
                    "is_local_llm": config.is_local_llm,
                    "llm_ready": config.llm_ready,
                    "default_whisper_model": config.whisper_model,
                    "default_language": config.whisper_language,
                    "default_threads": config.whisper_threads,
                    "default_llm_base_url": config.llm_base_url,
                    "default_llm_model": config.llm_model,
                    "whisper_models": list(AVAILABLE_WHISPER_MODELS.keys()),
                    "summary_styles": list(SUMMARY_PROMPTS.keys()),
                }
            )
            return

        if path == "/api/llm-models":
            config = load_config()
            qs = urllib.parse.parse_qs(parsed.query)
            base_url = (qs.get("base_url", [""])[0] or config.llm_base_url).strip()
            try:
                models = LLMClient(
                    base_url,
                    config.llm_api_key,
                    timeout=30,
                    extra_headers=config.llm_extra_headers,
                ).list_models()
                self.send_json({"models": models})
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
            return

        if path == "/api/jobs":
            self.send_json({"jobs": self.server.job_store.list_jobs()})
            return

        parts = [p for p in path.split("/") if p]
        if len(parts) == 5 and parts[0] == "api" and parts[1] == "jobs" and parts[3] == "files":
            target = self.server.job_store.get_file(parts[2], urllib.parse.unquote(parts[4]))
            if target is None:
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            self._serve_download(target)
            return

        if len(parts) == 3 and parts[0] == "api" and parts[1] == "jobs":
            snapshot = self.server.job_store.get(parts[2])
            if snapshot is None:
                self.send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self.send_json(snapshot)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]

        if len(parts) == 4 and parts[0] == "api" and parts[1] == "jobs" and parts[3] == "cancel":
            if not self.server.job_store.cancel(parts[2]):
                self.send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self.send_json({"ok": True})
            return

        if parsed.path == "/api/jobs":
            self._handle_upload(parsed.query)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def _handle_upload(self, raw_query: str) -> None:
        qs = urllib.parse.parse_qs(raw_query)

        def qstr(name: str, default: str = "") -> str:
            return qs.get(name, [default])[0]

        def qbool(name: str) -> bool:
            return qstr(name, "0").lower() in {"1", "true", "yes", "on"}

        content_length_raw = self.headers.get("Content-Length")
        if not content_length_raw:
            self.send_json({"error": "Missing Content-Length header"}, status=HTTPStatus.LENGTH_REQUIRED)
            return
        try:
            content_length = int(content_length_raw)
        except ValueError:
            self.send_json({"error": "Invalid Content-Length"}, status=HTTPStatus.BAD_REQUEST)
            return
        if content_length <= 0:
            self.send_json({"error": "Uploaded file is empty"}, status=HTTPStatus.BAD_REQUEST)
            return

        filename = Path(qstr("filename", "recording.mp4")).name
        ext = Path(filename).suffix.lower() or ".bin"
        upload_tmp_dir = Path(tempfile.mkdtemp(prefix="audio_ui_"))
        upload_path = upload_tmp_dir / f"input{ext}"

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
            self.send_json({"error": f"Upload interrupted: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        config = load_config()
        pipeline_options = PipelineOptions(
            model=qstr("model", config.whisper_model),
            language=qstr("language", config.whisper_language) or "auto",
            threads=max(1, int(qstr("threads", str(config.whisper_threads)))),
            audio_track=max(0, int(qstr("audio_track", "0"))),
            mix_tracks=qbool("mix_tracks"),
            keep_audio=qbool("keep_audio"),
            srt=qbool("srt"),
            timestamps=qbool("timestamps"),
            no_gpu=qbool("no_gpu"),
            cache_dir=DEFAULT_CACHE_DIR,
        )
        req = JobRequest(
            filename=filename,
            upload_path=upload_path,
            upload_tmp_dir=upload_tmp_dir,
            pipeline_options=pipeline_options,
            summarize=qbool("summarize"),
            summary_style=qstr("summary_style", "meeting"),
            llm_base_url=qstr("llm_base_url", ""),
            llm_model=qstr("llm_model", ""),
            custom_prompt=qstr("custom_prompt", ""),
        )
        job_id = self.server.job_store.submit(req)
        self.send_json({"job_id": job_id}, status=HTTPStatus.ACCEPTED)


def main() -> int:
    load_config([Path.cwd() / ".env", APP_DIR / ".env"])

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
    server = TranscriberServer((args.host, args.port), JobStore(OUTPUTS_DIR))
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
