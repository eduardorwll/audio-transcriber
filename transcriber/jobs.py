"""Thread-safe in-process JobStore managing background transcription & summary jobs."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from transcriber.config import AppConfig, load_config
from transcriber.llm import LLMClient, resolve_system_prompt
from transcriber.pipeline import (
    CancelledError,
    PipelineHooks,
    PipelineOptions,
    PipelineResult,
    run_transcription_pipeline,
)
from transcriber.whisper import output_path_for


def sanitize_stem(filename: str) -> str:
    stem = Path(filename).stem or "recording"
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-")
    return cleaned[:80] or "recording"


@dataclass(frozen=True)
class JobRequest:
    filename: str
    upload_path: Path
    upload_tmp_dir: Path
    pipeline_options: PipelineOptions
    summarize: bool = False
    summary_style: str = "meeting"
    llm_base_url: str = ""
    llm_model: str = ""
    custom_prompt: str = ""


@dataclass
class _Job:
    id: str
    filename: str
    created_at: float
    output_dir: Path
    status: str = "queued"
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
    thread: threading.Thread | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def append_log(self, line: str) -> None:
        text = line.rstrip("\r\n")
        if not text:
            return
        with self.lock:
            self.logs.append(text)
            if len(self.logs) > 400:
                self.logs = self.logs[-400:]

    def snapshot(self) -> dict:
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


PipelineRunnerFn = Callable[..., PipelineResult]
ConfigLoaderFn = Callable[[], AppConfig]
LLMFactoryFn = Callable[[str, str | None, dict[str, str]], LLMClient]


class JobStore:
    """Deep module owning job concurrency, cancellation, temp cleanup, and file lookup."""

    def __init__(
        self,
        outputs_dir: Path,
        *,
        pipeline_runner: PipelineRunnerFn = run_transcription_pipeline,
        config_loader: ConfigLoaderFn = load_config,
        llm_client_factory: LLMFactoryFn | None = None,
    ) -> None:
        self.outputs_dir = outputs_dir
        self._pipeline_runner = pipeline_runner
        self._config_loader = config_loader
        self._llm_client_factory = llm_client_factory or (
            lambda base_url, api_key, extra_headers: LLMClient(
                base_url, api_key, extra_headers=extra_headers
            )
        )
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()

    def submit(self, request: JobRequest) -> str:
        job_id = uuid.uuid4().hex[:12]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = self.outputs_dir / f"{sanitize_stem(request.filename)}_{stamp}_{job_id[:4]}"
        job = _Job(
            id=job_id,
            filename=request.filename,
            created_at=time.time(),
            output_dir=output_dir,
        )
        worker = threading.Thread(
            target=self._run_worker,
            args=(job, request),
            daemon=True,
        )
        job.thread = worker
        with self._lock:
            self._jobs[job_id] = job
        worker.start()
        return job_id

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
        return job.snapshot() if job is not None else None

    def list_jobs(self) -> list[dict]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [job.snapshot() for job in ordered]

    def get_file(self, job_id: str, filename: str) -> Path | None:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return None
        with job.lock:
            for file_path in job.files.values():
                if file_path.name == filename and file_path.is_file():
                    return file_path
        return None

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return False
        with job.lock:
            job.cancelled = True
            job.status = "cancelled"
            job.phase_label = "Cancelled"
            job.finished_at = time.time()
            proc = job.active_proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
        job.append_log("Job cancelled by user.")
        return True

    def wait(self, job_id: str, timeout: float = 10.0) -> dict | None:
        """Wait for a job's background worker to finish and return its snapshot."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return None
        if job.thread is not None:
            job.thread.join(timeout=timeout)
        return job.snapshot()

    def _run_worker(self, job: _Job, req: JobRequest) -> None:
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

            hooks = PipelineHooks(
                on_phase=on_phase,
                on_progress=on_progress,
                on_log=job.append_log,
                on_transcript_line=job.append_log,
                register_proc=register_proc,
                is_cancelled=is_cancelled,
            )

            result = self._pipeline_runner(
                media_path=req.upload_path,
                output_prefix=output_prefix,
                options=req.pipeline_options,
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

            if req.summarize:
                with job.lock:
                    if job.cancelled:
                        return
                    job.status = "summarizing"
                    job.phase_label = "Summarizing with LLM..."

                config = self._config_loader()
                base_url = req.llm_base_url.strip() or config.llm_base_url
                api_key = config.resolve_llm_api_key(base_url)
                llm_model = req.llm_model.strip() or config.llm_model
                system_prompt = resolve_system_prompt(
                    style=req.summary_style,
                    custom_prompt=req.custom_prompt,
                )

                job.append_log(f"Sending transcript to LLM model '{llm_model}' ({base_url})...")
                summary_path = output_path_for(output_prefix, ".summary.md")
                client = self._llm_client_factory(base_url, api_key, config.llm_extra_headers)
                summary_text = client.summarize_file(
                    transcript_path=result.transcript_path,
                    summary_path=summary_path,
                    model=llm_model,
                    system_prompt=system_prompt,
                )
                with job.lock:
                    job.summary_text = summary_text
                    job.files["summary"] = summary_path
                job.append_log(f"Summary saved to {summary_path.name}")

            with job.lock:
                if not job.cancelled:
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
            shutil.rmtree(req.upload_tmp_dir, ignore_errors=True)
