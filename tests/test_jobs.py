"""In-process lifecycle tests for transcriber.JobStore (zero HTTP sockets)."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transcriber import (  # noqa: E402
    AppConfig,
    CancelledError,
    JobRequest,
    JobStore,
    LLMClient,
    PipelineHooks,
    PipelineOptions,
    PipelineResult,
    output_path_for,
)


class TestJobStore(unittest.TestCase):
    def test_submit_transcribe_summarize_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            upload_tmp = td / "upload_tmp"
            upload_tmp.mkdir()
            upload_file = upload_tmp / "input.mp4"
            upload_file.write_bytes(b"fake-video")

            def fake_pipeline(
                media_path: Path,
                output_prefix: Path,
                options: PipelineOptions,
                hooks: PipelineHooks,
                display_name: str | None = None,
            ) -> PipelineResult:
                output_prefix.parent.mkdir(parents=True, exist_ok=True)
                if hooks.on_phase:
                    hooks.on_phase("transcribing", "Transcribing...")
                if hooks.on_progress:
                    hooks.on_progress(50)
                txt = output_path_for(output_prefix, ".txt")
                txt.write_text("Meeting transcript text\n", encoding="utf-8")
                return PipelineResult(transcript_path=txt, transcript_text="Meeting transcript text")

            def fake_transport(*_args) -> dict:
                return {"choices": [{"message": {"content": "## Notes\n- Done"}}]}

            store = JobStore(
                outputs_dir=td / "outputs",
                pipeline_runner=fake_pipeline,
                config_loader=lambda: AppConfig(llm_api_key="sk-test", llm_model="gpt-4o-mini"),
                llm_client_factory=lambda base_url, api_key, extra_headers: LLMClient(
                    base_url, api_key, extra_headers=extra_headers, transport=fake_transport
                ),
            )
            job_id = store.submit(
                JobRequest(
                    filename="recording_2026-11-19_19.03.33.mp4",
                    upload_path=upload_file,
                    upload_tmp_dir=upload_tmp,
                    pipeline_options=PipelineOptions(),
                    summarize=True,
                )
            )
            snap = store.wait(job_id)
            assert snap is not None
            self.assertEqual(snap["status"], "done")
            self.assertEqual(snap["progress"], 100)
            self.assertEqual(snap["transcript_text"], "Meeting transcript text")
            self.assertEqual(snap["summary_text"], "## Notes\n- Done")
            self.assertFalse(upload_tmp.exists(), "Temp upload dir should be cleaned up")

            # Safe file lookup
            txt_path = store.get_file(job_id, "recording_2026-11-19_19.03.33.txt")
            sum_path = store.get_file(job_id, "recording_2026-11-19_19.03.33.summary.md")
            self.assertIsNotNone(txt_path)
            self.assertIsNotNone(sum_path)
            self.assertIsNone(store.get_file(job_id, "../etc/passwd"))
            self.assertEqual(len(store.list_jobs()), 1)

    def test_cancel_and_temp_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            upload_tmp = td / "upload_tmp"
            upload_tmp.mkdir()
            upload_file = upload_tmp / "input.mp4"
            upload_file.write_bytes(b"fake-video")

            started = threading.Event()

            def blocking_pipeline(
                media_path: Path,
                output_prefix: Path,
                options: PipelineOptions,
                hooks: PipelineHooks,
                display_name: str | None = None,
            ) -> PipelineResult:
                started.set()
                while hooks.is_cancelled is None or not hooks.is_cancelled():
                    threading.Event().wait(0.01)
                raise CancelledError("cancelled")

            store = JobStore(outputs_dir=td / "outputs", pipeline_runner=blocking_pipeline)
            job_id = store.submit(
                JobRequest(
                    filename="meeting.mp4",
                    upload_path=upload_file,
                    upload_tmp_dir=upload_tmp,
                    pipeline_options=PipelineOptions(),
                )
            )
            self.assertTrue(started.wait(timeout=2.0))
            self.assertTrue(store.cancel(job_id))
            snap = store.wait(job_id)
            assert snap is not None
            self.assertEqual(snap["status"], "cancelled")
            self.assertFalse(upload_tmp.exists())

    def test_error_sets_failed_status_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            upload_tmp = td / "upload_tmp"
            upload_tmp.mkdir()
            upload_file = upload_tmp / "input.mp4"
            upload_file.write_bytes(b"fake")

            def failing_pipeline(*_args, **_kwargs) -> PipelineResult:
                raise RuntimeError("boom")

            store = JobStore(outputs_dir=td / "outputs", pipeline_runner=failing_pipeline)
            job_id = store.submit(
                JobRequest(
                    filename="bad.mp4",
                    upload_path=upload_file,
                    upload_tmp_dir=upload_tmp,
                    pipeline_options=PipelineOptions(),
                )
            )
            snap = store.wait(job_id)
            assert snap is not None
            self.assertEqual(snap["status"], "error")
            self.assertEqual(snap["error"], "boom")
            self.assertFalse(upload_tmp.exists())


if __name__ == "__main__":
    unittest.main()
