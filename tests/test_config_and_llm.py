"""Offline tests for transcriber.config and transcriber.llm via the transport seam."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transcriber import (  # noqa: E402
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    LLMClient,
    SUMMARY_PROMPTS,
    USER_AGENT,
    load_config,
    load_dotenv,
    resolve_system_prompt,
)


class TestConfig(unittest.TestCase):
    def test_defaults_and_placeholder_key_rejected(self) -> None:
        cfg = load_config(env={"OPENCODE_GO_API_KEY": "your_opencode_go_api_key_here"})
        self.assertFalse(cfg.has_llm_api_key)
        self.assertIsNone(cfg.llm_api_key)
        self.assertEqual(cfg.llm_base_url, DEFAULT_LLM_BASE_URL)
        self.assertEqual(cfg.llm_model, DEFAULT_LLM_MODEL)
        self.assertEqual(cfg.whisper_threads, 6)
        with self.assertRaisesRegex(RuntimeError, "OPENCODE_GO_API_KEY"):
            cfg.require_llm_api_key()

    def test_valid_env_overrides(self) -> None:
        cfg = load_config(
            env={
                "OPENCODE_GO_API_KEY": "oc_sk_real_key",
                "OPENCODE_GO_BASE_URL": "https://example.test/v1",
                "OPENCODE_GO_MODEL": "glm-5.3",
                "WHISPER_MODEL": "medium",
                "WHISPER_LANGUAGE": "pt",
                "WHISPER_THREADS": "12",
            }
        )
        self.assertTrue(cfg.has_llm_api_key)
        self.assertEqual(cfg.require_llm_api_key(), "oc_sk_real_key")
        self.assertEqual(cfg.llm_base_url, "https://example.test/v1")
        self.assertEqual(cfg.llm_model, "glm-5.3")
        self.assertEqual(cfg.whisper_model, "medium")
        self.assertEqual(cfg.whisper_language, "pt")
        self.assertEqual(cfg.whisper_threads, 12)

    def test_invalid_threads_falls_back_to_default(self) -> None:
        cfg = load_config(env={"WHISPER_THREADS": "not-a-number"})
        self.assertEqual(cfg.whisper_threads, 6)
        cfg_neg = load_config(env={"WHISPER_THREADS": "-3"})
        self.assertEqual(cfg_neg.whisper_threads, 6)

    def test_load_dotenv_strips_quotes_and_preserves_existing_env(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            env_file = Path(d) / ".env"
            env_file.write_text(
                '# comment\nTEST_TRANSCRIBER_A="quoted value"\nTEST_TRANSCRIBER_B=from_file\n',
                encoding="utf-8",
            )
            os.environ["TEST_TRANSCRIBER_B"] = "already_set"
            try:
                load_dotenv([env_file])
                self.assertEqual(os.environ.get("TEST_TRANSCRIBER_A"), "quoted value")
                self.assertEqual(os.environ.get("TEST_TRANSCRIBER_B"), "already_set")
            finally:
                os.environ.pop("TEST_TRANSCRIBER_A", None)
                os.environ.pop("TEST_TRANSCRIBER_B", None)


class TestLLMClient(unittest.TestCase):
    def test_resolve_system_prompt_priority(self) -> None:
        self.assertEqual(resolve_system_prompt(style="bullets"), SUMMARY_PROMPTS["bullets"])
        self.assertEqual(
            resolve_system_prompt(style="bullets", custom_prompt="  Custom instructions  "),
            "Custom instructions",
        )
        with tempfile.TemporaryDirectory() as d:
            pf = Path(d) / "prompt.txt"
            pf.write_text("From file prompt", encoding="utf-8")
            self.assertEqual(
                resolve_system_prompt(style="meeting", custom_prompt="Ignored", prompt_file=pf),
                "From file prompt",
            )

    def test_list_models_and_headers(self) -> None:
        captured: list[tuple[str, dict[str, str], dict | None, int]] = []

        def fake_transport(url: str, headers: dict[str, str], payload: dict | None, timeout: int) -> dict:
            captured.append((url, headers, payload, timeout))
            return {"data": [{"id": "kimi-k3"}, {"id": "glm-5.3"}]}

        client = LLMClient(
            "https://opencode.ai/inference/go/openai/v1/",
            api_key=None,
            timeout=120,
            transport=fake_transport,
        )
        models = client.list_models()
        self.assertEqual(models, ["kimi-k3", "glm-5.3"])
        url, headers, payload, timeout = captured[0]
        self.assertEqual(url, "https://opencode.ai/inference/go/openai/v1/models")
        self.assertIsNone(payload)
        self.assertEqual(timeout, 30)
        self.assertEqual(headers["User-Agent"], USER_AGENT)
        self.assertTrue(headers["x-opencode-session"].startswith("ses_"))
        self.assertNotIn("Authorization", headers)

    def test_summarize_file_writes_markdown_and_sends_bearer_token(self) -> None:
        captured: list[tuple[str, dict[str, str], dict | None, int]] = []

        def fake_transport(url: str, headers: dict[str, str], payload: dict | None, timeout: int) -> dict:
            captured.append((url, headers, payload, timeout))
            return {"choices": [{"message": {"content": "## Summary\n- Item 1"}}]}

        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            transcript = td / "meeting.txt"
            summary = td / "meeting.summary.md"
            transcript.write_text("We decided to use PostgreSQL.", encoding="utf-8")

            client = LLMClient(
                "https://opencode.ai/inference/go/openai/v1",
                api_key="oc_sk_secret",
                transport=fake_transport,
            )
            out = client.summarize_file(
                transcript_path=transcript,
                summary_path=summary,
                model="kimi-k3",
                system_prompt="Summarize cleanly.",
            )
            self.assertEqual(out, "## Summary\n- Item 1")
            self.assertEqual(summary.read_text(encoding="utf-8"), "## Summary\n- Item 1\n")

            url, headers, payload, _ = captured[0]
            self.assertEqual(url, "https://opencode.ai/inference/go/openai/v1/chat/completions")
            self.assertEqual(headers["Authorization"], "Bearer oc_sk_secret")
            assert payload is not None
            self.assertEqual(payload["model"], "kimi-k3")
            self.assertIn("PostgreSQL", payload["messages"][1]["content"])

    def test_summarize_rejects_empty_transcript_and_empty_choices(self) -> None:
        client = LLMClient("https://example.test/v1", transport=lambda *_: {"choices": []})
        with self.assertRaisesRegex(RuntimeError, "empty"):
            client.summarize_text("   ", model="kimi-k3", system_prompt="sys")
        with self.assertRaisesRegex(RuntimeError, "Unexpected response"):
            client.summarize_text("hello", model="kimi-k3", system_prompt="sys")


if __name__ == "__main__":
    unittest.main()
