"""Offline tests for provider-agnostic transcriber.config and transcriber.llm."""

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
    OPENCODE_GO_BASE_URL,
    OPENCODE_GO_DEFAULT_MODEL,
    SUMMARY_PROMPTS,
    USER_AGENT,
    is_local_endpoint,
    is_opencode_endpoint,
    load_config,
    load_dotenv,
    resolve_system_prompt,
)


class TestConfig(unittest.TestCase):
    def test_defaults_and_placeholder_key_rejected(self) -> None:
        cfg = load_config(env={"LLM_API_KEY": "your_api_key_here"})
        self.assertFalse(cfg.has_llm_api_key)
        self.assertFalse(cfg.llm_ready)
        self.assertIsNone(cfg.llm_api_key)
        self.assertEqual(cfg.llm_base_url, DEFAULT_LLM_BASE_URL)
        self.assertEqual(cfg.llm_model, DEFAULT_LLM_MODEL)
        self.assertEqual(cfg.whisper_threads, 6)
        with self.assertRaisesRegex(RuntimeError, "LLM_API_KEY"):
            cfg.resolve_llm_api_key()

    def test_generic_llm_env_overrides(self) -> None:
        cfg = load_config(
            env={
                "LLM_API_KEY": "sk-generic-key",
                "LLM_BASE_URL": "https://openrouter.ai/api/v1",
                "LLM_MODEL": "openai/gpt-4o-mini",
                "LLM_EXTRA_HEADERS": '{"HTTP-Referer": "https://example.com", "X-Title": "test"}',
                "WHISPER_MODEL": "medium",
                "WHISPER_LANGUAGE": "pt",
                "WHISPER_THREADS": "12",
            }
        )
        self.assertTrue(cfg.has_llm_api_key)
        self.assertTrue(cfg.llm_ready)
        self.assertEqual(cfg.resolve_llm_api_key(), "sk-generic-key")
        self.assertEqual(cfg.llm_base_url, "https://openrouter.ai/api/v1")
        self.assertEqual(cfg.llm_model, "openai/gpt-4o-mini")
        self.assertEqual(
            cfg.llm_extra_headers,
            {"HTTP-Referer": "https://example.com", "X-Title": "test"},
        )
        self.assertEqual(cfg.whisper_model, "medium")
        self.assertEqual(cfg.whisper_language, "pt")
        self.assertEqual(cfg.whisper_threads, 12)

    def test_legacy_opencode_env_fallback(self) -> None:
        cfg = load_config(env={"OPENCODE_GO_API_KEY": "oc_sk_legacy"})
        self.assertTrue(cfg.has_llm_api_key)
        self.assertEqual(cfg.resolve_llm_api_key(), "oc_sk_legacy")
        self.assertEqual(cfg.llm_base_url, OPENCODE_GO_BASE_URL)
        self.assertEqual(cfg.llm_model, OPENCODE_GO_DEFAULT_MODEL)

    def test_local_endpoint_allows_empty_api_key(self) -> None:
        cfg = load_config(env={"LLM_BASE_URL": "http://localhost:11434/v1", "LLM_MODEL": "llama3.2"})
        self.assertFalse(cfg.has_llm_api_key)
        self.assertTrue(cfg.is_local_llm)
        self.assertTrue(cfg.llm_ready)
        self.assertIsNone(cfg.resolve_llm_api_key())
        self.assertTrue(is_local_endpoint("http://127.0.0.1:1234/v1"))
        self.assertFalse(is_local_endpoint("https://api.openai.com/v1"))
        self.assertTrue(is_opencode_endpoint("https://opencode.ai/inference/go/openai/v1"))
        self.assertFalse(is_opencode_endpoint("https://api.openai.com/v1"))

    def test_invalid_threads_and_extra_headers(self) -> None:
        cfg = load_config(env={"WHISPER_THREADS": "not-a-number"})
        self.assertEqual(cfg.whisper_threads, 6)
        with self.assertRaisesRegex(RuntimeError, "LLM_EXTRA_HEADERS"):
            load_config(env={"LLM_EXTRA_HEADERS": "not-json"})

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

    def test_opencode_session_header_only_sent_to_opencode_hosts(self) -> None:
        captured: list[dict[str, str]] = []

        def fake_transport(_url: str, headers: dict[str, str], _payload: dict | None, _timeout: int) -> dict:
            captured.append(headers)
            return {"data": [{"id": "model-1"}]}

        LLMClient("https://opencode.ai/inference/go/openai/v1", transport=fake_transport).list_models()
        LLMClient(
            "https://api.openai.com/v1",
            api_key="sk-test",
            extra_headers={"X-Custom": "1"},
            transport=fake_transport,
        ).list_models()

        self.assertIn("x-opencode-session", captured[0])
        self.assertTrue(captured[0]["x-opencode-session"].startswith("ses_"))
        self.assertNotIn("Authorization", captured[0])

        self.assertNotIn("x-opencode-session", captured[1])
        self.assertEqual(captured[1]["Authorization"], "Bearer sk-test")
        self.assertEqual(captured[1]["X-Custom"], "1")
        self.assertEqual(captured[1]["User-Agent"], USER_AGENT)

    def test_summarize_file_works_with_any_openai_compatible_endpoint(self) -> None:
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
                "https://api.groq.com/openai/v1",
                api_key="gsk_secret",
                transport=fake_transport,
            )
            out = client.summarize_file(
                transcript_path=transcript,
                summary_path=summary,
                model="llama-3.3-70b-versatile",
                system_prompt="Summarize cleanly.",
            )
            self.assertEqual(out, "## Summary\n- Item 1")
            self.assertEqual(summary.read_text(encoding="utf-8"), "## Summary\n- Item 1\n")

            url, headers, payload, _ = captured[0]
            self.assertEqual(url, "https://api.groq.com/openai/v1/chat/completions")
            self.assertEqual(headers["Authorization"], "Bearer gsk_secret")
            self.assertNotIn("x-opencode-session", headers)
            assert payload is not None
            self.assertEqual(payload["model"], "llama-3.3-70b-versatile")

    def test_summarize_rejects_empty_transcript_and_empty_choices(self) -> None:
        client = LLMClient("http://localhost:11434/v1", transport=lambda *_: {"choices": []})
        with self.assertRaisesRegex(RuntimeError, "empty"):
            client.summarize_text("   ", model="llama3.2", system_prompt="sys")
        with self.assertRaisesRegex(RuntimeError, "Unexpected response"):
            client.summarize_text("hello", model="llama3.2", system_prompt="sys")


if __name__ == "__main__":
    unittest.main()
