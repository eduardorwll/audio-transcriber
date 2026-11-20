"""Provider-agnostic OpenAI-compatible LLM client behind a substitutable HTTP seam."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path

from transcriber.config import is_opencode_endpoint

USER_AGENT = "audio-transcriber/1.0"

SUMMARY_PROMPTS: dict[str, str] = {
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

HttpTransport = Callable[[str, dict[str, str], dict | None, int], dict]


def default_http_transport(
    url: str,
    headers: dict[str, str],
    payload: dict | None,
    timeout: int,
) -> dict:
    """Perform a JSON HTTP GET/POST request via Python stdlib urllib."""
    req_headers = dict(headers)
    data = None
    if payload is not None:
        req_headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=data,
        headers=req_headers,
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API error ({exc.code}) on {url}:\n{body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach LLM API ({url}): {exc.reason}") from exc


def resolve_system_prompt(
    *,
    style: str = "meeting",
    custom_prompt: str | None = None,
    prompt_file: Path | None = None,
) -> str:
    """Resolve the summarization system prompt from file, inline string, or preset style."""
    if prompt_file is not None:
        return prompt_file.expanduser().resolve().read_text(encoding="utf-8")
    if custom_prompt and custom_prompt.strip():
        return custom_prompt.strip()
    return SUMMARY_PROMPTS.get(style, SUMMARY_PROMPTS["meeting"])


class LLMClient:
    """Deep client for any OpenAI-compatible endpoint (OpenAI, OpenRouter, Groq, OpenCode, Ollama)."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        timeout: int = 300,
        extra_headers: Mapping[str, str] | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})
        self._transport = transport or default_http_transport

    def _headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        if is_opencode_endpoint(self.base_url):
            headers["x-opencode-session"] = f"ses_{uuid.uuid4().hex}"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)
        return headers

    def _request(self, path: str, payload: dict | None = None, *, timeout: int | None = None) -> dict:
        url = f"{self.base_url}/{path.lstrip('/')}"
        return self._transport(url, self._headers(), payload, timeout or self.timeout)

    def list_models(self) -> list[str]:
        """Fetch available model IDs from GET /models."""
        resp = self._request("/models", payload=None, timeout=min(self.timeout, 30))
        items = resp.get("data") or resp.get("models") or []
        result: list[str] = []
        for item in items:
            if isinstance(item, dict):
                model_id = item.get("id") or item.get("name")
                if model_id:
                    result.append(str(model_id))
        return result

    def summarize_text(self, transcript_text: str, *, model: str, system_prompt: str) -> str:
        """Send raw transcript text to POST /chat/completions and return Markdown output."""
        cleaned = transcript_text.strip()
        if not cleaned:
            raise RuntimeError("Transcript text is empty.")

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Transcript:\n\n{cleaned}"},
            ],
            "temperature": 0.2,
        }
        resp = self._request("/chat/completions", payload=payload)
        choices = resp.get("choices") or []
        if not choices:
            raise RuntimeError(
                f"Unexpected response format from LLM endpoint:\n{json.dumps(resp, indent=2)}"
            )

        content = choices[0].get("message", {}).get("content", "").strip()
        if not content:
            raise RuntimeError("LLM returned an empty summary.")
        return content

    def summarize_file(
        self,
        transcript_path: Path,
        summary_path: Path,
        *,
        model: str,
        system_prompt: str,
    ) -> str:
        """Read transcript_path, summarize via LLM, write summary_path, and return the summary."""
        transcript_text = transcript_path.read_text(encoding="utf-8").strip()
        if not transcript_text:
            raise RuntimeError(f"Transcript file is empty: {transcript_path}")

        content = self.summarize_text(transcript_text, model=model, system_prompt=system_prompt)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(content + "\n", encoding="utf-8")
        return content
