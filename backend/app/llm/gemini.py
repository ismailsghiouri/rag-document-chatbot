"""Google Gemini, through its REST API (`streamGenerateContent` with server-sent events)."""

import json
from collections.abc import Iterable, Iterator

import httpx

from app.llm.base import LLMError

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        temperature: float = 0.2,
        timeout: float = 120.0,
        base_url: str = GEMINI_API_URL,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = httpx.Client(
            base_url=base_url,
            # The key goes in a header rather than the URL, so it never ends up in logs.
            headers={"x-goog-api-key": api_key},
            timeout=httpx.Timeout(timeout, connect=10.0),
            transport=transport,
        )

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return "".join(self.stream(prompt, system=system))

    def stream(self, prompt: str, *, system: str | None = None) -> Iterator[str]:
        body: dict[str, object] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": self.temperature},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        try:
            with self._client.stream(
                "POST",
                f"/models/{self.model}:streamGenerateContent",
                params={"alt": "sse"},
                json=body,
            ) as response:
                if response.is_error:
                    response.read()
                    raise LLMError(
                        f"Gemini returned HTTP {response.status_code}: {_error_message(response)}"
                    )
                for data in _sse_data(response.iter_lines()):
                    text = _text_of(json.loads(data))
                    if text:
                        yield text
        except httpx.HTTPError as exc:
            raise LLMError(f"Gemini request failed: {exc!r}") from exc
        except json.JSONDecodeError as exc:
            raise LLMError("Gemini returned an invalid event") from exc


def _sse_data(lines: Iterable[str]) -> Iterator[str]:
    """The `data` of each server-sent event (multi-line data joined by newlines)."""
    data: list[str] = []
    for line in lines:
        if line.startswith("data:"):
            data.append(line.removeprefix("data:").removeprefix(" "))
        elif not line and data:
            yield "\n".join(data)
            data = []
    if data:
        yield "\n".join(data)


def _text_of(event: object) -> str:
    """The answer text carried by one streamed `GenerateContentResponse`."""
    if not isinstance(event, dict):
        raise LLMError("Gemini returned an unexpected event")
    if "error" in event:
        raise LLMError(f"Gemini error: {event['error']}")
    feedback = event.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        raise LLMError(f"Gemini blocked the prompt: {feedback['blockReason']}")

    candidates = event.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        return ""
    return "".join(
        part["text"]
        for part in parts
        # Thought summaries (only sent if requested) are not part of the answer.
        if isinstance(part, dict) and isinstance(part.get("text"), str) and not part.get("thought")
    )


def _error_message(response: httpx.Response) -> str:
    try:
        error = response.json()["error"]
        return str(error["message"])
    except (ValueError, KeyError, TypeError):
        return response.text[:200]
