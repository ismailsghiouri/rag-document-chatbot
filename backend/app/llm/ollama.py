"""A local model served by Ollama, through its `/api/chat` endpoint (newline-delimited JSON)."""

import json
from collections.abc import Iterator

import httpx

from app.llm.base import LLMError


class OllamaProvider:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        temperature: float = 0.2,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = httpx.Client(
            base_url=base_url,
            # The read timeout applies between two fragments, not to the whole answer; it
            # must cover loading the model on the first request.
            timeout=httpx.Timeout(timeout, connect=10.0),
            transport=transport,
        )

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return "".join(self.stream(prompt, system=system))

    def stream(self, prompt: str, *, system: str | None = None) -> Iterator[str]:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": self.temperature},
        }
        try:
            with self._client.stream("POST", "/api/chat", json=body) as response:
                if response.is_error:
                    response.read()
                    raise LLMError(
                        f"Ollama returned HTTP {response.status_code}: {_error_message(response)}"
                    )
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    text, done = _parse_line(json.loads(line))
                    if text:
                        yield text
                    if done:
                        return
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed ({exc!r}): is `ollama serve` running?") from exc
        except json.JSONDecodeError as exc:
            raise LLMError("Ollama returned an invalid line") from exc
        raise LLMError("Ollama closed the stream before the end of the answer")


def _parse_line(event: object) -> tuple[str, bool]:
    """The answer fragment carried by one line, and whether it is the last one."""
    if not isinstance(event, dict):
        raise LLMError("Ollama returned an unexpected line")
    if "error" in event:
        raise LLMError(f"Ollama error: {event['error']}")
    message = event.get("message")
    # Reasoning models send their reasoning in `message.thinking`: only `content` is kept.
    content = message.get("content") if isinstance(message, dict) else None
    return (content if isinstance(content, str) else ""), bool(event.get("done"))


def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"])
    except (ValueError, KeyError, TypeError):
        return response.text[:200]
