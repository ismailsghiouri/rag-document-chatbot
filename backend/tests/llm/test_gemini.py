"""GeminiProvider against a mocked HTTP transport: no network, no API key."""

import json
from collections.abc import Callable

import httpx
import pytest

from app.llm.base import LLMError
from app.llm.gemini import GeminiProvider

Handler = Callable[[httpx.Request], httpx.Response]


def _event(*parts: dict[str, object]) -> dict[str, object]:
    return {"candidates": [{"content": {"role": "model", "parts": list(parts)}}]}


def _sse(*events: object) -> httpx.Response:
    body = "".join(f"data: {json.dumps(event)}\r\n\r\n" for event in events)
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def _provider(handler: Handler) -> GeminiProvider:
    return GeminiProvider(
        api_key="secret-key",
        model="gemini-test",
        temperature=0.1,
        base_url="https://gemini.test/v1beta",
        transport=httpx.MockTransport(handler),
    )


def test_stream_yields_the_text_of_each_event_and_sends_the_expected_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _sse(
            _event({"text": "Le préavis "}),
            _event({"text": "est de 3 mois [1]."}),
            # Last event: no text, only the finish reason and usage.
            {"candidates": [{"finishReason": "STOP"}], "usageMetadata": {"totalTokenCount": 9}},
        )

    fragments = list(_provider(handler).stream("Contexte...", system="Règles"))

    assert fragments == ["Le préavis ", "est de 3 mois [1]."]
    (request,) = requests
    assert request.method == "POST"
    assert request.url.path == "/v1beta/models/gemini-test:streamGenerateContent"
    assert request.url.params["alt"] == "sse"
    assert request.headers["x-goog-api-key"] == "secret-key"
    assert "secret-key" not in str(request.url)
    assert json.loads(request.content) == {
        "contents": [{"role": "user", "parts": [{"text": "Contexte..."}]}],
        "generationConfig": {"temperature": 0.1},
        "systemInstruction": {"parts": [{"text": "Règles"}]},
    }


def test_stream_without_system_prompt_sends_no_system_instruction() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _sse(_event({"text": "ok"}))

    assert _provider(handler).generate("question") == "ok"
    assert "systemInstruction" not in bodies[0]


def test_stream_skips_thought_parts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _sse(_event({"text": "réflexion", "thought": True}, {"text": "réponse"}))

    assert list(_provider(handler).stream("q")) == ["réponse"]


def test_generate_joins_the_fragments() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _sse(_event({"text": "a"}), _event({"text": "b"}))

    assert _provider(handler).generate("q") == "ab"


def test_http_error_raises_llm_error_with_the_api_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"code": 400, "message": "API key not valid"}})

    with pytest.raises(LLMError, match="HTTP 400: API key not valid"):
        list(_provider(handler).stream("q"))


def test_network_error_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("unreachable", request=request)

    with pytest.raises(LLMError, match="request failed"):
        list(_provider(handler).stream("q"))


def test_blocked_prompt_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _sse({"promptFeedback": {"blockReason": "SAFETY"}})

    with pytest.raises(LLMError, match="SAFETY"):
        list(_provider(handler).stream("q"))


def test_invalid_event_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"data: {not json\n\n")

    with pytest.raises(LLMError, match="invalid event"):
        list(_provider(handler).stream("q"))
