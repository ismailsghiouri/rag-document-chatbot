"""OllamaProvider against a mocked HTTP transport: no Ollama server needed."""

import json
from collections.abc import Callable

import httpx
import pytest

from app.llm.base import LLMError
from app.llm.ollama import OllamaProvider

Handler = Callable[[httpx.Request], httpx.Response]


def _line(content: str, *, done: bool = False, **message: str) -> dict[str, object]:
    return {"message": {"role": "assistant", "content": content, **message}, "done": done}


def _ndjson(*lines: object) -> httpx.Response:
    body = "".join(json.dumps(line) + "\n" for line in lines)
    return httpx.Response(200, content=body.encode())


def _provider(handler: Handler) -> OllamaProvider:
    return OllamaProvider(
        base_url="http://ollama.test",
        model="llama-test",
        temperature=0.1,
        transport=httpx.MockTransport(handler),
    )


def test_stream_yields_message_contents_and_sends_the_expected_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _ndjson(_line("Le préavis "), _line("est de 3 mois [1]."), _line("", done=True))

    fragments = list(_provider(handler).stream("Contexte...", system="Règles"))

    assert fragments == ["Le préavis ", "est de 3 mois [1]."]
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "http://ollama.test/api/chat"
    assert json.loads(request.content) == {
        "model": "llama-test",
        "messages": [
            {"role": "system", "content": "Règles"},
            {"role": "user", "content": "Contexte..."},
        ],
        "stream": True,
        "options": {"temperature": 0.1},
    }


def test_stream_without_system_prompt_sends_only_the_user_message() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _ndjson(_line("ok", done=True))

    assert _provider(handler).generate("question") == "ok"
    assert bodies[0]["messages"] == [{"role": "user", "content": "question"}]


def test_stream_ignores_the_reasoning_of_thinking_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _ndjson(_line("", thinking="hmm"), _line("réponse"), _line("", done=True))

    assert list(_provider(handler).stream("q")) == ["réponse"]


def test_unknown_model_raises_llm_error_with_the_server_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'llama-test' not found"})

    with pytest.raises(LLMError, match="HTTP 404: model 'llama-test' not found"):
        list(_provider(handler).stream("q"))


def test_error_in_the_stream_raises_llm_error_after_the_first_fragments() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _ndjson(_line("début"), {"error": "out of memory"})

    stream = _provider(handler).stream("q")

    assert next(stream) == "début"
    with pytest.raises(LLMError, match="out of memory"):
        next(stream)


def test_stream_closed_before_done_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _ndjson(_line("début"))

    with pytest.raises(LLMError, match="before the end"):
        list(_provider(handler).stream("q"))


def test_unreachable_server_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(LLMError, match="ollama serve"):
        list(_provider(handler).stream("q"))
