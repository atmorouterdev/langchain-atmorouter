"""Unit tests (no network): HTTP is mocked with httpx.MockTransport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from langchain_core.load import dumpd, dumps
from langchain_core.messages import AIMessage
from pydantic import BaseModel, SecretStr

from langchain_atmorouter import DEFAULT_API_BASE, ChatAtmoRouter, __version__

KEY = "sk-test-not-a-real-key"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATMOROUTER_API_KEY", KEY)
    monkeypatch.delenv("ATMOROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)


def _completion(message: dict[str, Any], model: str = "zai/glm-5.4") -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


class Recorder:
    def __init__(self, responder: Any) -> None:
        self.requests: list[httpx.Request] = []
        self.responder = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responder(request)

    @property
    def last_json(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)


def _model(rec: Recorder, **kw: Any) -> ChatAtmoRouter:
    return ChatAtmoRouter(
        model="zai/glm-5.4",
        http_client=httpx.Client(transport=httpx.MockTransport(rec)),
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(rec)),
        max_retries=0,
        **kw,
    )


def test_defaults() -> None:
    m = ChatAtmoRouter(model="zai/glm-5.4")
    assert m.openai_api_base == DEFAULT_API_BASE == "https://atmorouter.dev/v1"
    assert isinstance(m.openai_api_key, SecretStr)
    assert m.openai_api_key.get_secret_value() == KEY
    assert m._llm_type == "atmorouter-chat"
    assert m.lc_secrets == {"openai_api_key": "ATMOROUTER_API_KEY"}
    assert m._get_ls_params()["ls_provider"] == "atmorouter"
    assert m.stream_usage is True
    assert __version__ == "0.1.0"


def test_key_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATMOROUTER_API_KEY")
    a = ChatAtmoRouter(model="x/y", api_key="k1")
    b = ChatAtmoRouter(model="x/y", atmorouter_api_key="k2")
    assert a.openai_api_key.get_secret_value() == "k1"  # type: ignore[union-attr]
    assert b.openai_api_key.get_secret_value() == "k2"  # type: ignore[union-attr]


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATMOROUTER_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "should-not-be-used")
    with pytest.raises(ValueError, match="ATMOROUTER_API_KEY"):
        ChatAtmoRouter(model="zai/glm-5.4")


def test_base_url_env_and_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATMOROUTER_API_BASE", "http://localhost:9/v1")
    assert ChatAtmoRouter().openai_api_base == "http://localhost:9/v1"
    assert ChatAtmoRouter(base_url="http://x/v1").openai_api_base == "http://x/v1"


def test_serialization_hides_key() -> None:
    m = ChatAtmoRouter(model="zai/glm-5.4", api_key="sk-secret-123")
    s = dumps(m)
    assert "sk-secret-123" not in s
    d = dumpd(m)
    assert d["id"] == ["langchain_atmorouter", "chat_models", "ChatAtmoRouter"]
    assert "sk-secret-123" not in repr(m)


def test_invoke_hits_atmorouter() -> None:
    rec = Recorder(lambda r: httpx.Response(200, json=_completion({"role": "assistant", "content": "pong"})))
    msg = _model(rec, max_tokens=50).invoke("ping")
    assert isinstance(msg, AIMessage) and msg.content == "pong"
    req = rec.requests[-1]
    assert str(req.url) == "https://atmorouter.dev/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    body = rec.last_json
    assert body["model"] == "zai/glm-5.4"
    assert body["messages"] == [{"role": "user", "content": "ping"}]
    assert msg.usage_metadata and msg.usage_metadata["total_tokens"] == 7


async def test_ainvoke() -> None:
    rec = Recorder(lambda r: httpx.Response(200, json=_completion({"role": "assistant", "content": "async pong"})))
    msg = await _model(rec).ainvoke("ping")
    assert msg.content == "async pong"


def _sse(chunks: list[dict[str, Any]]) -> bytes:
    out = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return out.encode()


def test_stream_requests_usage() -> None:
    base = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "zai/glm-5.4"}
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    ]
    rec = Recorder(lambda r: httpx.Response(200, content=_sse(chunks), headers={"content-type": "text/event-stream"}))
    parts = list(_model(rec).stream("hi"))
    assert "".join(str(p.content) for p in parts) == "Hello"
    body = rec.last_json
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    total = parts[0]
    for p in parts[1:]:
        total += p
    assert total.usage_metadata and total.usage_metadata["total_tokens"] == 5


class Weather(BaseModel):
    """Get the weather for a city."""

    city: str


def test_bind_tools_and_tool_call_parsing() -> None:
    tool_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "Weather", "arguments": '{"city": "Surabaya"}'}}
        ],
    }
    rec = Recorder(lambda r: httpx.Response(200, json=_completion(tool_msg)))
    msg = _model(rec).bind_tools([Weather]).invoke("weather in Surabaya?")
    assert msg.tool_calls[0]["name"] == "Weather"  # type: ignore[attr-defined]
    assert msg.tool_calls[0]["args"] == {"city": "Surabaya"}  # type: ignore[attr-defined]
    assert rec.last_json["tools"][0]["function"]["name"] == "Weather"


def test_structured_output_function_calling() -> None:
    tool_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "Weather", "arguments": '{"city": "Jakarta"}'}}
        ],
    }
    rec = Recorder(lambda r: httpx.Response(200, json=_completion(tool_msg)))
    out = _model(rec).with_structured_output(Weather, method="function_calling").invoke("x")
    assert out == Weather(city="Jakarta")


def test_never_uses_responses_api() -> None:
    m = ChatAtmoRouter(model="zai/glm-5.4")
    assert m._use_responses_api({"reasoning": {"effort": "low"}}) is False


def test_structured_output_defaults_to_function_calling() -> None:
    tool_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "Weather", "arguments": '{"city": "Bandung"}'}}
        ],
    }
    rec = Recorder(lambda r: httpx.Response(200, json=_completion(tool_msg)))
    out = _model(rec).with_structured_output(Weather).invoke("x")
    assert out == Weather(city="Bandung")
    assert "response_format" not in rec.last_json and rec.last_json["tools"]
