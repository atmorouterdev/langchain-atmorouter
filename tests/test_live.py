"""Live tests against the real API. Run with: ATMOROUTER_API_KEY=... pytest -m live"""

from __future__ import annotations

import os

import pytest
from pydantic import BaseModel

from langchain_atmorouter import ChatAtmoRouter

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("ATMOROUTER_API_KEY"), reason="no key"),
]
MODEL = os.environ.get("ATMOROUTER_TEST_MODEL", "zai/glm-5.4")


def _m(**kw: object) -> ChatAtmoRouter:
    return ChatAtmoRouter(model=MODEL, max_tokens=400, **kw)  # type: ignore[arg-type]


def test_invoke() -> None:
    msg = _m().invoke("Reply with the single word: pong")
    assert str(msg.content).strip()
    assert msg.usage_metadata is not None


def test_stream() -> None:
    parts = list(_m().stream("Count from 1 to 5, separated by spaces."))
    assert "".join(str(p.content) for p in parts).strip()


async def test_ainvoke() -> None:
    msg = await _m().ainvoke("Reply with the single word: pong")
    assert str(msg.content).strip()


class Weather(BaseModel):
    """Get the current weather for a city."""

    city: str


def test_tools() -> None:
    msg = _m().bind_tools([Weather], tool_choice="Weather").invoke("What's the weather in Surabaya?")
    assert msg.tool_calls and msg.tool_calls[0]["name"] == "Weather"  # type: ignore[attr-defined]


class Person(BaseModel):
    name: str
    age: int


def test_structured_output() -> None:
    out = _m().with_structured_output(Person).invoke(
        "Extract: Budi is 31 years old."
    )
    assert isinstance(out, Person) and out.age == 31
