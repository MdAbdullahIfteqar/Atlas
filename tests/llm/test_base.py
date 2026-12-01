"""Tests for atlas.llm (Commit 07): the factory, FakeLLM's cycling and echo, unknown backends."""

import pytest

from atlas.config import LLMConfig
from atlas.llm.base import ChatMessage
from atlas.llm.factory import get_llm
from atlas.llm.fake import FakeLLM

# The input every test sends: one user message.
PING = [ChatMessage("user", "ping")]


def test_factory_builds_fake() -> None:
    """backend "fake" gives a FakeLLM."""
    assert isinstance(get_llm(LLMConfig(backend="fake", model="x")), FakeLLM)


def test_fake_cycles_responses() -> None:
    """Canned responses come back in order; the result carries backend and timing."""
    llm = FakeLLM(responses=["a", "b"])
    first, second = llm.generate(PING), llm.generate(PING)
    assert (first.text, second.text) == ("a", "b")
    assert first.backend == "fake"
    assert first.latency_s >= 0  # measured, so never negative


def test_fake_echo() -> None:
    """echo=True returns the content of the last user message."""
    messages = [
        ChatMessage("system", "be brief"),
        ChatMessage("user", "first question"),
        ChatMessage("assistant", "an answer"),
        ChatMessage("user", "ping"),  # the last user message
    ]
    assert FakeLLM(echo=True).generate(messages).text == "ping"


def test_unknown_backend_lists_registered() -> None:
    """An unknown backend raises ValueError naming the registered ones, including "fake"."""
    with pytest.raises(ValueError, match="fake"):  # match: regex searched in the message
        get_llm(LLMConfig(backend="nope", model="x"))
