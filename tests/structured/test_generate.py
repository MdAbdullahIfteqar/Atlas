"""Tests for atlas.structured (Commit 58): server-side schemas, prompt mode retries, validation."""

import json

import httpx
import pytest
import respx
from pydantic import ValidationError

from atlas.llm.base import ChatMessage
from atlas.llm.fake import FakeLLM
from atlas.llm.ollama import OllamaClient
from atlas.llm.vllm_backend import VLLMClient
from atlas.structured.generate import generate_structured
from atlas.structured.schemas import AtlasAnswer

Q = [ChatMessage("user", "Does metformin help?")]
VALID = '{"answer":"x","decision":"yes","confidence":0.9,"cited_chunk_ids":[]}'


@respx.mock
def test_vllm_sends_json_schema() -> None:
    """vLLM gets response_format with the schema (decision enum inside); the reply parses."""
    route = respx.post("http://localhost:8000/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": VALID}}]})
    )
    parsed, _, attempts = generate_structured(VLLMClient(model="m"), Q, AtlasAnswer)
    body = json.loads(route.calls.last.request.content)
    schema = body["response_format"]["json_schema"]["schema"]
    assert "insufficient" in schema["properties"]["decision"]["enum"]
    assert isinstance(parsed, AtlasAnswer) and attempts == 1


@respx.mock
def test_ollama_sends_format() -> None:
    """Ollama gets format = the JSON schema."""
    route = respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": VALID}})
    )
    generate_structured(OllamaClient(model="m"), Q, AtlasAnswer)
    assert json.loads(route.calls.last.request.content)["format"] == AtlasAnswer.model_json_schema()


class Recorder(FakeLLM):
    """FakeLLM that keeps every conversation it was sent."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(responses=responses)
        self.seen: list = []

    def generate(self, messages: list, **params: object):  # noqa: ANN201
        self.seen.append(list(messages))
        return super().generate(messages, **params)


def test_prompt_mode_retries_with_error() -> None:
    """'not json' then valid JSON -> success on attempt 2; the retry carries the error text."""
    llm = Recorder(["not json", VALID])
    parsed, _, attempts = generate_structured(llm, Q, AtlasAnswer, mode="prompt")
    assert isinstance(parsed, AtlasAnswer) and attempts == 2
    assert "invalid" in llm.seen[1][-1].content


def test_prompt_mode_gives_up_quietly() -> None:
    """Two invalid replies -> (None, raw, 2), no exception."""
    parsed, raw, attempts = generate_structured(
        FakeLLM(responses=["nope"]), Q, AtlasAnswer, "prompt"
    )
    assert parsed is None and attempts == 2 and raw == "nope"


def test_confidence_range() -> None:
    """confidence must be within [0, 1]."""
    with pytest.raises(ValidationError):
        AtlasAnswer(answer="x", decision="yes", confidence=1.5, cited_chunk_ids=[])
