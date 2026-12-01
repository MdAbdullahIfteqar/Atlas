"""Tests for atlas.llm.ollama (Commit 08).

Unit tests mock Ollama's HTTP API with respx, so they need no server. The integration test
needs `ollama serve` running with the model pulled: `uv run pytest tests/llm/test_ollama.py
-m integration`.
"""

import json
from pathlib import Path

import httpx
import pytest
import respx

from atlas.config import load_config
from atlas.llm.base import ChatMessage
from atlas.llm.factory import get_llm
from atlas.llm.ollama import OllamaClient

CHAT_URL = "http://localhost:11434/api/chat"  # what OllamaClient calls with the default base_url
PING = [ChatMessage("user", "ping")]
OLLAMA_YAML = Path(__file__).resolve().parents[2] / "configs" / "ollama.yaml"


@respx.mock  # while the test runs, httpx requests go to respx routes instead of the network
def test_generate_maps_reply_and_sends_options() -> None:
    """generate() returns the text and token counts, and sends stream=false + num_predict."""
    route = respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "pong"},
                "prompt_eval_count": 12,
                "eval_count": 1,
            },
        )
    )
    result = OllamaClient(model="m", max_tokens=64).generate(PING)

    assert result.text == "pong"
    assert (result.prompt_tokens, result.completion_tokens) == (12, 1)
    # route.calls.last.request is the request OllamaClient actually sent.
    sent = json.loads(route.calls.last.request.content)
    assert sent["stream"] is False
    assert sent["options"]["num_predict"] == 64  # max_tokens -> Ollama's num_predict


@respx.mock
def test_stream_joins_ndjson_chunks() -> None:
    """stream() yields message.content from each NDJSON line; together they make the answer."""
    lines = [
        {"message": {"role": "assistant", "content": "po"}, "done": False},
        {"message": {"role": "assistant", "content": "n"}, "done": False},
        {"message": {"role": "assistant", "content": "g"}, "done": True},
    ]
    # NDJSON: one JSON object per line.
    body = "\n".join(json.dumps(line) for line in lines).encode()
    respx.post(CHAT_URL).mock(return_value=httpx.Response(200, content=body))

    client = OllamaClient(model="m")
    assert "".join(client.stream(PING)) == "pong"
    assert client.last_ttft_s is not None  # recorded when the first piece arrived


@pytest.mark.integration
def test_real_ollama_says_pong() -> None:
    """A real Ollama with OLLAMA_MODEL (default llama3.2:3b) pulled answers "pong"."""
    llm = get_llm(load_config(OLLAMA_YAML).llm)
    result = llm.generate([ChatMessage("user", "Reply with exactly the word pong.")])
    assert "pong" in result.text.lower()
