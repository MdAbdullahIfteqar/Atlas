"""Tests for atlas.llm.openai_compat and llamacpp (Commit 09).

Unit tests mock the /chat/completions endpoint with respx. The integration test needs
llama-server running on port 8080: `uv run pytest tests/llm/test_openai_compat.py -m integration`.
"""

import json
from pathlib import Path

import httpx
import pytest
import respx

from atlas.config import load_config
from atlas.llm.base import ChatMessage
from atlas.llm.factory import get_llm
from atlas.llm.llamacpp import LlamaCppClient

URL = "http://localhost:8080/v1/chat/completions"  # LlamaCppClient's default endpoint
PING = [ChatMessage("user", "ping")]
Q4_YAML = Path(__file__).resolve().parents[2] / "configs" / "llamacpp_q4.yaml"


def _sse(*pieces: str) -> bytes:
    """Build an SSE body: one `data:` line per text piece, then `data: [DONE]`."""
    events = [
        "data: " + json.dumps({"choices": [{"delta": {"content": p}}]}) + "\n\n" for p in pieces
    ]
    return ("".join(events) + "data: [DONE]\n\n").encode()


@respx.mock
def test_generate_parses_text_and_usage() -> None:
    """The answer text and the server's usage counts end up in the result."""
    respx.post(URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "hi there"}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2},
            },
        )
    )
    result = LlamaCppClient(model="m").generate(PING)
    assert result.text == "hi there"
    assert (result.prompt_tokens, result.completion_tokens) == (9, 2)
    assert result.backend == "llamacpp"


@respx.mock
def test_stream_joins_sse_chunks_and_records_ttft() -> None:
    """SSE chunks "Hel" + "lo" join to "Hello"; reading stops at [DONE]; ttft is recorded."""
    respx.post(URL).mock(return_value=httpx.Response(200, content=_sse("Hel", "lo")))
    client = LlamaCppClient(model="m")
    assert "".join(client.stream(PING)) == "Hello"
    assert client.last_ttft_s is not None


@respx.mock
def test_http_error_names_status_and_backend() -> None:
    """A 500 reply raises an error that says which backend failed and with what status."""
    respx.post(URL).mock(return_value=httpx.Response(500, text="boom"))
    with pytest.raises(RuntimeError) as excinfo:
        LlamaCppClient(model="m").generate(PING)
    message = str(excinfo.value)
    assert "500" in message and "llamacpp" in message


@pytest.mark.integration
def test_real_llama_server_answers() -> None:
    """A running llama-server returns some text."""
    llm = get_llm(load_config(Q4_YAML).llm)
    assert llm.generate([ChatMessage("user", "Say hello.")]).text.strip()
