"""Tests for atlas.llm.vllm_backend (Commit 11).

Unit tests mock vLLM's endpoint with respx. The gpu+integration test needs a running vLLM
server: `uv run pytest tests/llm/test_vllm.py -m "gpu and integration"`.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
import respx

from atlas.config import load_config
from atlas.llm.base import ChatMessage
from atlas.llm.factory import get_llm
from atlas.llm.vllm_backend import VLLMClient

URL = "http://localhost:8000/v1/chat/completions"  # VLLMClient's default endpoint
PING = [ChatMessage("user", "ping")]
VLLM_YAML = Path(__file__).resolve().parents[2] / "configs" / "vllm.yaml"
REPLY = {"choices": [{"message": {"role": "assistant", "content": "pong"}}]}


@respx.mock
def test_sends_base_model_or_lora_name() -> None:
    """The default URL is used; "model" is the base model, or the LoRA name when set."""
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=REPLY))

    VLLMClient(model="base-model").generate(PING)
    assert json.loads(route.calls.last.request.content)["model"] == "base-model"

    VLLMClient(model="base-model", lora_name="pubmed-lora").generate(PING)
    assert json.loads(route.calls.last.request.content)["model"] == "pubmed-lora"


@respx.mock
def test_stream_joins_text_and_records_ttft() -> None:
    """The streaming path (shared with llama.cpp) joins SSE chunks and records ttft."""
    chunks = ["po", "ng"]
    body = "".join(
        "data: " + json.dumps({"choices": [{"delta": {"content": c}}]}) + "\n\n" for c in chunks
    )
    respx.post(URL).mock(return_value=httpx.Response(200, content=body + "data: [DONE]\n\n"))

    client = VLLMClient(model="m")
    assert "".join(client.stream(PING)) == "pong"
    assert client.last_ttft_s is not None


@pytest.mark.gpu
@pytest.mark.integration
def test_real_vllm_handles_concurrent_calls() -> None:
    """8 calls at once against a real vLLM server all return text."""
    llm = get_llm(load_config(VLLM_YAML).llm)
    question = [ChatMessage("user", "Name one human organ.")]
    # 8 threads send requests at the same time; vLLM batches them on the GPU.
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: llm.generate(question), range(8)))
    assert all(r.text.strip() for r in results)
