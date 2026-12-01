"""Tests for the LLM gateway (Commit 80): respx-mocked upstreams A, B (gpu) and C (cpu)."""

from collections import Counter

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from atlas.services.gateway.app import Router, Upstream, create_app

A, B, C = "http://a:8000/v1", "http://b:8000/v1", "http://c:11434/v1"
REQUEST = {"model": "atlas-lora", "messages": [{"role": "user", "content": "hi"}]}


def _ok(name: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": f"from {name}"}}]})


@pytest.fixture
def gateway():
    """App + router with A:1, B:1 (gpu) and C (cpu, maps atlas-lora to the Ollama model)."""
    router = Router([
        Upstream("A", A, ["base", "atlas-lora"], "gpu", 1),
        Upstream("B", B, ["base", "atlas-lora"], "gpu", 1),
        Upstream("C", C, ["base", "atlas-lora"], "cpu", 1, {"atlas-lora": "llama3.2:3b"}),
    ])  # fmt: skip
    with respx.mock(assert_all_called=False) as mock:
        yield TestClient(create_app(router, health_interval_s=0)), router, mock


def test_weighted_round_robin(gateway) -> None:  # noqa: ANN001
    """1:1 weights over 100 requests: each GPU upstream gets 40-60."""
    client, _, mock = gateway
    mock.post(f"{A}/chat/completions").mock(return_value=_ok("A"))
    mock.post(f"{B}/chat/completions").mock(return_value=_ok("B"))
    hits = Counter(client.post("/v1/chat/completions", json=REQUEST).headers["x-atlas-upstream"]
                   for _ in range(100))  # fmt: skip
    assert 40 <= hits["A"] <= 60 and 40 <= hits["B"] <= 60 and hits["C"] == 0


def test_retry_on_5xx(gateway) -> None:  # noqa: ANN001
    """A answers 500 -> the request is retried on B; A's error metric counts it."""
    client, _, mock = gateway
    mock.post(f"{A}/chat/completions").mock(return_value=httpx.Response(500))
    mock.post(f"{B}/chat/completions").mock(return_value=_ok("B"))
    r = client.post("/v1/chat/completions", json=REQUEST)
    assert r.status_code == 200 and r.headers["x-atlas-upstream"] == "B"
    assert 'atlas_gateway_upstream_errors_total{upstream="A"} 1.0' in client.get("/metrics").text


def test_cpu_fallback_when_gpus_unhealthy(gateway) -> None:  # noqa: ANN001
    """Health checks fail for A and B -> C serves, with x-atlas-fallback: true and the
    model renamed for Ollama."""
    client, router, mock = gateway
    mock.get(f"{A}/models").mock(return_value=httpx.Response(503))
    mock.get(f"{B}/models").mock(side_effect=httpx.ConnectError("down"))
    mock.get(f"{C}/models").mock(return_value=httpx.Response(200, json={"data": []}))
    route = mock.post(f"{C}/chat/completions").mock(return_value=_ok("C"))
    assert router.check_health() == {"A": False, "B": False, "C": True}
    r = client.post("/v1/chat/completions", json=REQUEST)
    assert (
        r.headers["x-atlas-fallback"] == "true"
        and r.json()["choices"][0]["message"]["content"] == "from C"
    )
    assert b'"llama3.2:3b"' in route.calls.last.request.content


def test_unknown_model_404(gateway) -> None:  # noqa: ANN001
    """A model nobody serves -> 404 that says so."""
    client, _, _ = gateway
    r = client.post("/v1/chat/completions", json={**REQUEST, "model": "gpt-9"})
    assert r.status_code == 404 and "gpt-9" in r.json()["detail"]


def test_streaming_passthrough(gateway) -> None:  # noqa: ANN001
    """SSE chunks from the upstream arrive unchanged and in order."""
    client, router, mock = gateway
    router.upstreams[0].healthy = False  # force B
    chunks = [f'data: {{"choices": [{{"delta": {{"content": "t{i}"}}}}]}}\n\n' for i in range(5)]
    chunks.append("data: [DONE]\n\n")
    body = "".join(chunks).encode()
    mock.post(f"{B}/chat/completions").mock(
        return_value=httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    with client.stream("POST", "/v1/chat/completions", json={**REQUEST, "stream": True}) as r:
        received = b"".join(r.iter_bytes())
        assert r.headers["x-atlas-upstream"] == "B"
    assert received == body
