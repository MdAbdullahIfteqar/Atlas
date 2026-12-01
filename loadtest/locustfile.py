"""Locust load test for the Atlas API (needs `uv sync --extra load`).

    uv run locust -f loadtest/locustfile.py --host http://atlas.localtest.me
        --headless -u 50 -r 10 -t 5m        (one command, wrapped here)

User mix: 70% POST /v1/ask, 20% POST /v1/ask/stream, 10% POST /v1/agent.
Questions: 500 from the frozen test split; 20% of asks repeat an earlier question as a light
paraphrase, to exercise the semantic cache. Agent calls ask for a tool action and are never
approved (no side effects during load). The stream task reports time to first token as its own
Locust stat ("TTFT").
"""

import json
import random
import time
from pathlib import Path

from locust import HttpUser, between, events, task

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    json.loads(line)["question"]
    for line in (ROOT / "data" / "eval" / "pubmedqa_test.jsonl").open(encoding="utf-8")
][:500]
PARAPHRASES = ["In short: {q}", "{q} Please answer briefly.", "Quick question: {q}"]


class AtlasUser(HttpUser):
    """One simulated client."""

    wait_time = between(1, 3)

    def on_start(self) -> None:
        self.asked: list[str] = []

    def _question(self) -> str:
        if self.asked and random.random() < 0.2:  # a repeat, slightly reworded
            return random.choice(PARAPHRASES).format(q=random.choice(self.asked))
        q = random.choice(QUESTIONS)
        self.asked.append(q)
        return q

    @task(7)
    def ask(self) -> None:
        with self.client.post(
            "/v1/ask", json={"question": self._question()}, name="/v1/ask", catch_response=True
        ) as r:
            if r.status_code == 200 and "decision" not in r.json():
                r.failure("no decision in the answer")

    @task(2)
    def ask_stream(self) -> None:
        start = time.perf_counter()
        first = None
        with self.client.post(
            "/v1/ask/stream",
            json={"question": self._question()},
            name="/v1/ask/stream",
            stream=True,
            catch_response=True,
        ) as r:
            for chunk in r.iter_content(chunk_size=None):
                if chunk and first is None:
                    first = time.perf_counter() - start
            if first is not None:
                events.request.fire(
                    request_type="TTFT",
                    name="/v1/ask/stream",
                    response_time=first * 1000,
                    response_length=0,
                    exception=None,
                    context={},
                )

    @task(1)
    def agent(self) -> None:
        thread = f"load-{random.randrange(10**9)}"
        r = self.client.post(
            "/v1/agent",
            json={"input": "save a note about statins and stroke", "thread_id": thread},
            name="/v1/agent",
        )
        if r.status_code == 200 and r.json().get("interrupted"):
            self.client.post(
                "/v1/agent/resume",
                json={"thread_id": thread, "approved": False},
                name="/v1/agent/resume",
            )
