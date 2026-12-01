"""Stage 10 exit test (Commit 70): find evidence and share a cited summary to Slack.

Unit tests run everything in-process: retrieval (stubbed), notes (sqlite in tmp_path) and Slack
(mocked WebClient) are real MCP servers behind MCPManager; a scripted FakeLLM calls the tools.
The network test uses the real servers, the default model and a real Slack token.
"""

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from atlas.llm.fake import FakeLLM
from atlas.mcp_client.bridge import register_mcp_tools
from atlas.mcp_client.manager import MCPManager
from atlas.mcp_servers.notes_server import build_server as notes_server
from atlas.mcp_servers.retrieval_server import Components
from atlas.mcp_servers.retrieval_server import build_server as retrieval_server
from atlas.mcp_servers.slack_server import build_server as slack_server
from atlas.rag.chain import RagAnswer
from atlas.safety.approval import AutoApprove, AutoDeny, ChainedGate, PolicyApprove
from atlas.stores.base import Hit
from atlas.tools.registry import ToolRegistry
from atlas.workflows.share_evidence import MAX_POST_CHARS, share_evidence

TOPIC = "whether metformin reduces cancer risk"
POST = ("Metformin use is associated with lower cancer incidence in diabetics. Decision: yes. "
        "Sources: doc://d1 [d1::0], doc://d2 [d2::0]")  # fmt: skip


class StubRetriever:
    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit(f"d{i}::0", f"d{i}", 1 - i / 10, f"chunk {i}") for i in range(1, k + 1)]


def stub_rag(question: str) -> RagAnswer:
    return RagAnswer(
        "Lower cancer risk [d1::0][d2::0].\nAnswer: yes", "yes", ["d1::0", "d2::0"], []
    )


def _script() -> FakeLLM:
    """The three tool calls in order, then a one-line final answer."""
    calls = [
        ("atlas-retrieval__answer_with_citations", {"question": f"Does {TOPIC}?"}),
        ("atlas-notes__save_note", {"title": "Metformin and cancer", "body": "yes [d1::0]",
                                    "tags": ["evidence"], "source_chunk_ids": ["d1::0", "d2::0"]}),
        ("atlas-slack__post_message", {"channel": "#research", "text": POST}),
    ]  # fmt: skip
    turns: list[Any] = [{"tool_calls": [{"name": n, "arguments": a}]} for n, a in calls]
    return FakeLLM(responses=[*turns, "Saved the note and shared the summary."])


@pytest.fixture
def setup(tmp_path: Path):
    """Manager with the three servers in memory; yields (registry, slack mock, manager)."""
    slack = MagicMock()
    slack.chat_postMessage.return_value = {"ts": "1.0", "channel": "C1"}
    slack.chat_getPermalink.return_value = {"permalink": "https://slack/p1"}
    servers = {
        "atlas-retrieval": retrieval_server(
            Components(StubRetriever(), stub_rag, {}, {"d1": "abstract"})
        ),
        "atlas-notes": notes_server(f"sqlite:///{(tmp_path / 'notes.db').as_posix()}"),
        "atlas-slack": slack_server(
            slack, {"allowed_channels": ["#research", "#atlas-test"]}, tmp_path / "slack.jsonl"
        ),
    }
    specs = [
        {"name": "atlas-retrieval", "transport": "memory"},
        {"name": "atlas-notes", "transport": "memory", "side_effect_tools": ["save_note"]},
        {"name": "atlas-slack", "transport": "memory", "side_effect_tools": ["post_message"]},
    ]
    manager = MCPManager(specs, in_memory=servers).connect_all()
    registry = ToolRegistry()
    register_mcp_tools(registry, manager)
    yield registry, slack, manager
    manager.close_all()


def _audit() -> list[dict[str, Any]]:
    """Lines of the test's audit log ($ATLAS_AUDIT_PATH, set per test in conftest)."""
    path = Path(os.environ["ATLAS_AUDIT_PATH"])
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_share_end_to_end(setup) -> None:  # noqa: ANN001
    """search -> note -> approval -> Slack post, in that order, with citations and an audit."""
    registry, slack, manager = setup
    gate = ChainedGate(PolicyApprove.from_file(), fallback=AutoApprove())
    result = share_evidence(TOPIC, "#research", _script(), registry, gate)

    assert result.tool_order == ["atlas-retrieval__answer_with_citations",
                                 "atlas-notes__save_note", "atlas-slack__post_message"]  # fmt: skip
    assert result.posted and all(s.error is None for s in result.steps)
    text = slack.chat_postMessage.call_args.kwargs["text"]
    assert len(text) <= MAX_POST_CHARS and ("doc://" in text or "::" in text)
    assert len(manager.call("atlas-notes__list_notes", {})) == 1
    calls = [x for x in _audit() if x["result_status"] in ("ok", "error")]
    assert [x["tool"] for x in calls][:3] == result.tool_order  # 3 MCP call lines, in order


def test_denied_post_saves_note_only(setup) -> None:  # noqa: ANN001
    """With a deny fallback the note is saved (policy allows it) but nothing is posted."""
    registry, slack, manager = setup
    gate = ChainedGate(PolicyApprove.from_file(), fallback=AutoDeny())
    result = share_evidence(TOPIC, "#research", _script(), registry, gate)

    slack.chat_postMessage.assert_not_called()
    assert not result.posted and "not approved" in result.final_text
    assert len(manager.call("atlas-notes__list_notes", {})) == 1


@pytest.mark.network
@pytest.mark.integration
def test_share_real_slack() -> None:
    """Real model, real servers and SLACK_BOT_TOKEN: posts one message to #atlas-test."""
    if not os.environ.get("SLACK_BOT_TOKEN"):
        pytest.skip("SLACK_BOT_TOKEN not set")
    from atlas.config import load_config
    from atlas.llm.factory import get_llm
    from atlas.observability.langsmith import enable_tracing

    enable_tracing("atlas")  # a trace when LANGSMITH_API_KEY is set; harmless otherwise
    llm = get_llm(load_config("configs/default.yaml").llm)
    with MCPManager.from_config("configs/mcp/servers.yaml") as manager:
        registry = ToolRegistry()
        register_mcp_tools(registry, manager)
        result = share_evidence(TOPIC, "#atlas-test", llm, registry, PolicyApprove.from_file())
    assert result.posted, result.final_text
