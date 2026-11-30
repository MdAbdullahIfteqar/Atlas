"""Find evidence on a topic and share a short cited summary to Slack (Stage 10 exit workflow).

    result = share_evidence("whether metformin reduces cancer risk", "#research", llm, reg, gate)

Steps (the model drives them with the tool loop, prompt v005_share_evidence):
    1. atlas-retrieval__answer_with_citations   the cited answer
    2. atlas-notes__save_note                   the summary and its sources (side effect)
    3. atlas-slack__post_message                at most 600 chars with citations (side effect)
Every side-effect call goes through the approval gate. Two checks don't depend on the model:
a post must cite something (a doc:// link or a chunk id like 12345::0) and fit in 600 chars,
otherwise the tool refuses it. With LangSmith tracing on, the request is one "chain" trace and
each tool call a child "tool" run.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from atlas.llm.base import ChatMessage
from atlas.prompts import load_prompt
from atlas.tools.loop import ToolStep, run_tool_loop
from atlas.tools.registry import ToolRegistry

PROMPT_ID = "v005_share_evidence"
POST_TOOL = "atlas-slack__post_message"
MAX_POST_CHARS = 600
# doc://<id> links or chunk ids "<doc>::<n>" count as citations.
CITATION = re.compile(r"doc://\S+|\b[\w.-]+::\d+\b")


@dataclass
class ShareResult:
    """What happened: the final text, the tool steps in order, and whether the post went out."""

    final_text: str
    steps: list[ToolStep] = field(default_factory=list)
    posted: bool = False

    @property
    def tool_order(self) -> list[str]:
        """Names of the tools called, in order."""
        return [s.name for s in self.steps]


def check_post(text: str) -> None:
    """Refuse a Slack post that has no citation or is longer than MAX_POST_CHARS."""
    if len(text) > MAX_POST_CHARS:
        raise ValueError(f"post too long: {len(text)} > {MAX_POST_CHARS} characters")
    if not CITATION.search(text):
        raise ValueError("post has no citation (need a doc:// link or a chunk id)")


def _guard_and_trace(registry: ToolRegistry) -> None:
    """Wrap tool funcs: the post gets check_post; every tool becomes a traced "tool" run."""
    from atlas.observability.langsmith import traced

    for name in registry.names():
        tool = registry.get(name)
        func = tool.func
        if getattr(func, "_share_wrapped", False):  # registry reused: already wrapped
            continue
        if name == POST_TOOL:

            def guarded(args: Any, _func: Any = func) -> Any:
                check_post(args.text)
                return _func(args)

            func = guarded
        tool.func = traced(func, name, "tool", {"tool": name, "side_effect": tool.side_effect})
        tool.func._share_wrapped = True  # type: ignore[attr-defined]


def _run(topic: str, channel: str, llm: Any, registry: ToolRegistry, gate: Any) -> ShareResult:
    prompt = load_prompt(PROMPT_ID)
    messages = [ChatMessage(m["role"], m["content"])
                for m in prompt.render(topic=topic, channel=channel)]  # fmt: skip
    out = run_tool_loop(llm, messages, registry, gate, max_iterations=6)
    posts = [s for s in out.steps if s.name == POST_TOOL]
    posted = any(s.error is None and s.approved for s in posts)
    text = out.final_text
    if posts and not posted:
        reason = "not approved" if any(s.approved is False for s in posts) else posts[-1].error
        text = f"{text}\n(Slack post was {reason}; nothing was posted.)".strip()
    return ShareResult(text, out.steps, posted)


def share_evidence(
    topic: str, channel: str, llm: Any, registry: ToolRegistry, gate: Any
) -> ShareResult:
    """Run the workflow once; one LangSmith trace per request when tracing is on."""
    from atlas.observability.langsmith import traced

    _guard_and_trace(registry)
    meta = {"workflow": "share_evidence", "prompt_id": PROMPT_ID, "channel": channel}
    return traced(_run, "share_evidence", "chain", meta)(topic, channel, llm, registry, gate)
