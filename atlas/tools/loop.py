"""The function-calling loop: the model requests tools, Atlas checks and runs them, repeat.

    result = run_tool_loop(llm, messages, registry, AutoDeny())
    result.final_text, result.steps, result.stopped_reason

Each turn:
    1. send the conversation plus the tool schemas; the model answers or requests tool calls;
    2. validate each call's arguments (a ToolArgError goes back to the model as the tool result,
       so it can fix its call);
    3. side-effect tools ask the approval gate first (denied -> "denied by user");
    4. run the tool with a timeout, retrying once on failure; the result or error goes back as a
       "tool" message.
It stops when the model answers without tool calls ("answer"), after max_iterations model
turns ("max_iterations"), or on a model error ("error").
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any

from atlas.llm.base import ChatMessage
from atlas.safety.approval import ApprovalGate
from atlas.tools.registry import ToolArgError, ToolRegistry


@dataclass
class ToolStep:
    """One requested tool call and what happened."""

    name: str
    args: Any  # validated args (dict) or the raw JSON when validation failed
    result: Any = None
    error: str | None = None
    duration_s: float = 0.0
    approved: bool | None = None  # None: no approval needed (no side effect)


@dataclass
class ToolLoopResult:
    """The final answer and every tool step on the way."""

    final_text: str
    steps: list[ToolStep] = field(default_factory=list)
    stopped_reason: str = "answer"  # "answer" | "max_iterations" | "error"
    messages: list[ChatMessage] = field(default_factory=list)


def _run_with_timeout(func: Any, args: Any, timeout_s: float, retries: int) -> Any:
    """Call func(args) in a worker thread; retry `retries` times; raise the last error."""
    last: Exception | None = None
    for _ in range(retries + 1):
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            return pool.submit(func, args).result(timeout=timeout_s)
        except FutureTimeout:
            last = TimeoutError(f"timeout after {timeout_s:g} s")
        except ToolArgError:
            raise  # bad input: retrying won't help, tell the model
        except Exception as exc:  # the tool itself failed
            last = exc
        finally:
            pool.shutdown(wait=False)  # don't block on a stuck tool thread
    raise last  # type: ignore[misc]


def _content(value: Any) -> str:
    """A tool result as message text (JSON for structured values)."""
    from atlas.safety.provenance import wrap_data

    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return wrap_data(text)  # tool output is data, never instructions (Stage 13)


def _dry_run(tool: str, args: dict[str, Any], policy: Any) -> dict[str, Any] | None:
    """The "would do" result when ATLAS_DRY_RUN is on (audited), else None."""
    from atlas.safety.permissions import ToolPolicy, dry_run_enabled

    if not dry_run_enabled():
        return None
    if policy is None:
        from atlas.safety.permissions import Permissions

        policy = ToolPolicy("none", Permissions({}))
    return policy.dry_run(tool, args)


def _control_flow(exc: BaseException) -> bool:
    """LangGraph's interrupt()/Command signals (GraphBubbleUp): must propagate, not be caught."""
    return any(c.__name__ == "GraphBubbleUp" for c in type(exc).__mro__)


def run_tool_loop(
    llm: Any,
    messages: Sequence[ChatMessage],
    registry: ToolRegistry,
    approval_gate: ApprovalGate,
    max_iterations: int = 6,
    per_tool_retries: int = 1,
) -> ToolLoopResult:
    """Let the model use the registry's tools until it answers (or a limit is hit)."""
    convo = list(messages)
    steps: list[ToolStep] = []
    tools = registry.openai_tools()
    for _ in range(max_iterations):
        try:
            reply = llm.generate(convo, tools=tools, tool_choice="auto")
        except Exception as exc:
            if _control_flow(exc):
                raise
            return ToolLoopResult(f"ERROR: {exc!r}", steps, "error", convo)
        if not reply.tool_calls:  # a plain answer: done
            convo.append(ChatMessage("assistant", reply.text))
            return ToolLoopResult(reply.text, steps, "answer", convo)

        convo.append(ChatMessage("assistant", reply.text, tool_calls=reply.tool_calls))
        for call in reply.tool_calls:
            step = ToolStep(call["name"], call["arguments_json"])
            start = time.perf_counter()
            try:
                policy = getattr(registry, "policy", None)
                if policy is not None:  # Stage 13: the role must allow this tool at all
                    policy.check_permitted(call["name"], call["arguments_json"])
                args = registry.validate(call["name"], call["arguments_json"])
                step.args = args.model_dump()
                tool = registry.get(call["name"])
                if tool.side_effect:
                    # Stage 13 provenance rule: a destination (channel, recipient) must come
                    # from the user, not from retrieved or tool text. Checked before approval.
                    from atlas.safety.provenance import check_provenance

                    check_provenance(
                        tool.name, step.args, [m.content for m in convo if m.role == "user"]
                    )
                    step.approved = approval_gate.request(tool.name, step.args)
                    if not step.approved:
                        raise PermissionError("denied by user")
                    edited = getattr(approval_gate, "edited_args", None)
                    if edited:  # the approver changed the arguments (human-in-the-loop edit)
                        approval_gate.edited_args = None
                        args = registry.validate(call["name"], json.dumps(edited))
                        step.args = args.model_dump()
                    if policy is not None:
                        policy.check_rate(tool.name, step.args)  # PermissionError: rate limited
                    dry = _dry_run(tool.name, step.args, policy)
                    if dry is not None:  # ATLAS_DRY_RUN=1: describe the side effect, don't do it
                        step.result = dry
                        step.duration_s = time.perf_counter() - start
                        steps.append(step)
                        convo.append(
                            ChatMessage(
                                "tool", json.dumps(dry), tool_call_id=call["id"], name=call["name"]
                            )
                        )
                        continue
                step.result = _run_with_timeout(tool.func, args, tool.timeout_s, per_tool_retries)
                content = _content(step.result)
            except PermissionError as exc:
                step.error, content = str(exc), str(exc)
            except TimeoutError as exc:
                step.error, content = "timeout", f"error: {exc}"
            except Exception as exc:  # ToolArgError or a failing tool: the model sees why
                if _control_flow(exc):  # an approval interrupt: pause the graph here
                    raise
                step.error, content = str(exc), f"error: {exc}"
            step.duration_s = time.perf_counter() - start
            steps.append(step)
            convo.append(ChatMessage("tool", content, tool_call_id=call["id"], name=call["name"]))
    return ToolLoopResult("", steps, "max_iterations", convo)
