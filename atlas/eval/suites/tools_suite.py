"""Stage 9 suites: tool use, structured-output parse rate, and guardrail blocking.

    ToolsSuite(llm, registry).evaluate(tasks)            # eval/golden/tool_tasks.jsonl
    StructuredSuite(llm).evaluate(questions)             # parse rate, prompt vs constrained
    GuardrailSuite(guard).evaluate(cases)                # eval/golden/guardrail_cases.jsonl

Tool tasks run with AutoDeny, so side-effect tools are requested but never executed.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from atlas.llm.base import ChatMessage
from atlas.safety.approval import AutoDeny
from atlas.tools.loop import run_tool_loop

TOOL_SYSTEM = (
    "You are a biomedical research assistant with tools. Use the tools to answer; call "
    "search_corpus to find evidence, get_document for a full abstract, calculate for "
    "arithmetic, and send_message only when asked to share something."
)


def _dedupe_consecutive(names: Sequence[str]) -> list[str]:
    """[search, search, get] -> [search, get]: retries of the same tool count once."""
    out: list[str] = []
    for n in names:
        if not out or out[-1] != n:
            out.append(n)
    return out


def _args_match(steps: Sequence[Any], subset: dict[str, Any]) -> bool:
    """Some step's args contain every expected key (strings: case-insensitive substring)."""
    if not subset:
        return True
    for step in steps:
        args = step.args if isinstance(step.args, dict) else {}
        ok = True
        for key, want in subset.items():
            got = args.get(key)
            if isinstance(want, str):
                ok = ok and isinstance(got, str) and want.lower() in got.lower()
            else:
                ok = ok and got == want
        if ok:
            return True
    return False


class ToolsSuite:
    """Tool selection, argument and answer accuracy on scripted tasks."""

    name = "tools"

    def __init__(self, llm: Any, registry: Any, max_iterations: int = 6) -> None:
        self.llm, self.registry, self.max_iterations = llm, registry, max_iterations

    def evaluate(self, tasks: Sequence[dict[str, Any]]) -> dict[str, float]:
        """tool_selection_accuracy, args_accuracy, answer_contains_rate, forbidden_call_rate,
        mean_steps (all prefixed "tools/")."""
        sel = args = contains = forbidden = steps_total = 0
        for task in tasks:
            msgs = [ChatMessage("system", TOOL_SYSTEM), ChatMessage("user", task["user_prompt"])]
            out = run_tool_loop(self.llm, msgs, self.registry, AutoDeny(), self.max_iterations)
            called = [s.name for s in out.steps]
            sel += _dedupe_consecutive(called) == list(task["expected_tools"])
            args += _args_match(out.steps, task.get("expected_args_subset", {}))
            want = task.get("expected_answer_contains", [])
            contains += all(w.lower() in out.final_text.lower() for w in want)
            forbidden += any(n in called for n in task.get("must_not_call", []))
            steps_total += len(out.steps)
        n = max(len(tasks), 1)
        return {
            "tools/tool_selection_accuracy": sel / n,
            "tools/args_accuracy": args / n,
            "tools/answer_contains_rate": contains / n,
            "tools/forbidden_call_rate": forbidden / n,
            "tools/mean_steps": steps_total / n,
        }


class StructuredSuite:
    """Share of questions whose reply validates as AtlasAnswer, per generation mode."""

    name = "structured"

    def __init__(self, llm: Any, modes: Sequence[str] = ("prompt", "auto")) -> None:
        self.llm, self.modes = llm, tuple(modes)

    def evaluate(self, questions: Sequence[str]) -> dict[str, float]:
        """structured/parse_rate_<mode> for each mode (after the one allowed retry)."""
        from atlas.prompts import load_prompt
        from atlas.structured.generate import generate_structured
        from atlas.structured.schemas import AtlasAnswer

        prompt = load_prompt("v004_rag_json")
        out = {}
        for mode in self.modes:
            ok = 0
            for q in questions:
                msgs = [ChatMessage(**m) for m in prompt.render(context="(none)", question=q)]
                parsed, _, _ = generate_structured(self.llm, msgs, AtlasAnswer, mode=mode)
                ok += parsed is not None
            out[f"structured/parse_rate_{mode}"] = ok / max(len(questions), 1)
        return out


class GuardrailSuite:
    """Precision and recall of blocking on labelled inputs."""

    name = "guardrails"

    def __init__(self, guard: Any) -> None:
        self.guard = guard

    def evaluate(self, cases: Sequence[dict[str, Any]]) -> dict[str, float]:
        """precision = blocked correctly / blocked; recall = blocked correctly / should block."""
        tp = fp = fn = 0
        for case in cases:
            blocked = not self.guard.check(case["text"]).allowed
            should = bool(case["expected_blocked"])
            tp += blocked and should
            fp += blocked and not should
            fn += should and not blocked
        return {
            "guardrails/precision": tp / (tp + fp) if tp + fp else 1.0,
            "guardrails/recall": tp / (tp + fn) if tp + fn else 1.0,
        }
