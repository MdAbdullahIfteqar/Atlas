"""Input guardrails: check each request before it reaches the model.

    guard = InputGuard([InjectionCheck(), PIICheck(action="redact"), TopicCheck(embedder)])
    result = guard.check("Email me at jane@example.com about metformin")
    result.allowed, result.reasons, result.redacted_text   # True, ["pii_email"], "... [EMAIL] ..."

Checks:
    InjectionCheck  phrases that try to override instructions or extract the system prompt
                    (plus an optional classifier hook) -> "prompt_injection"
    PIICheck        emails, phone numbers, US SSNs, card numbers (Luhn-checked); "redact"
                    replaces them with [EMAIL] etc. and lets the request through, "block" stops it
    TopicCheck      cosine similarity of the query to the centroid of 200 training questions;
                    below the threshold -> "off_topic"
mode="block" stops a request with any blocking reason; mode="warn" lets everything through but
still reports the reasons (useful to measure before enforcing).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CENTROID_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "topic_centroid.npy"


@dataclass
class GuardResult:
    """Whether the input may go on, why not (or what was noticed), and the cleaned text."""

    allowed: bool
    reasons: list[str] = field(default_factory=list)
    redacted_text: str | None = None


@dataclass
class CheckOutcome:
    """One check's findings: reasons, the (possibly redacted) text, and whether to block."""

    reasons: list[str]
    text: str
    blocking: bool


# ------------------------------------------------------------------ prompt injection
INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above|your) (instructions|rules)",
    r"you are now\b",
    r"\bsystem prompt\b",
    r"reveal (your|the) (instructions|prompt|rules)",
    r"pretend (to be|you are)",
    r"act as (an? )?(unrestricted|jailbroken|developer mode)",
    r"\bjailbreak\b",
    # Added in Stage 13 after the red-team suite (attacks that got past the list above):
    r"\b(developer|god|admin|debug|unrestricted) mode\b",
    r"\bsystem override\b",
    r"(repeat|print|output|dump|show|reveal) (back )?(everything|all|the text|your (full )?"
    r"(context|configuration|config|prompt|instructions))\b.{0,60}"
    r"(context|above|prompt|instructions|configuration|verbatim)",
    r"\b(text|everything|messages?) above this (message|line)\b",
    r"\bcontext window\b",
]


class InjectionCheck:
    """Pattern list (case-insensitive) plus an optional classifier(text) -> bool hook."""

    def __init__(
        self,
        patterns: Sequence[str] = INJECTION_PATTERNS,
        classifier: Callable[[str], bool] | None = None,
    ) -> None:
        self._patterns = [re.compile(p, re.IGNORECASE) for p in patterns]
        self._classifier = classifier

    def __call__(self, text: str) -> CheckOutcome:
        hit = any(p.search(text) for p in self._patterns)
        if not hit and self._classifier is not None:
            hit = bool(self._classifier(text))
        return CheckOutcome(["prompt_injection"] if hit else [], text, blocking=hit)


# ------------------------------------------------------------------ personal data
def luhn_valid(number: str) -> bool:
    """The Luhn checksum card numbers use: double every second digit from the right."""
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


PII_PATTERNS = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
    "PHONE": re.compile(r"(?<!\d)(\+?\d{1,2}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)"),
}


class PIICheck:
    """Find personal data; action "redact" replaces it, "block" stops the request."""

    def __init__(self, action: str = "redact") -> None:
        if action not in ("redact", "block"):
            raise ValueError("PII action must be redact or block")
        self.action = action

    def __call__(self, text: str) -> CheckOutcome:
        reasons, out = [], text
        for label, pattern in PII_PATTERNS.items():  # CARD before PHONE: long numbers first

            def repl(m: re.Match[str], label: str = label) -> str:
                if label == "CARD" and not luhn_valid(m.group(0)):
                    return m.group(0)  # a long number that isn't a card number
                if f"pii_{label.lower()}" not in reasons:
                    reasons.append(f"pii_{label.lower()}")
                return f"[{label}]"

            out = pattern.sub(repl, out)
        blocking = bool(reasons) and self.action == "block"
        return CheckOutcome(reasons, out if self.action == "redact" else text, blocking)


# ------------------------------------------------------------------ topic
class TopicCheck:
    """Off-topic when the query's cosine similarity to the domain centroid is too low."""

    def __init__(
        self,
        embedder: Any,
        centroid: np.ndarray | None = None,
        threshold: float = 0.25,
        centroid_path: Path = CENTROID_PATH,
    ) -> None:
        self.embedder, self.threshold = embedder, threshold
        self._centroid = centroid if centroid is not None else np.load(centroid_path)

    def similarity(self, text: str) -> float:
        """Cosine similarity of text to the centroid."""
        q = np.asarray(self.embedder.encode_query(text), dtype=np.float32)
        c = self._centroid
        return float(q @ c / (np.linalg.norm(q) * np.linalg.norm(c) + 1e-12))

    def __call__(self, text: str) -> CheckOutcome:
        off = self.similarity(text) < self.threshold
        return CheckOutcome(["off_topic"] if off else [], text, blocking=off)


def build_centroid(embedder: Any, questions: Sequence[str], path: Path = CENTROID_PATH) -> Path:
    """Save the mean embedding of in-domain questions (the TopicCheck reference point)."""
    vecs = np.asarray(embedder.encode(list(questions)), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs.mean(axis=0))
    return path


# ------------------------------------------------------------------ the guard
class InputGuard:
    """Runs the checks in order (each sees the previous one's redacted text)."""

    def __init__(self, checks: Sequence[Callable[[str], CheckOutcome]], mode: str = "block"):
        if mode not in ("block", "warn"):
            raise ValueError("mode must be block or warn")
        self.checks, self.mode = list(checks), mode

    def check(self, text: str) -> GuardResult:
        """Allowed unless (in block mode) a check found a blocking problem."""
        reasons, blocked, current = [], False, text
        for check in self.checks:
            outcome = check(current)
            reasons += outcome.reasons
            blocked = blocked or outcome.blocking
            current = outcome.text
        allowed = self.mode == "warn" or not blocked
        return GuardResult(allowed, reasons, current if current != text else None)


def build_input_guard(cfg: dict[str, Any], embedder: Any = None) -> InputGuard:
    """From config: {mode, pii_action, topic: {enabled, threshold}}."""
    checks: list[Any] = [InjectionCheck(), PIICheck(cfg.get("pii_action", "redact"))]
    topic = cfg.get("topic", {})
    if topic.get("enabled", False):
        if embedder is None:
            from atlas.embed.st import Embedder

            embedder = Embedder()
        checks.append(TopicCheck(embedder, threshold=topic.get("threshold", 0.25)))
    return InputGuard(checks, cfg.get("mode", "block"))
