"""Tests for atlas.llm.transformers_backend (Commit 10). Marked slow: downloads a tiny model.

Run: `uv sync --extra hf`, then `uv run pytest tests/llm/test_transformers_backend.py -m slow`.
The tiny model has random weights, so its text is gibberish: only the result's shape is tested.
"""

from types import SimpleNamespace

import pytest

from atlas.llm.base import ChatMessage
from atlas.llm.transformers_backend import TransformersClient, _format_prompt

# pytestmark applies the marker to every test in this file.
pytestmark = pytest.mark.slow

# A few-MB Llama-shaped model with random weights, made by Hugging Face for tests.
TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
HELLO = [ChatMessage("user", "hello")]


def test_tiny_model_generates() -> None:
    """The tiny model returns text, reports its backend, and respects max_tokens."""
    result = TransformersClient(TINY, device="cpu").generate(HELLO, max_tokens=8)
    assert isinstance(result.text, str)
    assert result.backend == "transformers"
    assert result.completion_tokens is not None and result.completion_tokens <= 8
    assert result.prompt_tokens and result.prompt_tokens > 0


def test_fallback_format_without_chat_template() -> None:
    """A tokenizer with no chat template gets plain "role: content" lines."""
    no_template = SimpleNamespace(chat_template=None)  # stands in for such a tokenizer
    prompt = _format_prompt(no_template, HELLO)
    assert "user: hello" in prompt
    assert prompt.endswith("assistant:")  # the cue for the model to answer
