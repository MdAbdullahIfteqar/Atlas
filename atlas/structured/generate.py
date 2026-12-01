"""generate_structured: get a schema-valid JSON object out of any backend.

    answer, raw, attempts = generate_structured(llm, messages, AtlasAnswer)

How each backend is held to the schema (mode="auto"):
    vllm / llamacpp  OpenAI-style response_format {"type": "json_schema", ...}: vLLM enforces it
                     with guided decoding, llama-server turns it into a grammar.
    ollama           format = the JSON schema (Ollama constrains decoding to it).
    other / "prompt" the schema is described in the prompt and the reply parsed.
Either way the reply is validated with pydantic. On failure, one retry is made with the
validation error appended, so the model can fix it (max 2 attempts). It never raises for a
bad reply: it returns (None, raw_text, attempts) instead.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from atlas.llm.base import ChatMessage

MAX_ATTEMPTS = 2


def _constraint(llm: Any, schema: type[BaseModel]) -> dict[str, Any]:
    """Backend-specific generate() params that make the server enforce the schema."""
    from atlas.llm.ollama import OllamaClient
    from atlas.llm.openai_compat import OpenAICompatClient

    json_schema = schema.model_json_schema()
    if isinstance(llm, OpenAICompatClient):  # vLLM and llama.cpp
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": json_schema, "strict": True},
            }
        }
    if isinstance(llm, OllamaClient):
        return {"format": json_schema}
    return {}


def _json_instruction(schema: type[BaseModel]) -> str:
    """The prompt-mode instruction: reply with JSON only, matching this schema."""
    return (
        "Reply with ONLY a JSON object (no prose, no code fences) matching this JSON schema:\n"
        + json.dumps(schema.model_json_schema())
    )


def parse(text: str, schema: type[BaseModel]) -> BaseModel:
    """Validate the first {...} object in text (raises ValidationError / ValueError)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in the reply")
    return schema.model_validate_json(match.group(0))


def generate_structured(
    llm: Any,
    messages: Sequence[ChatMessage],
    schema: type[BaseModel],
    mode: str = "auto",
) -> tuple[BaseModel | None, str, int]:
    """(instance or None, last raw reply, attempts used)."""
    params = _constraint(llm, schema) if mode == "auto" else {}
    convo = list(messages)
    if not params:  # nothing enforces the schema server-side: describe it in the prompt
        convo.append(ChatMessage("user", _json_instruction(schema)))
    raw = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = llm.generate(convo, **params).text
        try:
            return parse(raw, schema), raw, attempt
        except (ValidationError, ValueError) as exc:
            # Show the model its own reply and what was wrong with it, then ask again.
            convo += [
                ChatMessage("assistant", raw),
                ChatMessage("user", f"That reply was invalid: {exc}. Reply with valid JSON only."),
            ]
    return None, raw, MAX_ATTEMPTS
