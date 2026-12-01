"""Build the agent's dependencies from an Atlas config.

    deps = build_deps(load_config("configs/default.yaml"), gate=CLIApprove())
    graph = build_agent_graph(deps)

Tools: the built-in registry, plus every MCP tool when an MCPManager is given (Stage 10).
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from atlas.agents.state import AgentDeps
from atlas.config import AtlasConfig

AGENT_TOPIC_THRESHOLD = 0.02
DEFAULT_EMBED = "sentence-transformers/all-MiniLM-L6-v2"


def build_deps(cfg: AtlasConfig, gate: Any = None, mcp_manager: Any = None) -> AgentDeps:
    """LLM, retriever (hybrid + rerank by default), tool registry and settings from cfg."""
    from atlas.llm.factory import get_llm
    from atlas.retrieve.pipeline import build_retriever
    from atlas.safety.approval import AutoDeny
    from atlas.tools.builtin import CorpusTools, builtin_registry

    retriever = build_retriever(cfg) if cfg.retrieval else None
    registry = builtin_registry(CorpusTools(retriever))
    if mcp_manager is not None:
        from atlas.mcp_client.bridge import register_mcp_tools

        register_mcp_tools(registry, mcp_manager)
    settings = {"k": (cfg.retrieval or {}).get("k", 5), **cfg.agent}
    if settings.get(
        "role"
    ):  # Stage 13: tools limited to the role (configs/safety/permissions.yaml)
        import os

        from atlas.safety.permissions import Permissions, ToolPolicy

        limiter = None
        if os.environ.get("REDIS_URL"):
            import redis

            from atlas.safety.ratelimit import RateLimiter

            limiter = RateLimiter(redis.Redis.from_url(os.environ["REDIS_URL"]))
        registry.policy = ToolPolicy(settings["role"], Permissions.from_file(), limiter)
    from atlas.harness.fallback import build_fallback

    llm = build_fallback(cfg)  # the primary, or a FallbackLLM chain when harness.fallback is set
    judge = None
    if settings.get("groundedness", True):  # on by default for the agent (Commit 73)
        from atlas.agents.nodes.answer import llm_groundedness_judge
        from atlas.config import LLMConfig

        judge_cfg = (cfg.eval or {}).get("judge")
        judge = llm_groundedness_judge(get_llm(LLMConfig(**judge_cfg)) if judge_cfg else llm)
    from atlas.guardrails.input import build_input_guard

    # Injection + PII + off-topic by default (the topic check needs the Stage 9 centroid).
    # Topic threshold 0.02, not the Stage 9 default 0.25: measured on 300 test questions,
    # 0.25 blocked ~40% of real biomedical questions (median similarity 0.29, p1 0.03), while
    # clearly off-topic prompts score <= 0.01.
    topic = {"enabled": True, "threshold": AGENT_TOPIC_THRESHOLD}
    guard_cfg = cfg.guardrails.get("input") or {"mode": "block", "topic": topic}
    deps = AgentDeps(llm, retriever, None, registry, gate or AutoDeny(), settings, judge)
    from atlas.retrieve.pipeline import _make_embedder

    # The topic check's embedder: the embed service when EMBED_URL is set (no torch in the API).
    embed_model = (cfg.retrieval or {}).get("embed", {}).get("model", DEFAULT_EMBED)
    topic_on = guard_cfg.get("topic", {}).get("enabled")
    deps.input_guard = build_input_guard(
        guard_cfg, _make_embedder(embed_model) if topic_on else None
    )
    return deps
