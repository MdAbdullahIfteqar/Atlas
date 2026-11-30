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
    llm = get_llm(cfg.llm)
    judge = None
    if settings.get("groundedness", True):  # on by default for the agent (Commit 73)
        from atlas.agents.nodes.answer import llm_groundedness_judge
        from atlas.config import LLMConfig

        judge_cfg = (cfg.eval or {}).get("judge")
        judge = llm_groundedness_judge(get_llm(LLMConfig(**judge_cfg)) if judge_cfg else llm)
    return AgentDeps(llm, retriever, None, registry, gate or AutoDeny(), settings, judge)
