"""atlas-retrieval: an MCP server that lets any MCP client search the corpus and get cited answers.

    atlas mcp serve retrieval                       # stdio (for Claude Desktop, Inspector, ...)
    atlas mcp serve retrieval --transport http      # streamable HTTP on http://127.0.0.1:8765/mcp

Tools:
    search(query, k=5)               -> [{chunk_id, doc_id, score, text}]
    get_chunk(chunk_id)              -> {chunk_id, doc_id, text}
    answer_with_citations(question)  -> AtlasAnswer as a dict (RAG + input/output guardrails)
Resource template: doc://{doc_id} -> the full abstract (text/plain)
Prompt: evidence_summary(topic) -> asks for a short cited summary

Built with the MCP Python SDK 2.x (MCPServer, the renamed FastMCP). The retriever and the RAG
pipeline are built once at startup from configs/default.yaml; tests inject stubs instead.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError

DEFAULT_CONFIG = "configs/default.yaml"
GUARDRAILS = {"input": {"mode": "block"}, "output": {"citations": True, "dosing": True}}


class Components:
    """What the server needs: a retriever, a question -> RagAnswer pipeline, chunk/doc lookup."""

    def __init__(
        self,
        retriever: Any,
        rag: Callable[[str], Any],
        chunks: dict[str, dict[str, Any]],
        docs: dict[str, str],
    ) -> None:
        self.retriever, self.rag, self.chunks, self.docs = retriever, rag, chunks, docs


def default_components(config_path: str = DEFAULT_CONFIG) -> Components:
    """Build the real retriever, the guarded RAG pipeline and the lookups from the config."""
    from atlas.config import load_config
    from atlas.ingest.corpus import load_corpus
    from atlas.jsonl import read_jsonl
    from atlas.rag.pipeline import build_rag
    from atlas.retrieve.indexes import ensure_chunks
    from atlas.retrieve.pipeline import build_retriever

    cfg = load_config(config_path)
    cfg = cfg.model_copy(update={"guardrails": {**GUARDRAILS, **cfg.guardrails}})
    retriever = build_retriever(cfg)
    chunker = (cfg.retrieval or {}).get("chunker", "fixed")
    chunks = {c["chunk_id"]: c for c in read_jsonl(ensure_chunks(chunker))}
    docs = {d["doc_id"]: d["text"] for d in load_corpus()}
    return Components(retriever, build_rag(cfg, retriever=retriever), chunks, docs)


def _answer_dict(ans: Any) -> dict[str, Any]:
    """A RagAnswer as an AtlasAnswer-shaped dict (the structured answer when there is one)."""
    if getattr(ans, "structured", None) is not None:
        return ans.structured.model_dump()
    return {
        "answer": ans.answer_text,
        "decision": ans.decision or "insufficient",
        "confidence": None,  # text mode has no self-reported confidence
        "cited_chunk_ids": list(ans.cited_ids),
    }


def build_server(components: Components | None = None) -> MCPServer:
    """The atlas-retrieval MCP server (components built from the default config if not given)."""
    parts = components or default_components()
    server = MCPServer(
        "atlas-retrieval",
        instructions="Search a PubMed abstract corpus and get answers with chunk citations.",
    )

    @server.tool()
    def search(query: str, k: int = 5) -> list[dict[str, Any]]:
        """Search the corpus; returns the k best chunks with ids, scores and text."""
        if not 1 <= k <= 20:
            raise ToolError("k must be between 1 and 20")
        return [
            {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "score": round(h.score, 4), "text": h.text}
            for h in parts.retriever.retrieve(query, k)
        ]

    @server.tool()
    def get_chunk(chunk_id: str) -> dict[str, Any]:
        """Get one chunk by its id (as returned by search)."""
        chunk = parts.chunks.get(chunk_id)
        if chunk is None:
            raise ToolError(f"chunk {chunk_id!r} not found")
        return {"chunk_id": chunk_id, "doc_id": chunk["doc_id"], "text": chunk["text"]}

    @server.tool()
    def answer_with_citations(question: str) -> dict[str, Any]:
        """Answer a biomedical question from the corpus, citing chunk ids (guardrails on)."""
        return _answer_dict(parts.rag(question))

    @server.resource("doc://{doc_id}", mime_type="text/plain")
    def document(doc_id: str) -> str:
        """The full abstract of a document."""
        if doc_id not in parts.docs:
            raise ResourceError(f"document {doc_id!r} not found")
        return parts.docs[doc_id]

    @server.prompt()
    def evidence_summary(topic: str) -> str:
        """A prompt asking for a short, cited evidence summary on a topic."""
        return (
            f"Find the evidence on {topic} with the search tool, then write a 3-5 sentence "
            "summary. Cite every claim with its chunk id in square brackets, and end with "
            "'Answer: yes', 'Answer: no' or 'Answer: maybe'."
        )

    return server
