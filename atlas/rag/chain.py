"""RAG with LangChain (LCEL): retrieve -> format context -> prompt -> LLM -> parse.

    chain = build_rag_chain(retriever, llm)          # prompt v003_rag (the default), top 5 chunks
    answer = chain.invoke("Does metformin reduce cancer risk?")
    answer.decision, answer.cited_ids                # "yes", ["pmid-123::0"]

The context is a list of "[chunk_id] text" blocks in rank order. The model is asked to cite
chunk ids in square brackets. Citations that are not among the retrieved chunks are dropped, so
a made-up id can never look like evidence.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from atlas.eval.closed_book import extract_decision
from atlas.prompts import Prompt, load_prompt

# A citation: "[" + chunk id ("anything::digits") + "]", e.g. [pmid-21645374::0].
CITATION = re.compile(r"\[([^\]]+::\d+)\]")


@dataclass
class RagAnswer:
    """What a RAG pipeline returns, whichever framework built it."""

    answer_text: str
    decision: str | None  # "yes" | "no" | "maybe" | None when it couldn't be parsed
    cited_ids: list[str] = field(default_factory=list)  # only ids that were really retrieved
    contexts: list[dict[str, Any]] = field(default_factory=list)  # retrieved chunks, rank order
    structured: Any = None  # the AtlasAnswer when rag.output is json (None otherwise)


def format_context(docs: list[Any]) -> str:
    """LangChain Documents -> "[chunk_id] text" blocks separated by blank lines, in rank order."""
    return "\n\n".join(f"[{d.metadata['chunk_id']}] {d.page_content}" for d in docs)


def parse_answer(text: str, contexts: list[dict[str, Any]]) -> RagAnswer:
    """Pull the decision and the valid citations out of the model's answer."""
    retrieved = {c["chunk_id"] for c in contexts}
    # dict.fromkeys: unique, in first-mention order. Unknown (hallucinated) ids are dropped.
    cited = [cid for cid in dict.fromkeys(CITATION.findall(text)) if cid in retrieved]
    return RagAnswer(text, extract_decision(text), cited, contexts)


def docs_to_contexts(docs: list[Any]) -> list[dict[str, Any]]:
    """Documents -> plain dicts kept in the answer (and in eval predictions)."""
    return [
        {
            "chunk_id": d.metadata["chunk_id"],
            "doc_id": d.metadata.get("doc_id"),
            "score": d.metadata.get("score"),
            "text": d.page_content,
        }
        for d in docs
    ]


def build_rag_chain(
    retriever: Any,
    llm: Any,
    prompt_id: str = "v003_rag",
    k: int = 5,
    prompt: Prompt | None = None,
    context_budget: int | None = None,
) -> Any:
    """An LCEL runnable: chain.invoke(question) -> RagAnswer.

    context_budget (Stage 13): the generate call's token budget. Chunks are cut and the
    lowest-ranked dropped so prompt + context fit (atlas.context.builder); None = no limit.

    retriever: a LangChain BaseRetriever, or anything with retrieve(query, k) (gets wrapped).
    llm: an Atlas LLMClient. prompt: overrides prompt_id (tests pass a custom one).
    """
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

    from atlas.rag.adapters import AtlasChatModel, AtlasRetriever

    if isinstance(retriever, BaseRetriever):
        lc_retriever = retriever
    else:
        lc_retriever = AtlasRetriever(retriever=retriever, k=k)
    tmpl = prompt or load_prompt(prompt_id)

    def to_messages(inp: dict[str, Any]) -> list[Any]:
        """Render our versioned prompt with the formatted context and the question."""
        rendered = tmpl.render(context=format_context(inp["docs"]), question=inp["question"])
        cls = {"system": SystemMessage, "user": HumanMessage}
        return [cls[m["role"]](content=m["content"]) for m in rendered]

    def fit(inp: dict[str, Any]) -> dict[str, Any]:
        """Keep only the chunks that fit the budget (best-ranked first, each cut if long)."""
        if not context_budget:
            return inp
        from langchain_core.documents import Document

        from atlas.context.builder import ContextBuilder

        builder = ContextBuilder(budgets={"generate": context_budget})
        reserved = sum(
            builder.tok.count(m["content"])
            for m in tmpl.render(context="", question=inp["question"])
        )
        docs = [
            {"id": d.metadata["chunk_id"], "text": d.page_content, "_doc": d} for d in inp["docs"]
        ]
        kept, _, _ = builder.fit_documents("generate", docs, reserved)
        fitted = [Document(page_content=k["text"], metadata=k["_doc"].metadata) for k in kept]
        return {**inp, "docs": fitted}

    def to_answer(inp: dict[str, Any]) -> RagAnswer:
        """Parse {question, docs, answer} into a RagAnswer."""
        return parse_answer(inp["answer"], docs_to_contexts(inp["docs"]))

    # 1. Run the retriever on the question, keeping the question too: {question, docs}.
    # 2. Add "answer": prompt messages -> chat model -> plain string.
    # 3. Parse everything into a RagAnswer.
    return (
        RunnableParallel(question=RunnablePassthrough(), docs=lc_retriever)
        | RunnableLambda(fit)
        | RunnablePassthrough.assign(
            answer=RunnableLambda(to_messages) | AtlasChatModel(llm=llm) | StrOutputParser()
        )
        | RunnableLambda(to_answer)
    )
