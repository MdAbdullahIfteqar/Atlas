"""Tests for atlas.rag.chain (Commit 23), with the stub retriever and FakeLLM from conftest.py."""

from atlas.llm.fake import FakeLLM
from atlas.rag.chain import build_rag_chain


def test_decision_citations_and_contexts(stub_retriever, rag_prompt, answer) -> None:
    """The answer's decision and citation are parsed; the 3 contexts keep rank order."""
    chain = build_rag_chain(stub_retriever, FakeLLM(responses=[answer]), prompt=rag_prompt)
    result = chain.invoke("Does metformin help?")
    assert result.decision == "yes"
    assert result.cited_ids == ["d2::0"]
    assert [c["chunk_id"] for c in result.contexts] == ["d1::0", "d2::0", "d3::0"]


def test_prompt_lists_context_in_rank_order(stub_retriever, rag_prompt) -> None:
    """With an echoing LLM, the answer is the rendered user message: d1 before d2 before d3."""
    answer = build_rag_chain(stub_retriever, FakeLLM(echo=True), prompt=rag_prompt).invoke("q?")
    text = answer.answer_text
    assert text.index("[d1::0]") < text.index("[d2::0]") < text.index("[d3::0]")


def test_unknown_citation_dropped(stub_retriever, rag_prompt) -> None:
    """A cited id that wasn't retrieved (hallucinated) is removed from cited_ids."""
    llm = FakeLLM(responses=["See [d9::0] and [d1::0].\nAnswer: no"])
    answer = build_rag_chain(stub_retriever, llm, prompt=rag_prompt).invoke("q?")
    assert answer.cited_ids == ["d1::0"]
