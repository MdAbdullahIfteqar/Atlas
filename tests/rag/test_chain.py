"""Tests for atlas.rag.chain (Commit 23), with a stub retriever and FakeLLM."""

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from atlas.llm.fake import FakeLLM
from atlas.prompts import Prompt
from atlas.rag.chain import build_rag_chain

# A minimal prompt with the two placeholders the chain fills (v003_rag arrives in Commit 24).
PROMPT = Prompt(
    id="test_rag",
    version="1.0.0",
    description="",
    system="Answer from the context.",
    template="Context:\n{context}\n\nQuestion: {question}",
)


class StubRetriever(BaseRetriever):
    """Always returns the same three documents, d1 first."""

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [
            Document(page_content=f"text {i}", metadata={"chunk_id": f"d{i}::0", "doc_id": f"d{i}"})
            for i in (1, 2, 3)
        ]


def test_decision_citations_and_contexts() -> None:
    """The answer's decision and citation are parsed; the 3 contexts keep rank order."""
    llm = FakeLLM(responses=["Metformin lowers risk [d2::0].\nAnswer: yes"])
    answer = build_rag_chain(StubRetriever(), llm, prompt=PROMPT).invoke("Does metformin help?")
    assert answer.decision == "yes"
    assert answer.cited_ids == ["d2::0"]
    assert [c["chunk_id"] for c in answer.contexts] == ["d1::0", "d2::0", "d3::0"]


def test_prompt_lists_context_in_rank_order() -> None:
    """With an echoing LLM, the answer is the rendered user message: d1 before d2 before d3."""
    answer = build_rag_chain(StubRetriever(), FakeLLM(echo=True), prompt=PROMPT).invoke("q?")
    text = answer.answer_text
    assert text.index("[d1::0]") < text.index("[d2::0]") < text.index("[d3::0]")


def test_unknown_citation_dropped() -> None:
    """A cited id that wasn't retrieved (hallucinated) is removed from cited_ids."""
    llm = FakeLLM(responses=["See [d9::0] and [d1::0].\nAnswer: no"])
    answer = build_rag_chain(StubRetriever(), llm, prompt=PROMPT).invoke("q?")
    assert answer.cited_ids == ["d1::0"]
