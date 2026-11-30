"""Tests for atlas.rag.llamaindex_engine (Commit 25): same answer as the LangChain chain."""

import pytest

from atlas.config import AtlasConfig, LLMConfig
from atlas.llm.fake import FakeLLM
from atlas.rag import pipeline
from atlas.rag.chain import build_rag_chain
from atlas.rag.llamaindex_engine import build_llamaindex_engine


def test_same_answer_as_langchain(stub_retriever, rag_prompt, answer) -> None:
    """Same retrieval + same model output -> same decision, citations and context order."""
    lc = build_rag_chain(stub_retriever, FakeLLM(responses=[answer]), prompt=rag_prompt)
    li = build_llamaindex_engine(
        None, None, FakeLLM(responses=[answer]), retriever=stub_retriever, prompt=rag_prompt
    )
    a, b = lc.invoke("q?"), li.query("q?")
    assert (a.decision, a.cited_ids) == (b.decision, b.cited_ids) == ("yes", ["d2::0"])
    assert [c["chunk_id"] for c in a.contexts] == [c["chunk_id"] for c in b.contexts]


@pytest.mark.parametrize("framework", ["langchain", "llamaindex"])
def test_config_picks_framework(framework: str, stub_retriever, monkeypatch) -> None:
    """rag.framework in the config decides which builder build_rag() calls."""
    called = []
    monkeypatch.setattr(
        pipeline, "build_rag_chain", lambda *a, **kw: called.append("langchain") or _Invokable()
    )
    import atlas.rag.llamaindex_engine as li

    monkeypatch.setattr(
        li,
        "build_llamaindex_engine",
        lambda *a, **kw: called.append("llamaindex") or _Invokable().invoke,
    )
    cfg = AtlasConfig(
        experiment_name="t",
        llm=LLMConfig(backend="fake", model="f"),
        prompt_id="v003_rag",
        rag={"framework": framework},
    )
    pipeline.build_rag(cfg, retriever=stub_retriever)
    assert called == [framework]


class _Invokable:
    """Stands in for an LCEL chain: build_rag returns its .invoke."""

    def invoke(self, question: str) -> None:
        return None
