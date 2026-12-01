"""The same RAG pipeline built with LlamaIndex, to compare frameworks on identical inputs.

    engine = build_llamaindex_engine(store, embedder, llm)     # prompt v003_rag, top 5 chunks
    answer = engine.query("Does metformin reduce cancer risk?")  # -> RagAnswer

Pieces (all LlamaIndex classes wrapping our own components):
    AtlasLlamaLLM        CustomLLM around our LLMClient
    AtlasLlamaRetriever  BaseRetriever around our retriever (retrieve(query, k) -> Hits)
    RetrieverQueryEngine with a PromptTemplate rendered from our prompt registry

The answer is parsed with the same parse_answer as the LangChain chain, so both return the same
RagAnswer for the same retrieval results and model output.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from llama_index.core import PromptTemplate
from llama_index.core.base.llms.types import CompletionResponseGen
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle, TextNode

from atlas.llm.base import ChatMessage
from atlas.prompts import Prompt, load_prompt
from atlas.rag.chain import RagAnswer, parse_answer


class AtlasLlamaLLM(CustomLLM):
    """A LlamaIndex LLM that sends the rendered prompt to an Atlas LLMClient as one user message."""

    llm: Any = None
    context_window: int = 8192  # used by LlamaIndex to decide how much context fits
    num_output: int = 512

    @property
    def metadata(self) -> LLMMetadata:
        """Model limits LlamaIndex reads when packing context."""
        return LLMMetadata(context_window=self.context_window, num_output=self.num_output)

    @llm_completion_callback()  # records the call in LlamaIndex's callback/trace system
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        """One completion: our LLMClient answers the prompt."""
        result = self.llm.generate([ChatMessage("user", prompt)])
        return CompletionResponse(text=result.text)

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        """Streaming, via our LLMClient.stream(): yields the growing text."""
        text = ""
        for piece in self.llm.stream([ChatMessage("user", prompt)]):
            text += piece
            yield CompletionResponse(text=text, delta=piece)


class AtlasLlamaRetriever(BaseRetriever):
    """A LlamaIndex retriever over anything with retrieve(query, k) -> list[Hit]."""

    def __init__(self, retriever: Any, k: int = 5) -> None:
        super().__init__()
        self._retriever, self._k = retriever, k

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        """Hits -> nodes. The node text carries the "[chunk_id] " tag the prompt asks to cite."""
        nodes = []
        for h in self._retriever.retrieve(query_bundle.query_str, self._k):
            node = TextNode(
                text=f"[{h.chunk_id}] {h.text}",
                id_=h.chunk_id,
                metadata={"chunk_id": h.chunk_id, "doc_id": h.doc_id, "raw_text": h.text},
                # Keep the metadata out of the prompt: the tag in the text is enough.
                excluded_llm_metadata_keys=["chunk_id", "doc_id", "raw_text"],
            )
            nodes.append(NodeWithScore(node=node, score=h.score))
        return nodes


def _template(prompt: Prompt) -> PromptTemplate:
    """Our prompt -> a LlamaIndex template ({context}/{question} -> {context_str}/{query_str})."""
    body = prompt.template.replace("{context}", "{context_str}").replace(
        "{question}", "{query_str}"
    )
    # A completion prompt has no separate system message, so the system text goes first.
    return PromptTemplate(f"{prompt.system}\n\n{body}" if prompt.system else body)


class LlamaIndexRagEngine:
    """Wraps a RetrieverQueryEngine so query() returns our RagAnswer."""

    def __init__(self, engine: RetrieverQueryEngine) -> None:
        self.engine = engine

    def query(self, question: str) -> RagAnswer:
        """Run the engine and parse its answer exactly like the LangChain chain does."""
        response = self.engine.query(question)
        contexts = [
            {
                "chunk_id": n.node.metadata["chunk_id"],
                "doc_id": n.node.metadata.get("doc_id"),
                "score": n.score,
                "text": n.node.metadata.get("raw_text", n.node.get_content(MetadataMode.NONE)),
            }
            for n in response.source_nodes  # in retrieval (rank) order
        ]
        return parse_answer(str(response), contexts)

    __call__ = query  # so an engine can be used like the chain's invoke function


def build_llamaindex_engine(
    store: Any,
    embedder: Any,
    llm: Any,
    prompt_id: str = "v003_rag",
    k: int = 5,
    retriever: Any | None = None,
    prompt: Prompt | None = None,
) -> LlamaIndexRagEngine:
    """RAG with LlamaIndex over our store + embedder (or a ready retriever) and LLMClient."""
    if retriever is None:
        from atlas.retrieve.semantic import SemanticRetriever

        retriever = SemanticRetriever(embedder, store)
    tmpl = prompt or load_prompt(prompt_id)
    engine = RetrieverQueryEngine.from_args(
        retriever=AtlasLlamaRetriever(retriever, k=k),
        llm=AtlasLlamaLLM(llm=llm),
        text_qa_template=_template(tmpl),
        # simple_summarize: put all retrieved chunks into ONE prompt and call the LLM once,
        # like the LangChain chain (the default "compact" mode may call it several times).
        response_mode="simple_summarize",
    )
    return LlamaIndexRagEngine(engine)
