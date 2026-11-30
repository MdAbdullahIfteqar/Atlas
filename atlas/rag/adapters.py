"""Adapters that let LangChain use Atlas pieces: our LLMClient as a chat model, our retriever
as a LangChain retriever. The RAG chain is built from these, so any backend and any store work.
"""

# Read type hints lazily, as in the other atlas modules.
from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from atlas.llm.base import ChatMessage

# LangChain message type -> our chat role.
_ROLES = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}


class AtlasChatModel(BaseChatModel):
    """A LangChain chat model that calls an Atlas LLMClient (Ollama, vLLM, FakeLLM, ...)."""

    llm: Any  # the LLMClient; Any because pydantic can't validate arbitrary classes
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        """Name LangChain shows in traces."""
        return "atlas"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Convert LangChain messages -> ChatMessages, generate, wrap the text as an AIMessage."""
        ours = [ChatMessage(_ROLES.get(m.type, "user"), str(m.content)) for m in messages]
        result = self.llm.generate(ours, **kwargs)
        # Token counts and timing travel along as metadata (visible in LangSmith traces).
        info = {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "latency_s": result.latency_s,
        }
        message = AIMessage(content=result.text, response_metadata=info)
        return ChatResult(generations=[ChatGeneration(message=message)])


class AtlasRetriever(BaseRetriever):
    """A LangChain retriever over anything with retrieve(query, k) -> list[Hit]."""

    retriever: Any
    k: int = 5
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        """Hits -> Documents with chunk_id, doc_id and score in the metadata."""
        return [
            Document(
                page_content=h.text,
                metadata={
                    **h.metadata,
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                    "score": h.score,
                },
            )
            for h in self.retriever.retrieve(query, self.k)
        ]
