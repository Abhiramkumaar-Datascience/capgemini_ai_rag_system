from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llama_index.core import Document
from llama_index.core.schema import NodeWithScore

from .llamaindex_factory import configure_llamaindex_models
from .vector_store import load_index
from .retriever import build_query_engine, nodes_to_citations
from ..phoenix_prompts import PhoenixPromptRegistry
from ..settings import settings


@dataclass
class RAGResult:
    answer: str
    citations: list[dict]
    contexts: list[str]


class RAGPipeline:
    def __init__(self) -> None:
        configure_llamaindex_models()
        self._index = load_index()
        self._qe = build_query_engine(self._index)
        self._prompts = PhoenixPromptRegistry()

    def warmup(self) -> None:
        # Ensure default prompt exists in Phoenix prompt hub (if phoenix is enabled & reachable)
        if settings.phoenix_enable:
            try:
                self._prompts.ensure_default_prompts()
            except Exception:
                # fall back silently
                pass

    def retrieve(self, question: str) -> list[NodeWithScore]:
        # Use retriever directly to also return nodes for citations
        return self._index.as_retriever(similarity_top_k=settings.retrieval_top_k).retrieve(question)

    def answer(self, question: str, history: str = "") -> RAGResult:
        # Retrieve context nodes
        nodes = self.retrieve(question)
        contexts = [n.node.get_content(metadata_mode="all") for n in nodes]
        citations = nodes_to_citations(nodes)

        # Prompt template from Phoenix
        prompt = self._prompts.get_chat_prompt().template
        context_block = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts)])

        rendered = prompt.format(context=context_block, history=history, question=question)

        # Use QueryEngine to produce final answer (LLM call)
        # We pass the rendered prompt as a query to keep skeleton simple; you can implement a custom PromptTemplate too.
        resp = self._qe.query(rendered)

        answer_text = str(resp)

        # Append citations section for UI
        if citations:
            sources_lines = ["Sources:"]
            for c in citations:
                sources_lines.append(f"- [{c['idx']}] {c['source_name']}")
            answer_text = answer_text.rstrip() + "\n\n" + "\n".join(sources_lines)

        return RAGResult(answer=answer_text, citations=citations, contexts=contexts)
