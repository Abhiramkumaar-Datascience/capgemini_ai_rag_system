from __future__ import annotations

from typing import Any

from llama_index.core.schema import NodeWithScore
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank

from ..settings import settings


def build_query_engine(index: VectorStoreIndex) -> RetrieverQueryEngine:
    retriever = index.as_retriever(similarity_top_k=settings.retrieval_top_k)
    postprocessors: list[Any] = []
    if settings.rerank_enabled:
        postprocessors.append(SentenceTransformerRerank(model=settings.rerank_model, top_n=settings.retrieval_top_k))
    return RetrieverQueryEngine(retriever=retriever, node_postprocessors=postprocessors)


def nodes_to_citations(nodes: list[NodeWithScore]) -> list[dict]:
    citations: list[dict] = []
    for i, n in enumerate(nodes, start=1):
        md = n.node.metadata or {}
        citations.append(
            {
                "idx": i,
                "source_name": md.get("source_name") or md.get("file_name") or md.get("source_path", "unknown"),
                "source_path": md.get("source_path", ""),
                "node_id": n.node.node_id,
                "score": float(n.score or 0.0),
            }
        )
    return citations
