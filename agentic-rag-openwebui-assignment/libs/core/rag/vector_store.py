from __future__ import annotations

from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core import StorageContext
from llama_index.core.schema import TextNode
from llama_index.core import VectorStoreIndex

from .settings import settings


def build_pgvector_store() -> PGVectorStore:
    # Uses psycopg sync URL for pgvector store
    return PGVectorStore.from_params(
        database=settings.postgres_db,
        host=settings.postgres_host,
        password=settings.postgres_password,
        port=settings.postgres_port,
        user=settings.postgres_user,
        table_name=settings.vector_table,
        embed_dim=settings.vector_dim,
    )


def build_index_from_nodes(nodes: list[TextNode]) -> VectorStoreIndex:
    vector_store = build_pgvector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex(nodes, storage_context=storage_context)


def load_index() -> VectorStoreIndex:
    vector_store = build_pgvector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_vector_store(vector_store=vector_store, storage_context=storage_context)
