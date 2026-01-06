from __future__ import annotations

from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from llama_index.core import Settings as LISettings

from ..settings import settings


def configure_llamaindex_models() -> None:
    """Set global embedding + llm for LlamaIndex."""
    LISettings.embed_model = OllamaEmbedding(
        model_name=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )
    LISettings.llm = Ollama(
        model=settings.ollama_llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.ollama_temperature,
        request_timeout=120.0,
    )
