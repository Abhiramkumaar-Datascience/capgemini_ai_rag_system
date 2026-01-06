from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # App
    app_env: str = Field(default="local", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="APP_LOG_LEVEL")

    # DB
    postgres_host: str = Field(default="postgres", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="ragdb", alias="POSTGRES_DB")
    postgres_user: str = Field(default="raguser", alias="POSTGRES_USER")
    postgres_password: str = Field(default="ragpass", alias="POSTGRES_PASSWORD")
    database_url: str | None = Field(default=None, alias="DATABASE_URL")

    # Vector store
    vector_table: str = Field(default="li_vectors", alias="VECTOR_TABLE")
    vector_dim: int = Field(default=768, alias="VECTOR_DIM")
    retrieval_top_k: int = Field(default=6, alias="RETRIEVAL_TOP_K")
    rerank_enabled: bool = Field(default=False, alias="RERANK_ENABLED")
    rerank_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2", alias="RERANK_MODEL")

    # Ollama
    ollama_base_url: str = Field(default="http://ollama:11434", alias="OLLAMA_BASE_URL")
    ollama_llm_model: str = Field(default="llama3.1", alias="OLLAMA_LLM_MODEL")
    ollama_embed_model: str = Field(default="nomic-embed-text", alias="OLLAMA_EMBED_MODEL")
    ollama_temperature: float = Field(default=0.2, alias="OLLAMA_TEMPERATURE")

    # Phoenix
    phoenix_enable: bool = Field(default=True, alias="PHOENIX_ENABLE")
    phoenix_collector_endpoint: str = Field(default="http://phoenix:6006", alias="PHOENIX_COLLECTOR_ENDPOINT")
    phoenix_project_name: str = Field(default="agentic-rag", alias="PHOENIX_PROJECT_NAME")
    phoenix_api_base: str = Field(default="http://phoenix:6006", alias="PHOENIX_API_BASE")
    phoenix_api_key: str | None = Field(default=None, alias="PHOENIX_API_KEY")
    phoenix_prompt_id_chat: str = Field(default="agentic_rag_chat_v1", alias="PHOENIX_PROMPT_ID_CHAT")

    # API
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_require_api_key: bool = Field(default=False, alias="API_REQUIRE_API_KEY")
    api_key: str | None = Field(default=None, alias="API_KEY")

    # Indexing
    docs_input_dir: str = Field(default="/app/data/raw", alias="DOCS_INPUT_DIR")
    chunk_size: int = Field(default=900, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")

    def build_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    def build_sync_database_url(self) -> str:
        # For LlamaIndex / PGVector which typically uses sync psycopg
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
