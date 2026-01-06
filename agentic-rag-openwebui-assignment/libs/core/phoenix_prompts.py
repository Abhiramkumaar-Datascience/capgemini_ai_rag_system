from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from phoenix.client import Client  # arize-phoenix-client
from .settings import settings


DEFAULT_CHAT_PROMPT = """You are a helpful, precise assistant.
You must answer using ONLY the provided context when available.
If the answer is not in the context, say you don't know and ask a clarifying question.

Return citations at the end in this format:
Sources:
- [1] <source>
- [2] <source>

Context:
{context}

Conversation so far:
{history}

User question:
{question}
"""


@dataclass(frozen=True)
class PromptTemplate:
    template: str
    identifier: str


class PhoenixPromptRegistry:
    """Prompt Hub wrapper: create + fetch latest prompt version."""

    def __init__(self) -> None:
        self._client = Client(base_url=settings.phoenix_api_base, api_key=settings.phoenix_api_key)

    def ensure_default_prompts(self) -> None:
        """Create the chat prompt if it doesn't exist yet."""
        prompt_id = settings.phoenix_prompt_id_chat
        try:
            _ = self._client.prompts.get(prompt_identifier=prompt_id)
            return
        except Exception:
            # Create v1
            self._client.prompts.create(
                prompt_identifier=prompt_id,
                template=DEFAULT_CHAT_PROMPT,
                description="Default agentic RAG chat prompt (v1).",
            )

    def get_chat_prompt(self) -> PromptTemplate:
        prompt_id = settings.phoenix_prompt_id_chat
        try:
            pv = self._client.prompts.get(prompt_identifier=prompt_id)
            return PromptTemplate(template=pv.template, identifier=prompt_id)
        except Exception:
            # fallback (still works even if phoenix is off)
            return PromptTemplate(template=DEFAULT_CHAT_PROMPT, identifier="fallback_default")
