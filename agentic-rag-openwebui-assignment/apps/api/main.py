from __future__ import annotations

import time
import uuid
from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware

from .schemas import ChatCompletionRequest, ChatCompletionResponse, ChatCompletionChoice, ChatMessage
from .security import verify_api_key

from libs.core.logging import configure_logging
from libs.core.settings import settings
from libs.core.db import init_db, AsyncSessionLocal
from libs.core.memory import append_message, get_recent_messages
from libs.core.phoenix_instrumentation import setup_phoenix_tracing
from libs.core.rag.pipeline import RAGPipeline
from libs.core.agents.crew import AgenticRAGCrew


configure_logging(settings.log_level)
setup_phoenix_tracing()

app = FastAPI(title="Agentic RAG Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGPipeline()
rag.warmup()
crew = AgenticRAGCrew(rag)


@app.on_event("startup")
async def _startup() -> None:
    await init_db()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


def _extract_question(messages: list[ChatMessage]) -> str:
    # For OpenAI chat format, latest user message is question
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return messages[-1].content if messages else ""


def _history_as_text(chat_msgs: list[dict]) -> str:
    lines = []
    for m in chat_msgs:
        lines.append(f"{m['role']}: {m['content']}")
    return "\n".join(lines)


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(payload: ChatCompletionRequest, _=Depends(verify_api_key)) -> ChatCompletionResponse:
    # Conversation id: prefer user field; otherwise generate a stable id per request
    conversation_id = payload.user or f"anon-{uuid.uuid4().hex[:12]}"

    question = _extract_question(payload.messages)

    # Persist user message
    async with AsyncSessionLocal() as session:
        await append_message(session, conversation_id, "user", question)
        recent = await get_recent_messages(session, conversation_id, limit=12)

    history = _history_as_text(recent[:-1])  # exclude the latest user message (already in question)

    # Agentic response (CrewAI + RAG with citations)
    result = crew.run(question=question, history=history)

    # Persist assistant answer
    async with AsyncSessionLocal() as session:
        await append_message(session, conversation_id, "assistant", result.answer)

    resp = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=payload.model or settings.ollama_llm_model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=result.answer),
                finish_reason="stop",
            )
        ],
    )
    return resp


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("apps.api.main:app", host=settings.api_host, port=settings.api_port, reload=False)
