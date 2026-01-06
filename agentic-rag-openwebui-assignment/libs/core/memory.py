from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from .db import Conversation, Message

async def ensure_conversation(session: AsyncSession, conversation_id: str) -> None:
    res = await session.execute(select(Conversation).where(Conversation.id == conversation_id))
    if res.scalar_one_or_none() is None:
        session.add(Conversation(id=conversation_id))
        await session.commit()

async def append_message(session: AsyncSession, conversation_id: str, role: str, content: str) -> None:
    await ensure_conversation(session, conversation_id)
    session.add(Message(conversation_id=conversation_id, role=role, content=content))
    await session.commit()

async def get_recent_messages(session: AsyncSession, conversation_id: str, limit: int = 12) -> list[dict]:
    res = await session.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
    )
    msgs = list(res.scalars())
    msgs.reverse()
    return [{"role": m.role, "content": m.content} for m in msgs]
