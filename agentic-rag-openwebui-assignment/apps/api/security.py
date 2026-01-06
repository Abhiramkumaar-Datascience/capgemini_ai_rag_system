from __future__ import annotations

from fastapi import Header, HTTPException
from ..core.settings import settings


async def verify_api_key(authorization: str | None = Header(default=None)) -> None:
    if not settings.api_require_api_key:
        return
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    # Expected format: Bearer <token>
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or parts[1] != (settings.api_key or ""):
        raise HTTPException(status_code=401, detail="Invalid API key")
