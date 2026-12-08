from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    session_id: str | None = None
    filters: dict = Field(default_factory=dict)
    profile: str | None = None


class IngestRequest(BaseModel):
    path: str
    tenant_id: str | None = None
    acl: list[str] | None = None
