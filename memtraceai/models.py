from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class MemoryKind(StrEnum):
    EVENT = "EVENT"
    FACT = "FACT"
    PREFERENCE = "PREFERENCE"


class Turn(BaseModel):
    role: str = Field(min_length=1)
    content: str = Field(min_length=1)


class ExtractedMemory(BaseModel):
    kind: MemoryKind
    content: str = Field(min_length=1)
    importance: float = Field(ge=1, le=10)
    entities: list[str] = Field(default_factory=list)


class AddTurnsRequest(BaseModel):
    agent_id: str = Field(min_length=1)
    turns: list[Turn]


class WriteResult(BaseModel):
    created: int = Field(default=0, ge=0)
    deduped: int = Field(default=0, ge=0)
    conflicted: int = Field(default=0, ge=0)


class RecallRequest(BaseModel):
    agent_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    top_k: int = 10
    max_tokens: int = 2000
    use_semantic: bool = True
    use_importance: bool = True
    use_decay: bool = True


class MemoryHit(BaseModel):
    id: int
    content: str
    kind: MemoryKind
    score: float
    importance: float
    created_at: datetime


class RecallResponse(BaseModel):
    memories: list[MemoryHit] = Field(default_factory=list)
    total_tokens: int = 0
    count: int = 0


class HealthResponse(BaseModel):
    status: str
    env: str
    version: str
