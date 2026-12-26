"""Data models and 5 runtime states for Native Vietnamese Knowledge Base (C10)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class KnowledgeStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    EMPTY = "EMPTY"
    MISSING = "MISSING"
    INVALID = "INVALID"
    NO_RELEVANT_ENTRIES = "NO_RELEVANT_ENTRIES"


class KnowledgeEntry(BaseModel):
    id: str = Field(description="Stable identifier e.g. VI-PRONOUN-001")
    category: str = Field(description="Category e.g. pronoun, emotion, royal, romance, sfx")
    tags: list[str] = Field(default_factory=list)
    scenario: str = ""
    avoid: list[str] = Field(default_factory=list)
    prefer: list[str] = Field(default_factory=list)
    guidance: str = ""


class KnowledgeBaseMetadata(BaseModel):
    status: KnowledgeStatus
    revision_sha256: str | None = None
    entry_count: int = 0
    path: str | None = None
