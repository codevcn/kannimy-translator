"""Data Models and Runtime States for Native Vietnamese Knowledge Base."""

from enum import Enum
from pathlib import Path
from pydantic import BaseModel, Field


class KnowledgeStatus(str, Enum):
    """5 Runtime states for Knowledge Base availability per Lead Architect Gate P3.6."""

    AVAILABLE = "AVAILABLE"                      # File exists, parsed successfully, >=1 entries
    EMPTY = "EMPTY"                              # File exists, but 0 entries / whitespace only
    MISSING = "MISSING"                          # File does not exist on disk
    INVALID = "INVALID"                          # File exists but is malformed / syntax corrupted
    NO_RELEVANT_ENTRIES = "NO_RELEVANT_ENTRIES"  # Valid KB, but 0 entries match current query/context


class KnowledgeEntry(BaseModel):
    """A single stable knowledge entry encoding native phrasing guidance."""

    id: str = Field(description="Stable identifier e.g. VI-PRONOUN-001, VI-ANGER-003")
    category: str = Field(description="Category e.g. pronoun, emotion, royal, romance, sfx")
    tags: list[str] = Field(default_factory=list, description="Search and matching tags")
    scenario: str = Field(default="", description="Narrative context description")
    avoid: list[str] = Field(default_factory=list, description="Phrases to avoid (translationese / machine MT)")
    prefer: list[str] = Field(default_factory=list, description="Recommended native spoken Vietnamese phrases")
    guidance: str = Field(default="", description="Instruction and cadence summary")


class KnowledgeBaseMetadata(BaseModel):
    """Metadata tracking knowledge base provenance and cryptographic revision."""

    status: KnowledgeStatus
    revision_sha256: str | None = None
    entry_count: int = 0
    path: str | None = None
