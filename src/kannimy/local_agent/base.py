"""Abstract interface for pluggable local translation agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..contracts import RegionsArtifact, TranslationRequest, TranslationResponse


@dataclass(frozen=True)
class AdapterCapabilities:
    name: str
    mode: str  # "file_handoff" | "cli"
    supports_chunking: bool = True
    supports_sequential_state: bool = True
    implemented: bool = True
    notes: str = ""


class LocalAgentAdapter(ABC):
    @property
    @abstractmethod
    def capabilities(self) -> AdapterCapabilities:
        """Describe adapter mode and support flags."""

    @abstractmethod
    def prepare_handoff(
        self,
        artifact: RegionsArtifact,
        *,
        series_dir: Path,
        chapter_id: str,
        series_reference: dict,
        lore_text: str = "",
        glossary: dict[str, str] | None = None,
        output_ns: str | None = None,
        continuity_summary: str = "",
        continuity_provenance: dict | None = None,
    ) -> list[TranslationRequest]:
        """Prepare ordered translation chunk request(s) under output/<chapter_id>/[ns/]handoff/."""

    @abstractmethod
    def submit_response(
        self,
        series_dir: Path,
        chapter_id: str,
        response_raw: str | dict,
        *,
        request_id: str | None = None,
        output_ns: str | None = None,
        replace: bool = False,
    ) -> TranslationResponse:
        """Strictly validate and persist a chunk response."""
