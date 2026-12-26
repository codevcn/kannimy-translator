"""Codex CLI adapter stub (deferred post-v1 per architecture)."""

from __future__ import annotations

from pathlib import Path

from ...contracts import RegionsArtifact, TranslationRequest, TranslationResponse
from ..base import AdapterCapabilities, LocalAgentAdapter


class CodexCliAdapterStub(LocalAgentAdapter):
    @property
    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name="codex_cli",
            mode="cli",
            implemented=False,
            notes="Stub only — làm sau (post-v1).",
        )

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
    ) -> list[TranslationRequest]:
        raise NotImplementedError("CodexCliAdapter is deferred post-v1.")

    def submit_response(
        self,
        series_dir: Path,
        chapter_id: str,
        response_raw: str | dict,
        *,
        request_id: str | None = None,
        output_ns: str | None = None,
    ) -> TranslationResponse:
        raise NotImplementedError("CodexCliAdapter is deferred post-v1.")
