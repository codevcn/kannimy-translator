"""Deterministic glossary manager taking precedence over general style (C11)."""

from __future__ import annotations

import unicodedata
from pydantic import BaseModel


class GlossaryEntry(BaseModel):
    source: str
    target: str
    notes: str | None = None


class GlossaryManager:
    def __init__(self, initial_terms: dict[str, str] | list[GlossaryEntry] | None = None) -> None:
        self._terms: dict[str, GlossaryEntry] = {}
        if isinstance(initial_terms, dict):
            for src, tgt in initial_terms.items():
                self.add_term(src, tgt)
        elif isinstance(initial_terms, list):
            for entry in initial_terms:
                self.add_entry(entry)

    def add_term(self, source: str, target: str, notes: str | None = None) -> None:
        src_key = unicodedata.normalize("NFC", source.strip())
        tgt_val = unicodedata.normalize("NFC", target.strip())
        if not src_key:
            raise ValueError("Glossary source term cannot be empty.")
        self._terms[src_key] = GlossaryEntry(source=src_key, target=tgt_val, notes=notes)

    def add_entry(self, entry: GlossaryEntry) -> None:
        self.add_term(entry.source, entry.target, entry.notes)

    def get_target(self, source: str) -> str | None:
        key = unicodedata.normalize("NFC", source.strip())
        entry = self._terms.get(key)
        return entry.target if entry else None

    def export_dict(self) -> dict[str, str]:
        return {entry.source: entry.target for entry in self._terms.values()}

    def find_matching_terms(self, text: str) -> dict[str, str]:
        low = unicodedata.normalize("NFC", text).lower()
        return {src: entry.target for src, entry in self._terms.items() if src.lower() in low}

    def __len__(self) -> int:
        return len(self._terms)
