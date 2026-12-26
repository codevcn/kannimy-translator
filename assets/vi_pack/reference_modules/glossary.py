"""Glossary Manager for Chapter-Wide Terminology Consistency."""

from typing import Any
from kannan.translation.contracts import GlossaryEntry


class GlossaryManager:
    """
    Deterministic dictionary of terms ensuring strict precedence over LLM stylistic bias.
    """

    def __init__(self, initial_terms: dict[str, str] | list[GlossaryEntry] | None = None):
        self._terms: dict[str, GlossaryEntry] = {}

        if isinstance(initial_terms, dict):
            for src, tgt in initial_terms.items():
                self.add_term(src, tgt)
        elif isinstance(initial_terms, list):
            for entry in initial_terms:
                self.add_entry(entry)

    def add_term(self, source: str, target: str, notes: str | None = None) -> None:
        """Add a term pair (e.g. 'Aina Casar' -> 'Aina Casar')."""
        src_key = source.strip()
        self._terms[src_key] = GlossaryEntry(source=src_key, target=target.strip(), notes=notes)

    def add_entry(self, entry: GlossaryEntry) -> None:
        """Add a GlossaryEntry instance."""
        self._terms[entry.source.strip()] = entry

    def get_target(self, source: str) -> str | None:
        """Look up canonical target for a source term."""
        entry = self._terms.get(source.strip())
        return entry.target if entry else None

    def export_dict(self) -> dict[str, str]:
        """Export as flat dictionary for TranslationRequest."""
        return {entry.source: entry.target for entry in self._terms.values()}

    def find_matching_terms(self, text: str) -> dict[str, str]:
        """Find terms present in the given text snippet."""
        matches: dict[str, str] = {}
        text_lower = text.lower()
        for src, entry in self._terms.items():
            if src.lower() in text_lower:
                matches[src] = entry.target
        return matches

    def __len__(self) -> int:
        return len(self._terms)
