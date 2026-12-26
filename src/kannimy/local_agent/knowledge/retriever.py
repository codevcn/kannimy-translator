"""Context-aware Native Vietnamese Knowledge Retriever with multi-word tag tokenization (C10, C11)."""

from __future__ import annotations

import re
from pathlib import Path

from .index import KnowledgeIndex
from .loader import load_native_vi_knowledge
from .models import KnowledgeBaseMetadata, KnowledgeEntry, KnowledgeStatus

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    """Split multi-word tags like 'School Life' or \"Girls' Love\" into lowercase matching tokens."""
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2}


class NativeViKnowledgeRetriever:
    """Match series tags/genre/relationships against canonical VI-* rules without crashing."""

    def __init__(
        self,
        kb_path: str | Path | None = None,
        entries: list[KnowledgeEntry] | None = None,
        metadata: KnowledgeBaseMetadata | None = None,
    ):
        if entries is not None:
            self._entries = list(entries)
            self._metadata = metadata or KnowledgeBaseMetadata(
                status=KnowledgeStatus.AVAILABLE if entries else KnowledgeStatus.EMPTY,
                entry_count=len(entries),
                path=str(kb_path) if kb_path else None,
            )
            self._status = self._metadata.status
        else:
            load_res = load_native_vi_knowledge(kb_path)
            self._status = load_res.status
            self._entries = load_res.entries
            self._metadata = load_res.metadata

        self._index = KnowledgeIndex(self._entries)

    @property
    def status(self) -> KnowledgeStatus:
        return self._status

    @property
    def metadata(self) -> KnowledgeBaseMetadata:
        return self._metadata

    @property
    def revision_sha256(self) -> str | None:
        return self._metadata.revision_sha256

    def get_by_id(self, entry_id: str) -> KnowledgeEntry | None:
        return self._index.get_by_id(entry_id)

    def retrieve(
        self,
        genre: str | None = None,
        tags: list[str] | None = None,
        categories: list[str] | None = None,
        character_relationships: list[str] | None = None,
        query: str | None = None,
        limit: int = 10,
    ) -> tuple[KnowledgeStatus, list[KnowledgeEntry]]:
        if self._status != KnowledgeStatus.AVAILABLE:
            return self._status, []

        search_tokens: set[str] = set()
        if genre:
            search_tokens.update(_tokenize(genre))
        if tags:
            for t in tags:
                search_tokens.update(_tokenize(t))
        if character_relationships:
            for rel in character_relationships:
                search_tokens.update(_tokenize(rel))
        if query:
            search_tokens.update(_tokenize(query))

        target_categories = {c.lower().strip() for c in (categories or []) if c.strip()}
        if not search_tokens and not target_categories:
            return KnowledgeStatus.AVAILABLE, self._entries[:limit]

        scored: list[tuple[float, KnowledgeEntry]] = []
        for entry in self._index.all_entries():
            if target_categories and entry.category.lower() not in target_categories:
                continue

            score = 0.0
            entry_tags: set[str] = set()
            for t in entry.tags:
                entry_tags.add(t.lower())
                entry_tags.update(_tokenize(t))
            score += len(entry_tags.intersection(search_tokens)) * 3.0

            if entry.category.lower() in search_tokens:
                score += 2.0

            content_lower = f"{entry.scenario} {entry.guidance}".lower()
            for tok in search_tokens:
                if len(tok) > 2 and tok in content_lower:
                    score += 1.0

            if score > 0.0:
                scored.append((score, entry))

        if not scored:
            return KnowledgeStatus.NO_RELEVANT_ENTRIES, []

        scored.sort(key=lambda x: (-x[0], x[1].id))
        return KnowledgeStatus.AVAILABLE, [entry for _, entry in scored[:limit]]

    @staticmethod
    def get_retrieved_ids(entries: list[KnowledgeEntry]) -> list[str]:
        return [e.id for e in entries]
