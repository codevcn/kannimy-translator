"""Context-Aware Native Vietnamese Knowledge Retriever."""

from pathlib import Path
from typing import Any
from kannan.translation.knowledge.index import KnowledgeIndex
from kannan.translation.knowledge.loader import load_native_vi_knowledge
from kannan.translation.knowledge.models import (
    KnowledgeBaseMetadata,
    KnowledgeEntry,
    KnowledgeStatus,
)


class NativeViKnowledgeRetriever:
    """
    Context-aware retriever matching chapter genre, character relationships,
    and narrative cues against canonical Vietnamese phrasing rules.
    """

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
                revision_sha256=None,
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
        """Direct lookup by stable ID (e.g. VI-PRONOUN-001)."""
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
        """
        Retrieve relevant phrasing rules matching the provided chapter context.

        Returns:
            tuple[KnowledgeStatus, list[KnowledgeEntry]]:
            - (AVAILABLE, entries) if matches are found.
            - (NO_RELEVANT_ENTRIES, []) if KB is valid but zero entries matched.
            - (MISSING | EMPTY | INVALID, []) if KB file was unavailable.
        """
        # If KB was not AVAILABLE at load time, return its load-time status and empty list
        if self._status != KnowledgeStatus.AVAILABLE:
            return self._status, []

        search_tokens: set[str] = set()
        if genre:
            search_tokens.add(genre.lower().strip())
        if tags:
            for t in tags:
                search_tokens.add(t.lower().strip())
        if character_relationships:
            for rel in character_relationships:
                search_tokens.update(rel.lower().replace("/", " ").replace("-", " ").split())
        if query:
            search_tokens.update(query.lower().split())

        target_categories = {c.lower().strip() for c in (categories or [])}

        scored_entries: list[tuple[float, KnowledgeEntry]] = []

        for entry in self._index.all_entries():
            score = 0.0

            # Filter by category if explicitly specified
            if target_categories and entry.category.lower() not in target_categories:
                continue

            # Tag match (+3 per matching tag)
            entry_tags = {t.lower() for t in entry.tags}
            tag_overlap = entry_tags.intersection(search_tokens)
            score += len(tag_overlap) * 3.0

            # Category keyword match (+2)
            if entry.category.lower() in search_tokens:
                score += 2.0

            # Content match in scenario or guidance (+1)
            content_lower = (entry.scenario + " " + entry.guidance).lower()
            for token in search_tokens:
                if len(token) > 2 and token in content_lower:
                    score += 1.0

            if score > 0.0:
                scored_entries.append((score, entry))

        # If no query criteria were passed at all, return top generic rules (pronouns, spoken omissions)
        if not search_tokens and not target_categories:
            default_entries = self._entries[:limit]
            return KnowledgeStatus.AVAILABLE, default_entries

        if not scored_entries:
            return KnowledgeStatus.NO_RELEVANT_ENTRIES, []

        # Sort descending by score
        scored_entries.sort(key=lambda x: x[0], reverse=True)
        results = [entry for _, entry in scored_entries[:limit]]
        return KnowledgeStatus.AVAILABLE, results

    @staticmethod
    def get_retrieved_ids(entries: list[KnowledgeEntry]) -> list[str]:
        """Extract list of stable IDs for audit metadata recording."""
        return [e.id for e in entries]
