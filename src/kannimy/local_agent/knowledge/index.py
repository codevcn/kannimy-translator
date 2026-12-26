"""Inverted index for Native Vietnamese Phrasing Knowledge Base."""

from __future__ import annotations

from collections import defaultdict

from .models import KnowledgeEntry


class KnowledgeIndex:
    def __init__(self, entries: list[KnowledgeEntry]):
        self._entries: list[KnowledgeEntry] = list(entries)
        self._by_id: dict[str, KnowledgeEntry] = {}
        self._by_category: dict[str, list[KnowledgeEntry]] = defaultdict(list)
        self._by_tag: dict[str, list[KnowledgeEntry]] = defaultdict(list)

        for entry in self._entries:
            self._by_id[entry.id] = entry
            self._by_category[entry.category.lower()].append(entry)
            for tag in entry.tags:
                self._by_tag[tag.lower()].append(entry)

    def get_by_id(self, entry_id: str) -> KnowledgeEntry | None:
        return self._by_id.get(entry_id)

    def get_by_category(self, category: str) -> list[KnowledgeEntry]:
        return list(self._by_category.get(category.lower(), []))

    def get_by_tag(self, tag: str) -> list[KnowledgeEntry]:
        return list(self._by_tag.get(tag.lower(), []))

    def all_entries(self) -> list[KnowledgeEntry]:
        return list(self._entries)

    def __len__(self) -> int:
        return len(self._entries)
