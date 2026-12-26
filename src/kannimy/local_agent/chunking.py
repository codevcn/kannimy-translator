"""Dialogue-boundary chunker with sequential pronoun/context propagation (C11)."""

from __future__ import annotations

from ..contracts import NeighborContextItem, RegionRecord

DEFAULT_TARGET_CHUNK_SIZE = 40
MIN_CHUNK_SIZE = 25
MAX_CHUNK_SIZE = 55


class DialogueBoundaryChunker:
    """
    Splits a chapter's translatable regions at natural page/caption boundaries
    while penalizing splits mid-dialogue between alternating speakers.
    """

    def __init__(
        self,
        *,
        target_size: int = DEFAULT_TARGET_CHUNK_SIZE,
        min_size: int = MIN_CHUNK_SIZE,
        max_size: int = MAX_CHUNK_SIZE,
    ) -> None:
        if not (1 <= min_size <= target_size <= max_size):
            raise ValueError("Require 1 <= min_size <= target_size <= max_size.")
        self.target_size = target_size
        self.min_size = min_size
        self.max_size = max_size

    def find_split_point(self, regions: list[RegionRecord], start_idx: int) -> int:
        total = len(regions)
        remaining = total - start_idx
        if remaining <= self.max_size:
            return total

        max_bound = min(total, start_idx + self.max_size)
        min_bound = min(max_bound, start_idx + self.min_size)
        target_idx = start_idx + self.target_size

        best_idx = max_bound
        best_score = -10_000.0

        for idx in range(min_bound, min(total, max_bound + 1)):
            prev_r = regions[idx - 1]
            curr_r = regions[idx]
            score = 0.0
            # Prefer splitting on page transitions (+10)
            if prev_r.page_id != curr_r.page_id:
                score += 10.0
            # Prefer splitting before caption/narration/sfx (+8)
            if curr_r.semantic_role in ("caption", "narration", "sfx"):
                score += 8.0
            # Penalize breaking an active back-and-forth exchange (-15)
            if prev_r.speaker_hint and curr_r.speaker_hint and prev_r.speaker_hint != curr_r.speaker_hint:
                score -= 15.0
            score -= abs(idx - target_idx) * 0.5
            if score > best_score:
                best_score = score
                best_idx = idx

        return best_idx

    def split_regions(self, regions: list[RegionRecord]) -> list[list[RegionRecord]]:
        if not regions:
            return []
        if len(regions) <= self.max_size:
            return [list(regions)]

        chunks: list[list[RegionRecord]] = []
        start = 0
        while start < len(regions):
            end = self.find_split_point(regions, start)
            if end <= start:
                end = min(len(regions), start + 1)
            chunks.append(regions[start:end])
            start = end
        return chunks


def build_following_preview(
    chunks: list[list[RegionRecord]],
    chunk_idx: int,
    *,
    count: int = 3,
) -> list[NeighborContextItem]:
    if chunk_idx + 1 >= len(chunks):
        return []
    return [
        NeighborContextItem(
            region_id=r.region_id,
            source_text=r.source_text,
            speaker=r.speaker_hint,
        )
        for r in chunks[chunk_idx + 1][:count]
    ]
