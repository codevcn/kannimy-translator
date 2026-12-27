"""Native Vietnamese Knowledge Base loader with 5-state safe fallback (C10)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import NamedTuple

from ...resources import resolve_resource_path
from .models import KnowledgeBaseMetadata, KnowledgeEntry, KnowledgeStatus

ENTRY_HEADER_PATTERN = re.compile(r"^##\s+(VI-[A-Z0-9_\-]+)\s*(?:—|-)?\s*(.*?)$", re.MULTILINE)


def _default_kb_path() -> Path:
    try:
        return resolve_resource_path("assets", "vi_pack", "native_vi_phrasing.md")
    except FileNotFoundError:
        return Path("assets/vi_pack/native_vi_phrasing.md")


class KnowledgeLoadResult(NamedTuple):
    status: KnowledgeStatus
    entries: list[KnowledgeEntry]
    revision_sha256: str | None
    metadata: KnowledgeBaseMetadata

    def __bool__(self) -> bool:
        return self.status == KnowledgeStatus.AVAILABLE and len(self.entries) > 0


def _parse_entry_block(entry_id: str, title: str, block_text: str) -> KnowledgeEntry | None:
    lines = [line.strip() for line in block_text.strip().splitlines() if line.strip()]
    if not lines and not title:
        return None

    category = "general"
    tags: list[str] = []
    scenario = title or ""
    avoid: list[str] = []
    prefer: list[str] = []
    guidance = ""
    current_section: str | None = None

    for line in lines:
        if line.startswith("Category:"):
            category = line.split(":", 1)[1].strip().lower()
            current_section = None
        elif line.startswith("Tags:"):
            raw_tags = line.split(":", 1)[1].strip()
            tags = [t.strip().lower() for t in raw_tags.split(",") if t.strip()]
            current_section = None
        elif line.startswith("Scenario:") or line.startswith("Context:"):
            scenario = line.split(":", 1)[1].strip()
            current_section = "scenario"
        elif line.startswith("Avoid:"):
            current_section = "avoid"
        elif line.startswith("Prefer:"):
            current_section = "prefer"
        elif line.startswith("Guidance:") or line.startswith("Notes:"):
            guidance = line.split(":", 1)[1].strip()
            current_section = "guidance"
        elif line.startswith("-") or line.startswith("*"):
            item = line[1:].strip()
            if current_section == "avoid":
                avoid.append(item)
            elif current_section == "prefer":
                prefer.append(item)
        else:
            if current_section == "guidance" and guidance:
                guidance += " " + line
            elif current_section == "scenario" and scenario:
                scenario += " " + line

    return KnowledgeEntry(
        id=entry_id,
        category=category,
        tags=tags,
        scenario=scenario,
        avoid=avoid,
        prefer=prefer,
        guidance=guidance,
    )


def load_native_vi_knowledge(path: str | Path | None = None) -> KnowledgeLoadResult:
    """Load native_vi_phrasing.md without raising on MISSING, EMPTY, or INVALID files."""
    kb_path = Path(path) if path is not None else _default_kb_path()

    if not kb_path.exists() or not kb_path.is_file():
        meta = KnowledgeBaseMetadata(status=KnowledgeStatus.MISSING, path=str(kb_path))
        return KnowledgeLoadResult(KnowledgeStatus.MISSING, [], None, meta)

    try:
        raw_bytes = kb_path.read_bytes()
    except OSError:
        meta = KnowledgeBaseMetadata(status=KnowledgeStatus.INVALID, path=str(kb_path))
        return KnowledgeLoadResult(KnowledgeStatus.INVALID, [], None, meta)

    digest = hashlib.sha256(raw_bytes).hexdigest()
    if not raw_bytes or not raw_bytes.strip():
        meta = KnowledgeBaseMetadata(status=KnowledgeStatus.EMPTY, revision_sha256=digest, path=str(kb_path))
        return KnowledgeLoadResult(KnowledgeStatus.EMPTY, [], digest, meta)

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        meta = KnowledgeBaseMetadata(status=KnowledgeStatus.INVALID, path=str(kb_path))
        return KnowledgeLoadResult(KnowledgeStatus.INVALID, [], None, meta)

    header_matches = list(ENTRY_HEADER_PATTERN.finditer(text))
    if not header_matches:
        meta = KnowledgeBaseMetadata(status=KnowledgeStatus.INVALID, revision_sha256=digest, path=str(kb_path))
        return KnowledgeLoadResult(KnowledgeStatus.INVALID, [], digest, meta)

    entries: list[KnowledgeEntry] = []
    for i, match in enumerate(header_matches):
        entry_id = match.group(1).strip()
        title = match.group(2).strip()
        start_pos = match.end()
        end_pos = header_matches[i + 1].start() if i + 1 < len(header_matches) else len(text)
        entry = _parse_entry_block(entry_id, title, text[start_pos:end_pos])
        if entry:
            entries.append(entry)

    if not entries:
        meta = KnowledgeBaseMetadata(status=KnowledgeStatus.INVALID, revision_sha256=digest, path=str(kb_path))
        return KnowledgeLoadResult(KnowledgeStatus.INVALID, [], digest, meta)

    meta = KnowledgeBaseMetadata(
        status=KnowledgeStatus.AVAILABLE,
        revision_sha256=digest,
        entry_count=len(entries),
        path=str(kb_path),
    )
    return KnowledgeLoadResult(KnowledgeStatus.AVAILABLE, entries, digest, meta)
