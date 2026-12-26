"""Native Vietnamese Knowledge Base Loader."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import NamedTuple

from kannan.translation.knowledge.models import (
    KnowledgeBaseMetadata,
    KnowledgeEntry,
    KnowledgeStatus,
)

DEFAULT_KB_PATH = Path("knowledge/native_vi_phrasing.md")
PACKAGE_KB_PATH = Path(__file__).parent / "native_vi_phrasing.md"
ENTRY_HEADER_PATTERN = re.compile(r"^##\s+(VI-[A-Z0-9_\-]+)\s*(?:—|-)?\s*(.*?)$", re.MULTILINE)


class KnowledgeLoadResult(NamedTuple):
    """Result of loading the knowledge base with graceful fallback status."""

    status: KnowledgeStatus
    entries: list[KnowledgeEntry]
    revision_sha256: str | None
    metadata: KnowledgeBaseMetadata

    def __bool__(self) -> bool:
        """Truthy if entries are available."""
        return self.status == KnowledgeStatus.AVAILABLE and len(self.entries) > 0


def _parse_entry_block(entry_id: str, title: str, block_text: str) -> KnowledgeEntry | None:
    """Parse key-value fields and bullet lists from an individual markdown section."""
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
    """
    Load Native Vietnamese phrasing knowledge base from disk.

    Handles all 5 runtime states without raising exceptions:
    - AVAILABLE: valid markdown, >= 1 entries extracted
    - EMPTY: 0-byte or whitespace-only file
    - MISSING: file does not exist on disk
    - INVALID: syntax corrupted or unparseable
    - (NO_RELEVANT_ENTRIES is handled during retrieval)

    Returns:
        KnowledgeLoadResult: (status, entries, revision_sha256, metadata)
    """
    if path:
        kb_path = Path(path)
    else:
        if DEFAULT_KB_PATH.exists() and DEFAULT_KB_PATH.is_file():
            kb_path = DEFAULT_KB_PATH
        elif PACKAGE_KB_PATH.exists() and PACKAGE_KB_PATH.is_file():
            kb_path = PACKAGE_KB_PATH
        else:
            kb_path = DEFAULT_KB_PATH

    if not kb_path.exists() or not kb_path.is_file():
        meta = KnowledgeBaseMetadata(
            status=KnowledgeStatus.MISSING,
            revision_sha256=None,
            entry_count=0,
            path=str(kb_path),
        )
        return KnowledgeLoadResult(
            status=KnowledgeStatus.MISSING,
            entries=[],
            revision_sha256=None,
            metadata=meta,
        )

    try:
        raw_bytes = kb_path.read_bytes()
    except Exception:
        meta = KnowledgeBaseMetadata(
            status=KnowledgeStatus.INVALID,
            revision_sha256=None,
            entry_count=0,
            path=str(kb_path),
        )
        return KnowledgeLoadResult(
            status=KnowledgeStatus.INVALID,
            entries=[],
            revision_sha256=None,
            metadata=meta,
        )

    if not raw_bytes or not raw_bytes.strip():
        h = hashlib.sha256(raw_bytes).hexdigest()
        meta = KnowledgeBaseMetadata(
            status=KnowledgeStatus.EMPTY,
            revision_sha256=h,
            entry_count=0,
            path=str(kb_path),
        )
        return KnowledgeLoadResult(
            status=KnowledgeStatus.EMPTY,
            entries=[],
            revision_sha256=h,
            metadata=meta,
        )

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        meta = KnowledgeBaseMetadata(
            status=KnowledgeStatus.INVALID,
            revision_sha256=None,
            entry_count=0,
            path=str(kb_path),
        )
        return KnowledgeLoadResult(
            status=KnowledgeStatus.INVALID,
            entries=[],
            revision_sha256=None,
            metadata=meta,
        )

    h = hashlib.sha256(raw_bytes).hexdigest()

    # Check for corruption marker or total absence of headings
    header_matches = list(ENTRY_HEADER_PATTERN.finditer(text))
    if not header_matches:
        # File has text but no recognizable VI- entries -> INVALID
        meta = KnowledgeBaseMetadata(
            status=KnowledgeStatus.INVALID,
            revision_sha256=h,
            entry_count=0,
            path=str(kb_path),
        )
        return KnowledgeLoadResult(
            status=KnowledgeStatus.INVALID,
            entries=[],
            revision_sha256=h,
            metadata=meta,
        )

    entries: list[KnowledgeEntry] = []
    try:
        for i, match in enumerate(header_matches):
            entry_id = match.group(1).strip()
            title = match.group(2).strip()
            start_pos = match.end()
            end_pos = header_matches[i + 1].start() if i + 1 < len(header_matches) else len(text)
            block_text = text[start_pos:end_pos]

            entry = _parse_entry_block(entry_id, title, block_text)
            if entry:
                entries.append(entry)

        if not entries:
            meta = KnowledgeBaseMetadata(
                status=KnowledgeStatus.INVALID,
                revision_sha256=h,
                entry_count=0,
                path=str(kb_path),
            )
            return KnowledgeLoadResult(
                status=KnowledgeStatus.INVALID,
                entries=[],
                revision_sha256=h,
                metadata=meta,
            )

        meta = KnowledgeBaseMetadata(
            status=KnowledgeStatus.AVAILABLE,
            revision_sha256=h,
            entry_count=len(entries),
            path=str(kb_path),
        )
        return KnowledgeLoadResult(
            status=KnowledgeStatus.AVAILABLE,
            entries=entries,
            revision_sha256=h,
            metadata=meta,
        )

    except Exception:
        meta = KnowledgeBaseMetadata(
            status=KnowledgeStatus.INVALID,
            revision_sha256=h,
            entry_count=0,
            path=str(kb_path),
        )
        return KnowledgeLoadResult(
            status=KnowledgeStatus.INVALID,
            entries=[],
            revision_sha256=h,
            metadata=meta,
        )
