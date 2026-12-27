"""Kannimy Vietnamese Localization Pack loader (master_vi_rules.md §1-20 + KB retriever)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from ..resources import resolve_resource_path
from .knowledge.models import KnowledgeEntry, KnowledgeStatus
from .knowledge.retriever import NativeViKnowledgeRetriever


@dataclass(frozen=True)
class MasterRules:
    rules_text: str
    rules_version: str
    rules_sha256: str
    path: Path


def load_master_vi_rules(custom_path: str | Path | None = None) -> MasterRules:
    """
    Load canonical assets/vi_pack/master_vi_rules.md and verify §1-20 (no §21-22).
    """
    if custom_path is not None:
        selected = Path(custom_path)
    else:
        selected = resolve_resource_path("assets", "vi_pack", "master_vi_rules.md")

    if not selected.is_file():
        raise FileNotFoundError(f"Master Vietnamese rules file not found: {selected}")

    raw = selected.read_bytes()
    text = raw.decode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()

    # Guard against accidentally loading legacy rules containing forbidden sections §21-22.
    if re.search(r"^###\s+2[12]\.", text, flags=re.MULTILINE):
        raise ValueError(
            f"Master rules file {selected} contains forbidden sections §21-22 (use master_vi_rules.md)."
        )
    for sec in range(1, 21):
        if not re.search(rf"^###\s+{sec}\.", text, flags=re.MULTILINE):
            raise ValueError(f"Master rules file {selected} is missing required section §{sec}.")

    m = re.search(r"^Version:\s*([^\r\n]+)", text, flags=re.MULTILINE)
    version = m.group(1).strip() if m else "kannimy-vi-rules/v1.0"
    return MasterRules(rules_text=text, rules_version=version, rules_sha256=digest, path=selected)


@dataclass(frozen=True)
class ViPackBundle:
    master_rules: MasterRules
    retriever: NativeViKnowledgeRetriever

    def retrieve_for_series(
        self,
        *,
        tags: list[str] | None = None,
        genre: str | None = None,
        query: str | None = None,
        limit: int = 10,
    ) -> tuple[KnowledgeStatus, list[KnowledgeEntry]]:
        return self.retriever.retrieve(genre=genre, tags=tags, query=query, limit=limit)


def load_vi_pack(
    *,
    rules_path: str | Path | None = None,
    kb_path: str | Path | None = None,
) -> ViPackBundle:
    """Load rules + KB retriever. KB issues never raise; rules must be valid."""
    return ViPackBundle(
        master_rules=load_master_vi_rules(rules_path),
        retriever=NativeViKnowledgeRetriever(kb_path=kb_path),
    )
