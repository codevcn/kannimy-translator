"""Unit tests for Milestone 3 (C10-C11): vi_pack, 5 KB states, pronouns, glossary, chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from kannimy.contracts import RegionRecord
from kannimy.local_agent.characters import (
    PronounRelationshipRegistry,
    PronounTransitionRejectedError,
)
from kannimy.local_agent.chunking import DialogueBoundaryChunker
from kannimy.local_agent.glossary import GlossaryManager
from kannimy.local_agent.knowledge.loader import load_native_vi_knowledge
from kannimy.local_agent.knowledge.models import KnowledgeStatus
from kannimy.local_agent.knowledge.retriever import NativeViKnowledgeRetriever
from kannimy.local_agent.vi_pack import load_master_vi_rules, load_vi_pack


def test_c10_master_vi_rules_and_rejects_forbidden_21_22(tmp_path: Path):
    rules = load_master_vi_rules()
    assert "kannimy-vi-rules/v1.0" in rules.rules_version
    assert len(rules.rules_sha256) == 64
    assert "### 1." in rules.rules_text
    assert "### 20." in rules.rules_text
    assert "### 21." not in rules.rules_text
    assert "### 22." not in rules.rules_text

    # Guard prevents loading rules files containing forbidden sections §21-22
    forbidden = tmp_path / "forbidden_rules.md"
    forbidden.write_text(rules.rules_text + "\n\n### 21. LEGACY SCHEMA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden sections"):
        load_master_vi_rules(forbidden)


def test_c10_kb_all_five_runtime_states_and_safe_fallback(tmp_path: Path):
    # 1. AVAILABLE
    res_ok = load_native_vi_knowledge()
    assert res_ok.status == KnowledgeStatus.AVAILABLE
    assert len(res_ok.entries) == 30
    assert res_ok.revision_sha256 is not None

    # 2. MISSING
    res_miss = load_native_vi_knowledge(tmp_path / "missing.md")
    assert res_miss.status == KnowledgeStatus.MISSING
    assert res_miss.entries == []
    st_m, ent_m = NativeViKnowledgeRetriever(tmp_path / "missing.md").retrieve(tags=["romance"])
    assert st_m == KnowledgeStatus.MISSING and ent_m == []

    # 3. EMPTY
    empty_file = tmp_path / "empty.md"
    empty_file.write_text("   \n\t  ", encoding="utf-8")
    res_empty = load_native_vi_knowledge(empty_file)
    assert res_empty.status == KnowledgeStatus.EMPTY
    assert res_empty.entries == []

    # 4. INVALID (malformed text with no VI- headers)
    bad_file = tmp_path / "invalid.md"
    bad_file.write_text("random corrupted content without entries", encoding="utf-8")
    res_bad = load_native_vi_knowledge(bad_file)
    assert res_bad.status == KnowledgeStatus.INVALID
    assert res_bad.entries == []

    # 4b. INVALID (bad UTF-8 bytes)
    bin_file = tmp_path / "bad_utf8.md"
    bin_file.write_bytes(b"\xff\xfe\x00\x01")
    assert load_native_vi_knowledge(bin_file).status == KnowledgeStatus.INVALID

    # 5. NO_RELEVANT_ENTRIES
    retriever = NativeViKnowledgeRetriever()
    st_none, ent_none = retriever.retrieve(tags=["xyznonexistenttoken999"])
    assert st_none == KnowledgeStatus.NO_RELEVANT_ENTRIES
    assert ent_none == []


def test_c11_retriever_multi_word_tags_and_vi_pack_bundle():
    pack = load_vi_pack()
    st, entries = pack.retrieve_for_series(
        tags=["Romance", "Comedy", "Girls' Love", "School Life", "Slice of Life"],
        limit=8,
    )
    assert st == KnowledgeStatus.AVAILABLE
    ids = {e.id for e in entries}
    # Multi-word tag "School Life" must match single-word KB tag "school"
    assert any(i.startswith("VI-PRONOUN-") for i in ids)
    assert any(i.startswith("VI-ROMANCE-") for i in ids)


def test_c11_directional_pronoun_registry_and_transition_guard():
    reg = PronounRelationshipRegistry()
    reg.set_relationship("Tsukushi", "Hinoka", "tớ / cậu", established_at="p001-r001")
    assert reg.get_relationship("Tsukushi", "Hinoka") == "tớ / cậu"
    assert reg.get_relationship("Hinoka", "Tsukushi") == "cậu / tớ"

    # Strictly directional get_state() — no reverse fallback
    reg2 = PronounRelationshipRegistry()
    reg2.set_relationship("A", "B", "tôi / cậu", register_reciprocal=False)
    assert reg2.get_state("A", "B") is not None
    assert reg2.get_state("B", "A") is None
    assert reg2.get_relationship("B", "A") is None

    # Formatting uses '->'
    rels = reg.all_relationships()
    assert "tsukushi -> hinoka" in rels
    assert "↔" not in next(iter(rels.keys()))

    # Reject invalid reason & low confidence
    with pytest.raises(PronounTransitionRejectedError):
        reg.transition_relationship(
            "Tsukushi", "Hinoka", "mình / cậu", "just_because", "p002-r001", confidence=0.95, raise_on_reject=True
        )
    assert reg.transition_relationship(
        "Tsukushi", "Hinoka", "mình / cậu", "intimacy_escalation", "p002-r001", confidence=0.5
    ) is False

    # Accept valid guarded transition — leaves reverse direction untouched!
    assert reg.transition_relationship(
        "Tsukushi", "Hinoka", "mình / cậu", "intimacy_escalation", "p003-r001", confidence=0.9, evidence="confession"
    ) is True
    assert reg.get_relationship("Tsukushi", "Hinoka") == "mình / cậu"
    assert reg.get_relationship("Hinoka", "Tsukushi") == "cậu / tớ"
    st = reg.get_state("Tsukushi", "Hinoka")
    assert st is not None and st.status == "transitioned" and len(st.transition_history) == 1


def test_c11_glossary_and_dialogue_boundary_chunker():
    gm = GlossaryManager({"Hinoka": "Hinoka", "Tsukushi": "Tsukushi"})
    gm.add_term("Kouhai", "đàn em")
    assert gm.get_target("Kouhai") == "đàn em"
    assert gm.find_matching_terms("Hinoka gặp Tsukushi và kouhai.") == {
        "Hinoka": "Hinoka",
        "Tsukushi": "Tsukushi",
        "Kouhai": "đàn em",
    }

    # Build 65 regions with a clean page transition at index 35
    regions: list[RegionRecord] = []
    for i in range(65):
        page_idx = 0 if i < 35 else 1
        regions.append(
            RegionRecord(
                region_id=f"p{page_idx + 1:03d}-r{(i if page_idx == 0 else i - 35) + 1:03d}",
                page_id=f"p{page_idx + 1:03d}",
                page_index=page_idx,
                reading_order=i,
                bbox_xyxy=(10, 10, 100, 60),
                source_text=f"Line {i}",
                speaker_hint="A" if i % 2 == 0 else "B",
            )
        )
    chunker = DialogueBoundaryChunker(target_size=40, min_size=25, max_size=55)
    chunks = chunker.split_regions(regions)
    assert len(chunks) == 2
    assert len(chunks[0]) == 35  # chose clean page break over mid-dialogue split!
    assert len(chunks[1]) == 30
