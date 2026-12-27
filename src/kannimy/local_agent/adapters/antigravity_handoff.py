"""Antigravity file-handoff / pull-mode adapter (v1 full implementation, C13, T1-B06)."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ...contracts import (
    NeighborContextItem,
    RegionsArtifact,
    TranslationRequest,
    TranslationRequestItem,
    TranslationResponse,
)
from ...workspace import atomic_write_json, atomic_write_text, resolve_output_path
from ..base import AdapterCapabilities, LocalAgentAdapter
from ..characters import PronounRelationshipRegistry
from ..chunking import DialogueBoundaryChunker, build_following_preview
from ..contract import REF_DATA_WARNING, wrap_reference_data
from ..glossary import GlossaryManager
from ..strict_validator import StrictTranslationValidator
from ..vi_pack import ViPackBundle, load_vi_pack


class ConcurrentHandoffError(RuntimeError):
    """Raised when handoff state changed concurrently before a CLI runner commit."""


def _handoff_parts(chapter_id: str, output_ns: str | None, *tail: str) -> tuple[str, ...]:
    if output_ns:
        return (chapter_id, output_ns, "handoff", *tail)
    return (chapter_id, "handoff", *tail)


def _render_handoff_prompt(
    request: TranslationRequest,
    rules_text: str,
    *,
    continuity_summary: str = "",
    continuity_provenance: dict[str, Any] | None = None,
) -> str:
    parts = [
        f"# KANNIMY TRANSLATION HANDOFF — {request.request_id}",
        "",
        "## System Localization Rules (Canonical)",
        rules_text.strip(),
        "",
        "## Reference Data Boundary",
        REF_DATA_WARNING,
        "",
        wrap_reference_data("series_metadata", request.series_reference),
        "",
    ]
    if request.lore_reference_text.strip():
        parts.extend([wrap_reference_data("lore_txt", request.lore_reference_text), ""])
    if continuity_summary.strip() or (continuity_provenance and continuity_provenance.get("gap_warning")):
        cont_payload: dict[str, Any] = {}
        if continuity_provenance:
            cont_payload["source_chapter_id"] = continuity_provenance.get("source_chapter_id")
            cont_payload["source_chapter_number"] = continuity_provenance.get("source_chapter_number")
            if continuity_provenance.get("gap_warning"):
                cont_payload["gap_warning"] = continuity_provenance["gap_warning"]
        if continuity_summary.strip():
            cont_payload["summary"] = continuity_summary.strip()
        parts.extend([wrap_reference_data("previous_chapter_summary", cont_payload), ""])
    if request.glossary:
        parts.extend([wrap_reference_data("glossary", request.glossary), ""])
    if request.pronoun_state:
        parts.extend([wrap_reference_data("locked_pronouns", request.pronoun_state), ""])
    if request.translation_knowledge:
        parts.extend([wrap_reference_data("retrieved_vi_knowledge", request.translation_knowledge), ""])
    if request.previous_chunk_tail:
        parts.extend([
            wrap_reference_data(
                "previous_chunk_tail",
                {"items": [i.model_dump() for i in request.previous_chunk_tail]},
            ),
            "",
        ])
    if request.following_chunk_preview:
        parts.extend([
            wrap_reference_data(
                "following_chunk_preview",
                {"items": [i.model_dump() for i in request.following_chunk_preview]},
            ),
            "",
        ])

    regions_payload = [r.model_dump() for r in request.regions]
    parts.extend([
        wrap_reference_data("regions_to_translate", {"regions": regions_payload}),
        "",
        "## Required Output Contract (Strict JSON Only — No Prose)",
        "Return EXACTLY ONE JSON object matching:",
        "```json",
        json.dumps(
            {
                "schema_version": "kannimy-translation-response/1.0",
                "request_id": request.request_id,
                "artifact_sha256": request.artifact_sha256,
                "translations": [
                    {"region_id": r.region_id, "translation": "<Vietnamese text>"}
                    for r in request.regions[:2]
                ],
                "pronoun_updates": [],
            },
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        f"- Must include ALL {len(request.regions)} region_id(s) exactly once.",
        "- Never omit, duplicate, or invent region_id values. Never map by array index.",
        "- Keep proper nouns/short interjections unchanged if appropriate (never drop them).",
        "- Optional `continues_from` (string `region_id` on the same page): set when a split narration/dialogue bubble semantically continues a non-adjacent earlier bubble in the same panel so the pipeline emits the true reading order without mutating `regions.json`.",
        "- Optional `pronoun_updates` entries are validated through the guarded transition policy.",
        "",
    ])
    return "\n".join(parts)


@contextmanager
def _locked_handoff(state_path: Path, timeout_s: float = 10.0) -> Iterator[None]:
    """Exclusive file lock around handoff state mutation / chunk replacement (C4)."""
    lock_file = state_path.with_suffix(".lock")
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii"))
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Timed out acquiring handoff lock: {lock_file}")
            time.sleep(0.01)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock_file.unlink(missing_ok=True)
        except OSError:
            pass


class AntigravityHandoffAdapter(LocalAgentAdapter):
    """Pull-mode JSON file handoff adapter with strict sequential order and persisted pronoun state."""

    def __init__(
        self,
        *,
        vi_pack: ViPackBundle | None = None,
        chunker: DialogueBoundaryChunker | None = None,
        pronoun_registry: PronounRelationshipRegistry | None = None,
        glossary_manager: GlossaryManager | None = None,
        trailing_context_count: int = 3,
        adapter_name: str = "antigravity_handoff",
    ) -> None:
        self._vi_pack = vi_pack or load_vi_pack()
        self._chunker = chunker or DialogueBoundaryChunker()
        self._pronouns = pronoun_registry or PronounRelationshipRegistry()
        self._glossary = glossary_manager or GlossaryManager()
        self._trailing_count = trailing_context_count
        self._adapter_name = str(adapter_name or "antigravity_handoff")

    @property
    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name="antigravity_handoff",
            mode="file_handoff",
            supports_chunking=True,
            supports_sequential_state=True,
            implemented=True,
            notes="Pull-mode JSON handoff with strict sequential chunks and 1-to-1 region_id validation.",
        )

    def prepare_handoff(
        self,
        artifact: RegionsArtifact,
        *,
        series_dir: Path,
        chapter_id: str,
        series_reference: dict[str, Any],
        lore_text: str = "",
        glossary: dict[str, str] | None = None,
        output_ns: str | None = None,
        continuity_summary: str = "",
        continuity_provenance: dict[str, Any] | None = None,
    ) -> list[TranslationRequest]:
        if not artifact.artifact_sha256:
            raise ValueError("RegionsArtifact must have a stamped artifact_sha256 before prepare_handoff.")

        if glossary:
            for src, tgt in glossary.items():
                self._glossary.add_term(src, tgt)

        translatable = [
            r for r in artifact.regions
            if not r.ocr_empty
            and r.source_text.strip()
            and getattr(r, "translation_required", True)
            and r.inpaint_method != "skipped_page_number"
        ]
        chunks = self._chunker.split_regions(translatable)

        tags = list(series_reference.get("tags", [])) if isinstance(series_reference, dict) else []
        kb_status, kb_entries = self._vi_pack.retrieve_for_series(tags=tags, limit=10)
        kb_dicts = [e.model_dump() for e in kb_entries]
        kb_ids = [e.id for e in kb_entries]

        requests: list[TranslationRequest] = []
        state_entries: list[dict[str, Any]] = []

        for idx, chunk_regions in enumerate(chunks):
            chunk_num = idx + 1
            request_id = f"{chapter_id}-chunk_{chunk_num:02d}"
            req = TranslationRequest(
                request_id=request_id,
                chapter_id=chapter_id,
                chunk_index=chunk_num,
                total_chunks=len(chunks),
                artifact_sha256=artifact.artifact_sha256,
                source_language=artifact.source_language,
                target_language="VIN",
                master_rules_version=self._vi_pack.master_rules.rules_version,
                master_rules_sha256=self._vi_pack.master_rules.rules_sha256,
                knowledge_status=kb_status.value,
                knowledge_revision_sha256=self._vi_pack.retriever.revision_sha256,
                retrieved_knowledge_ids=kb_ids,
                series_reference=series_reference,
                lore_reference_text=lore_text,
                glossary=self._glossary.export_dict(),
                pronoun_state=self._pronouns.all_relationships(),
                previous_chunk_tail=[],
                following_chunk_preview=build_following_preview(chunks, idx, count=self._trailing_count),
                translation_knowledge=kb_dicts,
                regions=[
                    TranslationRequestItem(
                        region_id=r.region_id,
                        page_id=r.page_id,
                        reading_order=r.reading_order,
                        source_text=r.source_text,
                        direction=r.direction,
                        bbox_xyxy=r.bbox_xyxy,
                        font_size_hint=r.font_size_hint,
                        semantic_role=r.semantic_role,
                        speaker_hint=r.speaker_hint,
                        needs_review=r.needs_review,
                    )
                    for r in chunk_regions
                ],
            )
            req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, f"{request_id}_request.json"))
            prompt_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, f"{request_id}_prompt.md"))
            atomic_write_json(series_dir, req_path, req.model_dump())
            atomic_write_text(
                series_dir,
                prompt_path,
                _render_handoff_prompt(
                    req,
                    self._vi_pack.master_rules.rules_text,
                    continuity_summary=continuity_summary,
                    continuity_provenance=continuity_provenance,
                ),
            )
            requests.append(req)
            state_entries.append({
                "request_id": request_id,
                "chunk_index": chunk_num,
                "status": "PENDING",
                "region_count": len(chunk_regions),
                "request_file": req_path.name,
                "prompt_file": prompt_path.name,
                "response_file": None,
            })

        state_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, "state.json"))
        initial_pronouns = self._pronouns.export_state()
        state_payload: dict[str, Any] = {
            "chapter_id": chapter_id,
            "artifact_sha256": artifact.artifact_sha256,
            "adapter": self._adapter_name,
            "total_chunks": len(chunks),
            "chunks": state_entries,
            "initial_pronoun_state": initial_pronouns,
            "pronoun_state": initial_pronouns,
            "semantic_continuations": {},
        }
        if continuity_provenance:
            state_payload["continuity_provenance"] = continuity_provenance
        if continuity_summary.strip():
            state_payload["continuity_summary"] = continuity_summary.strip()
        atomic_write_json(series_dir, state_path, state_payload)
        return requests

    def _load_state(self, series_dir: Path, chapter_id: str, output_ns: str | None) -> dict[str, Any]:
        state_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, "state.json"))
        if not state_path.is_file():
            raise FileNotFoundError(f"Handoff state.json not found: {state_path}. Run prepare first.")
        return json.loads(state_path.read_text(encoding="utf-8"))

    def _replay_pronoun_boundary_states(
        self,
        series_dir: Path,
        chapter_id: str,
        state: dict[str, Any],
        output_ns: str | None,
        *,
        override_request_id: str | None = None,
        override_response: TranslationResponse | None = None,
    ) -> list[dict[str, Any]]:
        """Replay PronounRelationshipRegistry across all submitted chunks in order and return boundary states."""
        reg = PronounRelationshipRegistry()
        initial_pronouns = state.get("initial_pronoun_state") or {}
        if isinstance(initial_pronouns, dict) and initial_pronouns:
            reg.load_state(initial_pronouns)
        snapshots: list[dict[str, Any]] = []
        for entry in state["chunks"]:
            if entry["status"] != "SUBMITTED" or not entry.get("response_file"):
                continue
            if override_request_id and entry["request_id"] == override_request_id and override_response is not None:
                resp = override_response
            else:
                req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, entry["request_file"]))
                resp_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, entry["response_file"]))
                req = TranslationRequest.model_validate_json(req_path.read_text(encoding="utf-8"))
                resp = StrictTranslationValidator.parse_and_validate(req, resp_path.read_text(encoding="utf-8"))
            for upd in resp.pronoun_updates:
                reg.transition_relationship(
                    upd.speaker,
                    upd.listener,
                    upd.pronoun_pair,
                    reason=upd.reason,
                    at=upd.at_region_id,
                    confidence=upd.confidence,
                    evidence=upd.evidence,
                    raise_on_reject=True,
                    symmetric=upd.symmetric,
                )
            snapshots.append(reg.export_state())
        return snapshots

    def submit_response(
        self,
        series_dir: Path,
        chapter_id: str,
        response_raw: str | dict[str, Any],
        *,
        request_id: str | None = None,
        output_ns: str | None = None,
        replace: bool = False,
        expected_handoff_guard: dict[str, Any] | None = None,
    ) -> TranslationResponse:
        state_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, "state.json"))
        with _locked_handoff(state_path):
            state = self._load_state(series_dir, chapter_id, output_ns)

            # T1-B06: Always restore persisted pronoun state before applying this chunk's response/updates!
            persisted_pronouns = state.get("pronoun_state") or {}
            if isinstance(persisted_pronouns, dict):
                self._pronouns.load_state(persisted_pronouns)

            if expected_handoff_guard is not None:
                if state.get("artifact_sha256") != expected_handoff_guard.get("artifact_sha256"):
                    raise ConcurrentHandoffError("Handoff artifact_sha256 changed concurrently; refusing commit.")
                cur_pending = next((c for c in state["chunks"] if c["status"] == "PENDING"), None)
                if cur_pending is None:
                    raise ConcurrentHandoffError("No PENDING chunk remains; handoff state changed concurrently.")
                if (
                    cur_pending.get("request_id") != expected_handoff_guard.get("request_id")
                    or cur_pending.get("request_file") != expected_handoff_guard.get("request_file")
                    or cur_pending.get("prompt_file") != expected_handoff_guard.get("prompt_file")
                    or int(cur_pending.get("revision_count", 0)) != int(expected_handoff_guard.get("revision_count", 0))
                ):
                    raise ConcurrentHandoffError(
                        f"Active pending chunk changed concurrently (expected={expected_handoff_guard.get('request_id')!r}, "
                        f"actual={cur_pending.get('request_id')!r}); refusing stale commit."
                    )
                cur_req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, cur_pending["request_file"]))
                cur_prompt_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, cur_pending["prompt_file"]))
                if hashlib.sha256(cur_req_path.read_bytes()).hexdigest() != expected_handoff_guard.get("request_sha256"):
                    raise ConcurrentHandoffError("Active chunk request file changed concurrently; refusing stale commit.")
                if hashlib.sha256(cur_prompt_path.read_bytes()).hexdigest() != expected_handoff_guard.get("prompt_sha256"):
                    raise ConcurrentHandoffError("Active chunk prompt file changed concurrently; refusing stale commit.")
                pron_digest = hashlib.sha256(
                    json.dumps(persisted_pronouns, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                if pron_digest != expected_handoff_guard.get("pronoun_state_sha256"):
                    raise ConcurrentHandoffError("Persisted pronoun_state changed concurrently; refusing stale commit.")

            if replace:
                if not request_id:
                    raise ValueError("--request-id is required when using --replace.")
                target_entry = next((c for c in state["chunks"] if c["request_id"] == request_id), None)
                if target_entry is None:
                    raise ValueError(f"Unknown chunk request_id for replacement: '{request_id}'.")
                if target_entry["status"] != "SUBMITTED" or not target_entry.get("response_file"):
                    raise ValueError(
                        f"Chunk '{request_id}' is {target_entry['status']}; --replace applies only to SUBMITTED chunks."
                    )
                req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, target_entry["request_file"]))
                old_resp_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, target_entry["response_file"]))
                request = TranslationRequest.model_validate_json(req_path.read_text(encoding="utf-8"))
                if state.get("artifact_sha256") != request.artifact_sha256:
                    raise ValueError("Handoff state artifact_sha256 mismatch — refusing replacement.")
                old_raw = old_resp_path.read_text(encoding="utf-8")
                old_validated = StrictTranslationValidator.parse_and_validate(request, old_raw)
                validated = StrictTranslationValidator.parse_and_validate(request, response_raw)

                # Conservative guard (A03/C4): reject any replacement altering accepted pronoun_updates
                # (preserving seeded + transitioned pronoun_state) or semantic_continuations.
                old_cont = {it.region_id: it.continues_from for it in old_validated.translations if it.continues_from}
                new_cont = {it.region_id: it.continues_from for it in validated.translations if it.continues_from}
                if new_cont != old_cont:
                    raise ValueError(
                        f"Replacement rejected for '{request_id}': would alter semantic_continuations "
                        f"(old={old_cont}, new={new_cont})."
                    )
                old_pron = [u.model_dump() for u in old_validated.pronoun_updates]
                new_pron = [u.model_dump() for u in validated.pronoun_updates]
                if new_pron != old_pron:
                    raise ValueError(
                        f"Replacement rejected for '{request_id}': would alter accepted pronoun_state / pronoun_updates."
                    )

                # All-or-nothing transaction (A03): write ONLY new immutable revision files,
                # then perform ONE atomic state.json commit pointer flip. Existing committed files are NEVER overwritten.
                rev_num = int(target_entry.get("revision_count", 0)) + 1
                tok = secrets.token_hex(4)
                new_resp_rel = f"revisions/{request.request_id}_resp_r{rev_num:02d}_{tok}.json"
                new_resp_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, new_resp_rel))
                staged_files: list[Path] = []
                try:
                    atomic_write_json(series_dir, new_resp_path, validated.model_dump())
                    staged_files.append(new_resp_path)

                    prev_resp_rel = target_entry["response_file"]
                    history = list(target_entry.get("revision_history") or [])
                    history.append({"revision": rev_num, "previous_response_file": prev_resp_rel, "new_response_file": new_resp_rel})
                    target_entry["response_file"] = new_resp_rel
                    target_entry["revision_count"] = rev_num
                    target_entry["last_revision_backup"] = prev_resp_rel
                    target_entry["revision_history"] = history

                    # Write updated pending next-chunk request/prompt to NEW revision paths (never overwrite live pending files).
                    next_entry = next(
                        (c for c in state["chunks"] if c["chunk_index"] == target_entry["chunk_index"] + 1),
                        None,
                    )
                    if next_entry is not None and next_entry["status"] == "PENDING":
                        by_id = validated.by_region_id()
                        tail_items = [
                            NeighborContextItem(
                                region_id=r.region_id,
                                source_text=r.source_text,
                                known_translation=by_id[r.region_id].translation,
                                speaker=by_id[r.region_id].speaker or r.speaker_hint,
                            )
                            for r in request.regions[-self._trailing_count :]
                        ]
                        next_req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, next_entry["request_file"]))
                        next_req = TranslationRequest.model_validate_json(next_req_path.read_text(encoding="utf-8"))
                        next_req = next_req.model_copy(update={"previous_chunk_tail": tail_items})
                        new_next_req_rel = f"revisions/{next_entry['request_id']}_req_r{rev_num:02d}_{tok}.json"
                        new_next_prompt_rel = f"revisions/{next_entry['request_id']}_prompt_r{rev_num:02d}_{tok}.md"
                        new_next_req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, new_next_req_rel))
                        new_next_prompt_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, new_next_prompt_rel))
                        atomic_write_json(series_dir, new_next_req_path, next_req.model_dump())
                        staged_files.append(new_next_req_path)
                        atomic_write_text(
                            series_dir,
                            new_next_prompt_path,
                            _render_handoff_prompt(
                                next_req,
                                self._vi_pack.master_rules.rules_text,
                                continuity_summary=str(state.get("continuity_summary") or ""),
                                continuity_provenance=state.get("continuity_provenance"),
                            ),
                        )
                        staged_files.append(new_next_prompt_path)
                        next_entry["request_file"] = new_next_req_rel
                        next_entry["prompt_file"] = new_next_prompt_rel

                    # Single atomic commit point!
                    atomic_write_json(series_dir, state_path, state)
                except Exception:
                    for orphan in staged_files:
                        try:
                            orphan.unlink(missing_ok=True)
                        except OSError:
                            pass
                    raise
                return validated

            # T1-B06: Enforce STRICT sequential submission order — only the first PENDING chunk may be submitted.
            next_pending = next((c for c in state["chunks"] if c["status"] == "PENDING"), None)
            if next_pending is None:
                raise ValueError("All handoff chunks have already been submitted.")
            if request_id is not None and request_id != next_pending["request_id"]:
                raise ValueError(
                    f"Out-of-order chunk submission rejected: expected '{next_pending['request_id']}' "
                    f"(next pending chunk), got '{request_id}'."
                )
            target_entry = next_pending

            req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, target_entry["request_file"]))
            request = TranslationRequest.model_validate_json(req_path.read_text(encoding="utf-8"))

            # Strict atomic validation BEFORE writing response or mutating pronoun state.
            validated = StrictTranslationValidator.parse_and_validate(request, response_raw)

            # Apply any proposed pronoun updates through the guarded transition policy (strictly raising on reject).
            for upd in validated.pronoun_updates:
                self._pronouns.transition_relationship(
                    upd.speaker,
                    upd.listener,
                    upd.pronoun_pair,
                    reason=upd.reason,
                    at=upd.at_region_id,
                    confidence=upd.confidence,
                    evidence=upd.evidence,
                    raise_on_reject=True,
                    symmetric=upd.symmetric,
                )

            resp_filename = f"{request.request_id}_response.json"
            resp_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, resp_filename))
            atomic_write_json(series_dir, resp_path, validated.model_dump())

            target_entry["status"] = "SUBMITTED"
            target_entry["response_file"] = resp_filename

            by_id = validated.by_region_id()
            tail_items = [
                NeighborContextItem(
                    region_id=r.region_id,
                    source_text=r.source_text,
                    known_translation=by_id[r.region_id].translation,
                    speaker=by_id[r.region_id].speaker or r.speaker_hint,
                )
                for r in request.regions[-self._trailing_count :]
            ]
            next_entry = next(
                (c for c in state["chunks"] if c["chunk_index"] == target_entry["chunk_index"] + 1),
                None,
            )
            if next_entry is not None and next_entry["status"] == "PENDING":
                next_req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, next_entry["request_file"]))
                next_req = TranslationRequest.model_validate_json(next_req_path.read_text(encoding="utf-8"))
                next_req = next_req.model_copy(
                    update={
                        "previous_chunk_tail": tail_items,
                        "pronoun_state": self._pronouns.all_relationships(),
                    }
                )
                atomic_write_json(series_dir, next_req_path, next_req.model_dump())
                next_prompt_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, next_entry["prompt_file"]))
                atomic_write_text(
                    series_dir,
                    next_prompt_path,
                    _render_handoff_prompt(
                        next_req,
                        self._vi_pack.master_rules.rules_text,
                        continuity_summary=str(state.get("continuity_summary") or ""),
                        continuity_provenance=state.get("continuity_provenance"),
                    ),
                )

            sem_cont = dict(state.get("semantic_continuations") or {})
            for item in validated.translations:
                if item.continues_from:
                    sem_cont[item.region_id] = item.continues_from
            state["semantic_continuations"] = sem_cont
            state["pronoun_state"] = self._pronouns.export_state()
            atomic_write_json(series_dir, state_path, state)
            return validated

    def load_merged_translations(
        self,
        series_dir: Path,
        chapter_id: str,
        artifact: RegionsArtifact,
        *,
        output_ns: str | None = None,
    ) -> dict[str, str]:
        """
        Merge all submitted chunk responses, RE-VALIDATING every single response against its
        original request file (missing/unknown/duplicate ID, request_id, artifact_sha256).
        """
        state = self._load_state(series_dir, chapter_id, output_ns)
        if state.get("artifact_sha256") != artifact.artifact_sha256:
            raise ValueError(
                "Handoff state artifact_sha256 does not match current regions.json — stale handoff blocked."
            )

        merged: dict[str, str] = {}
        for entry in state["chunks"]:
            if entry["status"] != "SUBMITTED" or not entry.get("response_file"):
                raise ValueError(f"Chunk '{entry['request_id']}' is still {entry['status']}; cannot resume render.")
            req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, entry["request_file"]))
            resp_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, entry["response_file"]))
            req = TranslationRequest.model_validate_json(req_path.read_text(encoding="utf-8"))
            if req.artifact_sha256 != artifact.artifact_sha256:
                raise ValueError(f"Stale chunk request '{req.request_id}' (artifact_sha256 mismatch).")

            # Full strict re-validation on raw JSON bytes from disk.
            validated = StrictTranslationValidator.parse_and_validate(req, resp_path.read_text(encoding="utf-8"))
            for rid, item in validated.by_region_id().items():
                if rid in merged:
                    raise ValueError(f"Duplicate region_id '{rid}' across chunks.")
                merged[rid] = item.translation

        expected = {
            r.region_id for r in artifact.regions
            if not r.ocr_empty
            and r.source_text.strip()
            and getattr(r, "translation_required", True)
            and r.inpaint_method != "skipped_page_number"
        }
        missing = expected - set(merged.keys())
        extra = set(merged.keys()) - expected
        if missing:
            raise ValueError(f"Missing translation(s) before render: {sorted(missing)[:5]}")
        if extra:
            raise ValueError(f"Unknown translation region_id(s) not in regions.json: {sorted(extra)[:5]}")
        return merged

    def load_semantic_continuations(
        self,
        series_dir: Path,
        chapter_id: str,
        artifact: RegionsArtifact,
        *,
        output_ns: str | None = None,
    ) -> dict[str, str]:
        """Re-read validated `continues_from` hints directly from submitted chunk responses (KOR-R4C-A02)."""
        state = self._load_state(series_dir, chapter_id, output_ns)
        if state.get("artifact_sha256") != artifact.artifact_sha256:
            raise ValueError("Handoff state artifact_sha256 mismatch while loading semantic continuations.")
        conts: dict[str, str] = {}
        for entry in state["chunks"]:
            if entry["status"] != "SUBMITTED" or not entry.get("response_file"):
                continue
            req_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, entry["request_file"]))
            resp_path = resolve_output_path(series_dir, *_handoff_parts(chapter_id, output_ns, entry["response_file"]))
            req = TranslationRequest.model_validate_json(req_path.read_text(encoding="utf-8"))
            validated = StrictTranslationValidator.parse_and_validate(req, resp_path.read_text(encoding="utf-8"))
            for item in validated.translations:
                if item.continues_from:
                    conts[item.region_id] = item.continues_from
        return conts

    def write_effective_reading_order(
        self,
        series_dir: Path,
        chapter_id: str,
        artifact: RegionsArtifact,
        *,
        output_ns: str | None = None,
    ) -> tuple[Path, dict[str, str]]:
        """Emit derived `effective_reading_order.json` from validated `continues_from` hints without mutating regions.json."""
        from ...vision.reading_layout import apply_semantic_continuation_order

        continuations = self.load_semantic_continuations(series_dir, chapter_id, artifact, output_ns=output_ns)
        by_page: dict[str, list[dict[str, Any]]] = {}
        for r in artifact.regions:
            by_page.setdefault(r.page_id, []).append({"region_id": r.region_id, "page_id": r.page_id, "reading_order": r.reading_order})
        ordered_all: list[dict[str, Any]] = []
        pages_out: dict[str, list[str]] = {}
        seq = 0
        for pid in sorted(by_page):
            reordered = apply_semantic_continuation_order(by_page[pid], continuations)
            pages_out[pid] = [item["region_id"] for item in reordered]
            for item in reordered:
                ordered_all.append({"region_id": item["region_id"], "page_id": pid, "effective_reading_order": seq})
                seq += 1
        out_parts = (chapter_id, output_ns, "effective_reading_order.json") if output_ns else (chapter_id, "effective_reading_order.json")
        out_path = resolve_output_path(series_dir, *out_parts)
        atomic_write_json(
            series_dir,
            out_path,
            {
                "schema_version": "kannimy-effective-reading-order/1.0",
                "job_id": artifact.job_id,
                "artifact_sha256": artifact.artifact_sha256,
                "semantic_continuations": continuations,
                "pages": pages_out,
                "regions": ordered_all,
            },
        )
        return out_path, continuations
