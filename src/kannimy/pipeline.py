"""High-level orchestration: vision -> prepare -> submit -> resume (CPU-only)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Any

from PIL import Image

from . import UPSTREAM_COMMIT
from .config import load_default_render_min_font_size
from .contracts import RegionsArtifact, TestReport, TranslationRequest, TranslationResponse
from .local_agent.adapters.antigravity_handoff import AntigravityHandoffAdapter
from .local_agent.adapters.codex_cli import CodexCliAdapter
from .local_agent.adapters.generic_cmd import GenericCmdAdapter, acquire_translate_lock
from .local_agent.characters import PronounRelationshipRegistry
from .local_agent.continuity import (
    ContinuityError,
    SeriesContinuitySnapshot,
    compute_handoff_revision_sha256,
    load_continuity_snapshot,
    load_glossary_file,
    merge_glossaries,
    sanitize_story_summary,
    validate_completed_report,
    validate_continuity_for_target,
    verify_render_overrides_on_disk,
    verify_rendered_outputs_exist,
)
from .local_agent.glossary import GlossaryManager
from .local_agent.registry import build_default_agent_registry
from .providers.gpu.base import GpuDuplicateJobError, GpuJobFailedError, VisionJobRequest, VisionJobResult
from .providers.gpu.kaggle_provider import KaggleGpuProvider
from .providers.gpu.mock_provider import MockGpuProvider
from .providers.gpu.modal_provider import ModalGpuProvider
from .providers.gpu.registry import GpuProviderRegistry, _locked_ledger
from .rendering.font_registry import FontRegistry
from .rendering.overrides import RenderOverrideEntry, load_render_overrides
from .rendering.renderer import RenderConfig, render_page_regions
from .reporting.compare import build_three_column_comparison
from .vision.regions import verify_artifact_integrity
from .workspace import (
    LoadedChapter,
    _is_reparse_point,
    atomic_write_bytes,
    atomic_write_json,
    compute_sha256,
    ensure_within_dir,
    load_and_validate_chapter,
    normalize_lang_code,
    resolve_output_path,
    snapshot_directory_hashes,
    verify_source_immutability,
)


def _ns_parts(chapter_id: str, output_ns: str | None, *tail: str) -> tuple[str, ...]:
    if output_ns:
        return (chapter_id, output_ns, *tail)
    return (chapter_id, *tail)


def verify_input_snapshot_against_disk(
    loaded: LoadedChapter,
    output_ns: str | None = None,
    *,
    artifact: RegionsArtifact | None = None,
) -> dict[str, Any]:
    """Enforce execution-bound input_snapshot.json across prepare/submit/resume (R2-B02, R3-B02)."""
    snap_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "input_snapshot.json"))
    if not snap_path.is_file():
        raise RuntimeError(
            f"Missing input_snapshot.json ({snap_path}). Re-run vision stage to establish immutable input baseline."
        )
    raw = json.loads(snap_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != "kannimy-input-snapshot/1.0":
        raise RuntimeError(f"Invalid or legacy input_snapshot.json format at {snap_path}. Re-run vision stage.")
    if raw.get("status") != "COMPLETED":
        raise RuntimeError(
            f"Vision execution snapshot is not COMPLETED (status={raw.get('status')!r}, job_id={raw.get('job_id')!r}); "
            "refusing to reuse stale artifact."
        )
    expected_files = raw.get("files")
    if not isinstance(expected_files, dict):
        raise RuntimeError(f"Malformed input_snapshot.json 'files' map at {snap_path}.")
    actual_snapshot = snapshot_directory_hashes(loaded.chapter_dir)
    if actual_snapshot != expected_files:
        raise RuntimeError(
            f"Source immutability violation: chapters/{loaded.chapter_id} changed since vision stage started."
        )
    if artifact is not None:
        if raw.get("job_id") != artifact.job_id:
            raise RuntimeError(
                f"Snapshot/artifact execution mismatch: snapshot job_id={raw.get('job_id')!r} != artifact job_id={artifact.job_id!r}."
            )
        if not artifact.artifact_sha256 or str(raw.get("artifact_sha256", "")).lower() != artifact.artifact_sha256.lower():
            raise RuntimeError(
                "Snapshot/artifact hash mismatch: refusing to combine new snapshot with stale/tampered artifact."
            )
    return raw


def validate_workspace(series_dir: str | Path, chapter_id: str, *, verify_hashes: bool = True) -> LoadedChapter:
    return load_and_validate_chapter(series_dir, chapter_id, verify_hashes=verify_hashes)


def build_default_gpu_registry() -> GpuProviderRegistry:
    reg = GpuProviderRegistry()
    reg.register("mock", MockGpuProvider)
    reg.register("modal", ModalGpuProvider)
    reg.register("kaggle", KaggleGpuProvider)
    return reg


def run_vision_stage(
    series_dir: str | Path,
    chapter_id: str,
    *,
    provider: str = "modal",
    detector: str = "default",
    two_pass: bool = False,
    selected_pages: list[str] | None = None,
    output_ns: str | None = None,
    reading_layout: str = "standard",
    text_threshold: float | None = None,
    box_threshold: float | None = None,
    gpu_provider_instance: Any | None = None,
    verify_hashes: bool = True,
) -> VisionJobResult:
    """
    Run vision stage and snapshot input hashes upfront under output/<chapter>/[ns/]input_snapshot.json.
    """
    loaded = load_and_validate_chapter(series_dir, chapter_id, verify_hashes=verify_hashes)
    out_dir = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns))
    out_dir.mkdir(parents=True, exist_ok=True)

    snap_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "input_snapshot.json"))
    job_suffix = f"{output_ns}" if output_ns else provider
    logical_job_key = f"{loaded.series.slug}/{loaded.chapter_id}/{job_suffix}"
    unique_job_id = f"{loaded.series.slug}-{loaded.chapter_id}-{job_suffix}-{int(time.time())}-{secrets.token_hex(4)}"
    req = VisionJobRequest(
        job_id=unique_job_id,
        logical_job_key=logical_job_key,
        series_dir=loaded.series_dir,
        series_slug=loaded.series.slug,
        chapter_id=loaded.chapter_id,
        source_language=normalize_lang_code(loaded.chapter.language),
        reading_direction=loaded.series.reading_direction,
        image_paths=loaded.image_paths,
        source_hashes=loaded.source_hashes,
        output_dir=out_dir,
        output_namespace=output_ns or "",
        detector=detector,
        mode="two_pass" if two_pass else "one_pass",
        selected_pages=selected_pages,
        reading_layout=reading_layout,  # type: ignore[arg-type]
        series_tags=list(loaded.series.tags),
        text_threshold=text_threshold,
        box_threshold=box_threshold,
    )

    def _write_snapshot(status: str, artifact_sha256: str | None) -> None:
        atomic_write_json(
            loaded.series_dir,
            snap_path,
            {
                "schema_version": "kannimy-input-snapshot/1.0",
                "job_id": unique_job_id,
                "logical_job_key": logical_job_key,
                "status": status,
                "artifact_sha256": artifact_sha256,
                "files": loaded.chapter_snapshot,
            },
        )

    # Refuse reusing an already completed Modal namespace BEFORE touching input_snapshot.json (FIX004-R2-A02).
    # Non-Modal providers preserve existing R3-B02 rerun-failure snapshot invalidation semantics.
    regions_dest = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "regions.json"))
    if ((provider == "modal") or isinstance(gpu_provider_instance, ModalGpuProvider)) and regions_dest.exists():
        raise GpuJobFailedError(
            f"Output namespace already contains completed artifact: {regions_dest}. Use a fresh --output-ns."
        )

    try:
        if gpu_provider_instance is not None:
            res = gpu_provider_instance.run_vision_job(req)
        else:
            reg = build_default_gpu_registry()
            res = reg.dispatch_with_policy(req, primary=provider, allow_auto_fallback=False)
    except GpuDuplicateJobError:
        # Active/uncertain prior job blocked before execution — keep prior snapshot untouched.
        raise
    except Exception:
        # Invalidate snapshot so downstream prepare/submit/resume CANNOT reuse stale prior artifact (R3-B02).
        _write_snapshot("FAILED", None)
        raise

    if verify_hashes and not verify_source_immutability(loaded):
        _write_snapshot("FAILED", None)
        raise RuntimeError("Source immutability violation detected after vision stage!")

    _write_snapshot("COMPLETED", res.artifact.artifact_sha256)
    vision_meta_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "vision_meta.json"))
    gpu_page_time_s = round(sum(float(p.timing_ms.get("total_ms", 0.0)) for p in res.artifact.pages) / 1000.0, 3)
    meta_dict = res.metadata if isinstance(res.metadata, dict) else {}
    gpu_time_val = res.gpu_time_s if (res.gpu_time_s is not None and res.gpu_time_s > 0.0) else None
    if gpu_time_val is None and meta_dict.get("provider_gpu_time_s") is not None:
        gpu_time_val = float(meta_dict["provider_gpu_time_s"])
    est_cost_val = res.estimated_cost_usd
    cost_rate_prov = meta_dict.get("cost_rate_provenance")
    cost_rate_val = meta_dict.get("cost_rate_usd_per_s")
    atomic_write_json(
        loaded.series_dir,
        vision_meta_path,
        {
            "schema_version": "kannimy-vision-meta/1.0",
            "job_id": res.job_id,
            "artifact_sha256": res.artifact.artifact_sha256,
            "provider": res.provider,
            "gpu_time_s": round(gpu_time_val, 3) if gpu_time_val is not None else None,
            "gpu_page_time_s": gpu_page_time_s,
            "provider_wall_time_s": meta_dict.get("provider_wall_time_s"),
            "estimated_cost_usd": round(float(est_cost_val), 6) if est_cost_val is not None else None,
            "cost_rate_usd_per_s": cost_rate_val,
            "cost_rate_provenance": cost_rate_prov,
            "batch_count": meta_dict.get("batch_count", 1),
        },
    )
    return res


def run_kaggle_collect(
    series_dir: str | Path,
    chapter_id: str,
    *,
    output_ns: str = "kaggle",
    job_id: str | None = None,
    kernel_ref: str | None = None,
    detector: str = "default",
    two_pass: bool = False,
    selected_pages: list[str] | None = None,
    reading_layout: str = "standard",
    text_threshold: float | None = None,
    box_threshold: float | None = None,
    mark_failed: bool = False,
    kaggle_provider_instance: Any | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Collect a late-completing Kaggle vision job (e.g. after queue timeout) without re-running GPU."""
    loaded = load_and_validate_chapter(series_dir, chapter_id, verify_hashes=verify_hashes)
    out_dir = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns))
    snap_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "input_snapshot.json"))
    ledger_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "_jobs_ledger.json"))
    regions_dest = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "regions.json"))

    if regions_dest.is_file():
        raise GpuJobFailedError(
            f"Output namespace already contains regions.json: {regions_dest}. Refusing to overwrite."
        )
    if not snap_path.is_file():
        raise FileNotFoundError(
            f"Missing input_snapshot.json ({snap_path}); cannot reconcile unknown execution."
        )
    snap_raw = json.loads(snap_path.read_text(encoding="utf-8"))
    if not isinstance(snap_raw, dict) or snap_raw.get("schema_version") != "kannimy-input-snapshot/1.0":
        raise RuntimeError(f"Invalid input_snapshot.json format at {snap_path}.")
    if snap_raw.get("status") == "COMPLETED":
        raise GpuJobFailedError(
            f"Namespace '{output_ns}' snapshot is already COMPLETED (job_id={snap_raw.get('job_id')!r})."
        )
    expected_files = snap_raw.get("files")
    if not isinstance(expected_files, dict) or loaded.chapter_snapshot != expected_files:
        raise RuntimeError(
            f"Source immutability violation: chapters/{loaded.chapter_id} changed since original vision job started."
        )

    target_job_id = (job_id or str(snap_raw.get("job_id") or "")).strip()
    if not target_job_id:
        raise RuntimeError(f"Missing target job_id in {snap_path}; pass --job-id explicitly.")
    logical_job_key = str(snap_raw.get("logical_job_key") or f"{loaded.series.slug}/{loaded.chapter_id}/{output_ns}")

    if ledger_path.is_file():
        ledger_raw = json.loads(ledger_path.read_text(encoding="utf-8"))
        existing = ledger_raw.get(target_job_id) if isinstance(ledger_raw, dict) else None
        if isinstance(existing, dict) and existing.get("status") == "COMPLETED":
            raise GpuJobFailedError(f"Ledger entry '{target_job_id}' is already COMPLETED.")

    req = VisionJobRequest(
        job_id=target_job_id,
        logical_job_key=logical_job_key,
        series_dir=loaded.series_dir,
        series_slug=loaded.series.slug,
        chapter_id=loaded.chapter_id,
        source_language=normalize_lang_code(loaded.chapter.language),
        reading_direction=loaded.series.reading_direction,
        image_paths=loaded.image_paths,
        source_hashes=loaded.source_hashes,
        output_dir=out_dir,
        output_namespace=output_ns,
        detector=detector,
        mode="two_pass" if two_pass else "one_pass",
        selected_pages=selected_pages,
        reading_layout=reading_layout,  # type: ignore[arg-type]
        series_tags=list(loaded.series.tags),
        text_threshold=text_threshold,
        box_threshold=box_threshold,
    )

    provider = kaggle_provider_instance or KaggleGpuProvider()
    collect_res = provider.collect_completed_job(req, kernel_ref=kernel_ref)
    now_iso = datetime.now(timezone.utc).isoformat()

    if collect_res.outcome == "STILL_ACTIVE":
        return {
            "status": "STILL_ACTIVE",
            "job_id": target_job_id,
            "output_ns": output_ns,
            "kernel_ref": collect_res.kernel_ref,
            "remote_status": collect_res.remote_status,
            "message": collect_res.message,
        }

    if collect_res.outcome == "REMOTE_TERMINATED":
        if not mark_failed:
            return {
                "status": "REMOTE_TERMINATED",
                "job_id": target_job_id,
                "output_ns": output_ns,
                "kernel_ref": collect_res.kernel_ref,
                "remote_status": collect_res.remote_status,
                "ledger_updated": False,
                "message": (
                    f"{collect_res.message} No local files modified because shared kernel slug may reflect "
                    "a newer job; re-run with --mark-failed once verified."
                ),
            }
        with _locked_ledger(ledger_path):
            ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {}
            prev = ledger.get(target_job_id, {}) if isinstance(ledger.get(target_job_id), dict) else {}
            entry: dict[str, Any] = {
                "execution_id": target_job_id,
                "logical_job_key": logical_job_key,
                "status": "FAILED",
                "provider": "kaggle",
                "reconciled_at": now_iso,
                "reconciled_note": collect_res.message[:300],
            }
            if prev.get("error"):
                entry["previous_error"] = prev["error"]
            if prev.get("last_status"):
                entry["previous_last_status"] = prev["last_status"]
            ledger[target_job_id] = entry
            atomic_write_json(loaded.series_dir, ledger_path, ledger)
        atomic_write_json(
            loaded.series_dir,
            snap_path,
            {
                "schema_version": "kannimy-input-snapshot/1.0",
                "job_id": target_job_id,
                "logical_job_key": logical_job_key,
                "status": "FAILED",
                "artifact_sha256": None,
                "files": expected_files,
            },
        )
        return {
            "status": "RECONCILED_FAILED",
            "job_id": target_job_id,
            "output_ns": output_ns,
            "kernel_ref": collect_res.kernel_ref,
            "remote_status": collect_res.remote_status,
            "ledger_updated": True,
            "message": collect_res.message,
        }

    res = collect_res.vision_result
    assert res is not None
    atomic_write_json(
        loaded.series_dir,
        snap_path,
        {
            "schema_version": "kannimy-input-snapshot/1.0",
            "job_id": target_job_id,
            "logical_job_key": logical_job_key,
            "status": "COMPLETED",
            "artifact_sha256": res.artifact.artifact_sha256,
            "files": expected_files,
        },
    )
    gpu_page_time_s = round(sum(float(p.timing_ms.get("total_ms", 0.0)) for p in res.artifact.pages) / 1000.0, 3)
    vision_meta_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "vision_meta.json"))
    atomic_write_json(
        loaded.series_dir,
        vision_meta_path,
        {
            "schema_version": "kannimy-vision-meta/1.0",
            "job_id": res.job_id,
            "artifact_sha256": res.artifact.artifact_sha256,
            "provider": res.provider,
            "gpu_time_s": None,
            "gpu_page_time_s": gpu_page_time_s,
            "provider_wall_time_s": None,
            "estimated_cost_usd": None,
            "cost_rate_usd_per_s": None,
            "cost_rate_provenance": None,
            "batch_count": 1,
        },
    )
    with _locked_ledger(ledger_path):
        ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {}
        prev = ledger.get(target_job_id, {}) if isinstance(ledger.get(target_job_id), dict) else {}
        entry = {
            "execution_id": target_job_id,
            "logical_job_key": logical_job_key,
            "status": "COMPLETED",
            "provider": "kaggle",
            "finished_at": now_iso,
            "reconciled_at": now_iso,
        }
        if prev.get("error"):
            entry["previous_error"] = prev["error"]
        if prev.get("last_status"):
            entry["previous_last_status"] = prev["last_status"]
        ledger[target_job_id] = entry
        atomic_write_json(loaded.series_dir, ledger_path, ledger)

    return {
        "status": "COLLECTED",
        "job_id": res.job_id,
        "provider": res.provider,
        "output_ns": output_ns,
        "kernel_ref": collect_res.kernel_ref,
        "pages": len(res.artifact.pages),
        "regions": len(res.artifact.regions),
        "artifact_sha256": res.artifact.artifact_sha256,
        "regions_path": str(res.regions_path),
    }


def _write_json_exclusive(path: Path, data: dict[str, Any]) -> None:
    """Create a new UTF-8 JSON file atomically without overwriting any existing file (O_CREAT | O_EXCL)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(path), flags, 0o644)
    try:
        written = 0
        while written < len(raw):
            n = os.write(fd, raw[written:])
            if n <= 0:
                raise OSError(f"Short write while creating {path}.")
            written += n
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            path.unlink()
        except OSError:
            pass
        raise
    else:
        os.close(fd)


def _check_no_reparse_ancestors(target: Path, stop_at: Path) -> None:
    """Reject symlinks/junctions anywhere along the chain from target up to stop_at (inclusive)."""
    cur = target
    stop_norm = os.path.normcase(os.path.abspath(str(stop_at)))
    while True:
        if cur.exists() or cur.is_symlink():
            if _is_reparse_point(cur):
                raise ContinuityError(f"Refusing path containing symlink/junction: {cur}")
        if os.path.normcase(os.path.abspath(str(cur))) == stop_norm:
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def run_prepare_stage(
    series_dir: str | Path,
    chapter_id: str,
    *,
    agent_name: str = "antigravity_handoff",
    glossary: dict[str, str] | None = None,
    output_ns: str | None = None,
    continuity_path: str | Path | None = None,
    glossary_path: str | Path | None = None,
    allow_mock_continuity_for_test: bool = False,
    adapter_instance: Any | None = None,
) -> list[TranslationRequest]:
    """Verify input_snapshot.json and regions.json hash & bounds before creating handoff chunks (T1-B03, R2-B02)."""
    loaded = load_and_validate_chapter(series_dir, chapter_id, verify_hashes=False)
    regions_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "regions.json"))
    if not regions_path.is_file():
        raise FileNotFoundError(f"regions.json missing: {regions_path}. Run vision stage first.")
    artifact = RegionsArtifact.model_validate_json(regions_path.read_text(encoding="utf-8"))
    verify_artifact_integrity(artifact, verify_clean_files=False)
    verify_input_snapshot_against_disk(loaded, output_ns=output_ns, artifact=artifact)

    extra_glossary = merge_glossaries(
        glossary or {},
        load_glossary_file(glossary_path) if glossary_path is not None else {},
    )
    continuity_summary = ""
    continuity_provenance: dict[str, Any] | None = None
    seeded_pronouns: PronounRelationshipRegistry | None = None
    merged_glossary = extra_glossary

    if continuity_path is not None:
        snap = load_continuity_snapshot(continuity_path)
        _, continuity_provenance = validate_continuity_for_target(
            snap,
            target_series_slug=loaded.series.slug,
            target_provider=loaded.series.provider,
            target_provider_series_id=loaded.series.provider_series_id,
            target_source_language=artifact.source_language,
            target_chapter_number=loaded.chapter.chapter_number,
            series_dir=loaded.series_dir,
            allow_mock_for_test=allow_mock_continuity_for_test,
        )
        merged_glossary = merge_glossaries(snap.glossary, extra_glossary)
        continuity_summary = sanitize_story_summary(snap.story_summary)
        seeded_pronouns = PronounRelationshipRegistry()
        seeded_pronouns.load_state(snap.pronoun_state)

    if adapter_instance is not None:
        adapter = adapter_instance
    elif agent_name.lower().strip() in ("antigravity_handoff", "generic_cmd", "codex_cli") and (seeded_pronouns is not None or merged_glossary):
        norm_agent = agent_name.lower().strip()
        if norm_agent == "antigravity_handoff":
            adapter = AntigravityHandoffAdapter(
                pronoun_registry=seeded_pronouns,
                glossary_manager=GlossaryManager(merged_glossary),
            )
        elif norm_agent == "codex_cli":
            adapter = CodexCliAdapter(
                pronoun_registry=seeded_pronouns,
                glossary_manager=GlossaryManager(merged_glossary),
            )
        else:
            adapter = GenericCmdAdapter(
                pronoun_registry=seeded_pronouns,
                glossary_manager=GlossaryManager(merged_glossary),
            )
    else:
        adapter = build_default_agent_registry().get(agent_name)

    extra_kwargs: dict[str, Any] = {}
    if continuity_provenance is not None or continuity_summary:
        extra_kwargs["continuity_summary"] = continuity_summary
        extra_kwargs["continuity_provenance"] = continuity_provenance
    return adapter.prepare_handoff(
        artifact,
        series_dir=loaded.series_dir,
        chapter_id=loaded.chapter_id,
        series_reference=loaded.series.model_dump(),
        lore_text=loaded.lore_text,
        glossary=merged_glossary or None,
        output_ns=output_ns,
        **extra_kwargs,
    )


def run_continuity_export(
    series_dir: str | Path,
    chapter_id: str,
    *,
    output_ns: str | None = None,
    out_path: str | Path,
    summary: str | None = None,
    summary_file: str | Path | None = None,
    glossary_file: str | Path | None = None,
    allow_mock_for_test: bool = False,
) -> dict[str, Any]:
    """Export a fail-closed series continuity snapshot from a fully completed, rendered chapter."""
    if summary is not None and summary_file is not None:
        raise ContinuityError("Specify either --summary or --summary-file, not both.")

    loaded = load_and_validate_chapter(series_dir, chapter_id, verify_hashes=True)
    regions_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "regions.json"))
    if not regions_path.is_file():
        raise ContinuityError(f"regions.json missing: {regions_path}")
    artifact = RegionsArtifact.model_validate_json(regions_path.read_text(encoding="utf-8"))
    clean_dir = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "clean"))
    verify_artifact_integrity(artifact, clean_dir=clean_dir, verify_clean_files=True)
    verify_input_snapshot_against_disk(loaded, output_ns=output_ns, artifact=artifact)

    state_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "handoff", "state.json"))
    if not state_path.is_file():
        raise ContinuityError(f"Missing handoff/state.json: {state_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    chunks = state.get("chunks") if isinstance(state, dict) else None
    if not isinstance(chunks, list) or not chunks:
        raise ContinuityError("Cannot export continuity from empty or malformed handoff state.")
    if state.get("artifact_sha256") != artifact.artifact_sha256:
        raise ContinuityError("Handoff state artifact_sha256 does not match regions.json.")
    pending = [c.get("request_id") for c in chunks if c.get("status") != "SUBMITTED"]
    if pending:
        raise ContinuityError(f"Cannot export continuity while chunks remain unsubmitted: {pending[:5]}")

    handoff_rev = compute_handoff_revision_sha256(loaded.series_dir, loaded.chapter_id, output_ns=output_ns)

    report_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "test_report.json"))
    if not report_path.is_file():
        raise ContinuityError(f"Missing test_report.json ({report_path}). Run CPU resume before exporting continuity.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_sha_map = validate_completed_report(
        report,
        artifact=artifact,
        expected_page_count=int(loaded.chapter.page_count),
        expected_handoff_revision=handoff_rev,
        allow_mock_for_test=allow_mock_for_test,
    )
    verify_rendered_outputs_exist(
        loaded.series_dir,
        loaded.chapter_id,
        artifact,
        output_ns=output_ns,
        expected_sha256_map=expected_sha_map,
    )
    verify_render_overrides_on_disk(
        loaded.series_dir,
        loaded.chapter_id,
        artifact,
        report["metadata"],
        output_ns=output_ns,
    )

    # Recover effective glossary from active first chunk request (if any) and merge optional glossary_file.
    base_glossary: dict[str, str] = {}
    first_req_rel = chunks[0].get("request_file")
    if isinstance(first_req_rel, str) and first_req_rel:
        first_req_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "handoff", first_req_rel))
        if first_req_path.is_file():
            first_req_raw = json.loads(first_req_path.read_text(encoding="utf-8"))
            if isinstance(first_req_raw.get("glossary"), dict):
                base_glossary = first_req_raw["glossary"]
    extra_glossary = load_glossary_file(glossary_file) if glossary_file is not None else {}
    merged_glossary = merge_glossaries(base_glossary, extra_glossary)

    raw_summary = Path(summary_file).read_text(encoding="utf-8") if summary_file is not None else summary
    safe_summary = sanitize_story_summary(raw_summary)

    pronoun_state = state.get("pronoun_state") or {}
    reg = PronounRelationshipRegistry()
    reg.load_state(pronoun_state)

    allowed_ns_dir = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns))
    dest = Path(out_path)
    _check_no_reparse_ancestors(dest, loaded.series_dir)
    resolved_dest = ensure_within_dir(dest, allowed_ns_dir, label="continuity_out_path")

    snapshot = SeriesContinuitySnapshot(
        series_slug=loaded.series.slug,
        provider=loaded.series.provider,
        provider_series_id=loaded.series.provider_series_id,
        source_chapter_id=loaded.chapter_id,
        source_chapter_number=loaded.chapter.chapter_number,
        source_output_ns=output_ns or "",
        source_artifact_sha256=str(artifact.artifact_sha256),
        source_handoff_revision_sha256=handoff_rev,
        source_language=artifact.source_language,
        pronoun_state=reg.export_state(),
        glossary=merged_glossary,
        story_summary=safe_summary,
    )
    _write_json_exclusive(resolved_dest, snapshot.model_dump())
    return {
        "status": "OK",
        "path": str(resolved_dest),
        "series_slug": snapshot.series_slug,
        "source_chapter_id": snapshot.source_chapter_id,
        "source_chapter_number": snapshot.source_chapter_number,
        "source_artifact_sha256": snapshot.source_artifact_sha256,
        "source_handoff_revision_sha256": snapshot.source_handoff_revision_sha256,
        "pronoun_pairs": len(snapshot.pronoun_state),
        "glossary_terms": len(snapshot.glossary),
        "summary_chars": len(snapshot.story_summary),
    }


def run_submit_stage(
    series_dir: str | Path,
    chapter_id: str,
    response_raw: str | dict[str, Any],
    *,
    agent_name: str = "antigravity_handoff",
    request_id: str | None = None,
    output_ns: str | None = None,
    replace: bool = False,
    adapter_instance: Any | None = None,
) -> TranslationResponse:
    loaded = load_and_validate_chapter(series_dir, chapter_id, verify_hashes=False)
    regions_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "regions.json"))
    if not regions_path.is_file():
        raise FileNotFoundError(f"regions.json missing: {regions_path}. Run vision stage first.")
    artifact = RegionsArtifact.model_validate_json(regions_path.read_text(encoding="utf-8"))
    verify_artifact_integrity(artifact, verify_clean_files=False)
    verify_input_snapshot_against_disk(loaded, output_ns=output_ns, artifact=artifact)
    adapter = adapter_instance or build_default_agent_registry().get(agent_name)
    submit_kwargs: dict[str, Any] = {"request_id": request_id, "output_ns": output_ns}
    if replace:
        submit_kwargs["replace"] = True
    return adapter.submit_response(
        loaded.series_dir,
        loaded.chapter_id,
        response_raw,
        **submit_kwargs,
    )


_SAFE_NS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _validate_safe_namespace(ns: str, label: str) -> str:
    val = str(ns or "").strip()
    if not _SAFE_NS_RE.match(val) or val.endswith("."):
        raise ValueError(f"Invalid {label}: {ns!r} (expected single safe segment without trailing dot).")
    if val.split(".")[0].upper() in _WIN_RESERVED_NAMES:
        raise ValueError(f"Invalid {label}: {ns!r} (Windows reserved device name).")
    return val


def _validate_safe_asset_filename(name: str | None, label: str) -> str:
    """Enforce single safe filename (no traversal, separators, drive prefix, trailing dot, or reserved names)."""
    val = str(name or "")
    if not val or val in (".", "..") or val.endswith((".", " ")):
        raise ValueError(f"Invalid {label}: {name!r}")
    if "/" in val or "\\" in val or ":" in val or "\x00" in val or ".." in val:
        raise ValueError(f"Unsafe path characters in {label}: {name!r}")
    if val.split(".")[0].upper() in _WIN_RESERVED_NAMES:
        raise ValueError(f"Reserved device name in {label}: {name!r}")
    return val


def run_reuse_vision_stage(
    series_dir: str | Path,
    chapter_id: str,
    *,
    from_ns: str,
    output_ns: str,
) -> dict[str, Any]:
    """
    CPU-only reuse of a verified completed vision artifact into a fresh namespace (TR-07).
    Validates raw un-resolved paths against symlinks/reparse points BEFORE resolution, verifies
    source ledger/vision_meta/declared mask SHA-256 provenance, performs independent file copies,
    never overwrites existing output_ns, never copies handoff/translated/compare/test_report/_jobs_ledger,
    and writes vision_reuse.json.
    """
    src_ns = _validate_safe_namespace(from_ns, "--from-ns")
    dst_ns = _validate_safe_namespace(output_ns, "--output-ns")
    if src_ns == dst_ns:
        raise ValueError(f"--output-ns ({dst_ns!r}) must differ from --from-ns ({src_ns!r}).")

    loaded = load_and_validate_chapter(series_dir, chapter_id, verify_hashes=True)
    # TR07-R1-A04: Check RAW un-resolved ancestors BEFORE calling resolve_output_path()!
    raw_out_root = loaded.series_dir / "output"
    raw_src_dir = raw_out_root / loaded.chapter_id / src_ns
    raw_dst_dir = raw_out_root / loaded.chapter_id / dst_ns
    _check_no_reparse_ancestors(raw_src_dir, loaded.series_dir)
    _check_no_reparse_ancestors(raw_dst_dir, loaded.series_dir)
    if not raw_src_dir.is_dir():
        raise FileNotFoundError(f"Source vision namespace does not exist: {raw_src_dir}")
    if raw_dst_dir.exists() or raw_dst_dir.is_symlink():
        raise FileExistsError(f"Destination namespace already exists (refusing overwrite): {raw_dst_dir}")

    src_dir = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, src_ns))
    dst_dir = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, dst_ns))

    regions_path = raw_src_dir / "regions.json"
    clean_dir = raw_src_dir / "clean"
    snap_path = raw_src_dir / "input_snapshot.json"
    for p in (regions_path, clean_dir, snap_path):
        if _is_reparse_point(p):
            raise RuntimeError(f"Refusing symlink/reparse path: {p}")
    if not regions_path.is_file() or not clean_dir.is_dir():
        raise FileNotFoundError(f"Source namespace missing regions.json or clean/: {src_dir}")
    artifact = RegionsArtifact.model_validate_json(regions_path.read_text(encoding="utf-8"))
    verify_artifact_integrity(artifact, clean_dir=clean_dir, verify_clean_files=True)
    snap_raw = verify_input_snapshot_against_disk(loaded, output_ns=src_ns, artifact=artifact)

    # TR07-R1-A05 & TR07-R2-A04: Verify source vision_meta.json provenance (REQUIRED for non-mock).
    is_mock = str(artifact.provider or "").strip().lower() == "mock"
    vmeta_path = raw_src_dir / "vision_meta.json"
    if not is_mock and not (vmeta_path.exists() or vmeta_path.is_symlink()):
        raise RuntimeError(f"Missing required vision_meta.json for non-mock reuse: {vmeta_path}")
    if vmeta_path.exists() or vmeta_path.is_symlink():
        if _is_reparse_point(vmeta_path) or not vmeta_path.is_file():
            raise RuntimeError(f"Refusing invalid/reparse vision_meta.json: {vmeta_path}")
        vm = json.loads(vmeta_path.read_text(encoding="utf-8"))
        if not isinstance(vm, dict):
            raise RuntimeError("Source vision_meta.json must be a JSON object.")
        if vm.get("job_id") != artifact.job_id:
            raise RuntimeError("Source vision_meta.json job_id mismatch against regions.json.")
        if str(vm.get("artifact_sha256") or "").lower() != str(artifact.artifact_sha256 or "").lower():
            raise RuntimeError("Source vision_meta.json artifact_sha256 mismatch against regions.json.")
        vm_provider = vm.get("provider")
        if not is_mock and (not isinstance(vm_provider, str) or not vm_provider.strip()):
            raise RuntimeError("Source vision_meta.json missing required provider for non-mock reuse.")
        if vm_provider is not None and str(vm_provider).strip().lower() != str(artifact.provider).strip().lower():
            raise RuntimeError("Source vision_meta.json provider mismatch against regions.json.")
        # Historical vision_meta.json may omit output_namespace; validate if present.
        if vm.get("output_namespace") not in (None, "", src_ns):
            raise RuntimeError("Source vision_meta.json output_namespace mismatch.")

    # Verify source ledger consistency for non-mock providers (never copy ledger into destination).
    src_ledger_path = raw_src_dir / "_jobs_ledger.json"
    expected_logical_key = f"{loaded.series.slug}/{loaded.chapter_id}/{src_ns}"
    if not is_mock:
        if _is_reparse_point(src_ledger_path) or not src_ledger_path.is_file():
            raise RuntimeError(f"Missing or reparse source _jobs_ledger.json: {src_ledger_path}")
        ledger = json.loads(src_ledger_path.read_text(encoding="utf-8"))
        job_entry = ledger.get(artifact.job_id) if isinstance(ledger, dict) else None
        if not isinstance(job_entry, dict) or job_entry.get("status") != "COMPLETED":
            raise RuntimeError(f"Source ledger does not show COMPLETED job '{artifact.job_id}'.")
        if str(job_entry.get("provider") or "").strip().lower() != str(artifact.provider or "").strip().lower():
            raise RuntimeError(f"Source ledger provider mismatch for job '{artifact.job_id}'.")
        snap_logical = snap_raw.get("logical_job_key")
        ledg_logical = job_entry.get("logical_job_key")
        if not isinstance(snap_logical, str) or not snap_logical.strip():
            raise RuntimeError("Source input_snapshot.json missing required logical_job_key for non-mock reuse.")
        if not isinstance(ledg_logical, str) or not ledg_logical.strip():
            raise RuntimeError(f"Source ledger missing required logical_job_key for job '{artifact.job_id}'.")
        if ledg_logical != snap_logical or snap_logical != expected_logical_key:
            raise RuntimeError(
                f"Source logical_job_key mismatch for job '{artifact.job_id}': "
                f"ledger={ledg_logical!r}, snapshot={snap_logical!r}, expected={expected_logical_key!r}."
            )

    # Stage independent copies into a temporary sibling directory, verify, then atomically rename.
    stage_dir = dst_dir.parent / f".reuse_tmp_{dst_ns}_{secrets.token_hex(4)}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    copied_hashes: dict[str, str] = {}
    try:
        for fname in ("regions.json", "input_snapshot.json", "vision_meta.json"):
            sp = raw_src_dir / fname
            if fname == "vision_meta.json" and not sp.is_file():
                continue
            if _is_reparse_point(sp):
                raise RuntimeError(f"Refusing symlink/reparse file: {sp}")
            dp = stage_dir / fname
            shutil.copyfile(sp, dp)
            copied_hashes[fname] = compute_sha256(dp)

        dst_clean = stage_dir / "clean"
        dst_clean.mkdir(parents=True, exist_ok=True)
        declared_masks: list[tuple[str, str]] = []
        for page in artifact.pages:
            clean_name = _validate_safe_asset_filename(page.clean_filename, f"clean_filename ({page.page_id})")
            sp_img = ensure_within_dir(clean_dir / clean_name, clean_dir, label="source_clean_image")
            if _is_reparse_point(clean_dir / clean_name) or not sp_img.is_file():
                raise RuntimeError(f"Missing or reparse clean image: {sp_img}")
            dp_img = ensure_within_dir(dst_clean / clean_name, dst_clean, label="dest_clean_image")
            shutil.copyfile(sp_img, dp_img)
            copied_hashes[f"clean/{clean_name}"] = compute_sha256(dp_img)
            if page.mask_filename:
                mask_name = _validate_safe_asset_filename(page.mask_filename, f"mask_filename ({page.page_id})")
                if not isinstance(page.mask_sha256, str) or not re.match(r"^[0-9a-fA-F]{64}$", page.mask_sha256):
                    raise RuntimeError(
                        f"Page '{page.page_id}' declares mask_filename '{mask_name}' without valid mask_sha256."
                    )
                declared_masks.append((mask_name, page.mask_sha256))

        src_masks = raw_src_dir / "masks"
        if declared_masks:
            if _is_reparse_point(src_masks) or not src_masks.is_dir():
                raise RuntimeError(f"Source masks/ directory missing or reparse while artifact declares masks: {src_masks}")
            dst_masks = stage_dir / "masks"
            dst_masks.mkdir(parents=True, exist_ok=True)
            for mname, expected_msha in declared_masks:
                sp_raw_m = src_masks / mname
                if _is_reparse_point(sp_raw_m):
                    raise RuntimeError(f"Refusing symlink/reparse mask file: {sp_raw_m}")
                sp_m = ensure_within_dir(sp_raw_m, src_masks, label="source_mask_file")
                if not sp_m.is_file():
                    raise RuntimeError(f"Declared mask file missing: {sp_m}")
                actual_msha = compute_sha256(sp_m)
                if actual_msha.lower() != expected_msha.lower():
                    raise RuntimeError(f"Declared mask SHA-256 mismatch for '{mname}': {actual_msha} != {expected_msha}")
                dp_m = ensure_within_dir(dst_masks / mname, dst_masks, label="dest_mask_file")
                shutil.copyfile(sp_m, dp_m)
                if compute_sha256(dp_m).lower() != actual_msha.lower():
                    raise RuntimeError(f"Copied mask SHA-256 verification failed for '{mname}'.")
                copied_hashes[f"masks/{mname}"] = actual_msha
        elif src_masks.is_dir() and not _is_reparse_point(src_masks):
            dst_masks = stage_dir / "masks"
            dst_masks.mkdir(parents=True, exist_ok=True)
            for mp in sorted(src_masks.iterdir()):
                if _is_reparse_point(mp):
                    raise RuntimeError(f"Refusing symlink/reparse mask file: {mp}")
                if mp.is_file():
                    dp_m = dst_masks / mp.name
                    shutil.copyfile(mp, dp_m)
                    copied_hashes[f"masks/{mp.name}"] = compute_sha256(dp_m)

        # Verify copied artifact, snapshot, and clean integrity before publish
        dst_art = RegionsArtifact.model_validate_json((stage_dir / "regions.json").read_text(encoding="utf-8"))
        verify_artifact_integrity(dst_art, clean_dir=dst_clean, verify_clean_files=True)
        dst_snap = json.loads((stage_dir / "input_snapshot.json").read_text(encoding="utf-8"))
        if dst_snap.get("status") != "COMPLETED" or dst_snap.get("job_id") != dst_art.job_id:
            raise RuntimeError("Copied input_snapshot.json verification failed before publish.")
        if str(dst_snap.get("artifact_sha256") or "").lower() != str(dst_art.artifact_sha256 or "").lower():
            raise RuntimeError("Copied input_snapshot.json artifact_sha256 mismatch before publish.")

        reuse_meta = {
            "schema_version": "kannimy-vision-reuse/1.0",
            "series_slug": loaded.series.slug,
            "chapter_id": loaded.chapter_id,
            "source_output_ns": src_ns,
            "target_output_ns": dst_ns,
            "source_job_id": artifact.job_id,
            "logical_job_key": snap_raw.get("logical_job_key"),
            "source_provider": artifact.provider,
            "artifact_sha256": artifact.artifact_sha256,
            "incremental_gpu_cost_usd": 0.0,
            "copied_files_sha256": copied_hashes,
            "reused_at": datetime.now(timezone.utc).isoformat(),
        }
        _write_json_exclusive(stage_dir / "vision_reuse.json", reuse_meta)

        if raw_dst_dir.exists() or raw_dst_dir.is_symlink():
            raise FileExistsError(f"Destination namespace appeared concurrently: {raw_dst_dir}")
        os.rename(stage_dir, dst_dir)
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return {
        "status": "REUSED",
        "chapter_id": loaded.chapter_id,
        "source_output_ns": src_ns,
        "output_ns": dst_ns,
        "source_job_id": artifact.job_id,
        "source_provider": artifact.provider,
        "pages": len(artifact.pages),
        "regions": len(artifact.regions),
        "artifact_sha256": artifact.artifact_sha256,
        "incremental_gpu_cost_usd": 0.0,
        "copied_files": len(copied_hashes),
        "output_dir": str(dst_dir),
    }


def run_resume_stage(
    series_dir: str | Path,
    chapter_id: str,
    *,
    font_id: str | None = None,
    emit_compare: bool = False,
    overflow_policy: str = "error",
    min_font_size: int | None = None,
    output_ns: str | None = None,
    render_overrides_path: str | Path | None = None,
    font_registry: FontRegistry | None = None,
) -> TestReport:
    """
    Render translated pages purely on LOCAL CPU from verified clean/ + regions.json + handoff responses.
    NEVER invokes any GPU provider.
    """
    t0 = time.perf_counter()
    loaded = load_and_validate_chapter(series_dir, chapter_id, verify_hashes=True)
    regions_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "regions.json"))
    if not regions_path.is_file():
        raise FileNotFoundError(f"regions.json missing: {regions_path}. Run vision stage first.")
    artifact = RegionsArtifact.model_validate_json(regions_path.read_text(encoding="utf-8"))

    clean_dir = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "clean"))
    # T1-B03 / R3-B02: Verify artifact hash, clean PNG hashes, AND snapshot-to-artifact execution binding!
    verify_artifact_integrity(artifact, clean_dir=clean_dir, verify_clean_files=True)
    verify_input_snapshot_against_disk(loaded, output_ns=output_ns, artifact=artifact)

    preserved_overrides: dict[str, RenderOverrideEntry] | None = None
    render_overrides_sha256: str | None = None
    expected_ov_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "render_overrides.json"))
    raw_expected_ov = (
        loaded.series_dir / "output" / loaded.chapter_id / "render_overrides.json"
        if not output_ns
        else loaded.series_dir / "output" / loaded.chapter_id / output_ns / "render_overrides.json"
    )
    if render_overrides_path is not None:
        raw_ov_path = Path(render_overrides_path)
        _check_no_reparse_ancestors(raw_ov_path, loaded.series_dir)
        if os.path.normcase(os.path.abspath(str(raw_ov_path))) != os.path.normcase(os.path.abspath(str(expected_ov_path))):
            raise ValueError(
                f"--render-overrides must point to committed namespace file '{expected_ov_path}' (got '{raw_ov_path}')."
            )
        preserved_overrides, render_overrides_sha256 = load_render_overrides(
            expected_ov_path, artifact, output_ns=output_ns
        )
    elif raw_expected_ov.exists() or raw_expected_ov.is_symlink():
        # TR07-R2-A02: Never silently ignore a committed render_overrides.json when flag is omitted.
        raise ValueError(
            f"Committed render_overrides.json exists at '{raw_expected_ov}'. "
            "Pass --render-overrides explicitly or remove/use a fresh namespace."
        )

    handoff = AntigravityHandoffAdapter()
    translations_by_id = handoff.load_merged_translations(
        loaded.series_dir, loaded.chapter_id, artifact, output_ns=output_ns
    )
    eff_order_path, sem_continuations = handoff.write_effective_reading_order(
        loaded.series_dir, loaded.chapter_id, artifact, output_ns=output_ns
    )
    handoff_rev = compute_handoff_revision_sha256(loaded.series_dir, loaded.chapter_id, output_ns=output_ns)

    freg = font_registry or FontRegistry()
    resolved_min_font = load_default_render_min_font_size() if min_font_size is None else min_font_size
    effective_font_id = font_id or freg.default_font_id
    font_fallback_notice = None if font_id is not None else freg.default_fallback_notice
    rcfg = RenderConfig(font_id=effective_font_id, min_font_size=resolved_min_font, overflow_policy=overflow_policy)

    regions_by_page: dict[str, list[Any]] = {}
    for r in artifact.regions:
        regions_by_page.setdefault(r.page_id, []).append(r)

    compare_files: list[str] = []
    translated_sha256: dict[str, str] = {}
    render_meta: dict[str, Any] = {
        "rendered_region_count": 0,
        "preserved_region_count": 0,
        "preserved_source_regions": [],
        "compact_fallback_regions": [],
        "expanded_regions": [],
        "font_borrowed_chars": [],
    }
    for page in artifact.pages:
        if not page.clean_filename:
            raise FileNotFoundError(f"Page {page.page_id} has no clean image; cannot render.")
        clean_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "clean", page.clean_filename))
        orig_path = loaded.chapter_dir / page.source_filename
        src_page_sha = loaded.source_hashes.get(page.source_filename, "")
        with Image.open(clean_path) as im_clean, Image.open(orig_path) as im_src:
            rendered_im, _ = render_page_regions(
                im_clean,
                regions_by_page.get(page.page_id, []),
                translations_by_id,
                freg,
                config=rcfg,
                source_image=im_src,
                preserved_overrides=preserved_overrides,
                source_page_sha256=src_page_sha,
                render_meta_out=render_meta,
            )
        buf = io.BytesIO()
        rendered_im.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        translated_sha256[page.clean_filename] = hashlib.sha256(png_bytes).hexdigest()
        out_png = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "translated", page.clean_filename))
        atomic_write_bytes(loaded.series_dir, out_png, png_bytes)

        if emit_compare:
            orig_path = loaded.chapter_dir / page.source_filename
            comp_im = build_three_column_comparison(orig_path, clean_path, out_png, font_registry=freg)
            cbuf = io.BytesIO()
            comp_im.save(cbuf, format="PNG")
            comp_png = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "compare", page.clean_filename))
            atomic_write_bytes(loaded.series_dir, comp_png, cbuf.getvalue())
            compare_files.append(comp_png.name)

    immut_ok = verify_source_immutability(loaded)
    render_elapsed = round(time.perf_counter() - t0, 3)

    src_lang = artifact.source_language
    if src_lang == "KOR":
        ocr_note = (
            "Current artifact tested with source_language=KOR (TASK-KANNIMY-002). "
            "ENG was tested in TASK-KANNIMY-001. Live OCR quality for JPN, CHS, and CHT remains untested."
        )
    elif src_lang == "ENG":
        ocr_note = (
            "Current artifact tested with source_language=ENG (TASK-KANNIMY-001). "
            "Live OCR quality for JPN, CHS, CHT, and KOR must be verified separately with real samples."
        )
    else:
        untested = ", ".join(l for l in ("JPN", "CHS", "CHT", "KOR", "ENG") if l != src_lang)
        ocr_note = (
            f"Current artifact tested with source_language={src_lang}. "
            f"Live OCR quality for {untested} must be verified separately with real samples."
        )
    vision_meta_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "vision_meta.json"))
    vision_meta: dict[str, Any] = {}
    if vision_meta_path.is_file():
        raw_vm = json.loads(vision_meta_path.read_text(encoding="utf-8"))
        if (
            isinstance(raw_vm, dict)
            and raw_vm.get("job_id") == artifact.job_id
            and str(raw_vm.get("artifact_sha256", "")).lower() == artifact.artifact_sha256.lower()
        ):
            vision_meta = raw_vm
    gpu_page_time_s = round(sum(float(p.timing_ms.get("total_ms", 0.0)) for p in artifact.pages) / 1000.0, 3)

    vision_reuse_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "vision_reuse.json"))
    reused_vision_meta: dict[str, Any] | None = None
    if vision_reuse_path.is_file():
        reused_vision_meta = json.loads(vision_reuse_path.read_text(encoding="utf-8"))

    report = TestReport(
        series_slug=loaded.series.slug,
        chapter_id=loaded.chapter_id,
        output_namespace=output_ns or "",
        job_id=artifact.job_id,
        upstream_commit=UPSTREAM_COMMIT,
        provider=artifact.provider,
        mode="cpu_resume",
        source_language=src_lang,
        page_count=len(artifact.pages),
        region_count=len(artifact.regions),
        flat_bg_regions=sum(p.flat_bg_regions for p in artifact.pages),
        lama_regions=sum(p.lama_regions for p in artifact.pages),
        empty_ocr_regions=sum(p.empty_ocr_regions for p in artifact.pages),
        precision=artifact.precision,
        timing_s={"cpu_render_s": render_elapsed},
        gpu_time_s=vision_meta.get("gpu_time_s"),
        estimated_cost_usd=vision_meta.get("estimated_cost_usd"),
        source_integrity_verified=immut_ok,
        artifact_integrity_verified=True,
        ocr_live_coverage_note=ocr_note,
        comparisons=compare_files,
        metadata={
            "font_id": effective_font_id,
            "font_fallback_notice": font_fallback_notice,
            "font_borrowed_chars": list(render_meta["font_borrowed_chars"]),
            "min_font_size": resolved_min_font,
            "effective_reading_order_file": eff_order_path.name,
            "semantic_continuations_count": len(sem_continuations),
            "handoff_revision_sha256": handoff_rev,
            "translated_sha256": translated_sha256,
            "render_overrides_sha256": render_overrides_sha256,
            "rendered_region_count": render_meta["rendered_region_count"],
            "preserved_region_count": render_meta["preserved_region_count"],
            "preserved_source_regions": render_meta["preserved_source_regions"],
            "compact_fallback_regions": render_meta["compact_fallback_regions"],
            "expanded_regions": render_meta["expanded_regions"],
            "reused_vision": reused_vision_meta,
            "gpu_page_time_s": gpu_page_time_s,
            "provider_wall_time_s": vision_meta.get("provider_wall_time_s"),
            "cost_rate_usd_per_s": vision_meta.get("cost_rate_usd_per_s"),
            "cost_rate_provenance": vision_meta.get("cost_rate_provenance"),
            "batch_count": vision_meta.get("batch_count", 1),
        },
    )
    report_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "test_report.json"))
    atomic_write_json(loaded.series_dir, report_path, report.model_dump())
    return report


def run_translate_stage(
    series_dir: str | Path,
    chapter_id: str,
    *,
    agent_name: str = "codex_cli",
    output_ns: str | None = None,
    cmd_file: str | Path | None = None,
    input_mode: str | None = None,
    output_mode: str | None = None,
    timeout_s: float = 300.0,
    max_retries: int = 1,
    max_output_bytes: int = 4194304,
    model: str | None = None,
    codex_exe: str | Path | None = None,
    pass_env: list[str] | tuple[str, ...] = (),
    continuity_path: str | Path | None = None,
    glossary_path: str | Path | None = None,
    glossary: dict[str, str] | None = None,
    dry_run: bool = False,
    allow_mock_continuity_for_test: bool = False,
    adapter_instance: GenericCmdAdapter | None = None,
) -> dict[str, Any]:
    """
    Execute a local non-interactive AI CLI sequentially over handoff chunks (TR-06).

    - Verifies input_snapshot.json and regions.json before running (and before/after each attempt).
    - Does NOT auto-run vision, resume, or continuity-export.
    - When --dry-run is True, performs read-only planning only (no handoff dir, lock, or subprocess).
    """
    norm_agent = agent_name.lower().strip()
    if norm_agent not in ("generic_cmd", "codex_cli"):
        raise ValueError(
            f"Unsupported agent for `kannimy translate`: {agent_name!r}. Expected 'generic_cmd' or 'codex_cli'."
        )

    loaded = load_and_validate_chapter(series_dir, chapter_id, verify_hashes=False)
    regions_path = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "regions.json"))
    if not regions_path.is_file():
        raise FileNotFoundError(f"regions.json missing: {regions_path}. Run vision stage first.")
    artifact = RegionsArtifact.model_validate_json(regions_path.read_text(encoding="utf-8"))
    verify_artifact_integrity(artifact, verify_clean_files=False)
    verify_input_snapshot_against_disk(loaded, output_ns=output_ns, artifact=artifact)

    extra_glossary = merge_glossaries(
        glossary or {},
        load_glossary_file(glossary_path) if glossary_path is not None else {},
    )
    continuity_summary = ""
    continuity_provenance: dict[str, Any] | None = None
    seeded_pronouns: PronounRelationshipRegistry | None = None
    merged_glossary = extra_glossary

    if continuity_path is not None:
        snap = load_continuity_snapshot(continuity_path)
        _, continuity_provenance = validate_continuity_for_target(
            snap,
            target_series_slug=loaded.series.slug,
            target_provider=loaded.series.provider,
            target_provider_series_id=loaded.series.provider_series_id,
            target_source_language=artifact.source_language,
            target_chapter_number=loaded.chapter.chapter_number,
            series_dir=loaded.series_dir,
            allow_mock_for_test=allow_mock_continuity_for_test,
        )
        merged_glossary = merge_glossaries(snap.glossary, extra_glossary)
        continuity_summary = sanitize_story_summary(snap.story_summary)
        seeded_pronouns = PronounRelationshipRegistry()
        seeded_pronouns.load_state(snap.pronoun_state)

    if adapter_instance is not None:
        adapter = adapter_instance
    elif norm_agent == "codex_cli":
        if cmd_file is not None:
            raise ValueError("--cmd-file is only valid with --agent generic_cmd.")
        if input_mode not in (None, "stdin"):
            raise ValueError("codex_cli preset requires --input-mode stdin (uses `codex exec ... -`).")
        if output_mode not in (None, "file"):
            raise ValueError("codex_cli preset requires --output-mode file (uses --output-last-message).")
        adapter = CodexCliAdapter(
            model=model,
            codex_exe=codex_exe,
            timeout_s=timeout_s,
            max_retries=max_retries,
            max_output_bytes=max_output_bytes,
            pass_env=pass_env,
            pronoun_registry=seeded_pronouns,
            glossary_manager=GlossaryManager(merged_glossary) if merged_glossary else None,
        )
    else:
        if cmd_file is None:
            raise ValueError("--cmd-file is required when --agent generic_cmd is selected.")
        if model is not None or codex_exe is not None:
            raise ValueError("--model and --codex-exe apply only to --agent codex_cli.")
        adapter = GenericCmdAdapter(
            cmd_file=cmd_file,
            input_mode=input_mode or "stdin",
            output_mode=output_mode or "stdout",
            timeout_s=timeout_s,
            max_retries=max_retries,
            max_output_bytes=max_output_bytes,
            pass_env=pass_env,
            pronoun_registry=seeded_pronouns,
            glossary_manager=GlossaryManager(merged_glossary) if merged_glossary else None,
        )

    if dry_run:
        return adapter.build_plan(
            artifact,
            series_dir=loaded.series_dir,
            chapter_id=loaded.chapter_id,
            output_ns=output_ns,
        )

    handoff_dir = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns, "handoff"))
    state_path = handoff_dir / "state.json"

    def _verify_source() -> None:
        fresh = load_and_validate_chapter(loaded.series_dir, loaded.chapter_id, verify_hashes=False)
        verify_input_snapshot_against_disk(fresh, output_ns=output_ns, artifact=artifact)

    with acquire_translate_lock(handoff_dir, timeout_s=0.0):
        _verify_source()
        handoff_created = False
        ignored_seed_flags = False
        if not state_path.is_file():
            extra_kwargs: dict[str, Any] = {}
            if continuity_provenance is not None or continuity_summary:
                extra_kwargs["continuity_summary"] = continuity_summary
                extra_kwargs["continuity_provenance"] = continuity_provenance
            adapter.prepare_handoff(
                artifact,
                series_dir=loaded.series_dir,
                chapter_id=loaded.chapter_id,
                series_reference=loaded.series.model_dump(),
                lore_text=loaded.lore_text,
                glossary=merged_glossary or None,
                output_ns=output_ns,
                **extra_kwargs,
            )
            handoff_created = True
        else:
            if continuity_path is not None or glossary_path is not None or glossary:
                ignored_seed_flags = True

        summary = adapter.run_pending_chunks(
            loaded.series_dir,
            loaded.chapter_id,
            artifact,
            output_ns=output_ns,
            verify_source_fn=_verify_source,
        )
        summary["handoff_dir"] = str(handoff_dir)
        summary["handoff_created"] = handoff_created
        if ignored_seed_flags:
            summary["note"] = "Existing handoff/state.json reused; --continuity/--glossary apply only when creating a new handoff."
        if continuity_provenance is not None and handoff_created:
            summary["continuity_provenance"] = continuity_provenance
        return summary


def get_chapter_status(series_dir: str | Path, chapter_id: str, *, output_ns: str | None = None) -> dict[str, Any]:
    loaded = load_and_validate_chapter(series_dir, chapter_id, verify_hashes=False)
    out_dir = resolve_output_path(loaded.series_dir, *_ns_parts(loaded.chapter_id, output_ns))
    regions_file = out_dir / "regions.json"
    handoff_dir = out_dir / "handoff"
    translated_dir = out_dir / "translated"
    compare_dir = out_dir / "compare"
    report_file = out_dir / "test_report.json"

    return {
        "series_slug": loaded.series.slug,
        "chapter_id": loaded.chapter_id,
        "output_namespace": output_ns or "",
        "language": loaded.chapter.language,
        "reading_direction": loaded.series.reading_direction,
        "page_count": loaded.chapter.page_count,
        "output_dir": str(out_dir),
        "has_regions_json": regions_file.is_file(),
        "handoff_requests": len(list(handoff_dir.glob("*_request.json"))) if handoff_dir.is_dir() else 0,
        "handoff_responses": len(list(handoff_dir.glob("*_response.json"))) if handoff_dir.is_dir() else 0,
        "translated_pages": len(list(translated_dir.glob("*.png"))) if translated_dir.is_dir() else 0,
        "compare_pages": len(list(compare_dir.glob("*.png"))) if compare_dir.is_dir() else 0,
        "has_test_report": report_file.is_file(),
    }
