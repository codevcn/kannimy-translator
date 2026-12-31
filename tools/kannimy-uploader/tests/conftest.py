"""Shared pytest fixtures for kannimy-uploader tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
from PIL import Image
import pytest

from kannimy_uploader.contracts import (
    AuthStatus,
    DestinationUploadRecord,
    PreparedArtifact,
    ProviderAvailability,
    ProviderCapabilities,
    UploadDestination,
    UploadOptions,
    UploadResult,
    UploadTarget,
    ValidatedChapter,
)
from kannimy_uploader.integrity import (
    build_restoration_mask,
    compute_artifact_sha256,
    compute_handoff_revision_sha256,
    compute_sha256,
    snapshot_directory_hashes,
)


def make_png(path: Path, *, size: tuple[int, int] = (120, 160), color: tuple[int, int, int] = (240, 240, 240)) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    im.save(path, format="PNG")
    return compute_sha256(path), path.stat().st_size


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return compute_sha256(path)


def build_series_root(
    root: Path,
    *,
    slug: str = "demo-series",
    title: str = "Truyện Demo",
    with_cover: bool = True,
    extra_series_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "schema_version": "kannimy-series/1.0",
        "title": title,
        "slug": slug,
        "source_language": "ENG",
        "target_language": "vi",
        "reading_direction": "rtl",
        "provider": "mangadex",
        "authors": ["Demo Author"],
        "tags": ["Action"],
    }
    if with_cover:
        cov_sha, _ = make_png(root / "cover.png", size=(100, 140), color=(20, 80, 160))
        meta["cover_filename"] = "cover.png"
        meta["cover_sha256"] = cov_sha
    if extra_series_fields:
        meta.update(extra_series_fields)
    write_json(root / "series.json", meta)
    (root / "chapters").mkdir(exist_ok=True)
    (root / "output").mkdir(exist_ok=True)
    return meta


def add_complete_chapter(
    series_dir: Path,
    *,
    chapter_id: str = "chapter_01",
    chapter_number: str = "1",
    output_ns: str = "modal_v1",
    provider: str = "modal",
    pages: int = 2,
    size: tuple[int, int] = (120, 160),
    with_mask: bool = False,
    with_preserve_override: bool = False,
    needs_review: bool = False,
    empty_ocr: bool = False,
) -> dict[str, Any]:
    series_meta = json.loads((series_dir / "series.json").read_text(encoding="utf-8"))
    ch_dir = series_dir / "chapters" / chapter_id
    ch_dir.mkdir(parents=True, exist_ok=True)

    assets: list[dict[str, Any]] = []
    page_records: list[dict[str, Any]] = []
    regions: list[dict[str, Any]] = []
    translated_sha: dict[str, str] = {}

    ns_dir = series_dir / "output" / chapter_id / output_ns
    clean_dir = ns_dir / "clean"
    trans_dir = ns_dir / "translated"
    masks_dir = ns_dir / "masks"
    handoff_dir = ns_dir / "handoff"
    clean_dir.mkdir(parents=True, exist_ok=True)
    trans_dir.mkdir(parents=True, exist_ok=True)
    handoff_dir.mkdir(parents=True, exist_ok=True)
    if with_mask:
        masks_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(pages):
        fn = f"p{idx + 1:03d}.png"
        pid = f"p{idx + 1:03d}"
        src_sha, src_sz = make_png(ch_dir / fn, size=size, color=(200 + idx, 210, 220))
        cln_sha, _ = make_png(clean_dir / fn, size=size, color=(255, 255, 255))
        trn_sha, _ = make_png(trans_dir / fn, size=size, color=(250, 250 - idx, 240))
        translated_sha[fn] = trn_sha

        mask_fn = None
        mask_sha = None
        if with_mask:
            mask_fn = f"{pid}_mask.png"
            mask_sha, _ = make_png(masks_dir / mask_fn, size=size, color=(0, 0, 0))

        assets.append({
            "index": idx,
            "filename": fn,
            "width": size[0],
            "height": size[1],
            "size_bytes": src_sz,
            "sha256": src_sha,
        })
        reg_is_empty = empty_ocr and idx == 0
        reg = {
            "region_id": f"{pid}-r001",
            "page_id": pid,
            "page_index": idx,
            "reading_order": idx,
            "bbox_xyxy": [10, 10, 50, 40],
            "polygons": [[[10, 10], [50, 10], [50, 40], [10, 40]]],
            "angle": 0.0,
            "source_text": "" if reg_is_empty else f"Hello {idx + 1}",
            "ocr_confidence": 0.99,
            "ocr_empty": reg_is_empty,
            "needs_review": needs_review or reg_is_empty,
            "direction": "h",
            "font_size_hint": 16,
            "fg_color_rgb": [0, 0, 0],
            "bg_color_rgb": [255, 255, 255],
            "inpaint_method": "skipped_empty_ocr" if reg_is_empty else "opencv_flat",
            "inpaint_reason": "ocr_empty_needs_review" if reg_is_empty else "",
            "semantic_role": None,
            "speaker_hint": None,
            "translation_required": True,
        }
        regions.append(reg)
        page_records.append({
            "page_id": pid,
            "page_index": idx,
            "source_filename": fn,
            "source_sha256": src_sha,
            "width": size[0],
            "height": size[1],
            "clean_filename": fn,
            "clean_sha256": cln_sha,
            "mask_filename": mask_fn,
            "mask_sha256": mask_sha,
            "region_count": 1,
            "flat_bg_regions": 0 if reg_is_empty else 1,
            "lama_regions": 0,
            "empty_ocr_regions": 1 if reg_is_empty else 0,
            "timing_ms": {"total": 10.0},
        })

    write_json(
        ch_dir / "chapter.json",
        {
            "schema_version": "kannimy-chapter/1.0",
            "chapter_number": chapter_number,
            "chapter_title": f"Chapter {chapter_number}",
            "language": "ENG",
            "page_count": pages,
            "assets": assets,
        },
    )

    job_id = f"{series_meta['slug']}-{chapter_id}-{output_ns}-job1"
    artifact: dict[str, Any] = {
        "schema_version": "kannimy-regions/1.0",
        "job_id": job_id,
        "upstream_commit": "35bb0de1effe55e795188c072655808dad1b14c7",
        "effective_config": {"detector": "default"},
        "series_slug": series_meta["slug"],
        "chapter_id": chapter_id,
        "source_language": "ENG",
        "reading_direction": "rtl",
        "provider": provider,
        "detector": "default",
        "ocr": "48px",
        "inpainter": "lama_large_512px",
        "precision": {"detector": "bf16"},
        "pages": page_records,
        "regions": regions,
    }
    artifact["artifact_sha256"] = compute_artifact_sha256(artifact)
    write_json(ns_dir / "regions.json", artifact)

    ch_snap = snapshot_directory_hashes(ch_dir)
    write_json(
        ns_dir / "input_snapshot.json",
        {
            "schema_version": "kannimy-input-snapshot/1.0",
            "status": "COMPLETED",
            "job_id": job_id,
            "logical_job_key": f"{series_meta['slug']}/{chapter_id}/{output_ns}",
            "chapter_id": chapter_id,
            "output_namespace": output_ns,
            "provider": provider,
            "artifact_sha256": artifact["artifact_sha256"],
            "files": ch_snap,
        },
    )

    req_file = "requests/chunk_01.json"
    resp_file = "responses/chunk_01.json"
    write_json(handoff_dir / req_file, {"request_id": f"{chapter_id}-chunk_01", "artifact_sha256": artifact["artifact_sha256"]})
    write_json(handoff_dir / resp_file, {"request_id": f"{chapter_id}-chunk_01", "translations": []})
    state = {
        "chapter_id": chapter_id,
        "artifact_sha256": artifact["artifact_sha256"],
        "adapter": "antigravity_handoff",
        "total_chunks": 1,
        "initial_pronoun_state": {},
        "pronoun_state": {},
        "semantic_continuations": {},
        "chunks": [{
            "request_id": f"{chapter_id}-chunk_01",
            "chunk_index": 1,
            "status": "SUBMITTED",
            "request_file": req_file,
            "response_file": resp_file,
            "revision_count": 0,
        }],
    }
    write_json(handoff_dir / "state.json", state)
    active_rev = compute_handoff_revision_sha256(series_dir, chapter_id, output_ns, state=state)

    report_metadata: dict[str, Any] = {
        "handoff_revision_sha256": active_rev,
        "translated_sha256": translated_sha,
        "preserved_region_count": 0,
    }
    if with_preserve_override:
        target_reg = regions[0]
        target_pg = page_records[0]
        ov_payload = {
            "schema_version": "kannimy-render-overrides/1.0",
            "artifact_sha256": artifact["artifact_sha256"],
            "output_ns": output_ns,
            "regions": [{
                "region_id": target_reg["region_id"],
                "action": "preserve_source",
                "reason": "cover_credit",
                "note": "Keep original logo",
            }],
        }
        ov_sha = write_json(ns_dir / "render_overrides.json", ov_payload)
        mask = build_restoration_mask(target_reg, size[1], size[0], expand_px=2)
        mask_sha = hashlib.sha256(np.packbits(mask.astype(np.uint8)).tobytes()).hexdigest()
        report_metadata["preserved_region_count"] = 1
        report_metadata["render_overrides_sha256"] = ov_sha
        report_metadata["preserved_source_regions"] = [{
            "region_id": target_reg["region_id"],
            "page_id": target_pg["page_id"],
            "action": "preserve_source",
            "reason": "cover_credit",
            "note": "Keep original logo",
            "source_text": target_reg["source_text"],
            "source_page_sha256": target_pg["source_sha256"],
            "restoration_mask_sha256": mask_sha,
            "restored_pixels": int(mask.sum()),
        }]

    report = {
        "schema_version": "kannimy-test-report/1.0",
        "series_slug": series_meta["slug"],
        "chapter_id": chapter_id,
        "output_namespace": output_ns,
        "job_id": job_id,
        "upstream_commit": artifact["upstream_commit"],
        "provider": provider,
        "mode": "cpu_resume",
        "source_language": "ENG",
        "target_language": "VIN",
        "page_count": pages,
        "region_count": len(regions),
        "flat_bg_regions": 0 if empty_ocr else len(regions),
        "lama_regions": 0,
        "empty_ocr_regions": 1 if empty_ocr else 0,
        "source_integrity_verified": True,
        "artifact_integrity_verified": True,
        "errors": [],
        "metadata": report_metadata,
    }
    write_json(ns_dir / "test_report.json", report)
    return {
        "chapter_id": chapter_id,
        "chapter_dir": ch_dir,
        "ns_dir": ns_dir,
        "artifact": artifact,
        "report": report,
        "handoff_rev": active_rev,
        "translated_sha": translated_sha,
    }


def make_cbz(path: Path, chapter: ValidatedChapter, *, comic_number: str | None = None, comic_series: str | None = None, comic_page_count: int | None = None, extra_entries: dict[str, bytes] | None = None, include_comic_info: bool = True, raw_xml: str | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        if include_comic_info:
            pc = comic_page_count if comic_page_count is not None else (chapter.page_count + (1 if chapter.has_cover else 0))
            xml = raw_xml or f'<ComicInfo><Series>{comic_series or chapter.series_title}</Series><Number>{comic_number or chapter.chapter_number}</Number><PageCount>{pc}</PageCount></ComicInfo>'
            zf.writestr("ComicInfo.xml", xml.encode("utf-8"))
        if chapter.has_cover and chapter.cover_filename:
            zf.writestr("000_cover.png", (chapter.series_dir / chapter.cover_filename).read_bytes())
        for idx, fn in enumerate(chapter.translated_files, start=1):
            src = chapter.series_dir / "output" / chapter.chapter_id / chapter.output_ns / "translated" / fn
            zf.writestr(f"{idx:03d}_{fn}", src.read_bytes())
        if extra_entries:
            for k, v in extra_entries.items():
                zf.writestr(k, v)
    return compute_sha256(path)


class FakeUploadProvider:
    """Configurable provider-agnostic double for unified runner unit tests."""

    def __init__(
        self,
        provider_id: str = "fake_svc",
        *,
        upload_outcomes: dict[str, UploadResult] | None = None,
        resume_outcomes: dict[str, UploadResult] | None = None,
        supports_overwrite: bool = True,
    ) -> None:
        self.provider_id = provider_id
        self.capabilities = ProviderCapabilities(
            supports_dry_run=True,
            supports_resume=True,
            supports_wait_scan=True,
            supports_overwrite=supports_overwrite,
            supports_targets=True,
            supports_duplicate_detection=True,
            artifact_format="pkg",
            auth_modes=["fake"],
        )
        self.upload_outcomes = dict(upload_outcomes or {})
        self.resume_outcomes = dict(resume_outcomes or {})
        self.calls: list[tuple[str, str]] = []

    def availability(self) -> ProviderAvailability:
        return ProviderAvailability(available=True, version="1.0.0", compatible=True)

    def resolve_destination(
        self, *, server: str | None, profile: str | None, target: str | None, require_target: bool = True
    ) -> UploadDestination:
        return UploadDestination(
            provider_id=self.provider_id,
            server=(server or "https://example.test").rstrip("/"),
            profile=profile or "default",
            target_id=target or ("lib-1" if require_target else ""),
        )

    def auth_status(self, destination: UploadDestination, *, timeout_s: float = 60.0) -> AuthStatus:
        return AuthStatus(authenticated=True, auth_type="fake", server_url=destination.server, username="tester")

    def list_targets(self, destination: UploadDestination, *, timeout_s: float = 60.0) -> list[UploadTarget]:
        return [UploadTarget(target_id="lib-1", name="Main Library")]

    def prepare(self, chapter: ValidatedChapter, staging_dir: Path, *, timeout_s: float = 300.0) -> PreparedArtifact:
        self.calls.append(("prepare", chapter.chapter_id))
        staging_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"ch": chapter.chapter_id, "fp": chapter.input_fingerprint}, sort_keys=True).encode("utf-8")
        sha = hashlib.sha256(payload).hexdigest()
        rel = f"{sha}.pkg"
        art_path = staging_dir / rel
        art_path.write_bytes(payload)
        return PreparedArtifact(
            provider_id=self.provider_id,
            artifact_path=art_path,
            relative_path=rel,
            archive_sha256=sha,
            size_bytes=len(payload),
            page_count=chapter.page_count,
            has_cover=chapter.has_cover,
        )

    def verify_artifact(self, chapter: ValidatedChapter, artifact: PreparedArtifact) -> None:
        if not artifact.artifact_path.is_file():
            raise ValueError("missing fake artifact")
        if compute_sha256(artifact.artifact_path) != artifact.archive_sha256:
            raise ValueError("fake artifact sha mismatch")

    def upload(self, artifact: PreparedArtifact, destination: UploadDestination, options: UploadOptions) -> UploadResult:
        ch_id = json.loads(artifact.artifact_path.read_text(encoding="utf-8"))["ch"]
        self.calls.append(("upload", ch_id))
        return self.upload_outcomes.get(
            ch_id,
            UploadResult(status="UPLOADED", upload_id=f"u-{ch_id}", archive_sha256=artifact.archive_sha256, scan_status="completed", exit_code=0),
        )

    def resume(
        self,
        state: DestinationUploadRecord,
        artifact_path: Path,
        destination: UploadDestination,
        options: UploadOptions,
    ) -> UploadResult:
        self.calls.append(("resume", state.chapter_id))
        return self.resume_outcomes.get(
            state.chapter_id,
            UploadResult(status="UPLOADED", upload_id=state.upload_id, archive_sha256=state.archive_sha256, scan_status="completed", exit_code=0),
        )
