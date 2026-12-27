"""Modal L4 GPU provider adapter with client-side auto-batching, strict mask/cost checks & atomic publish (C5, C7, C9)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from ...config import build_provider_env, find_project_root, load_toml_config, redact_secrets
from ...resources import resolve_resource_path
from ...contracts import PageVisionResult, RegionRecord, RegionsArtifact
from ...vision.regions import stamp_artifact_sha256, verify_artifact_integrity
from ...workspace import (
    PathSecurityError,
    _is_reparse_point,
    atomic_write_bytes,
    atomic_write_json,
    compute_sha256,
    ensure_within_dir,
    resolve_output_path,
)
from .base import (
    GpuJobFailedError,
    GpuUncertainStateError,
    GpuUnavailableError,
    GpuVisionProvider,
    ProviderCapabilities,
    VisionJobRequest,
    VisionJobResult,
    compute_request_fingerprint,
    verify_artifact_matches_request,
)

FORBIDDEN_APP_NAMES = frozenset({"jizura-forced-alignment"})
DEFAULT_MAX_BATCH_PAGES = 24
DEFAULT_MAX_BATCH_BYTES = 41943040  # 40 MiB input payload cap per RPC batch


def _ns_parts(request: VisionJobRequest, *tail: str) -> tuple[str, ...]:
    if request.output_namespace:
        return (request.chapter_id, request.output_namespace, *tail)
    return (request.chapter_id, *tail)


def _validate_non_negative_finite(val: Any, label: str) -> float:
    """Fail-closed validation for billing rates and GPU durations (A04/C5)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid {label}: {val!r} (expected non-negative finite number, not bool).")
    fval = float(val)
    if math.isnan(fval) or math.isinf(fval) or fval < 0.0:
        raise ValueError(f"Invalid {label}: {val!r} (must be finite and >= 0).")
    return fval


def plan_modal_batches(
    image_paths: list[Path],
    *,
    max_batch_pages: int = DEFAULT_MAX_BATCH_PAGES,
    max_batch_bytes: int = DEFAULT_MAX_BATCH_BYTES,
) -> list[list[Path]]:
    """Split pages sequentially so each batch stays within both page-count and input byte-size limits (C7)."""
    if max_batch_pages < 1:
        raise ValueError(f"Invalid max_batch_pages: {max_batch_pages}")
    if max_batch_bytes < 1:
        raise ValueError(f"Invalid max_batch_bytes: {max_batch_bytes}")
    if not image_paths:
        raise GpuJobFailedError("Cannot dispatch Modal vision job with zero pages.")

    batches: list[list[Path]] = []
    cur: list[Path] = []
    cur_bytes = 0
    for p in image_paths:
        size = p.stat().st_size
        if size > max_batch_bytes:
            raise GpuJobFailedError(
                f"Single image '{p.name}' ({size} bytes) exceeds modal max_batch_bytes ({max_batch_bytes} bytes)."
            )
        if cur and (len(cur) >= max_batch_pages or cur_bytes + size > max_batch_bytes):
            batches.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(p)
        cur_bytes += size
    if cur:
        batches.append(cur)
    return batches


def _precision_signature(prec: dict[str, str]) -> tuple[str, ...]:
    return (
        str(prec.get("detector_runtime_dtype", prec.get("detector", ""))),
        str(prec.get("ocr_runtime_dtype", prec.get("ocr", ""))),
        str(prec.get("lama_runtime_dtype", prec.get("lama", ""))),
        str(prec.get("gpu_name", "")),
    )


def _config_signature(eff: dict[str, Any]) -> tuple[Any, ...]:
    return (
        eff.get("detector"),
        eff.get("ocr"),
        eff.get("inpainter"),
        eff.get("detection_size"),
        eff.get("inpainting_size"),
        eff.get("text_threshold"),
        eff.get("box_threshold"),
        eff.get("reading_layout"),
    )


def _resolve_contained_mask_path(mask_dir: Path, filename: str, page_id: str) -> Path:
    """Strictly contain mask_filename as a plain child file inside mask_dir (FIX004-R2-A03)."""
    if (
        not filename
        or "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or ":" in filename
        or filename in (".", "..")
        or Path(filename).is_absolute()
        or Path(filename).name != filename
    ):
        raise GpuJobFailedError(
            f"Invalid mask_filename for page '{page_id}': {filename!r} (must be a plain filename inside masks/)."
        )
    if mask_dir.exists() or _is_reparse_point(mask_dir):
        if _is_reparse_point(mask_dir):
            raise GpuJobFailedError(f"Mask directory must not be a symlink or junction: {mask_dir}")
    mp_raw = mask_dir / filename
    if _is_reparse_point(mp_raw):
        raise GpuJobFailedError(f"Mask file must not be a symlink or junction for page '{page_id}': {mp_raw}")
    try:
        mp = ensure_within_dir(mp_raw, mask_dir, label=f"mask {filename}")
    except PathSecurityError as exc:
        raise GpuJobFailedError(f"Mask path escapes masks/ for page '{page_id}': {exc}") from exc
    if not mp.is_file():
        raise GpuJobFailedError(f"Declared mask file missing for page '{page_id}': {mp}")
    return mp


def _verify_batch_masks(artifact: RegionsArtifact, dl_dir: Path) -> None:
    """Strictly verify every declared mask file is contained inside masks/, exists, and matches SHA-256 (A07/A03)."""
    mask_dir = dl_dir / "masks"
    for page in artifact.pages:
        has_name = bool(page.mask_filename)
        has_sha = bool(page.mask_sha256)
        if has_name != has_sha:
            raise GpuJobFailedError(
                f"Incomplete mask metadata on page '{page.page_id}': filename={page.mask_filename!r}, sha256={page.mask_sha256!r}."
            )
        if not has_name:
            continue
        mp = _resolve_contained_mask_path(mask_dir, str(page.mask_filename), page.page_id)
        actual = compute_sha256(mp).lower()
        expected = str(page.mask_sha256).lower()
        if actual != expected:
            raise GpuJobFailedError(
                f"Mask SHA-256 mismatch for page '{page.page_id}' ({page.mask_filename}): expected {expected}, got {actual}."
            )


def _merge_batch_artifacts(
    batch_items: list[tuple[RegionsArtifact, Path, bytes | None]],
    parent_request: VisionJobRequest,
    *,
    staging_clean_dir: Path,
    staging_mask_dir: Path,
) -> tuple[RegionsArtifact, list[tuple[str, bytes]], dict[str, Any]]:
    """
    Merge verified sub-job artifacts into one canonical parent RegionsArtifact (A07/C7).
    - Checks cross-batch provenance, effective config, and runtime precision consistency.
    - Never silently drops declared mask_filename/mask_sha256.
    - Re-indexes page_index, page_id, region_id, reading_order, clean/mask filenames continuously.
    - Preserves per-batch pip-freeze identity when missing or divergent.
    - Re-stamps artifact_sha256 over the merged artifact.
    """
    if not batch_items:
        raise GpuJobFailedError("No batch artifacts to merge.")

    first_art = batch_items[0][0]
    ref_prec = _precision_signature(first_art.precision or {})
    ref_cfg = _config_signature(first_art.effective_config or {})
    merged_pages: list[PageVisionResult] = []
    merged_regions: list[RegionRecord] = []
    seen_sources: set[str] = set()
    global_page_idx = 0
    global_reading_order = 0
    freeze_by_batch: list[tuple[int, bytes | None]] = []

    staging_clean_dir.mkdir(parents=True, exist_ok=True)
    has_any_mask = False

    for b_idx, (art, b_dir, freeze_raw) in enumerate(batch_items, start=1):
        if (
            art.series_slug != parent_request.series_slug
            or art.chapter_id != parent_request.chapter_id
            or art.source_language != parent_request.source_language
            or art.reading_direction != parent_request.reading_direction
            or art.detector != parent_request.detector
            or art.ocr != parent_request.ocr
            or art.inpainter != parent_request.inpainter
            or art.upstream_commit != first_art.upstream_commit
        ):
            raise GpuJobFailedError(
                f"Batch {b_idx} provenance/model config mismatch against parent job '{parent_request.job_id}'."
            )
        if _precision_signature(art.precision or {}) != ref_prec:
            raise GpuJobFailedError(
                f"Batch {b_idx} runtime precision mismatch ({_precision_signature(art.precision or {})} != {ref_prec})."
            )
        if _config_signature(art.effective_config or {}) != ref_cfg:
            raise GpuJobFailedError(
                f"Batch {b_idx} effective_config mismatch ({_config_signature(art.effective_config or {})} != {ref_cfg})."
            )
        freeze_by_batch.append((b_idx, freeze_raw if (freeze_raw is not None and freeze_raw.strip()) else None))

        regions_by_old_page: dict[str, list[RegionRecord]] = {}
        for r in art.regions:
            regions_by_old_page.setdefault(r.page_id, []).append(r)

        for page in art.pages:
            if page.source_filename in seen_sources:
                raise GpuJobFailedError(f"Duplicate page '{page.source_filename}' across Modal batches.")
            seen_sources.add(page.source_filename)

            new_page_id = f"p{global_page_idx + 1:03d}"
            new_clean_name: str | None = None
            if page.clean_filename:
                src_clean = b_dir / "clean" / page.clean_filename
                if not src_clean.is_file():
                    raise GpuJobFailedError(f"Missing batch clean PNG '{src_clean}' during merge.")
                new_clean_name = f"{new_page_id}.png"
                shutil.copyfile(src_clean, staging_clean_dir / new_clean_name)

            new_mask_name: str | None = None
            if page.mask_filename or page.mask_sha256:
                if not page.mask_filename or not page.mask_sha256:
                    raise GpuJobFailedError(f"Incomplete mask metadata on page '{page.page_id}' during merge.")
                src_mask = _resolve_contained_mask_path(b_dir / "masks", str(page.mask_filename), page.page_id)
                has_any_mask = True
                staging_mask_dir.mkdir(parents=True, exist_ok=True)
                new_mask_name = f"{new_page_id}_mask.png"
                shutil.copyfile(src_mask, staging_mask_dir / new_mask_name)

            old_regs = sorted(regions_by_old_page.get(page.page_id, []), key=lambda x: (x.reading_order, x.region_id))
            for local_idx, rec in enumerate(old_regs):
                new_rid = f"{new_page_id}-r{local_idx + 1:03d}"
                merged_regions.append(
                    rec.model_copy(
                        update={
                            "region_id": new_rid,
                            "page_id": new_page_id,
                            "page_index": global_page_idx,
                            "reading_order": global_reading_order,
                        }
                    )
                )
                global_reading_order += 1

            merged_pages.append(
                page.model_copy(
                    update={
                        "page_id": new_page_id,
                        "page_index": global_page_idx,
                        "clean_filename": new_clean_name,
                        "mask_filename": new_mask_name,
                        "region_count": len(old_regs),
                    }
                )
            )
            global_page_idx += 1

    eff_cfg = dict(first_art.effective_config or {})
    eff_cfg["request_fingerprint"] = compute_request_fingerprint(parent_request)
    eff_cfg["batch_count"] = len(batch_items)
    eff_cfg["sub_job_ids"] = [a.job_id for a, _, _ in batch_items]

    merged_art = stamp_artifact_sha256(
        RegionsArtifact(
            job_id=parent_request.job_id,
            upstream_commit=first_art.upstream_commit,
            effective_config=eff_cfg,
            series_slug=parent_request.series_slug,
            chapter_id=parent_request.chapter_id,
            source_language=parent_request.source_language,
            reading_direction=parent_request.reading_direction,
            provider="modal",
            detector=parent_request.detector,
            ocr=parent_request.ocr,
            inpainter=parent_request.inpainter,
            precision=dict(first_art.precision or {}),
            pages=merged_pages,
            regions=merged_regions,
        )
    )

    # Preserve exact batch identity if any pip-freeze is missing or differs across batches (A07).
    freeze_outputs: list[tuple[str, bytes]] = []
    freeze_map: dict[str, str | None] = {}
    present_blobs = [b for _, b in freeze_by_batch if b is not None]
    if present_blobs and len(present_blobs) == len(freeze_by_batch) and all(b == present_blobs[0] for b in present_blobs):
        freeze_outputs.append(("modal_pip_freeze.txt", present_blobs[0]))
        for b_idx, _ in freeze_by_batch:
            freeze_map[f"b{b_idx:02d}"] = "modal_pip_freeze.txt"
    else:
        for b_idx, blob in freeze_by_batch:
            if blob is not None:
                fname = f"modal_pip_freeze_b{b_idx:02d}.txt"
                freeze_outputs.append((fname, blob))
                freeze_map[f"b{b_idx:02d}"] = fname
            else:
                freeze_map[f"b{b_idx:02d}"] = None

    merge_meta = {
        "batch_count": len(batch_items),
        "sub_job_ids": [a.job_id for a, _, _ in batch_items],
        "has_masks": has_any_mask,
        "pip_freeze_files": [name for name, _ in freeze_outputs],
        "pip_freeze_by_batch": freeze_map,
    }
    return merged_art, freeze_outputs, merge_meta


class ModalGpuProvider(GpuVisionProvider):
    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        cfg_file = Path(config_path) if config_path else resolve_resource_path("configs", "modal.toml")
        self._cfg = load_toml_config(cfg_file)
        app_name = str(self._cfg["provider"]["app_name"]).strip()
        if app_name in FORBIDDEN_APP_NAMES:
            raise ValueError(f"Refusing to target forbidden existing Modal app: {app_name!r}")
        self._app_name = app_name
        self._volume_name = str(self._cfg["provider"]["volume_name"]).strip()
        self._runner = runner or subprocess.run
        modal_sec = self._cfg.get("modal", {}) if isinstance(self._cfg.get("modal"), dict) else {}
        self._max_batch_pages = int(modal_sec.get("max_batch_pages", DEFAULT_MAX_BATCH_PAGES))
        self._max_batch_bytes = int(modal_sec.get("max_batch_bytes", DEFAULT_MAX_BATCH_BYTES))
        billing_sec = self._cfg.get("billing", {}) if isinstance(self._cfg.get("billing"), dict) else {}
        if "gpu_rate_usd_per_s" in billing_sec and billing_sec["gpu_rate_usd_per_s"] is not None:
            self._gpu_rate_usd_per_s: float | None = _validate_non_negative_finite(
                billing_sec["gpu_rate_usd_per_s"], "billing.gpu_rate_usd_per_s"
            )
        else:
            self._gpu_rate_usd_per_s = None
        self._cost_rate_provenance = str(billing_sec.get("rate_provenance", "")).strip() or None

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="modal",
            gpu_label=str(self._cfg["provider"]["gpu"]),
            supports_native_bf16=True,
            default_lama_precision=str(self._cfg["precision"]["lama"]),
            supports_batch_cli=True,
            supports_two_pass=True,
            is_mock=False,
        )

    def build_scoped_env(self) -> dict[str, str]:
        return build_provider_env("modal", os.environ)

    def build_stage_payload(self, request: VisionJobRequest, *, work_dir: Path) -> Path:
        work_dir.mkdir(parents=True, exist_ok=True)
        selected = set(request.selected_pages) if request.selected_pages else None
        pages = [
            {"filename": p.name, "sha256": request.source_hashes[p.name]}
            for p in request.image_paths
            if selected is None or p.name in selected
        ]
        manifest = {
            "job_id": request.job_id,
            "app_name": self._app_name,
            "volume_name": self._volume_name,
            "series_slug": request.series_slug,
            "chapter_id": request.chapter_id,
            "source_language": request.source_language,
            "reading_direction": request.reading_direction,
            "detector": request.detector,
            "ocr": request.ocr,
            "inpainter": request.inpainter,
            "mode": request.mode,
            "detection_size": request.detection_size,
            "inpainting_size": request.inpainting_size,
            "reading_layout": request.reading_layout,
            "series_tags": list(request.series_tags),
            "text_threshold": request.text_threshold,
            "box_threshold": request.box_threshold,
            "request_fingerprint": compute_request_fingerprint(request),
            "precision": self._cfg["precision"],
            "lifecycle": self._cfg["lifecycle"],
            "pages": pages,
        }
        manifest_path = work_dir / "job_manifest.json"
        atomic_write_json(request.series_dir, manifest_path, manifest)
        return manifest_path

    def _run_single_batch(
        self,
        batch_req: VisionJobRequest,
        *,
        env: dict[str, str],
        worker_script: Path,
        work_dir: Path,
        dl_dir: Path,
    ) -> tuple[RegionsArtifact, bytes | None, float | None, float]:
        manifest_path = self.build_stage_payload(batch_req, work_dir=work_dir)
        dl_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "modal",
            "run",
            str(worker_script),
            "--manifest",
            str(manifest_path),
            "--input-dir",
            str(batch_req.image_paths[0].parent),
            "--output-dir",
            str(dl_dir),
        ]
        t0 = time.perf_counter()
        try:
            proc = self._runner(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=int(self._cfg["lifecycle"]["timeout_s"]),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GpuUncertainStateError(
                f"Modal job '{batch_req.job_id}' timed out — remote state unknown; reconcile before retrying."
            ) from exc
        except OSError as exc:
            raise GpuUnavailableError(f"Modal CLI invocation failed: {redact_secrets(str(exc), env)}") from exc
        wall_s = time.perf_counter() - t0

        if proc.returncode != 0:
            raw_err = proc.stderr or proc.stdout or ""
            raise GpuJobFailedError(
                f"Modal job '{batch_req.job_id}' failed (exit {proc.returncode}): "
                f"{redact_secrets(raw_err[-1500:], env)}"
            )

        dl_regions = dl_dir / "regions.json"
        if not dl_regions.is_file():
            raise GpuJobFailedError(f"Modal job finished without producing {dl_regions}")

        artifact = RegionsArtifact.model_validate_json(dl_regions.read_text(encoding="utf-8"))
        verify_artifact_matches_request(artifact, batch_req, expected_provider="modal")
        dl_clean = dl_dir / "clean"
        verify_artifact_integrity(
            artifact,
            clean_dir=dl_clean if dl_clean.is_dir() else None,
            verify_clean_files=(batch_req.mode in ("one_pass", "two_pass")),
        )
        _verify_batch_masks(artifact, dl_dir)

        freeze_bytes: bytes | None = None
        dl_freeze = dl_dir / "modal_pip_freeze.txt"
        if dl_freeze.is_file():
            raw_fz = dl_freeze.read_bytes()
            if raw_fz.strip():
                freeze_bytes = raw_fz

        provider_gpu_s: float | None = None
        dl_meta = dl_dir / "modal_provider_meta.json"
        if dl_meta.is_file():
            raw_meta = json.loads(dl_meta.read_text(encoding="utf-8"))
            if isinstance(raw_meta, dict) and raw_meta.get("provider_gpu_time_s") is not None:
                provider_gpu_s = _validate_non_negative_finite(
                    raw_meta["provider_gpu_time_s"], "provider_gpu_time_s"
                )

        return artifact, freeze_bytes, provider_gpu_s, wall_s

    def _publish_atomic_artifact(
        self,
        request: VisionJobRequest,
        *,
        artifact: RegionsArtifact,
        clean_src_dir: Path | None,
        mask_src_dir: Path | None,
        freeze_outputs: list[tuple[str, bytes]],
    ) -> tuple[Path, Path | None, list[str]]:
        """
        Publish complete artifact atomically into an empty namespace with rollback on any error (A06/A07).
        Refuses to overwrite an existing completed regions.json so prior results can never be corrupted.
        """
        regions_path = resolve_output_path(request.series_dir, *_ns_parts(request, "regions.json"))
        if regions_path.exists():
            raise GpuJobFailedError(
                f"Output namespace already contains completed artifact: {regions_path}. Use a fresh --output-ns."
            )

        # Refuse overwriting any pre-existing destination file inside an incomplete namespace (FIX004-R2-O02).
        planned_dests: list[Path] = []
        if clean_src_dir is not None and clean_src_dir.is_dir():
            planned_dests.extend(
                resolve_output_path(request.series_dir, *_ns_parts(request, "clean", png.name))
                for png in sorted(clean_src_dir.glob("*.png"))
            )
        if mask_src_dir is not None and mask_src_dir.is_dir():
            planned_dests.extend(
                resolve_output_path(request.series_dir, *_ns_parts(request, "masks", mpng.name))
                for mpng in sorted(mask_src_dir.glob("*.png"))
            )
        planned_dests.extend(
            resolve_output_path(request.series_dir, *_ns_parts(request, fname))
            for fname, _ in freeze_outputs
        )
        existing = [p for p in planned_dests if p.exists()]
        if existing:
            raise GpuJobFailedError(
                f"Output namespace contains pre-existing destination file(s): {existing[0]}. Use a fresh --output-ns."
            )

        written_files: list[Path] = []
        created_dirs: list[Path] = []
        try:
            out_clean_dir: Path | None = None
            if clean_src_dir is not None and clean_src_dir.is_dir():
                out_clean_dir = resolve_output_path(request.series_dir, *_ns_parts(request, "clean"))
                if not out_clean_dir.exists():
                    created_dirs.append(out_clean_dir)
                for png in sorted(clean_src_dir.glob("*.png")):
                    dest = resolve_output_path(request.series_dir, *_ns_parts(request, "clean", png.name))
                    atomic_write_bytes(request.series_dir, dest, png.read_bytes())
                    written_files.append(dest)

            if mask_src_dir is not None and mask_src_dir.is_dir():
                out_mask_dir = resolve_output_path(request.series_dir, *_ns_parts(request, "masks"))
                if not out_mask_dir.exists():
                    created_dirs.append(out_mask_dir)
                for mpng in sorted(mask_src_dir.glob("*.png")):
                    dest = resolve_output_path(request.series_dir, *_ns_parts(request, "masks", mpng.name))
                    atomic_write_bytes(request.series_dir, dest, mpng.read_bytes())
                    written_files.append(dest)

            freeze_paths: list[str] = []
            for fname, raw in freeze_outputs:
                dest = resolve_output_path(request.series_dir, *_ns_parts(request, fname))
                atomic_write_bytes(request.series_dir, dest, raw)
                written_files.append(dest)
                freeze_paths.append(str(dest))

            # Final commit marker written last.
            atomic_write_json(request.series_dir, regions_path, artifact.model_dump())
            written_files.append(regions_path)
            return regions_path, out_clean_dir, freeze_paths
        except Exception:
            for wf in reversed(written_files):
                try:
                    wf.unlink(missing_ok=True)
                except OSError:
                    pass
            for d in reversed(created_dirs):
                try:
                    if d.is_dir() and not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass
            raise

    def run_vision_job(self, request: VisionJobRequest) -> VisionJobResult:
        env = self.build_scoped_env()
        if not (env.get("MODAL_TOKEN_ID") and env.get("MODAL_TOKEN_SECRET")):
            raise GpuUnavailableError("Modal credentials missing in scoped environment.")

        worker_script = find_project_root() / "workers" / "modal_worker.py"
        if not worker_script.is_file():
            raise GpuUnavailableError(f"Modal worker script missing: {worker_script}")

        regions_dest = resolve_output_path(request.series_dir, *_ns_parts(request, "regions.json"))
        if regions_dest.exists():
            raise GpuJobFailedError(
                f"Output namespace already contains completed artifact: {regions_dest}. Use a fresh --output-ns."
            )

        selected = set(request.selected_pages) if request.selected_pages else None
        req_paths = [p for p in request.image_paths if selected is None or p.name in selected]
        batches = plan_modal_batches(
            req_paths,
            max_batch_pages=self._max_batch_pages,
            max_batch_bytes=self._max_batch_bytes,
        )

        out_root = resolve_output_path(request.series_dir, *_ns_parts(request))
        out_root.mkdir(parents=True, exist_ok=True)
        work_root = resolve_output_path(request.series_dir, *_ns_parts(request, "_modal_job"))

        staging_root = Path(tempfile.mkdtemp(prefix=f".staging_{request.job_id}_", dir=str(out_root)))
        try:
            if len(batches) == 1:
                dl_dir = staging_root / "b01"
                artifact, freeze_bytes, provider_gpu_s, wall_s = self._run_single_batch(
                    request, env=env, worker_script=worker_script, work_dir=work_root, dl_dir=dl_dir
                )
                freeze_outputs = [("modal_pip_freeze.txt", freeze_bytes)] if freeze_bytes is not None else []
                regions_path, out_clean_dir, freeze_paths = self._publish_atomic_artifact(
                    request,
                    artifact=artifact,
                    clean_src_dir=(dl_dir / "clean") if (dl_dir / "clean").is_dir() else None,
                    mask_src_dir=(dl_dir / "masks") if (dl_dir / "masks").is_dir() else None,
                    freeze_outputs=freeze_outputs,
                )

                meta: dict[str, Any] = {
                    "app_name": self._app_name,
                    "volume_name": self._volume_name,
                    "batch_count": 1,
                    "provider_wall_time_s": round(wall_s, 3),
                }
                if provider_gpu_s is not None:
                    meta["provider_gpu_time_s"] = round(provider_gpu_s, 3)
                if freeze_paths:
                    meta["pip_freeze_path"] = freeze_paths[0]
                    meta["pip_freeze_by_batch"] = {"b01": "modal_pip_freeze.txt"}
                else:
                    meta["pip_freeze_by_batch"] = {"b01": None}

                est_cost: float | None = None
                if provider_gpu_s is not None and self._gpu_rate_usd_per_s is not None:
                    est_cost = _validate_non_negative_finite(provider_gpu_s * self._gpu_rate_usd_per_s, "estimated_cost_usd")
                    est_cost = round(est_cost, 6)
                    meta["cost_rate_usd_per_s"] = self._gpu_rate_usd_per_s
                    meta["cost_rate_provenance"] = self._cost_rate_provenance or "configs/modal.toml:[billing].gpu_rate_usd_per_s"

                return VisionJobResult(
                    job_id=request.job_id,
                    provider="modal",
                    mode=request.mode,
                    artifact=artifact,
                    regions_path=regions_path,
                    clean_dir=out_clean_dir,
                    gpu_time_s=round(provider_gpu_s, 3) if provider_gpu_s is not None else 0.0,
                    estimated_cost_usd=est_cost,
                    metadata=meta,
                )

            # Multi-batch client-side execution (A06/A07/A08/C7).
            batch_items: list[tuple[RegionsArtifact, Path, bytes | None]] = []
            gpu_times: list[float] = []
            all_gpu_known = True
            total_wall_s = 0.0

            for b_idx, batch_paths in enumerate(batches, start=1):
                sub_id = f"{request.job_id}-b{b_idx:02d}"
                sub_req = replace(
                    request,
                    job_id=sub_id,
                    selected_pages=[p.name for p in batch_paths],
                )
                dl_dir = staging_root / f"b{b_idx:02d}"
                sub_work = work_root / f"b{b_idx:02d}"
                try:
                    sub_art, sub_fz, sub_gpu_s, sub_wall_s = self._run_single_batch(
                        sub_req, env=env, worker_script=worker_script, work_dir=sub_work, dl_dir=dl_dir
                    )
                except GpuUnavailableError as exc:
                    if b_idx > 1:
                        # A08: After batch 1 already executed on GPU, NEVER allow auto-fallback of the whole chapter!
                        raise GpuJobFailedError(
                            f"Sub-batch b{b_idx:02d} failed to invoke after prior GPU execution; "
                            f"auto-fallback blocked: {exc}"
                        ) from exc
                    raise
                batch_items.append((sub_art, dl_dir, sub_fz))
                total_wall_s += sub_wall_s
                if sub_gpu_s is None:
                    all_gpu_known = False
                else:
                    gpu_times.append(sub_gpu_s)

            merged_clean_stage = staging_root / "merged_clean"
            merged_mask_stage = staging_root / "merged_masks"
            merged_art, freeze_outputs, merge_meta = _merge_batch_artifacts(
                batch_items,
                request,
                staging_clean_dir=merged_clean_stage,
                staging_mask_dir=merged_mask_stage,
            )

            verify_artifact_matches_request(merged_art, request, expected_provider="modal")
            verify_artifact_integrity(
                merged_art,
                clean_dir=merged_clean_stage if merged_clean_stage.is_dir() else None,
                verify_clean_files=(request.mode in ("one_pass", "two_pass")),
            )
            # Verify merged masks directly against merged_mask_stage
            for page in merged_art.pages:
                if page.mask_filename:
                    mp = merged_mask_stage / page.mask_filename
                    if not mp.is_file() or compute_sha256(mp).lower() != str(page.mask_sha256).lower():
                        raise GpuJobFailedError(f"Merged mask verification failed for {page.page_id}")

            regions_path, out_clean_dir, freeze_paths = self._publish_atomic_artifact(
                request,
                artifact=merged_art,
                clean_src_dir=merged_clean_stage if merged_clean_stage.is_dir() else None,
                mask_src_dir=merged_mask_stage if (merge_meta.get("has_masks") and merged_mask_stage.is_dir()) else None,
                freeze_outputs=freeze_outputs,
            )

            total_gpu_s = round(sum(gpu_times), 3) if (all_gpu_known and gpu_times) else None
            est_cost = None
            meta = {
                "app_name": self._app_name,
                "volume_name": self._volume_name,
                "batch_count": len(batches),
                "sub_job_ids": merge_meta["sub_job_ids"],
                "pip_freeze_paths": freeze_paths,
                "pip_freeze_by_batch": merge_meta["pip_freeze_by_batch"],
                "provider_wall_time_s": round(total_wall_s, 3),
            }
            if total_gpu_s is not None:
                meta["provider_gpu_time_s"] = total_gpu_s
            if total_gpu_s is not None and self._gpu_rate_usd_per_s is not None:
                est_cost = _validate_non_negative_finite(total_gpu_s * self._gpu_rate_usd_per_s, "estimated_cost_usd")
                est_cost = round(est_cost, 6)
                meta["cost_rate_usd_per_s"] = self._gpu_rate_usd_per_s
                meta["cost_rate_provenance"] = self._cost_rate_provenance or "configs/modal.toml:[billing].gpu_rate_usd_per_s"

            return VisionJobResult(
                job_id=request.job_id,
                provider="modal",
                mode=request.mode,
                artifact=merged_art,
                regions_path=regions_path,
                clean_dir=out_clean_dir,
                gpu_time_s=total_gpu_s if total_gpu_s is not None else 0.0,
                estimated_cost_usd=est_cost,
                metadata=meta,
            )
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
