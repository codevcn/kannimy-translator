"""Kaggle T4 batch CLI fallback provider adapter (C9, T1-B01, T1-B05, T1-B09).

Full lifecycle:
1. Stage private job dataset (pages/ + job_manifest.json + allowlisted code bundle; ZERO .env/secrets).
2. Create or update private Kaggle job dataset via CLI.
3. Push batch kernel referencing pinned cache dataset 'kannimy-vision-cache' + job dataset.
4. Poll 'kaggle kernels status' until COMPLETE/ERROR/CANCEL (bounded timeout -> GpuUncertainStateError).
5. Download output via 'kaggle kernels output' into an isolated temp dir (NEVER trusts pre-existing local regions.json!).
6. Verify job_id, artifact_sha256, and clean PNG SHA-256 hashes, then write safely via atomic_write_*.

Note: Kaggle's NvidiaTeslaT4 accelerator allocates T4x2 hardware; worker pins cuda:0 and forces LaMa FP32.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Callable

from ...config import build_provider_env, find_project_root, load_toml_config, redact_secrets
from ...contracts import RegionsArtifact
from ...vision.regions import verify_artifact_integrity
from ...workspace import atomic_write_bytes, atomic_write_json, resolve_output_path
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


def _ns_parts(request: VisionJobRequest, *tail: str) -> tuple[str, ...]:
    if request.output_namespace:
        return (request.chapter_id, request.output_namespace, *tail)
    return (request.chapter_id, *tail)


def _parse_dataset_status(proc: subprocess.CompletedProcess[str]) -> str:
    """Strictly parse `kaggle datasets status` output; fail-closed on non-zero exit or ambiguous text (R1-A02, R2-A02)."""
    if proc.returncode != 0:
        return "cli_error"
    lines = [ln.strip().lower() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    # Ignore Kaggle CLI version warning lines.
    status_lines = [ln for ln in lines if not ln.startswith("warning:")]
    if not status_lines:
        return "unknown"
    last = status_lines[-1]
    prior = " ".join(status_lines[:-1])
    if re.search(r"\b(error|failed)\b", last) or re.search(r"\b(error|failed)\b", prior):
        return "error"
    if "not ready" in last or "not yet ready" in last or re.search(r"\b(pending|processing|queued)\b", last):
        return "pending"
    if re.search(r"\b(not\s+(?:yet\s+)?ready|pending|processing|queued)\b", prior):
        return "pending"
    # Accept ONLY exact standalone terminal READY state — never substring-match inside another sentence.
    if re.fullmatch(r"(?:dataset\s+status\s*:\s*)?ready", last):
        return "ready"
    return "unknown"


def _build_allowlisted_code_bundle(root: Path, dest_zip: Path) -> Path:
    """Bundle pyproject.toml, src/kannimy, configs/default.toml, configs/models.lock.json (NO .env, NO secrets)."""
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ("pyproject.toml", "configs/default.toml", "configs/models.lock.json", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            fp = root / rel
            if fp.is_file():
                zf.write(fp, arcname=rel)
        for fp in sorted((root / "src" / "kannimy").rglob("*.py")):
            if "__pycache__" in fp.parts:
                continue
            zf.write(fp, arcname=fp.relative_to(root).as_posix())
    return dest_zip


class KaggleGpuProvider(GpuVisionProvider):
    """Kaggle batch worker adapter (NvidiaTeslaT4 allocated as T4x2; worker uses cuda:0 + LaMa FP32)."""

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        cfg_file = Path(config_path) if config_path else find_project_root() / "configs" / "kaggle.toml"
        self._cfg = load_toml_config(cfg_file)
        if str(self._cfg["precision"]["lama"]).lower() != "fp32":
            raise ValueError("Kaggle T4 config MUST set precision.lama = 'fp32'.")
        self._runner = runner or subprocess.run
        self._sleep = sleep_fn or time.sleep

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="kaggle",
            gpu_label="NvidiaTeslaT4 (Kaggle allocates T4x2; worker uses cuda:0)",
            supports_native_bf16=False,
            default_lama_precision="fp32",
            supports_batch_cli=True,
            supports_two_pass=True,
            is_mock=False,
        )

    def build_scoped_env(self) -> dict[str, str]:
        return build_provider_env("kaggle", os.environ)

    def _job_dataset_slug(self, request: VisionJobRequest) -> str:
        safe_id = "".join(c if c.isalnum() or c == "-" else "-" for c in request.job_id.lower()).strip("-")
        digest = hashlib.sha256(request.job_id.encode("utf-8")).hexdigest()[:8]
        # Include short execution digest so Kaggle never mounts a stale version of an overwritten slug.
        return f"kannimy-job-{safe_id[:26].rstrip('-')}-{digest}"

    def stage_job_dataset(self, request: VisionJobRequest, *, dataset_dir: Path, username: str) -> Path:
        """Stage private Kaggle job dataset: pages/, job_manifest.json, kannimy_bundle.zip (NO .env)."""
        dataset_dir.mkdir(parents=True, exist_ok=True)
        pages_dir = dataset_dir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        selected = set(request.selected_pages) if request.selected_pages else None
        page_entries = []
        for p in request.image_paths:
            if selected is not None and p.name not in selected:
                continue
            (pages_dir / p.name).write_bytes(p.read_bytes())
            page_entries.append({"filename": p.name, "sha256": request.source_hashes[p.name]})

        _build_allowlisted_code_bundle(find_project_root(), dataset_dir / "kannimy_bundle.zip")

        ds_slug = self._job_dataset_slug(request)
        ds_meta = {
            "title": ds_slug,
            "id": f"{username}/{ds_slug}",
            "licenses": [{"name": "other"}],
        }
        (dataset_dir / "dataset-metadata.json").write_text(
            json.dumps(ds_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        manifest = {
            "job_id": request.job_id,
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
            "precision": {**self._cfg["precision"], "lama": "fp32"},
            "pages": page_entries,
        }
        (dataset_dir / "job_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return dataset_dir / "dataset-metadata.json"

    def stage_kernel_metadata(
        self,
        request: VisionJobRequest,
        *,
        stage_dir: Path,
        username: str | None = None,
        job_dataset_slug: str | None = None,
    ) -> Path:
        stage_dir.mkdir(parents=True, exist_ok=True)
        uname = (username or os.environ.get("KAGGLE_USERNAME", "")).strip()
        if not uname:
            raise GpuUnavailableError("KAGGLE_USERNAME missing in environment.")

        kernel_slug = str(self._cfg["provider"]["worker_kernel_slug"])
        cache_slug = str(self._cfg["provider"]["cache_dataset_slug"])
        data_sources = [f"{uname}/{cache_slug}"]
        if job_dataset_slug:
            data_sources.append(f"{uname}/{job_dataset_slug}")

        kernel_meta = {
            "id": f"{uname}/{kernel_slug}",
            "title": kernel_slug,
            "code_file": "kaggle_worker.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": bool(self._cfg["provider"]["enable_internet"]),
            "dataset_sources": data_sources,
            "competition_sources": [],
            "kernel_sources": [],
        }
        selected = set(request.selected_pages) if request.selected_pages else None
        job_manifest = {
            "job_id": request.job_id,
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
            "precision": {**self._cfg["precision"], "lama": "fp32"},
            "pages": [
                {"filename": p.name, "sha256": request.source_hashes[p.name]}
                for p in request.image_paths
                if selected is None or p.name in selected
            ],
        }
        (stage_dir / "kernel-metadata.json").write_text(
            json.dumps(kernel_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (stage_dir / "job_manifest.json").write_text(
            json.dumps(job_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return stage_dir / "kernel-metadata.json"

    def _run_cli(self, cmd: list[str], env: dict[str, str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
        try:
            return self._runner(
                cmd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise GpuUncertainStateError(
                f"Kaggle CLI command timed out ({cmd[:3]}); reconcile remote state before retrying."
            ) from exc
        except OSError as exc:
            raise GpuUnavailableError(f"Kaggle CLI failed to launch: {redact_secrets(str(exc), env)}") from exc

    def run_vision_job(self, request: VisionJobRequest) -> VisionJobResult:
        env = self.build_scoped_env()
        username = env.get("KAGGLE_USERNAME", "").strip()
        if not (username and env.get("KAGGLE_KEY")):
            raise GpuUnavailableError("Kaggle credentials missing in scoped environment.")

        kernel_slug = str(self._cfg["provider"]["worker_kernel_slug"])
        kernel_ref = f"{username}/{kernel_slug}"
        ds_slug = self._job_dataset_slug(request)
        worker_src = find_project_root() / "workers" / "kaggle_worker.py"
        if not worker_src.is_file():
            raise GpuUnavailableError(f"Kaggle worker script missing: {worker_src}")

        with tempfile.TemporaryDirectory(prefix="kannimy_kaggle_") as td:
            tmp_root = Path(td)
            ds_dir = tmp_root / "job_ds"
            k_dir = tmp_root / "kernel"
            dl_dir = tmp_root / "download"
            dl_dir.mkdir()

            # 1. Stage private job dataset & upload (create, or version if exists)
            self.stage_job_dataset(request, dataset_dir=ds_dir, username=username)
            ds_proc = self._run_cli(["kaggle", "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env)
            if ds_proc.returncode != 0:
                if "already" in (ds_proc.stdout + ds_proc.stderr).lower():
                    ds_proc = self._run_cli(
                        ["kaggle", "datasets", "version", "-p", str(ds_dir), "-m", f"job {request.job_id}", "--dir-mode", "zip"],
                        env,
                    )
                if ds_proc.returncode != 0:
                    raise GpuJobFailedError(
                        f"Kaggle job dataset upload failed: {redact_secrets((ds_proc.stderr or ds_proc.stdout)[-1500:], env)}"
                    )

            # Wait until Kaggle reports exit 0 AND explicit 'ready' status before pushing kernel (R1-A02, R2-A02).
            ds_ref = f"{username}/{ds_slug}"
            ds_deadline = time.monotonic() + float(self._cfg["lifecycle"].get("dataset_ready_timeout_s", 120))
            while True:
                ds_st = self._run_cli(["kaggle", "datasets", "status", ds_ref], env, timeout=60)
                parsed_status = _parse_dataset_status(ds_st)
                if parsed_status == "ready":
                    break
                raw_msg = redact_secrets(((ds_st.stderr or "") + " " + (ds_st.stdout or "")).strip()[:400], env)
                if parsed_status in ("error", "cli_error"):
                    raise GpuJobFailedError(
                        f"Kaggle job dataset '{ds_ref}' status check failed (exit {ds_st.returncode}, "
                        f"state={parsed_status}): {raw_msg}"
                    )
                if time.monotonic() >= ds_deadline:
                    raise GpuUncertainStateError(
                        f"Kaggle job dataset '{ds_ref}' timed out waiting for 'ready' status (last={parsed_status})."
                    )
                self._sleep(5)

            # 2. Push private GPU kernel referencing cache + job dataset
            self.stage_kernel_metadata(request, stage_dir=k_dir, username=username, job_dataset_slug=ds_slug)
            (k_dir / "kaggle_worker.py").write_text(worker_src.read_text(encoding="utf-8"), encoding="utf-8")
            push_proc = self._run_cli(["kaggle", "kernels", "push", "-p", str(k_dir)], env)
            if push_proc.returncode != 0:
                raise GpuJobFailedError(
                    f"Kaggle kernel push failed: {redact_secrets((push_proc.stderr or push_proc.stdout)[-1500:], env)}"
                )

            # 3. Poll kernel status until terminal state or timeout (-> GpuUncertainStateError)
            timeout_s = int(self._cfg["lifecycle"]["batch_timeout_s"])
            poll_s = int(self._cfg["lifecycle"]["poll_interval_s"])
            deadline = time.monotonic() + timeout_s
            terminal = None
            while True:
                st_proc = self._run_cli(["kaggle", "kernels", "status", kernel_ref], env, timeout=60)
                out_lower = (st_proc.stdout + " " + st_proc.stderr).lower()
                if "complete" in out_lower:
                    terminal = "complete"
                    break
                if any(tok in out_lower for tok in ("error", "cancel", "failed")):
                    raise GpuJobFailedError(
                        f"Kaggle kernel '{kernel_ref}' terminated unsuccessfully: {redact_secrets(out_lower[:300], env)}"
                    )
                if time.monotonic() >= deadline:
                    raise GpuUncertainStateError(
                        f"Kaggle kernel '{kernel_ref}' timed out waiting for completion; reconcile before retrying."
                    )
                self._sleep(poll_s)

            # 4. Download output strictly into isolated temp dir (NEVER read stale local regions.json!)
            dl_proc = self._run_cli(["kaggle", "kernels", "output", kernel_ref, "-p", str(dl_dir)], env, timeout=300)
            if dl_proc.returncode != 0:
                raise GpuJobFailedError(
                    f"Kaggle output download failed: {redact_secrets((dl_proc.stderr or dl_proc.stdout)[:400], env)}"
                )

            dl_regions = dl_dir / "regions.json"
            if not dl_regions.is_file():
                dl_regions = dl_dir / "output" / "regions.json"
            if not dl_regions.is_file():
                raise GpuJobFailedError(
                    f"Kaggle kernel completed ({terminal}) but did not download regions.json into {dl_dir}."
                )

            artifact = RegionsArtifact.model_validate_json(dl_regions.read_text(encoding="utf-8"))
            verify_artifact_matches_request(artifact, request, expected_provider="kaggle")

            dl_clean = dl_regions.parent / "clean"
            verify_artifact_integrity(
                artifact,
                clean_dir=dl_clean if dl_clean.is_dir() else None,
                verify_clean_files=(request.mode in ("one_pass", "two_pass")),
            )

            # 5. Atomic safe writes into dedicated output namespace
            regions_path = resolve_output_path(request.series_dir, *_ns_parts(request, "regions.json"))
            atomic_write_json(request.series_dir, regions_path, artifact.model_dump())

            out_clean_dir: Path | None = None
            if dl_clean.is_dir():
                out_clean_dir = resolve_output_path(request.series_dir, *_ns_parts(request, "clean"))
                for png in sorted(dl_clean.glob("*.png")):
                    dest = resolve_output_path(request.series_dir, *_ns_parts(request, "clean", png.name))
                    atomic_write_bytes(request.series_dir, dest, png.read_bytes())

            return VisionJobResult(
                job_id=request.job_id,
                provider="kaggle",
                mode=request.mode,
                artifact=artifact,
                regions_path=regions_path,
                clean_dir=out_clean_dir,
                metadata={
                    "kernel_ref": kernel_ref,
                    "job_dataset": f"{username}/{ds_slug}",
                    "accelerator_note": "NvidiaTeslaT4 (Kaggle allocates T4x2; worker pins cuda:0, LaMa FP32)",
                },
            )
