"""Modal L4 worker entrypoint — thin transport shell around kannimy.vision.pipeline_worker (T1-B08).

- Dedicated app 'kannimy-vision' and volume 'kannimy-models' ONLY.
- Never touches 'kannan-vision' or 'jizura-forced-alignment'.
- Exposes module-level `app`, `@app.function` (`run_vision`), and `@app.local_entrypoint` (`main`)
  in global scope as required by Modal 1.6+.
- Bundles allowlisted src/kannimy, pinned upstream/manga-image-translator, configs/, and licenses (NO .env).
- Bootstraps checkpoints into /models via temp download -> SHA-256 verify -> atomic replace -> volume.commit().
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

APP_NAME = "kannimy-vision"
VOLUME_NAME = "kannimy-models"
VOLUME_MOUNT = "/models"
APP_ROOT = "/app"
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_paths() -> None:
    for p in (f"{APP_ROOT}/src", f"{APP_ROOT}/upstream/manga-image-translator"):
        if p not in sys.path:
            sys.path.insert(0, p)


def _atomic_write_raw(dest: Path, raw: bytes) -> None:
    if (dest.exists() or dest.is_symlink()) and dest.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink artifact: {dest}")
    if os.name == "nt" and hasattr(dest, "is_junction") and (dest.exists() or dest.is_junction()) and dest.is_junction():
        raise ValueError(f"Refusing to overwrite junction artifact: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".kannimy_m_", suffix=".tmp", dir=str(dest.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def run_modal_job_payload(
    payload: dict,
    *,
    input_dir: Path,
    output_dir: Path,
    model_dir: Path = Path(VOLUME_MOUNT),
) -> dict:
    """Bootstrap/verify checkpoints and run shared vision pipeline on Modal L4."""
    _ensure_paths()
    from kannimy.vision.pipeline_worker import WorkerJobSpec, execute_shared_vision_pipeline
    from kannimy.vision.upstream_bridge import bootstrap_checkpoints

    detector = payload.get("detector", "default")
    ocr = payload.get("ocr", "48px")
    inpainter = payload.get("inpainter", "lama_large")
    bootstrap_checkpoints(
        model_dir,
        detector=detector,
        ocr=ocr,
        inpainter=inpainter,
        lock_path=Path(APP_ROOT) / "configs" / "models.lock.json",
    )

    image_paths = [input_dir / item["filename"] for item in payload["pages"]]
    source_hashes = {item["filename"]: item["sha256"] for item in payload["pages"]}
    prec = payload.get("precision", {})
    job = WorkerJobSpec(
        job_id=payload.get("job_id", ""),
        series_slug=payload["series_slug"],
        chapter_id=payload["chapter_id"],
        source_language=payload["source_language"],
        reading_direction=payload["reading_direction"],
        provider_name="modal",
        image_paths=image_paths,
        source_hashes=source_hashes,
        output_dir=output_dir,
        model_dir=model_dir,
        detector=detector,
        ocr=ocr,
        inpainter=inpainter,
        mode=payload.get("mode", "one_pass"),
        detection_size=int(payload.get("detection_size", 2048)),
        inpainting_size=int(payload.get("inpainting_size", 2048)),
        requested_lama_precision=str(prec.get("lama", "bf16")),
        requested_detector_precision=str(prec.get("detector", "fp16")),
        requested_ocr_precision=str(prec.get("ocr", "fp16")),
        upstream_path=Path(APP_ROOT) / "upstream" / "manga-image-translator",
        lock_path=Path(APP_ROOT) / "configs" / "models.lock.json",
        request_fingerprint=str(payload.get("request_fingerprint", "")),
        reading_layout=str(payload.get("reading_layout", "standard")),
        series_tags=list(payload.get("series_tags") or []),
        text_threshold=float(payload["text_threshold"]) if payload.get("text_threshold") is not None else None,
        box_threshold=float(payload["box_threshold"]) if payload.get("box_threshold") is not None else None,
    )
    artifact = asyncio.run(execute_shared_vision_pipeline(job))
    _atomic_write_raw(
        output_dir / "regions.json",
        json.dumps(artifact.model_dump(), ensure_ascii=False, indent=2).encode("utf-8"),
    )
    return artifact.model_dump()


try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

app = None
volume = None
image = None
run_vision = None
main = None

if modal is not None:
    app = modal.App(APP_NAME)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    _PY_IGNORE = ["**/__pycache__", "**/*.pyc", "**/*.pyo", "**/.pytest_cache"]
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgl1", "libglib2.0-0", "libsm6", "libxext6", "git", "build-essential")
        .pip_install_from_requirements(str(_REPO_ROOT / "requirements" / "modal.lock.txt"))
        .env({"PYTHONPATH": f"{APP_ROOT}/src:{APP_ROOT}/upstream/manga-image-translator", "PYTHONUTF8": "1"})
        .add_local_dir(
            str(_REPO_ROOT / "src" / "kannimy"),
            remote_path=f"{APP_ROOT}/src/kannimy",
            copy=True,
            ignore=_PY_IGNORE,
        )
        .add_local_dir(
            str(_REPO_ROOT / "configs"),
            remote_path=f"{APP_ROOT}/configs",
            copy=True,
        )
        .add_local_dir(
            str(_REPO_ROOT / "upstream" / "manga-image-translator" / "manga_translator"),
            remote_path=f"{APP_ROOT}/upstream/manga-image-translator/manga_translator",
            copy=True,
            ignore=_PY_IGNORE,
        )
        .add_local_file(str(_REPO_ROOT / "pyproject.toml"), remote_path=f"{APP_ROOT}/pyproject.toml", copy=True)
        .add_local_file(str(_REPO_ROOT / "LICENSE"), remote_path=f"{APP_ROOT}/LICENSE", copy=True)
        .add_local_file(
            str(_REPO_ROOT / "THIRD_PARTY_NOTICES.md"),
            remote_path=f"{APP_ROOT}/THIRD_PARTY_NOTICES.md",
            copy=True,
        )
    )

    @app.function(
        image=image,
        gpu="L4",
        volumes={VOLUME_MOUNT: volume},
        min_containers=0,
        buffer_containers=0,
        scaledown_window=60,
        max_containers=1,
        timeout=900,
    )
    def run_vision(payload: dict, page_bytes: dict[str, bytes]) -> dict:
        import subprocess
        import tempfile
        import time

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="kannimy_modal_") as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            for fname, raw in page_bytes.items():
                (in_dir / fname).write_bytes(raw)
            prev_dbg = os.environ.get("KANNIMY_DEBUG_VISION")
            if payload.get("debug_vision"):
                os.environ["KANNIMY_DEBUG_VISION"] = "1"
            try:
                result = run_modal_job_payload(payload, input_dir=in_dir, output_dir=out_dir)
            finally:
                if payload.get("debug_vision"):
                    if prev_dbg is None:
                        os.environ.pop("KANNIMY_DEBUG_VISION", None)
                    else:
                        os.environ["KANNIMY_DEBUG_VISION"] = prev_dbg
            # Commit model cache volume after verified checkpoint bootstrap & run.
            volume.commit()
            elapsed = round(time.perf_counter() - t0, 3)
            pip_freeze = ""
            try:
                fz = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False)
                if fz.returncode == 0:
                    pip_freeze = fz.stdout
            except OSError:
                pass
            print(
                json.dumps(
                    {
                        "modal_event": "run_vision_complete",
                        "job_id": result.get("job_id"),
                        "pages": len(result.get("pages", [])),
                        "regions": len(result.get("regions", [])),
                        "precision": result.get("precision", {}),
                        "elapsed_s": elapsed,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            clean_bytes = {
                p.name: p.read_bytes() for p in sorted((out_dir / "clean").glob("*.png"))
            } if (out_dir / "clean").is_dir() else {}
            mask_bytes = {
                p.name: p.read_bytes() for p in sorted((out_dir / "masks").glob("*.png"))
            } if (out_dir / "masks").is_dir() else {}
            debug_bytes = {
                p.name: p.read_bytes() for p in sorted((out_dir / "debug_vision").iterdir()) if p.is_file()
            } if (out_dir / "debug_vision").is_dir() else {}
            return {
                "artifact": result,
                "clean_pngs": clean_bytes,
                "mask_pngs": mask_bytes,
                "debug_vision_files": debug_bytes,
                "pip_freeze": pip_freeze,
                "provider_gpu_time_s": elapsed,
            }

    @app.local_entrypoint()
    def main(manifest: str, input_dir: str, output_dir: str) -> None:
        payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
        in_p = Path(input_dir)
        out_p = Path(output_dir)
        page_bytes = {item["filename"]: (in_p / item["filename"]).read_bytes() for item in payload["pages"]}
        resp = run_vision.remote(payload, page_bytes)
        _atomic_write_raw(
            out_p / "regions.json",
            json.dumps(resp["artifact"], ensure_ascii=False, indent=2).encode("utf-8"),
        )
        for fname, raw in resp["clean_pngs"].items():
            _atomic_write_raw(out_p / "clean" / fname, raw)
        for fname, raw in (resp.get("mask_pngs") or {}).items():
            _atomic_write_raw(out_p / "masks" / fname, raw)
        for fname, raw in (resp.get("debug_vision_files") or {}).items():
            _atomic_write_raw(out_p / "debug_vision" / fname, raw)
        pip_freeze = resp.get("pip_freeze")
        if isinstance(pip_freeze, str) and pip_freeze.strip():
            _atomic_write_raw(out_p / "modal_pip_freeze.txt", pip_freeze.encode("utf-8"))
        if resp.get("provider_gpu_time_s") is not None:
            _atomic_write_raw(
                out_p / "modal_provider_meta.json",
                json.dumps({"provider_gpu_time_s": float(resp["provider_gpu_time_s"])}, indent=2).encode("utf-8"),
            )


def build_modal_app():
    """Return the global Modal App instance (kept for compatibility)."""
    if app is None:
        raise RuntimeError("Modal SDK is not installed in this environment.")
    return app
