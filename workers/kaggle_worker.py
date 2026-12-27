"""Kaggle T4 batch worker entrypoint — thin wrapper around kannimy.vision.pipeline_worker (T1-B09).

- Kaggle's NvidiaTeslaT4 accelerator provisions T4x2; this worker pins CUDA device 0.
- T4 (SM 7.5) lacks native BF16 -> LaMa ALWAYS runs in FP32 (NEVER BF16 or FP16).
- Extracts allowlisted kannimy_bundle.zip from attached private job dataset and
  upstream_manga_translator.zip from kannimy-vision-cache.
- Installs missing upstream Python deps while preserving Kaggle's preinstalled CUDA PyTorch.
- Zero secrets/.env read or written.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

_EXTRA_PIP_PKGS = [
    "--extra-index-url",
    "https://frederik-uni.github.io/manga-image-translator-rust/python/wheels/simple/",
    # Translator SDKs (openai, google-genai, groq, deepl, tiktoken) stay pinned here because
    # upstream manga_translator/translators/__init__.py imports them eagerly at module load.
    "einops==0.8.2",
    "pyclipper==1.4.0",
    "shapely==2.2.0",
    "omegaconf==2.4.0",
    "timm==1.0.30",
    "kornia==0.9.2",
    "open_clip_torch==4.3.0",
    "ctranslate2==4.9.5",
    "onnxruntime==1.32.0",
    "manga-ocr==0.1.16",
    "py3langid==0.4.0",
    "langcodes[data]==3.5.2",
    "langdetect==1.0.9",
    "editdistance==0.8.1",
    "colorama==0.4.6",
    "python-dotenv==1.2.4",
    "ImageHash==4.3.2",
    "freetype-py==2.5.1",
    "PyHyphen==4.0.4",
    "khatt==0.20.0",
    "python-bidi==0.6.12",
    "marshmallow==3.26.2",
    "backports.cached-property==1.0.2",
    "aioshutil==1.6",
    "aiofiles==25.1.0",
    "nest-asyncio==1.6.0",
    "openai==2.54.0",
    "google-genai==2.12.1",
    "groq==1.7.0",
    "deepl==2.2.0",
    "tiktoken==0.14.0",
    "rusty-manga-image-translator==0.12.1",
    "Cython==3.0.12",
    "pydensecrf @ git+https://github.com/zyddnys/pydensecrf.git@3ca3d8f0cbd9701f4a765f97fbad43f9b2fe80a6",
]


def _unpack_zip(bundle_zip: Path, target_dir: Path) -> None:
    if bundle_zip.is_file():
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            zf.extractall(target_dir)


def _find_file(base: Path, filename: str, *, prefer_substr: str = "") -> Path | None:
    if not base.is_dir():
        return None
    matches = sorted(base.rglob(filename))
    if prefer_substr:
        pref = [m for m in matches if prefer_substr in str(m)]
        if pref:
            return pref[0]
    return matches[0] if matches else None


def _find_wheelhouse_dir(base: Path = Path("/kaggle/input")) -> Path | None:
    """Locate an optional pre-cached wheels/ directory under kannimy-vision-cache to cut cold pip time."""
    if not base.is_dir():
        return None
    for whl in sorted(base.rglob("*.whl")):
        if "kannimy-vision-cache" in str(whl) or whl.parent.name == "wheels":
            return whl.parent
    return None


def _ensure_kaggle_deps() -> dict[str, str]:
    """Install only missing packages needed by upstream manga_translator/__init__.py."""
    check = subprocess.run(
        [sys.executable, "-c", "import colorama, einops, pyclipper, timm, manga_ocr, rusty_manga_image_translator, khatt, langcodes, py3langid, omegaconf, kornia, open_clip, ctranslate2, onnxruntime, freetype, hyphen, bidi, openai, google.genai, groq, deepl, tiktoken, aioshutil, aiofiles, imagehash, editdistance, langdetect, pydensecrf"],
        capture_output=True, text=True, check=False,
    )
    if check.returncode != 0:
        pip_cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--no-input"]
        wheelhouse = _find_wheelhouse_dir()
        if wheelhouse is not None:
            print(f"Using cached wheelhouse at {wheelhouse}...", flush=True)
            pip_cmd.extend(["--find-links", str(wheelhouse)])
        print("Installing missing upstream packages on Kaggle runtime (preserving preinstalled CUDA torch)...", flush=True)
        proc = subprocess.run(
            [*pip_cmd, *_EXTRA_PIP_PKGS],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            print("PIP STDERR:", proc.stderr[-2000:], flush=True)
            raise RuntimeError(f"Kaggle dependency install failed (exit {proc.returncode})")
    import torch
    import numpy
    import cv2

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "numpy": numpy.__version__,
        "opencv": cv2.__version__,
        "visible_gpu_count": str(torch.cuda.device_count()),
        "device_0": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "bf16_native": str(torch.cuda.is_bf16_supported(including_emulation=False)) if torch.cuda.is_available() else "False",
    }
    print("KAGGLE_RUNTIME:", json.dumps(info, ensure_ascii=False), flush=True)
    return info


def run_kaggle_job(
    manifest_path: str | Path | None = None,
    input_dir: str | Path | None = None,
    model_dir: str | Path = "/kaggle/input/kannimy-vision-cache/models",
    upstream_dir: str | Path = "/kaggle/input/kannimy-vision-cache/upstream/manga-image-translator",
    output_dir: str | Path = "/kaggle/working/output",
) -> dict:
    t0 = time.perf_counter()
    # Log hardware allocation BEFORE pinning cuda:0 so we record whether Kaggle allocated T4x2.
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        print("KAGGLE_ALLOCATED_GPUS:", smi.stdout.strip().replace("\n", " | "), flush=True)
    except OSError:
        pass

    # Pin single T4 device (cuda:0) even when Kaggle provisions T4x2 hardware.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    input_base = Path("/kaggle/input")
    if manifest_path is None:
        found_m = _find_file(input_base, "job_manifest.json", prefer_substr="kannimy-job")
        if found_m is None:
            raise FileNotFoundError("Could not locate job_manifest.json under /kaggle/input")
        manifest_path = found_m
    job_dir = Path(manifest_path).parent
    if input_dir is None:
        input_dir = job_dir / "pages"
        if not input_dir.is_dir():
            input_dir = job_dir

    work_code = Path("/kaggle/working/_kannimy_code")
    bundle_zip = job_dir / "kannimy_bundle.zip"
    if not bundle_zip.is_file():
        bundle_zip = _find_file(input_base, "kannimy_bundle.zip", prefer_substr="kannimy-job") or bundle_zip
    if bundle_zip.is_file():
        _unpack_zip(bundle_zip, work_code)
    else:
        # Kaggle may auto-extract zip archives inside uploaded datasets.
        found_pkg = _find_file(job_dir, "__init__.py", prefer_substr="src/kannimy") or _find_file(
            input_base, "__init__.py", prefer_substr="kannimy/src/kannimy"
        ) or _find_file(input_base, "__init__.py", prefer_substr="src/kannimy")
        if found_pkg is None:
            listing = [str(p) for p in sorted(input_base.rglob("*"))[:40]]
            raise FileNotFoundError(f"Could not locate kannimy bundle or src/kannimy under /kaggle/input: {listing}")
        work_code = found_pkg.parents[2]
    src_dir = str(work_code / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    up_p = Path(upstream_dir)
    if not (up_p / "manga_translator").is_dir():
        up_zip = _find_file(input_base, "upstream_manga_translator.zip", prefer_substr="kannimy-vision-cache")
        if up_zip is not None:
            up_p = Path("/kaggle/working/_kannimy_upstream/manga-image-translator")
            _unpack_zip(up_zip, up_p)
        else:
            found_up = _find_file(input_base, "manga_translator.py", prefer_substr="kannimy-vision-cache") or _find_file(
                input_base, "manga_translator.py"
            )
            if found_up is not None:
                up_p = found_up.parents[1]
    if up_p.is_dir() and str(up_p) not in sys.path:
        sys.path.insert(0, str(up_p))
    print(
        f"KAGGLE_PATHS: job_dir={job_dir} input_dir={input_dir} work_code={work_code} upstream={up_p}",
        flush=True,
    )

    runtime_info = _ensure_kaggle_deps()

    from kannimy.vision.pipeline_worker import WorkerJobSpec, execute_shared_vision_pipeline
    from kannimy.vision.upstream_bridge import bootstrap_checkpoints

    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    in_p = Path(input_dir)
    out_p = Path(output_dir)
    detector = payload.get("detector", "default")
    ocr = payload.get("ocr", "48px")
    inpainter = payload.get("inpainter", "lama_large")

    # Verify or bootstrap checkpoints into /tmp (outside /kaggle/working so kernels output stays small).
    m_dir = Path(model_dir)
    if not m_dir.is_dir():
        m_dir = Path("/tmp/kannimy_models")
        bootstrap_checkpoints(
            m_dir,
            detector=detector,
            ocr=ocr,
            inpainter=inpainter,
            lock_path=work_code / "configs" / "models.lock.json",
        )

    image_paths = [in_p / item["filename"] for item in payload["pages"]]
    source_hashes = {item["filename"]: item["sha256"] for item in payload["pages"]}
    prec = payload.get("precision", {})

    job = WorkerJobSpec(
        job_id=payload.get("job_id", ""),
        series_slug=payload["series_slug"],
        chapter_id=payload["chapter_id"],
        source_language=payload["source_language"],
        reading_direction=payload["reading_direction"],
        provider_name="kaggle",
        image_paths=image_paths,
        source_hashes=source_hashes,
        output_dir=out_p,
        model_dir=m_dir,
        detector=detector,
        ocr=ocr,
        inpainter=inpainter,
        mode=payload.get("mode", "one_pass"),
        detection_size=int(payload.get("detection_size", 2048)),
        inpainting_size=int(payload.get("inpainting_size", 2048)),
        requested_lama_precision="fp32",  # Hard guard: T4 MUST run LaMa in FP32
        requested_detector_precision=str(prec.get("detector", "fp16")),
        requested_ocr_precision=str(prec.get("ocr", "fp16")),
        upstream_path=up_p if up_p.is_dir() else None,
        lock_path=work_code / "configs" / "models.lock.json",
        request_fingerprint=str(payload.get("request_fingerprint", "")),
        reading_layout=str(payload.get("reading_layout", "standard")),
        series_tags=list(payload.get("series_tags") or []),
        text_threshold=float(payload["text_threshold"]) if payload.get("text_threshold") is not None else None,
        box_threshold=float(payload["box_threshold"]) if payload.get("box_threshold") is not None else None,
    )
    artifact = asyncio.run(execute_shared_vision_pipeline(job))
    out_p.mkdir(parents=True, exist_ok=True)
    out_file = out_p / "regions.json"
    if (out_file.exists() or out_file.is_symlink()) and out_file.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink artifact: {out_file}")
    if os.name == "nt" and hasattr(out_file, "is_junction") and (out_file.exists() or out_file.is_junction()) and out_file.is_junction():
        raise ValueError(f"Refusing to overwrite junction artifact: {out_file}")
    fd, tmp_name = tempfile.mkstemp(prefix=".kannimy_k_", suffix=".tmp", dir=str(out_p))
    tmp_file = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(json.dumps(artifact.model_dump(), ensure_ascii=False, indent=2).encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_file, out_file)
    except Exception:
        if tmp_file.exists():
            tmp_file.unlink(missing_ok=True)
        raise

    # Save non-secret installed package snapshot for lockfile pinning.
    try:
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True, text=True, check=False,
        )
        if freeze.returncode == 0:
            (out_p / "kaggle_pip_freeze.txt").write_text(freeze.stdout, encoding="utf-8")
    except OSError:
        pass

    print(
        json.dumps(
            {
                "kaggle_event": "run_kaggle_job_complete",
                "job_id": artifact.job_id,
                "pages": len(artifact.pages),
                "regions": len(artifact.regions),
                "precision": artifact.precision,
                "runtime": runtime_info,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return artifact.model_dump()


if __name__ == "__main__":
    run_kaggle_job()
