"""Clean bridge to pinned zyddnys/manga-image-translator checkpoints and models (C5, T1-B03, T1-B08)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import UPSTREAM_COMMIT
from ..resources import resolve_resource_path

ALLOWED_DETECTORS = frozenset({"default", "ctd"})
ALLOWED_OCRS = frozenset({"48px"})
ALLOWED_INPAINTERS = frozenset({"lama_large"})

CHECKPOINT_SUBDIRS = {
    "detect_default": "detection",
    "detect_ctd_cuda": "detection",
    "detect_ctd_onnx": "detection",
    "ocr_48px_model": "ocr",
    "ocr_48px_dict": "ocr",
    "inpaint_lama_large": "inpainting",
}


class CheckpointIntegrityError(ValueError):
    """Raised when a model ID is disallowed, missing, or fails SHA-256 verification."""


@dataclass(frozen=True)
class CheckpointSpec:
    key: str
    role: str
    upstream_key: str
    filename: str
    url: str
    sha256: str


def validate_vision_model_selection(detector: str, ocr: str, inpainter: str) -> list[str]:
    """Validate strict model allowlist and return required checkpoint keys (T1-B03)."""
    if detector not in ALLOWED_DETECTORS:
        raise CheckpointIntegrityError(
            f"Unsupported detector {detector!r}. Allowed v1: {sorted(ALLOWED_DETECTORS)}"
        )
    if ocr not in ALLOWED_OCRS:
        raise CheckpointIntegrityError(
            f"Unsupported OCR model {ocr!r}. Allowed v1: {sorted(ALLOWED_OCRS)}"
        )
    if inpainter not in ALLOWED_INPAINTERS:
        raise CheckpointIntegrityError(
            f"Unsupported inpainter {inpainter!r}. Allowed v1: {sorted(ALLOWED_INPAINTERS)}"
        )
    keys = [
        "detect_default" if detector == "default" else "detect_ctd_cuda",
        "ocr_48px_model",
        "ocr_48px_dict",
        "inpaint_lama_large",
    ]
    return keys


def load_models_lock(lock_path: str | Path | None = None) -> dict[str, CheckpointSpec]:
    path = Path(lock_path) if lock_path else resolve_resource_path("configs", "models.lock.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("upstream_commit") != UPSTREAM_COMMIT:
        raise CheckpointIntegrityError(
            f"models.lock.json upstream_commit ({raw.get('upstream_commit')}) != pinned {UPSTREAM_COMMIT}."
        )
    specs: dict[str, CheckpointSpec] = {}
    for key, info in raw.get("checkpoints", {}).items():
        specs[key] = CheckpointSpec(
            key=key,
            role=str(info["role"]),
            upstream_key=str(info["upstream_key"]),
            filename=str(info["filename"]),
            url=str(info["url"]),
            sha256=str(info["sha256"]).lower(),
        )
    return specs


def verify_checkpoint_file(path: str | Path, expected_sha256: str) -> str:
    """Verify exact SHA-256 of a checkpoint file BEFORE loading it into PyTorch."""
    p = Path(path)
    if not p.is_file():
        raise CheckpointIntegrityError(f"Checkpoint file missing: {p}")
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    if actual != expected_sha256.lower():
        raise CheckpointIntegrityError(
            f"Checkpoint SHA-256 mismatch for {p.name}: expected {expected_sha256}, got {actual}."
        )
    return actual


def verify_required_checkpoints(
    model_dir: str | Path,
    *,
    detector: str = "default",
    ocr: str = "48px",
    inpainter: str = "lama_large",
    lock_path: str | Path | None = None,
) -> dict[str, str]:
    """Validate model allowlist and verify SHA-256 of every required checkpoint before load."""
    required_keys = validate_vision_model_selection(detector, ocr, inpainter)
    specs = load_models_lock(lock_path)
    mdir = Path(model_dir)

    verified: dict[str, str] = {}
    for key in required_keys:
        if key not in specs:
            raise CheckpointIntegrityError(f"Checkpoint key '{key}' missing from models.lock.json.")
        spec = specs[key]
        candidates = [
            mdir / CHECKPOINT_SUBDIRS.get(key, "") / spec.filename,
            mdir / spec.filename,
        ]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise CheckpointIntegrityError(
                f"Required checkpoint '{spec.filename}' ({key}) not found under {mdir}."
            )
        verified[key] = verify_checkpoint_file(found, spec.sha256)
    return verified


def bootstrap_checkpoints(
    model_dir: str | Path,
    *,
    detector: str = "default",
    ocr: str = "48px",
    inpainter: str = "lama_large",
    lock_path: str | Path | None = None,
    downloader: Any | None = None,
) -> dict[str, Path]:
    """
    Download missing checkpoints into upstream layout under model_dir:
    download to temp file -> verify exact SHA-256 -> atomic os.replace() (T1-B08).
    """
    required_keys = validate_vision_model_selection(detector, ocr, inpainter)
    specs = load_models_lock(lock_path)
    mdir = Path(model_dir)
    installed: dict[str, Path] = {}

    for key in required_keys:
        spec = specs[key]
        dest = mdir / CHECKPOINT_SUBDIRS[key] / spec.filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file():
            verify_checkpoint_file(dest, spec.sha256)
            installed[key] = dest
            continue

        fd, tmp_name = tempfile.mkstemp(prefix=f".{spec.filename}.", suffix=".tmp", dir=str(dest.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            if downloader is not None:
                downloader(spec.url, tmp_path)
            else:
                req = urllib.request.Request(spec.url, headers={"User-Agent": "kannimy-vision/0.1"})
                with urllib.request.urlopen(req, timeout=300) as resp, tmp_path.open("wb") as out_fh:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                    out_fh.flush()
                    os.fsync(out_fh.fileno())
            verify_checkpoint_file(tmp_path, spec.sha256)
            os.replace(tmp_path, dest)
            installed[key] = dest
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return installed


def add_upstream_to_syspath(upstream_path: str | Path | None = None) -> Path:
    """Expose upstream/manga-image-translator without modifying upstream files."""
    up_dir = Path(upstream_path) if upstream_path else find_project_root() / "upstream" / "manga-image-translator"
    resolved = up_dir.resolve()
    if not (resolved / "manga_translator").is_dir():
        raise FileNotFoundError(f"Upstream manga_translator package not found at: {resolved}")
    s_path = str(resolved)
    if s_path not in sys.path:
        sys.path.insert(0, s_path)
    return resolved


def build_upstream_vision_config(
    *,
    detector: str = "default",
    ocr: str = "48px",
    inpainter: str = "lama_large",
    detection_size: int = 2048,
    inpainting_size: int = 2048,
    inpainting_precision: str = "bf16",
    text_threshold: float = 0.5,
    box_threshold: float = 0.7,
    unclip_ratio: float | None = None,
    mask_dilation_offset: int = 20,
    kernel_size: int = 3,
    rtl: bool = True,
    upstream_path: str | Path | None = None,
) -> Any:
    """
    Build an upstream manga_translator.config.Config tuned for decoupled GPU vision pass.
    Explicitly validates model allowlist and blocks passing 'fp16' to upstream LaMa.
    """
    validate_vision_model_selection(detector, ocr, inpainter)
    if inpainting_precision == "fp16" and inpainter in ("lama_large", "lama_mpe"):
        raise ValueError(
            "Refusing to pass 'fp16' to upstream LaMa (upstream silently coerces fp16 -> bf16, "
            "breaking T4). Pass 'bf16' (native BF16 GPUs) or 'fp32'."
        )

    add_upstream_to_syspath(upstream_path)
    from manga_translator.config import (
        Config,
        Detector,
        DetectorConfig,
        Inpainter,
        InpainterConfig,
        InpaintPrecision,
        Ocr,
        OcrConfig,
        RenderConfig,
        Translator,
        TranslatorConfig,
    )

    det_enum = Detector(detector)
    det_kwargs: dict[str, Any] = {
        "detector": det_enum,
        "detection_size": detection_size,
        "text_threshold": text_threshold,
        "box_threshold": box_threshold,
    }
    if unclip_ratio is not None:
        det_kwargs["unclip_ratio"] = unclip_ratio
    elif det_enum == Detector.default:
        det_kwargs["unclip_ratio"] = 2.3

    return Config(
        detector=DetectorConfig(**det_kwargs),
        ocr=OcrConfig(ocr=Ocr(ocr)),
        inpainter=InpainterConfig(
            inpainter=Inpainter(inpainter),
            inpainting_size=inpainting_size,
            inpainting_precision=InpaintPrecision(inpainting_precision),
        ),
        translator=TranslatorConfig(
            translator=Translator.none,
            target_lang="VIN",
            no_text_lang_skip=True,
        ),
        render=RenderConfig(rtl=rtl, no_hyphenation=True),
        mask_dilation_offset=mask_dilation_offset,
        kernel_size=kernel_size,
    )
