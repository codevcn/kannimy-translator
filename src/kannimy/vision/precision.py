"""GPU capability detection and safe precision policy (C8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Precision = Literal["fp32", "fp16", "bf16"]


@dataclass(frozen=True)
class GpuCapability:
    device_name: str
    cuda_available: bool
    compute_capability: tuple[int, int] | None
    native_bf16_supported: bool
    vram_gb: float | None = None
    notes: str = ""


@dataclass(frozen=True)
class ResolvedPrecision:
    lama: Precision
    detector: Precision
    ocr: Precision
    fallback: Precision = "fp32"
    reason: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "lama": self.lama,
            "detector": self.detector,
            "ocr": self.ocr,
            "fallback": self.fallback,
            "reason": self.reason,
        }


def detect_gpu_capability(torch_module: Any | None = None) -> GpuCapability:
    """
    Detect actual GPU capability without relying on emulated BF16.
    Passes including_emulation=False to torch.cuda.is_bf16_supported when supported,
    and additionally enforces compute capability >= (8, 0) for native CUDA BF16.
    """
    if torch_module is None:
        return GpuCapability(
            device_name="cpu",
            cuda_available=False,
            compute_capability=None,
            native_bf16_supported=False,
            vram_gb=None,
            notes="no-torch-runtime",
        )

    if not getattr(torch_module, "cuda", None) or not torch_module.cuda.is_available():
        return GpuCapability(
            device_name="cpu",
            cuda_available=False,
            compute_capability=None,
            native_bf16_supported=False,
            vram_gb=None,
            notes="cuda-unavailable",
        )

    props = torch_module.cuda.get_device_properties(0)
    cc = (int(props.major), int(props.minor))
    device_name = str(getattr(props, "name", "cuda:0"))
    total_mem = float(getattr(props, "total_memory", 0)) / (1024 ** 3) if getattr(props, "total_memory", 0) else None

    bf16_flag = False
    is_bf16_fn = getattr(torch_module.cuda, "is_bf16_supported", None)
    if callable(is_bf16_fn):
        try:
            bf16_flag = bool(is_bf16_fn(including_emulation=False))
        except TypeError:
            # Older PyTorch lacks including_emulation kwarg: require hardware SM >= 8.0 as well.
            bf16_flag = bool(is_bf16_fn()) and cc >= (8, 0)

    # Extra guard: Turing (T4, SM 7.5) and older NEVER have native BF16.
    native_bf16 = bool(bf16_flag and cc >= (8, 0))
    return GpuCapability(
        device_name=device_name,
        cuda_available=True,
        compute_capability=cc,
        native_bf16_supported=native_bf16,
        vram_gb=round(total_mem, 2) if total_mem is not None else None,
        notes=f"sm_{cc[0]}{cc[1]}",
    )


def resolve_vision_precision(
    capability: GpuCapability,
    *,
    requested_lama: Precision = "bf16",
    requested_detector: Precision = "fp16",
    requested_ocr: Precision = "fp16",
    detector_fp16_verified: bool = False,
    ocr_fp16_verified: bool = False,
) -> ResolvedPrecision:
    """
    Resolve actual per-model precision honoring upstream's LaMa behavior.

    CRITICAL UPSTREAM FACT (inpainting_lama_mpe.py L96-101):
    Passing 'fp16' to upstream LaMa forcibly switches autocast to 'bf16'.
    Therefore on GPUs without native BF16 (e.g. Kaggle T4 SM 7.5) or on CPU,
    LaMa MUST resolve to 'fp32' — NEVER 'bf16' and NEVER 'fp16'.
    """
    notes: list[str] = []

    if not capability.cuda_available:
        return ResolvedPrecision(
            lama="fp32",
            detector="fp32",
            ocr="fp32",
            reason="cpu-safe-fp32",
        )

    # LaMa precision rule
    if requested_lama == "bf16" and capability.native_bf16_supported:
        lama_prec: Precision = "bf16"
        notes.append("lama=bf16(native)")
    elif requested_lama == "fp16":
        if capability.native_bf16_supported:
            lama_prec = "bf16"
            notes.append("lama=fp16->bf16(upstream-lama-rule)")
        else:
            lama_prec = "fp32"
            notes.append("lama=fp16->fp32(t4-no-native-bf16)")
    elif requested_lama == "bf16" and not capability.native_bf16_supported:
        lama_prec = "fp32"
        notes.append("lama=bf16->fp32(no-native-bf16)")
    else:
        lama_prec = "fp32"
        notes.append("lama=fp32")

    # Detector & OCR default safely to fp32 unless fp16 has been verified for this runtime.
    if requested_detector == "fp16" and detector_fp16_verified:
        det_prec: Precision = "fp16"
        notes.append("detector=fp16(verified)")
    elif requested_detector == "bf16" and capability.native_bf16_supported:
        det_prec = "bf16"
        notes.append("detector=bf16(native)")
    else:
        det_prec = "fp32"
        notes.append("detector=fp32")

    if requested_ocr == "fp16" and ocr_fp16_verified:
        ocr_prec: Precision = "fp16"
        notes.append("ocr=fp16(verified)")
    elif requested_ocr == "bf16" and capability.native_bf16_supported:
        ocr_prec = "bf16"
        notes.append("ocr=bf16(native)")
    else:
        ocr_prec = "fp32"
        notes.append("ocr=fp32")

    return ResolvedPrecision(
        lama=lama_prec,
        detector=det_prec,
        ocr=ocr_prec,
        fallback="fp32",
        reason=";".join(notes),
    )
