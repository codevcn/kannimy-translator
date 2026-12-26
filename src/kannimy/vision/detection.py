"""Detection wrapper delegating to pinned upstream detectors."""

from __future__ import annotations

from typing import Any

import numpy as np

from .upstream_bridge import add_upstream_to_syspath


async def run_detection(
    image_rgb: np.ndarray,
    config: Any,
    *,
    device: str = "cuda",
    upstream_path: str | None = None,
    verbose: bool = False,
) -> tuple[list[Any], np.ndarray | None, np.ndarray | None]:
    """Run upstream text detector (default or ctd) on a single RGB page."""
    add_upstream_to_syspath(upstream_path)
    from manga_translator.detection import dispatch as dispatch_detection

    return await dispatch_detection(
        config.detector.detector,
        image_rgb,
        config.detector.detection_size,
        config.detector.text_threshold,
        config.detector.box_threshold,
        config.detector.unclip_ratio,
        config.detector.det_invert,
        config.detector.det_gamma_correct,
        config.detector.det_rotate,
        config.detector.det_auto_rotate,
        device,
        verbose,
    )
