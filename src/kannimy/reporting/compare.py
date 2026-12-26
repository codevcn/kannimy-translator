"""3-column comparison image generator (Original | Clean | Translated) and TestReport helper."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ..rendering.font_registry import FontRegistry


def _load_label_font(font_registry: FontRegistry | None, size: int = 22) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_registry is not None:
        try:
            font, _, _ = font_registry.load_pillow_font(size, weight="bold")
            return font
        except Exception:
            pass
    return ImageFont.load_default()


def build_three_column_comparison(
    original_path: str | Path,
    clean_path: str | Path,
    translated_path: str | Path,
    *,
    out_path: str | Path | None = None,
    labels: tuple[str, str, str] = ("Original", "Clean", "Translated"),
    font_registry: FontRegistry | None = None,
    gap_px: int = 12,
    header_px: int = 44,
) -> Image.Image:
    """Stitch Original | Clean | Translated horizontally with a labeled header bar."""
    with Image.open(original_path) as im_o, Image.open(clean_path) as im_c, Image.open(translated_path) as im_t:
        orig = im_o.convert("RGB")
        clean = im_c.convert("RGB")
        trans = im_t.convert("RGB")

    # Normalize heights to original image height for crisp side-by-side alignment.
    target_h = orig.height
    cols: list[Image.Image] = []
    for im in (orig, clean, trans):
        if im.height != target_h:
            new_w = max(1, round(im.width * (target_h / im.height)))
            cols.append(im.resize((new_w, target_h), Image.Resampling.LANCZOS))
        else:
            cols.append(im)

    total_w = sum(c.width for c in cols) + gap_px * 2
    canvas = Image.new("RGB", (total_w, target_h + header_px), color=(28, 30, 36))
    draw = ImageDraw.Draw(canvas)
    font = _load_label_font(font_registry, 22)

    cur_x = 0
    for col, label in zip(cols, labels):
        draw.text((cur_x + 12, 10), label, fill=(240, 244, 248), font=font)
        canvas.paste(col, (cur_x, header_px))
        cur_x += col.width + gap_px

    if out_path is not None:
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(buf.getvalue())
    return canvas
