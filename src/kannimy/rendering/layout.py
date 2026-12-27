"""DP optimal line balancing and Vietnamese NFC layout engine (adapted from upstream layout.py, C15)."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import regex
from PIL import Image, ImageDraw, ImageFont

from ..config import load_default_render_min_font_size
from .font_registry import FontRegistry


class LayoutOverflowError(ValueError):
    """Raised when text cannot fit inside a balloon even at min_font_size (no silent clipping)."""


@dataclass(frozen=True)
class FittedLayout:
    lines: list[str]
    line_widths: list[int]
    font_size: int
    line_height: int
    total_height: int
    max_line_width: int
    box_width: int
    box_height: int


def _tokenize_grapheme_words(paragraph: str) -> list[tuple[str, str]]:
    """
    Split a paragraph into (leading_gap, word) units preserving Unicode grapheme clusters (\\X).
    Hyphenation is intentionally disabled for Vietnamese space-separated syllables.
    """
    parts: list[tuple[str, str]] = []
    word = ""
    gap = ""
    for cluster in regex.findall(r"\X", paragraph):
        if cluster.isspace():
            if word:
                parts.append((gap, word))
                word = ""
            gap = " "
            continue
        word += cluster
    if word:
        parts.append((gap, word))
    return parts


def _balanced_wrap(parts: list[tuple[str, str]], limit: int, measure: Callable[[str], int]) -> list[str]:
    """
    Dynamic programming line balancing minimizing (line_count, sum((limit - width)^2)).
    Direct adaptation of upstream rendering/layout.py _balanced() without hyphenation.
    """
    if not parts:
        return [""]
    widths = [measure(w) for _, w in parts]
    gaps = [measure(g) for g, _ in parts]
    if sum(widths) + sum(gaps) <= limit:
        return ["".join(g + w for g, w in parts)]

    costs: list[tuple[int, int]] = [(0, 0)]
    starts: list[int] = []
    for i in range(len(parts)):
        width = 0
        best: tuple[int, int] | None = None
        start = i
        for j in range(i, -1, -1):
            width += widths[j]
            if width > limit and j < i:
                break
            lines_cnt, waste = costs[j]
            overflow_pen = max(0, width - limit)
            cost = (lines_cnt + 1 + (1000 if overflow_pen else 0), waste + (limit - width) ** 2 + overflow_pen ** 2)
            if best is None or cost < best:
                best = cost
                start = j
            width += gaps[j]
        assert best is not None
        costs.append(best)
        starts.append(start)

    rows: list[str] = []
    end = len(parts)
    while end > 0:
        st = starts[end - 1]
        row = "".join(g + w for g, w in parts[st:end]).lstrip()
        rows.append(row)
        end = st
    rows.reverse()
    return rows


def wrap_text_nfc(
    text: str,
    max_width: int,
    measure: Callable[[str], int],
) -> tuple[list[str], list[int]]:
    """Normalize NFC, preserve explicit newlines, and DP-balance each paragraph (no hyphenation)."""
    nfc = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    cached_measure = lru_cache(maxsize=None)(measure)
    lines: list[str] = []
    for para in nfc.split("\n"):
        stripped = para.strip()
        if not stripped:
            lines.append("")
            continue
        parts = _tokenize_grapheme_words(stripped)
        lines.extend(_balanced_wrap(parts, max(1, max_width), cached_measure))
    widths = [cached_measure(ln) for ln in lines]
    return lines, widths


def _measure_with_pillow(font: ImageFont.FreeTypeFont, text: str) -> int:
    if not text:
        return 0
    return int(round(font.getlength(text)))


def split_text_font_runs(
    text: str,
    primary_font_id: str,
    char_font_overrides: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Split text into contiguous (segment, font_id) runs; whitespace stays with primary_font_id."""
    if not text:
        return []
    if not char_font_overrides:
        return [(text, primary_font_id)]
    runs: list[tuple[str, str]] = []
    cur_fid = ""
    buf: list[str] = []
    for ch in text:
        target_fid = primary_font_id if ch.isspace() else char_font_overrides.get(ch, primary_font_id)
        if buf and target_fid != cur_fid:
            runs.append(("".join(buf), cur_fid))
            buf = [ch]
            cur_fid = target_fid
        else:
            cur_fid = target_fid
            buf.append(ch)
    if buf:
        runs.append(("".join(buf), cur_fid))
    return runs


def load_fonts_for_overrides(
    font_registry: FontRegistry,
    size: int,
    primary_font_id: str,
    char_font_overrides: dict[str, str] | None = None,
    *,
    weight: str = "regular",
    verify_sha256: bool = True,
    primary_font: ImageFont.FreeTypeFont | None = None,
) -> dict[str, ImageFont.FreeTypeFont]:
    """Load primary font plus any fallback font(s) referenced in `char_font_overrides` at `size`."""
    if primary_font is None:
        primary_font, _, _ = font_registry.load_pillow_font(
            size, font_id=primary_font_id, weight=weight, verify_sha256=verify_sha256
        )
    loaded: dict[str, ImageFont.FreeTypeFont] = {primary_font_id: primary_font}
    if not char_font_overrides:
        return loaded
    for fb_id in dict.fromkeys(char_font_overrides.values()):
        if fb_id not in loaded:
            fb_font, _, _ = font_registry.load_pillow_font(
                size, font_id=fb_id, weight=weight, verify_sha256=verify_sha256
            )
            loaded[fb_id] = fb_font
    return loaded


def measure_text_runs(
    text: str,
    primary_font_id: str,
    fonts_by_id: dict[str, ImageFont.FreeTypeFont],
    char_font_overrides: dict[str, str] | None = None,
) -> int:
    """Measure pixel advance width across contiguous font runs (exact float sum before rounding)."""
    if not text:
        return 0
    if not char_font_overrides:
        return _measure_with_pillow(fonts_by_id[primary_font_id], text)
    total = 0.0
    for seg, fid in split_text_font_runs(text, primary_font_id, char_font_overrides):
        total += fonts_by_id[fid].getlength(seg)
    return int(round(total))


def bbox_text_runs(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    primary_font_id: str,
    fonts_by_id: dict[str, ImageFont.FreeTypeFont],
    char_font_overrides: dict[str, str] | None = None,
    *,
    stroke_width: int = 0,
) -> tuple[int, int, int, int] | None:
    """Compute union bounding box across baseline-aligned font runs."""
    if not text:
        return None
    primary_font = fonts_by_id[primary_font_id]
    if not char_font_overrides:
        return draw.textbbox(xy, text, font=primary_font, stroke_width=stroke_width)
    p_ascent, _ = primary_font.getmetrics()
    pen_x = float(xy[0])
    base_y = xy[1]
    union_box: tuple[int, int, int, int] | None = None
    for seg, fid in split_text_font_runs(text, primary_font_id, char_font_overrides):
        r_font = fonts_by_id[fid]
        r_ascent, _ = r_font.getmetrics()
        run_y = base_y + (p_ascent - r_ascent)
        bx0, by0, bx1, by1 = draw.textbbox(
            (int(round(pen_x)), run_y), seg, font=r_font, stroke_width=stroke_width
        )
        union_box = (
            (bx0, by0, bx1, by1)
            if union_box is None
            else (
                min(union_box[0], bx0),
                min(union_box[1], by0),
                max(union_box[2], bx1),
                max(union_box[3], by1),
            )
        )
        pen_x += r_font.getlength(seg)
    return union_box


def draw_text_runs(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    primary_font_id: str,
    fonts_by_id: dict[str, ImageFont.FreeTypeFont],
    char_font_overrides: dict[str, str] | None = None,
    *,
    fill: tuple[int, int, int, int],
    stroke_width: int = 0,
    stroke_fill: tuple[int, int, int, int] | None = None,
) -> None:
    """
    Draw text across baseline-aligned font runs at the same font size.
    Single-run text keeps the exact legacy draw.text call; multi-run text with stroke
    renders all strokes first (pass 1) then all fills (pass 2) so neighboring strokes
    never clip adjacent glyph fills.
    """
    if not text:
        return
    primary_font = fonts_by_id[primary_font_id]
    if not char_font_overrides:
        draw.text(
            xy,
            text,
            font=primary_font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )
        return
    p_ascent, _ = primary_font.getmetrics()
    pen_x = float(xy[0])
    base_y = xy[1]
    placed: list[tuple[str, ImageFont.FreeTypeFont, int, int]] = []
    for seg, fid in split_text_font_runs(text, primary_font_id, char_font_overrides):
        r_font = fonts_by_id[fid]
        r_ascent, _ = r_font.getmetrics()
        placed.append((seg, r_font, int(round(pen_x)), base_y + (p_ascent - r_ascent)))
        pen_x += r_font.getlength(seg)
    if stroke_fill is not None and stroke_width > 0:
        for seg, r_font, rx, ry in placed:
            draw.text(
                (rx, ry),
                seg,
                font=r_font,
                fill=stroke_fill,
                stroke_width=stroke_width,
                stroke_fill=stroke_fill,
            )
    for seg, r_font, rx, ry in placed:
        draw.text((rx, ry), seg, font=r_font, fill=fill, stroke_width=0)


def fit_text_to_box(
    text: str,
    box_width: int,
    box_height: int,
    font_registry: FontRegistry,
    *,
    font_id: str | None = None,
    weight: str = "regular",
    preferred_size: int | None = None,
    min_font_size: int | None = None,
    max_font_size: int = 64,
    line_spacing_ratio: float = 1.18,
    padding_px: int = 4,
    stroke_width: int = 0,
    overflow_policy: str = "error",
    char_font_overrides: dict[str, str] | None = None,
    verify_sha256: bool = True,
) -> tuple[FittedLayout, ImageFont.FreeTypeFont]:
    """
    Search downward from preferred/max font size to min_font_size using the EXACT Pillow font
    (plus any baseline-aligned fallback fonts in `char_font_overrides`) that will render the text.
    Raises LayoutOverflowError if text still overflows at min_font_size.
    """
    if min_font_size is None:
        min_font_size = load_default_render_min_font_size()
    if isinstance(min_font_size, bool) or not isinstance(min_font_size, int) or min_font_size < 1:
        raise ValueError(f"Invalid min_font_size: {min_font_size!r} (expected positive integer).")
    nfc_text = unicodedata.normalize("NFC", text).strip()
    if not nfc_text:
        font, _, _ = font_registry.load_pillow_font(
            min_font_size, font_id=font_id, weight=weight, verify_sha256=verify_sha256
        )
        return (
            FittedLayout([], [], min_font_size, min_font_size, 0, 0, box_width, box_height),
            font,
        )

    primary_id = font_registry.get(font_id).font_id
    avail_w = max(1, box_width - 2 * (padding_px + stroke_width))
    avail_h = max(1, box_height - 2 * (padding_px + stroke_width))
    start_size = min(max_font_size, max(min_font_size, preferred_size or max_font_size))

    last_layout: FittedLayout | None = None
    last_font: ImageFont.FreeTypeFont | None = None

    for size in range(start_size, min_font_size - 1, -1):
        font, _, _ = font_registry.load_pillow_font(
            size, font_id=primary_id, weight=weight, verify_sha256=verify_sha256
        )
        fonts_by_id = load_fonts_for_overrides(
            font_registry,
            size,
            primary_id,
            char_font_overrides,
            weight=weight,
            verify_sha256=verify_sha256,
            primary_font=font,
        )
        lines, widths = wrap_text_nfc(
            nfc_text,
            avail_w,
            lambda s, pid=primary_id, fbs=fonts_by_id, ov=char_font_overrides: measure_text_runs(
                s, pid, fbs, ov
            ),
        )
        line_h = max(size, int(round(size * line_spacing_ratio)))
        # Measure actual ascender/descender height headroom so Vietnamese stacked diacritics never clip.
        ascent = max(f.getmetrics()[0] for f in fonts_by_id.values())
        descent = max(f.getmetrics()[1] for f in fonts_by_id.values())
        first_line_h = max(line_h, ascent + descent)
        total_h = first_line_h if len(lines) == 1 else first_line_h + (len(lines) - 1) * line_h
        max_w = max(widths) if widths else 0

        layout = FittedLayout(
            lines=lines,
            line_widths=widths,
            font_size=size,
            line_height=line_h,
            total_height=total_h,
            max_line_width=max_w,
            box_width=box_width,
            box_height=box_height,
        )
        last_layout = layout
        last_font = font

        if max_w <= avail_w and total_h <= avail_h:
            return layout, font

    assert last_layout is not None and last_font is not None
    if overflow_policy == "error":
        raise LayoutOverflowError(
            f"Text overflow even at min_font_size={min_font_size}px: "
            f"needed {last_layout.max_line_width}x{last_layout.total_height}px inside "
            f"available {avail_w}x{avail_h}px for text={nfc_text!r}."
        )
    return last_layout, last_font


def render_compact_ink_aware_layer(
    text: str,
    box_width: int,
    box_height: int,
    font_registry: FontRegistry,
    *,
    font_id: str | None = None,
    weight: str = "regular",
    preferred_size: int | None = None,
    min_font_size: int | None = None,
    max_font_size: int = 64,
    line_spacing_ratio: float = 1.18,
    padding_px: int = 4,
    stroke_width: int = 0,
    fg_rgb: tuple[int, int, int] = (15, 15, 15),
    stroke_rgb: tuple[int, int, int] | None = None,
    alignment: str = "center",
    char_font_overrides: dict[str, str] | None = None,
    verify_sha256: bool = True,
) -> tuple[Image.Image, FittedLayout, ImageFont.FreeTypeFont, int] | None:
    """
    TR-07 A1 fallback (invoked ONLY after standard fit_text_to_box() fails at min_font_size).
    Keeps min_font_size unchanged, measures actual rendered RGBA alpha>0 pixel bounds
    (preserving full Vietnamese stacked diacritics, stroke_width, and baseline-aligned borrowed punct),
    allows eff_pad=0 on small straight boxes (10 <= box_height <= 16), and for multiline tries tighter
    gaps down to at least 1px clear gap between consecutive lines' inked bounds.
    Returns (tight_fitted_rgba_layer, layout, font, used_padding) or None if still impossible.
    """
    if min_font_size is None:
        min_font_size = load_default_render_min_font_size()
    nfc_text = unicodedata.normalize("NFC", text).strip()
    if not nfc_text or box_width < 4 or box_height < 10:
        return None

    primary_id = font_registry.get(font_id).font_id
    start_size = min(max_font_size, max(min_font_size, preferred_size or min_font_size))
    pad_candidates = [padding_px]
    if 10 <= box_height <= 16 and 0 not in pad_candidates:
        pad_candidates.append(0)
    elif padding_px > 1 and 1 not in pad_candidates:
        pad_candidates.append(1)

    fill_rgba = (fg_rgb[0], fg_rgb[1], fg_rgb[2], 255)
    stroke_rgba = (stroke_rgb[0], stroke_rgb[1], stroke_rgb[2], 255) if (stroke_rgb and stroke_width) else None

    for eff_pad in pad_candidates:
        avail_w = box_width - 2 * (eff_pad + stroke_width)
        avail_h = box_height - 2 * (eff_pad + stroke_width)
        if avail_w < 4 or avail_h < 8:
            continue
        for size in range(start_size, min_font_size - 1, -1):
            font, _, _ = font_registry.load_pillow_font(
                size, font_id=primary_id, weight=weight, verify_sha256=verify_sha256
            )
            fonts_by_id = load_fonts_for_overrides(
                font_registry,
                size,
                primary_id,
                char_font_overrides,
                weight=weight,
                verify_sha256=verify_sha256,
                primary_font=font,
            )
            lines, widths = wrap_text_nfc(
                nfc_text,
                avail_w,
                lambda s, pid=primary_id, fbs=fonts_by_id, ov=char_font_overrides: measure_text_runs(
                    s, pid, fbs, ov
                ),
            )
            if not lines or max(widths or [0]) > avail_w + 2 * stroke_width:
                continue

            p_ascent = font.getmetrics()[0]
            max_ascent = max(f.getmetrics()[0] for f in fonts_by_id.values())
            y_origin = max(10, max(0, max_ascent - p_ascent) + 4) + stroke_width
            # Render each line independently on a scratch canvas to capture EXACT ink pixels (alpha > 0)
            scratch_w = max(box_width + 20, max(widths or [0]) + 4 * stroke_width + 20)
            scratch_h = max(box_height + 20, size * 4 + 4 * stroke_width + y_origin + 10)
            line_crops: list[tuple[Image.Image, int, int]] = []
            valid = True
            for ln in lines:
                if not ln:
                    line_crops.append((Image.new("RGBA", (1, 1), (0, 0, 0, 0)), 0, 0))
                    continue
                tmp = Image.new("RGBA", (scratch_w, scratch_h), (0, 0, 0, 0))
                td = ImageDraw.Draw(tmp)
                draw_text_runs(
                    td,
                    (10 + stroke_width, y_origin),
                    ln,
                    primary_id,
                    fonts_by_id,
                    char_font_overrides,
                    fill=fill_rgba,
                    stroke_width=stroke_width,
                    stroke_fill=stroke_rgba,
                )
                alpha_bbox = tmp.getchannel("A").getbbox()
                if alpha_bbox is None:
                    valid = False
                    break
                crop = tmp.crop(alpha_bbox)
                line_crops.append((crop, crop.size[0], crop.size[1]))
            if not valid:
                continue

            base_gap = max(1, int(round(size * (line_spacing_ratio - 1.0))))
            gap_candidates = list(dict.fromkeys([base_gap, max(1, base_gap - 1), 1])) if len(line_crops) > 1 else [0]
            for gap in gap_candidates:
                total_ink_h = sum(lh for _, _, lh in line_crops) + max(0, len(line_crops) - 1) * gap
                max_ink_w = max((lw for _, lw, _ in line_crops), default=0)
                if max_ink_w > box_width - 2 * eff_pad or total_ink_h > box_height - 2 * eff_pad:
                    continue

                layer = Image.new("RGBA", (box_width, box_height), (0, 0, 0, 0))
                cur_y = (box_height - total_ink_h) // 2
                for crop, lw, lh in line_crops:
                    if alignment == "left":
                        cur_x = eff_pad
                    elif alignment == "right":
                        cur_x = box_width - eff_pad - lw
                    else:
                        cur_x = (box_width - lw) // 2
                    layer.alpha_composite(crop, dest=(cur_x, cur_y))
                    cur_y += lh + gap

                final_bbox = layer.getchannel("A").getbbox()
                if final_bbox is None:
                    continue
                gx0, gy0, gx1, gy1 = final_bbox
                if gx0 < 0 or gy0 < 0 or gx1 > box_width or gy1 > box_height:
                    continue

                layout = FittedLayout(
                    lines=lines,
                    line_widths=widths,
                    font_size=size,
                    line_height=max(1, (total_ink_h + max(0, len(line_crops) - 1)) // max(1, len(line_crops))),
                    total_height=total_ink_h,
                    max_line_width=max_ink_w,
                    box_width=box_width,
                    box_height=box_height,
                )
                return layer, layout, font, eff_pad
    return None
