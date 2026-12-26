"""DP optimal line balancing and Vietnamese NFC layout engine (adapted from upstream layout.py, C15)."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import regex
from PIL import ImageFont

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
) -> tuple[FittedLayout, ImageFont.FreeTypeFont]:
    """
    Search downward from preferred/max font size to min_font_size using the EXACT Pillow font
    that will render the text. Raises LayoutOverflowError if text still overflows at min_font_size.
    """
    if min_font_size is None:
        min_font_size = load_default_render_min_font_size()
    if isinstance(min_font_size, bool) or not isinstance(min_font_size, int) or min_font_size < 1:
        raise ValueError(f"Invalid min_font_size: {min_font_size!r} (expected positive integer).")
    nfc_text = unicodedata.normalize("NFC", text).strip()
    if not nfc_text:
        font, _, _ = font_registry.load_pillow_font(min_font_size, font_id=font_id, weight=weight)
        return (
            FittedLayout([], [], min_font_size, min_font_size, 0, 0, box_width, box_height),
            font,
        )

    avail_w = max(1, box_width - 2 * (padding_px + stroke_width))
    avail_h = max(1, box_height - 2 * (padding_px + stroke_width))
    start_size = min(max_font_size, max(min_font_size, preferred_size or max_font_size))

    last_layout: FittedLayout | None = None
    last_font: ImageFont.FreeTypeFont | None = None

    for size in range(start_size, min_font_size - 1, -1):
        font, _, _ = font_registry.load_pillow_font(size, font_id=font_id, weight=weight)
        lines, widths = wrap_text_nfc(nfc_text, avail_w, lambda s, f=font: _measure_with_pillow(f, s))
        line_h = max(size, int(round(size * line_spacing_ratio)))
        # Measure actual ascender/descender height headroom so Vietnamese stacked diacritics never clip.
        ascent, descent = font.getmetrics()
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
