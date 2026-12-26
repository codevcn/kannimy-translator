"""Swappable font registry with real fallback chain and pure-Python TTF cmap + Pillow verifier (C14, T1-B07)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import find_project_root

_VI_LOWER = (
    "aàáảãạăằắẳẵặâầấẩẫậ"
    "eèéẻẽẹêềếểễệ"
    "iìíỉĩị"
    "oòóỏõọôồốổỗộơờớởỡợ"
    "uùúủũụưừứửữự"
    "yỳýỷỹỵ"
    "đ"
)
_VI_UPPER = _VI_LOWER.upper()
_ASCII_BASE = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!?;:'\"()-+=/% "
_COMIC_PUNCT = "…—–“”‘’"
VIETNAMESE_NFC_CHARSET: tuple[str, ...] = tuple(
    dict.fromkeys(unicodedata.normalize("NFC", _VI_LOWER + _VI_UPPER + _ASCII_BASE + _COMIC_PUNCT))
)


class FontRegistryError(ValueError):
    """Raised when a requested font is missing, corrupted, or lacks required glyphs."""


@dataclass(frozen=True)
class FontEntry:
    font_id: str
    family: str
    license: str
    weights: dict[str, Path]
    sha256: dict[str, str] = field(default_factory=dict)
    fallback_ids: tuple[str, ...] = ()
    license_path: Path | None = None

    def resolve_path(self, weight: str = "regular") -> Path:
        w_key = weight.lower().strip()
        if w_key in self.weights:
            return self.weights[w_key]
        if "regular" in self.weights:
            return self.weights["regular"]
        return next(iter(self.weights.values()))


@dataclass(frozen=True)
class FontCoverageReport:
    font_path: str
    total_chars: int
    cmap_covered: int
    render_covered: int
    missing_cmap: list[str]
    missing_render: list[str]
    coverage_ratio: float
    passed: bool


def parse_ttf_cmap_codepoints(font_path: str | Path) -> set[int]:
    """Pure-Python TrueType/OpenType 'cmap' table parser (formats 4 and 12)."""
    data = Path(font_path).read_bytes()
    if len(data) < 12:
        raise FontRegistryError(f"Invalid TTF/OTF file (too short): {font_path}")

    _, num_tables = struct.unpack_from(">IH", data, 0)
    cmap_offset = None
    for i in range(num_tables):
        off = 12 + i * 16
        if off + 16 > len(data):
            break
        if data[off : off + 4] == b"cmap":
            _, cmap_offset, _ = struct.unpack_from(">III", data, off + 4)
            break
    if cmap_offset is None:
        raise FontRegistryError(f"No 'cmap' table found in font: {font_path}")

    _, num_subtables = struct.unpack_from(">HH", data, cmap_offset)
    codepoints: set[int] = set()
    for i in range(num_subtables):
        sub_rec = cmap_offset + 4 + i * 8
        platform_id, encoding_id, rel_offset = struct.unpack_from(">HHI", data, sub_rec)
        if not (platform_id == 0 or (platform_id == 3 and encoding_id in (1, 10))):
            continue
        sub_off = cmap_offset + rel_offset
        if sub_off + 4 > len(data):
            continue
        fmt = struct.unpack_from(">H", data, sub_off)[0]

        if fmt == 4:
            _, _, seg_count_x2 = struct.unpack_from(">HHH", data, sub_off + 2)
            seg_count = seg_count_x2 // 2
            end_codes_off = sub_off + 14
            start_codes_off = end_codes_off + seg_count_x2 + 2
            id_delta_off = start_codes_off + seg_count_x2
            id_range_off = id_delta_off + seg_count_x2
            for seg in range(seg_count):
                end_code = struct.unpack_from(">H", data, end_codes_off + seg * 2)[0]
                start_code = struct.unpack_from(">H", data, start_codes_off + seg * 2)[0]
                if start_code == 0xFFFF and end_code == 0xFFFF:
                    continue
                id_delta = struct.unpack_from(">h", data, id_delta_off + seg * 2)[0]
                range_val = struct.unpack_from(">H", data, id_range_off + seg * 2)[0]
                for cp in range(start_code, end_code + 1):
                    if range_val == 0:
                        gid = (cp + id_delta) & 0xFFFF
                    else:
                        ptr = id_range_off + seg * 2 + range_val + (cp - start_code) * 2
                        if ptr + 2 > len(data):
                            gid = 0
                        else:
                            gid = struct.unpack_from(">H", data, ptr)[0]
                            if gid != 0:
                                gid = (gid + id_delta) & 0xFFFF
                    if gid != 0:
                        codepoints.add(cp)
        elif fmt == 12:
            num_groups = struct.unpack_from(">I", data, sub_off + 12)[0]
            grp_off = sub_off + 16
            for g in range(num_groups):
                start_c, end_c, start_gid = struct.unpack_from(">III", data, grp_off + g * 12)
                if start_gid == 0 and start_c == end_c:
                    continue
                for cp in range(start_c, min(end_c, 0x10FFFF) + 1):
                    if (start_gid + (cp - start_c)) != 0:
                        codepoints.add(cp)
    return codepoints


def _render_glyph_bitmap(font: ImageFont.FreeTypeFont, ch: str, canvas_size: int = 64) -> np.ndarray:
    img = Image.new("L", (canvas_size, canvas_size), color=0)
    draw = ImageDraw.Draw(img)
    draw.text((8, 8), ch, fill=255, font=font)
    return np.asarray(img, dtype=np.uint8)


def verify_font_vietnamese_coverage(font_path: str | Path, *, font_size: int = 28) -> FontCoverageReport:
    p = Path(font_path)
    if not p.is_file():
        raise FontRegistryError(f"Font file not found: {p}")

    cmap_cps = parse_ttf_cmap_codepoints(p)
    font = ImageFont.truetype(io.BytesIO(p.read_bytes()), size=font_size)
    tofu_bmp = _render_glyph_bitmap(font, "\uFFFF")

    missing_cmap: list[str] = []
    missing_render: list[str] = []
    total = 0
    for ch in VIETNAMESE_NFC_CHARSET:
        if ch == " ":
            continue
        total += 1
        if ord(ch) not in cmap_cps:
            missing_cmap.append(ch)
        bmp = _render_glyph_bitmap(font, ch)
        if not bmp.any() or np.array_equal(bmp, tofu_bmp):
            missing_render.append(ch)

    cmap_cov = total - len(missing_cmap)
    render_cov = total - len(missing_render)
    ratio = min(cmap_cov, render_cov) / total if total else 0.0
    return FontCoverageReport(
        font_path=str(p),
        total_chars=total,
        cmap_covered=cmap_cov,
        render_covered=render_cov,
        missing_cmap=missing_cmap,
        missing_render=missing_render,
        coverage_ratio=round(ratio, 4),
        passed=(not missing_cmap and not missing_render),
    )


class FontRegistry:
    """Configurable, swappable font registry with fallback chain and strict glyph checking."""

    def __init__(self, registry_path: str | Path | None = None) -> None:
        self._path = Path(registry_path) if registry_path is not None else find_project_root() / "assets" / "fonts" / "registry.json"
        if not self._path.is_file():
            raise FontRegistryError(f"Font registry not found: {self._path}")

        self._base_dir = self._path.parent
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        self._default_id = str(raw.get("default_font_id", "")).strip()
        self._entries: dict[str, FontEntry] = {}
        self._cmap_cache: dict[Path, set[int]] = {}

        for font_id, info in raw.get("fonts", {}).items():
            weights = {w.lower(): (self._base_dir / rel).resolve() for w, rel in info.get("weights", {}).items()}
            lic_rel = info.get("license_path")
            self._entries[font_id.lower()] = FontEntry(
                font_id=font_id.lower(),
                family=str(info["family"]),
                license=str(info.get("license", "UNKNOWN")),
                weights=weights,
                sha256={w.lower(): str(h).lower() for w, h in info.get("sha256", {}).items()},
                fallback_ids=tuple(str(x).lower() for x in info.get("fallback_ids", [])),
                license_path=(self._base_dir / lic_rel).resolve() if lic_rel else None,
            )

    @property
    def default_font_id(self) -> str:
        env_override = os.environ.get("KANNIMY_DEFAULT_FONT", "").strip().lower()
        if env_override and env_override in self._entries:
            return env_override
        return self._default_id

    def available_fonts(self) -> list[str]:
        return sorted(self._entries)

    def register(self, entry: FontEntry) -> None:
        self._entries[entry.font_id.lower()] = entry

    def get(self, font_id: str | None = None) -> FontEntry:
        key = (font_id or self.default_font_id).lower().strip()
        if key not in self._entries:
            raise FontRegistryError(f"Font ID {key!r} not found in registry. Available: {self.available_fonts()}")
        return self._entries[key]

    def _get_cmap(self, font_path: Path) -> set[int]:
        if font_path not in self._cmap_cache:
            self._cmap_cache[font_path] = parse_ttf_cmap_codepoints(font_path)
        return self._cmap_cache[font_path]

    def ensure_text_supported(
        self,
        text: str,
        *,
        font_id: str | None = None,
        weight: str = "regular",
    ) -> FontEntry:
        """
        Verify every printable char in text is covered by the selected font OR one of its
        configured fallback_ids; returns the first FontEntry covering 100% of text,
        or raises FontRegistryError instead of silently rendering tofu (T1-B07).
        """
        primary = self.get(font_id)
        chain = [primary.font_id, *primary.fallback_ids]
        required = {ord(ch) for ch in unicodedata.normalize("NFC", text) if not ch.isspace()}
        if not required:
            return primary

        last_missing: list[str] = []
        for fid in chain:
            if fid not in self._entries:
                continue
            cand = self._entries[fid]
            cmap = self._get_cmap(cand.resolve_path(weight))
            missing = sorted(chr(cp) for cp in (required - cmap))
            if not missing:
                return cand
            last_missing = missing
        raise FontRegistryError(
            f"Unsupported glyph(s) for font chain {chain}: {last_missing[:10]}"
        )

    def load_pillow_font(
        self,
        size: int,
        *,
        font_id: str | None = None,
        weight: str = "regular",
        verify_sha256: bool = True,
    ) -> tuple[ImageFont.FreeTypeFont, FontEntry, Path]:
        entry = self.get(font_id)
        font_path = entry.resolve_path(weight)
        if not font_path.is_file():
            raise FontRegistryError(f"Font file missing for '{entry.font_id}' ({weight}): {font_path}")
        raw_bytes = font_path.read_bytes()
        expected_sha = entry.sha256.get(weight.lower())
        if verify_sha256 and expected_sha:
            actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
            if actual_sha != expected_sha.lower():
                raise FontRegistryError(
                    f"Font SHA-256 mismatch for {font_path.name}: expected {expected_sha}, got {actual_sha}."
                )
        return ImageFont.truetype(io.BytesIO(raw_bytes), size=max(1, int(size))), entry, font_path
