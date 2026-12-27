"""Swappable font registry with real fallback chain and pure-Python TTF cmap + Pillow verifier (C14, T1-B07)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..resources import resolve_resource_path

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
REQUIRED_VIETNAMESE_CHARSET: tuple[str, ...] = tuple(
    dict.fromkeys(unicodedata.normalize("NFC", _VI_LOWER + _VI_UPPER + _ASCII_BASE))
)
BORROWABLE_COMIC_PUNCT: tuple[str, ...] = tuple(dict.fromkeys(_COMIC_PUNCT))
BORROWABLE_COMIC_PUNCT_SET: frozenset[str] = frozenset(BORROWABLE_COMIC_PUNCT)
VIETNAMESE_NFC_CHARSET: tuple[str, ...] = tuple(
    dict.fromkeys((*REQUIRED_VIETNAMESE_CHARSET, *BORROWABLE_COMIC_PUNCT))
)


SUPPORTED_FONT_EXTENSIONS: tuple[str, ...] = (".ttf", ".otf")
MAX_FONT_FILE_BYTES: int = 32 * 1024 * 1024
_SUPPORTED_SFNT_MAGICS: dict[bytes, str] = {
    b"\x00\x01\x00\x00": "truetype",
    b"true": "truetype",
    b"OTTO": "opentype_cff",
}
_REJECTED_FONT_MAGICS: dict[bytes, str] = {
    b"ttcf": "ttc_collection",
    b"wOFF": "woff",
    b"wOF2": "woff2",
    b"PK\x03\x04": "zip_archive",
}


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
    source: str = "builtin"
    borrowed_chars: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def resolve_weight_key(self, weight: str = "regular") -> tuple[str, Path]:
        w_key = weight.lower().strip()
        if w_key in self.weights:
            return w_key, self.weights[w_key]
        if "regular" in self.weights:
            return "regular", self.weights["regular"]
        first_key = next(iter(self.weights))
        return first_key, self.weights[first_key]

    def resolve_path(self, weight: str = "regular") -> Path:
        return self.resolve_weight_key(weight)[1]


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
    required_total: int = 0
    required_missing: list[str] = field(default_factory=list)
    borrowed_punct: list[str] = field(default_factory=list)
    accepted_with_fallback: bool = False


def detect_rejected_font_magic(data: bytes) -> str | None:
    """Return a short format label if header bytes match a known unsupported container."""
    head = data[:4]
    if head in _REJECTED_FONT_MAGICS:
        return _REJECTED_FONT_MAGICS[head]
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png_image"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg_image"
    if data[:4] == b"%PDF":
        return "pdf_document"
    return None


def inspect_sfnt_tables(data: bytes, label: str = "<font>") -> tuple[str, dict[bytes, tuple[int, int]]]:
    """Validate SFNT header and table directory bounds; return (sfnt_kind, {tag: (offset, length)})."""
    if len(data) < 12:
        raise FontRegistryError(f"Invalid TTF/OTF file (too short): {label}")
    if len(data) > MAX_FONT_FILE_BYTES:
        raise FontRegistryError(f"Font file exceeds {MAX_FONT_FILE_BYTES} bytes limit: {label}")

    magic = data[:4]
    sfnt_kind = _SUPPORTED_SFNT_MAGICS.get(magic)
    if sfnt_kind is None:
        rejected = detect_rejected_font_magic(data)
        if rejected:
            raise FontRegistryError(f"Unsupported font container '{rejected}' (expected .ttf/.otf SFNT): {label}")
        raise FontRegistryError(f"Invalid TTF/OTF magic header: {label}")

    try:
        _, num_tables = struct.unpack_from(">IH", data, 0)
    except struct.error as exc:
        raise FontRegistryError(f"Corrupt SFNT header: {label}") from exc

    if num_tables == 0 or 12 + num_tables * 16 > len(data):
        raise FontRegistryError(f"Corrupt SFNT table directory (out of bounds): {label}")

    tables: dict[bytes, tuple[int, int]] = {}
    for i in range(num_tables):
        off = 12 + i * 16
        tag = data[off : off + 4]
        try:
            _, tbl_offset, tbl_len = struct.unpack_from(">III", data, off + 4)
        except struct.error as exc:
            raise FontRegistryError(f"Corrupt SFNT table record: {label}") from exc
        if tbl_offset < 12 or tbl_offset + tbl_len > len(data):
            raise FontRegistryError(f"SFNT table {tag!r} extends past EOF: {label}")
        if tag in tables:
            raise FontRegistryError(f"Duplicate SFNT table tag {tag!r}: {label}")
        tables[tag] = (tbl_offset, tbl_len)

    if b"cmap" not in tables:
        raise FontRegistryError(f"No 'cmap' table found in font: {label}")
    return sfnt_kind, tables


def read_sfnt_family_name(data: bytes, tables: dict[bytes, tuple[int, int]]) -> str | None:
    """Extract a clean font family name from SFNT 'name' table (prefers ID 16, then ID 1)."""
    name_rec = tables.get(b"name")
    if name_rec is None:
        return None
    name_off, name_len = name_rec
    if name_len < 6:
        return None
    try:
        _, count, str_offset = struct.unpack_from(">HHH", data, name_off)
    except struct.error:
        return None
    storage_base = name_off + str_offset
    if storage_base > name_off + name_len or name_off + 6 + count * 12 > name_off + name_len:
        return None

    best_score = -1
    best_name: str | None = None
    for i in range(count):
        rec_off = name_off + 6 + i * 12
        try:
            platform_id, encoding_id, language_id, name_id, length, offset = struct.unpack_from(
                ">HHHHHH", data, rec_off
            )
        except struct.error:
            break
        if name_id not in (1, 16) or length <= 0:
            continue
        start = storage_base + offset
        end = start + length
        if start < storage_base or end > name_off + name_len:
            continue
        raw = data[start:end]
        decoded: str | None = None
        if platform_id == 3 and encoding_id in (1, 10):
            try:
                decoded = raw.decode("utf-16-be")
            except UnicodeDecodeError:
                continue
            score = 30 if language_id == 0x0409 else 20
        elif platform_id == 0:
            try:
                decoded = raw.decode("utf-16-be")
            except UnicodeDecodeError:
                continue
            score = 18
        elif platform_id == 1 and encoding_id == 0:
            decoded = raw.decode("latin-1", errors="ignore")
            score = 10
        else:
            continue
        if name_id == 16:
            score += 100
        cleaned = "".join(ch for ch in unicodedata.normalize("NFC", decoded) if ch.isprintable()).strip()
        if cleaned and score > best_score:
            best_score = score
            best_name = cleaned
    return best_name


_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def parse_ttf_cmap_codepoints_bytes(data: bytes, label: str = "<font>") -> set[int]:
    """Pure-Python TrueType/OpenType 'cmap' table parser (formats 4 and 12) bounded per subtable."""
    _, tables = inspect_sfnt_tables(data, label=label)
    cmap_offset, cmap_len = tables[b"cmap"]
    cmap_end = cmap_offset + cmap_len
    if cmap_len < 4:
        raise FontRegistryError(f"Truncated 'cmap' table header: {label}")

    try:
        _, num_subtables = struct.unpack_from(">HH", data, cmap_offset)
        if num_subtables == 0 or cmap_offset + 4 + num_subtables * 8 > cmap_end:
            raise FontRegistryError(f"Invalid or truncated 'cmap' subtable directory: {label}")

        codepoints: set[int] = set()
        seen_subtable_offsets: set[int] = set()
        for i in range(num_subtables):
            sub_rec = cmap_offset + 4 + i * 8
            platform_id, encoding_id, rel_offset = struct.unpack_from(">HHI", data, sub_rec)
            if not (platform_id == 0 or (platform_id == 3 and encoding_id in (1, 10))):
                continue
            sub_off = cmap_offset + rel_offset
            if sub_off < cmap_offset + 4 or sub_off + 4 > cmap_end:
                raise FontRegistryError(f"Malformed 'cmap' subtable offset: {label}")
            if sub_off in seen_subtable_offsets:
                continue
            seen_subtable_offsets.add(sub_off)
            fmt = struct.unpack_from(">H", data, sub_off)[0]

            if fmt == 4:
                if sub_off + 14 > cmap_end:
                    raise FontRegistryError(f"Truncated cmap format 4 header: {label}")
                _, sub_len, _, seg_count_x2 = struct.unpack_from(">HHHH", data, sub_off)
                if sub_len < 16 or sub_off + sub_len > cmap_end:
                    raise FontRegistryError(f"Invalid cmap format 4 subtable length ({sub_len}): {label}")
                sub_end = sub_off + sub_len
                if seg_count_x2 < 2 or seg_count_x2 % 2 != 0:
                    raise FontRegistryError(f"Invalid cmap format 4 segCountX2: {label}")
                seg_count = seg_count_x2 // 2
                end_codes_off = sub_off + 14
                reserved_pad_off = end_codes_off + seg_count_x2
                start_codes_off = reserved_pad_off + 2
                id_delta_off = start_codes_off + seg_count_x2
                id_range_off = id_delta_off + seg_count_x2
                glyph_array_start = id_range_off + seg_count_x2
                if glyph_array_start > sub_end:
                    raise FontRegistryError(f"Truncated cmap format 4 arrays beyond subtable length: {label}")
                prev_end = -1
                for seg in range(seg_count):
                    end_code = struct.unpack_from(">H", data, end_codes_off + seg * 2)[0]
                    start_code = struct.unpack_from(">H", data, start_codes_off + seg * 2)[0]
                    if start_code > end_code:
                        raise FontRegistryError(f"Invalid cmap format 4 segment bounds: {label}")
                    if start_code <= prev_end:
                        raise FontRegistryError(f"Overlapping or unsorted cmap format 4 segments: {label}")
                    prev_end = end_code
                    if start_code == 0xFFFF and end_code == 0xFFFF:
                        if seg != seg_count - 1:
                            raise FontRegistryError(f"Premature cmap format 4 sentinel segment: {label}")
                        continue
                    id_delta = struct.unpack_from(">h", data, id_delta_off + seg * 2)[0]
                    range_val = struct.unpack_from(">H", data, id_range_off + seg * 2)[0]
                    for cp in range(start_code, end_code + 1):
                        if range_val == 0:
                            gid = (cp + id_delta) & 0xFFFF
                        else:
                            ptr = id_range_off + seg * 2 + range_val + (cp - start_code) * 2
                            if ptr < glyph_array_start or ptr + 2 > sub_end or (ptr - glyph_array_start) % 2 != 0:
                                raise FontRegistryError(
                                    f"cmap format 4 glyphIdArray address outside valid range: {label}"
                                )
                            gid = struct.unpack_from(">H", data, ptr)[0]
                            if gid != 0:
                                gid = (gid + id_delta) & 0xFFFF
                        if gid != 0:
                            codepoints.add(cp)
            elif fmt == 12:
                if sub_off + 16 > cmap_end:
                    raise FontRegistryError(f"Truncated cmap format 12 header: {label}")
                _, _, sub_len, _, num_groups = struct.unpack_from(">HHIII", data, sub_off)
                if sub_len < 16 or sub_off + sub_len > cmap_end:
                    raise FontRegistryError(f"Invalid cmap format 12 subtable length ({sub_len}): {label}")
                sub_end = sub_off + sub_len
                grp_off = sub_off + 16
                if grp_off + num_groups * 12 > sub_end:
                    raise FontRegistryError(f"Truncated cmap format 12 groups beyond subtable length: {label}")
                prev_end = -1
                for g in range(num_groups):
                    start_c, end_c, start_gid = struct.unpack_from(">III", data, grp_off + g * 12)
                    if start_c > end_c or end_c > 0x10FFFF:
                        raise FontRegistryError(f"Invalid cmap format 12 group bounds: {label}")
                    if start_c <= prev_end:
                        raise FontRegistryError(f"Overlapping or unsorted cmap format 12 groups: {label}")
                    prev_end = end_c
                    if start_gid == 0 and start_c == end_c:
                        continue
                    for cp in range(start_c, end_c + 1):
                        if (start_gid + (cp - start_c)) != 0:
                            codepoints.add(cp)
    except struct.error as exc:
        raise FontRegistryError(f"Malformed 'cmap' table in font: {label}") from exc
    return codepoints


def parse_ttf_cmap_codepoints(font_path: str | Path) -> set[int]:
    """Pure-Python TrueType/OpenType 'cmap' table parser (formats 4 and 12)."""
    p = Path(font_path)
    return parse_ttf_cmap_codepoints_bytes(p.read_bytes(), label=str(p))


def _render_glyph_bitmap(font: ImageFont.FreeTypeFont, ch: str, canvas_size: int = 64) -> np.ndarray:
    img = Image.new("L", (canvas_size, canvas_size), color=0)
    draw = ImageDraw.Draw(img)
    draw.text((8, 8), ch, fill=255, font=font)
    return np.asarray(img, dtype=np.uint8)


def verify_font_vietnamese_coverage_bytes(
    data: bytes,
    label: str = "<font>",
    *,
    font_size: int = 28,
) -> FontCoverageReport:
    """Verify cmap and rendered Pillow glyph coverage over VIETNAMESE_NFC_CHARSET using exact bytes."""
    cmap_cps = parse_ttf_cmap_codepoints_bytes(data, label=label)
    try:
        font = ImageFont.truetype(io.BytesIO(data), size=font_size)
    except (OSError, ValueError) as exc:
        raise FontRegistryError(f"Pillow failed to open font '{label}': {exc}") from exc
    tofu_bmp = _render_glyph_bitmap(font, "\uFFFF")

    missing_cmap: list[str] = []
    missing_render: list[str] = []
    required_missing_set: set[str] = set()
    borrowed_punct_set: set[str] = set()
    total = 0
    required_total = 0
    for ch in VIETNAMESE_NFC_CHARSET:
        if ch == " ":
            continue
        total += 1
        is_borrowable = ch in BORROWABLE_COMIC_PUNCT_SET
        if not is_borrowable:
            required_total += 1
        cmap_ok = ord(ch) in cmap_cps
        if not cmap_ok:
            missing_cmap.append(ch)
        bmp = _render_glyph_bitmap(font, ch)
        render_ok = bool(bmp.any() and not np.array_equal(bmp, tofu_bmp))
        if not render_ok:
            missing_render.append(ch)
        if not cmap_ok or not render_ok:
            if is_borrowable:
                borrowed_punct_set.add(ch)
            else:
                required_missing_set.add(ch)

    cmap_cov = total - len(missing_cmap)
    render_cov = total - len(missing_render)
    ratio = min(cmap_cov, render_cov) / total if total else 0.0
    required_missing = [ch for ch in REQUIRED_VIETNAMESE_CHARSET if ch in required_missing_set]
    borrowed_punct = [ch for ch in BORROWABLE_COMIC_PUNCT if ch in borrowed_punct_set]
    strict_passed = not missing_cmap and not missing_render
    return FontCoverageReport(
        font_path=label,
        total_chars=total,
        cmap_covered=cmap_cov,
        render_covered=render_cov,
        missing_cmap=missing_cmap,
        missing_render=missing_render,
        coverage_ratio=round(ratio, 4),
        passed=strict_passed,
        required_total=required_total,
        required_missing=required_missing,
        borrowed_punct=borrowed_punct,
        accepted_with_fallback=(not required_missing),
    )


def verify_font_vietnamese_coverage(font_path: str | Path, *, font_size: int = 28) -> FontCoverageReport:
    p = Path(font_path)
    if not p.is_file():
        raise FontRegistryError(f"Font file not found: {p}")
    return verify_font_vietnamese_coverage_bytes(p.read_bytes(), label=str(p), font_size=font_size)


class FontRegistry:
    """Configurable, swappable font registry with fallback chain and strict glyph checking."""

    def __init__(
        self,
        registry_path: str | Path | None = None,
        *,
        user_fonts_dir: str | Path | None = None,
        include_user_fonts: bool | None = None,
    ) -> None:
        self._path = Path(registry_path) if registry_path is not None else resolve_resource_path("assets", "fonts", "registry.json")
        if not self._path.is_file():
            raise FontRegistryError(f"Font registry not found: {self._path}")

        self._base_dir = self._path.parent
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        self._default_id = str(raw.get("default_font_id", "")).strip().lower()
        self._builtin_default_id = self._default_id
        self._user_default_id: str | None = None
        self._user_fonts_dir: Path | None = None
        self._user_registry_error: str | None = None
        self._default_fallback_notice: str | None = None
        self._integrity_cache: dict[tuple[Path, int, int, str, str], tuple[bool, str | None]] = {}
        self._entries: dict[str, FontEntry] = {}
        self._cmap_cache: dict[tuple[Path, str], set[int]] = {}
        self._broken_punct_cache: dict[tuple[Path, str], frozenset[str]] = {}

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
                source="builtin",
            )

        self._builtin_ids: frozenset[str] = frozenset(self._entries)
        should_load_user = include_user_fonts if include_user_fonts is not None else (registry_path is None or user_fonts_dir is not None)
        if should_load_user:
            self._load_user_fonts(user_fonts_dir)

    def _load_user_fonts(self, user_fonts_dir: str | Path | None) -> None:
        from .user_fonts import get_user_fonts_dir, load_user_font_entries

        uf_dir = get_user_fonts_dir(user_fonts_dir)
        self._user_fonts_dir = uf_dir
        try:
            user_entries, active_default = load_user_font_entries(uf_dir, reserved_ids=self._builtin_ids)
        except FontRegistryError as exc:
            # Fail safely back to built-in default if user font config is damaged.
            self._user_registry_error = str(exc)
            return

        for fid, entry in user_entries.items():
            if fid not in self._builtin_ids:
                self._entries[fid] = entry
        if active_default:
            if active_default in self._entries:
                self._user_default_id = active_default
            else:
                self._user_registry_error = (
                    f"Active custom font '{active_default}' is missing or invalid in user registry"
                )

    @property
    def builtin_default_font_id(self) -> str:
        return self._builtin_default_id

    @property
    def builtin_font_ids(self) -> frozenset[str]:
        return self._builtin_ids

    @property
    def user_default_font_id(self) -> str | None:
        return self._user_default_id

    @property
    def user_fonts_dir(self) -> Path | None:
        return self._user_fonts_dir

    @property
    def user_registry_error(self) -> str | None:
        return self._user_registry_error

    @property
    def default_fallback_notice(self) -> str | None:
        # Trigger default resolution so callers reading the notice immediately get up-to-date status.
        _ = self.default_font_id
        return self._default_fallback_notice

    @property
    def env_default_font_override(self) -> str | None:
        env_override = os.environ.get("KANNIMY_DEFAULT_FONT", "").strip().lower()
        if env_override and env_override in self._entries:
            return env_override
        return None

    def _entry_default_usable(self, entry: FontEntry) -> tuple[bool, str | None]:
        """Validate every declared weight of an active custom font (existence, 64-hex SHA-256, Pillow open)."""
        if not entry.weights:
            return False, "no weights declared"
        for w_key, path in sorted(entry.weights.items()):
            try:
                if not path.is_file():
                    return False, f"file missing for weight '{w_key}' ({path.name})"
                st = path.stat()
                expected_sha = entry.sha256.get(w_key.lower())
                norm_expected_sha = expected_sha.strip().lower() if isinstance(expected_sha, str) else ""
                if entry.source == "user" and not _SHA256_HEX_RE.match(norm_expected_sha):
                    return False, f"missing or invalid SHA-256 for weight '{w_key}' ({path.name})"
                cache_key = (path, st.st_mtime_ns, st.st_size, norm_expected_sha, entry.source)
                cached = self._integrity_cache.get(cache_key)
                if cached is not None:
                    if not cached[0]:
                        return cached
                    continue
                raw = path.read_bytes()
                if norm_expected_sha:
                    actual_sha = hashlib.sha256(raw).hexdigest().lower()
                    if actual_sha != norm_expected_sha:
                        res = (False, f"SHA-256 mismatch for weight '{w_key}' ({path.name})")
                        self._integrity_cache[cache_key] = res
                        return res
                ImageFont.truetype(io.BytesIO(raw), size=16)
                self._integrity_cache[cache_key] = (True, None)
            except (StopIteration, OSError, ValueError) as exc:
                return False, f"weight '{w_key}' unreadable ({exc})"
        return True, None

    @property
    def default_font_id(self) -> str:
        env_override = self.env_default_font_override
        if env_override:
            cand = self._entries[env_override]
            if cand.source != "user":
                self._default_fallback_notice = None
                return env_override
            ok, err = self._entry_default_usable(cand)
            if ok:
                self._default_fallback_notice = None
                return env_override
            self._default_fallback_notice = (
                f"Active font override '{env_override}' is unusable ({err}); falling back to '{self._default_id}'."
            )
            return self._default_id
        if self._user_default_id and self._user_default_id in self._entries:
            cand = self._entries[self._user_default_id]
            if cand.source != "user":
                self._default_fallback_notice = None
                return self._user_default_id
            ok, err = self._entry_default_usable(cand)
            if ok:
                self._default_fallback_notice = None
                return self._user_default_id
            self._default_fallback_notice = (
                f"Active custom font '{self._user_default_id}' is unusable ({err}); falling back to '{self._default_id}'."
            )
            return self._default_id
        if self._user_registry_error:
            self._default_fallback_notice = (
                f"User font registry could not be read ({self._user_registry_error}); falling back to '{self._default_id}'."
            )
        else:
            self._default_fallback_notice = None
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

    def verify_and_read_font_bytes(
        self,
        entry: FontEntry,
        *,
        weight: str = "regular",
        verify_sha256: bool = True,
        require_sha256: bool = False,
    ) -> tuple[bytes, str, Path]:
        """
        Resolve actual weight key/path, read exact font bytes, and verify declared or required
        64-hex SHA-256 BEFORE any cmap parsing, Pillow opening, or fallback selection.
        """
        resolved_weight, font_path = entry.resolve_weight_key(weight)
        try:
            if not font_path.is_file():
                raise FontRegistryError(
                    f"Font file missing for '{entry.font_id}' ({resolved_weight}): {font_path}"
                )
            raw_bytes = font_path.read_bytes()
        except OSError as exc:
            raise FontRegistryError(
                f"Cannot read font file for '{entry.font_id}' ({resolved_weight}): {font_path.name} ({exc})"
            ) from exc
        expected_sha = entry.sha256.get(resolved_weight.lower())
        norm_expected = expected_sha.strip().lower() if isinstance(expected_sha, str) else ""
        must_have_sha = require_sha256 or (entry.source == "user") or (entry.font_id == self._builtin_default_id)
        if must_have_sha:
            if not _SHA256_HEX_RE.match(norm_expected):
                raise FontRegistryError(
                    f"Missing or invalid SHA-256 for font '{entry.font_id}' ({resolved_weight}): {font_path.name}."
                )
            actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
            if actual_sha != norm_expected:
                raise FontRegistryError(
                    f"Font SHA-256 mismatch for {font_path.name}: expected {norm_expected}, got {actual_sha}."
                )
        elif verify_sha256 and expected_sha is not None:
            if not _SHA256_HEX_RE.match(norm_expected):
                raise FontRegistryError(
                    f"Invalid SHA-256 for font '{entry.font_id}' ({resolved_weight}): {font_path.name}."
                )
            actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
            if actual_sha != norm_expected:
                raise FontRegistryError(
                    f"Font SHA-256 mismatch for {font_path.name}: expected {norm_expected}, got {actual_sha}."
                )
        return raw_bytes, resolved_weight, font_path

    def _get_cmap_from_bytes(self, font_path: Path, raw_bytes: bytes) -> set[int]:
        digest = hashlib.sha256(raw_bytes).hexdigest().lower()
        key = (font_path, digest)
        cached = self._cmap_cache.get(key)
        if cached is None:
            cached = parse_ttf_cmap_codepoints_bytes(raw_bytes, label=str(font_path))
            self._cmap_cache[key] = cached
        return cached

    def _get_cmap(self, font_path: Path) -> set[int]:
        if not font_path.is_file():
            raise FontRegistryError(f"Font file missing: {font_path}")
        return self._get_cmap_from_bytes(font_path, font_path.read_bytes())

    def _get_broken_borrowable_punct_from_bytes(
        self,
        font_path: Path,
        raw_bytes: bytes,
        cmap: set[int] | None = None,
    ) -> frozenset[str]:
        """Detect rare comic punctuation chars that exist in cmap yet render blank/tofu."""
        digest = hashlib.sha256(raw_bytes).hexdigest().lower()
        key = (font_path, digest)
        cached = self._broken_punct_cache.get(key)
        if cached is not None:
            return cached
        active_cmap = cmap if cmap is not None else self._get_cmap_from_bytes(font_path, raw_bytes)
        present_punct = [ch for ch in BORROWABLE_COMIC_PUNCT if ord(ch) in active_cmap]
        if not present_punct:
            self._broken_punct_cache[key] = frozenset()
            return frozenset()
        try:
            font = ImageFont.truetype(io.BytesIO(raw_bytes), size=28)
        except (OSError, ValueError) as exc:
            raise FontRegistryError(f"Pillow failed to open font '{font_path}': {exc}") from exc
        tofu_bmp = _render_glyph_bitmap(font, "\uFFFF")
        broken: set[str] = set()
        for ch in present_punct:
            bmp = _render_glyph_bitmap(font, ch)
            if not bmp.any() or np.array_equal(bmp, tofu_bmp):
                broken.add(ch)
        res = frozenset(broken)
        self._broken_punct_cache[key] = res
        return res

    def verify_borrow_fallback(
        self,
        borrow_chars: list[str] | tuple[str, ...],
        *,
        weight: str = "regular",
        verify_sha256: bool = True,
    ) -> str:
        """
        Verify built-in safety fallback font integrity (requiring valid 64-hex SHA-256 on the
        resolved weight) and ensure every requested borrowable glyph renders validly.
        """
        borrow_id = self._builtin_default_id
        if not borrow_id or borrow_id not in self._entries:
            raise FontRegistryError(f"Built-in fallback '{borrow_id}' is unavailable.")
        borrow_entry = self._entries[borrow_id]
        borrow_bytes, _, borrow_path = self.verify_and_read_font_bytes(
            borrow_entry,
            weight=weight,
            verify_sha256=verify_sha256,
            require_sha256=True,
        )
        borrow_cmap = self._get_cmap_from_bytes(borrow_path, borrow_bytes)
        borrow_broken = self._get_broken_borrowable_punct_from_bytes(
            borrow_path, borrow_bytes, borrow_cmap
        )
        still_missing = [
            ch for ch in borrow_chars if (ord(ch) not in borrow_cmap) or (ch in borrow_broken)
        ]
        if still_missing:
            raise FontRegistryError(
                f"Built-in fallback '{borrow_id}' also lacks glyph(s): {sorted(still_missing)[:10]}"
            )
        return borrow_id

    def resolve_text_font_plan(
        self,
        text: str,
        *,
        font_id: str | None = None,
        weight: str = "regular",
        verify_sha256: bool = True,
    ) -> tuple[str, dict[str, str], tuple[str, ...]]:
        """
        Resolve how `text` should be rendered while keeping the built-in default
        (Be Vietnam Pro) as the protected safety fallback for missing rare comic
        punctuation (BORROWABLE_COMIC_PUNCT_SET).

        Verifies primary font SHA-256 BEFORE any cmap inspection or fallback decision,
        and verifies fallback font SHA-256 (mandatory 64-hex) before borrowing or
        selecting a whole-region fallback.

        Returns (primary_font_id, char_font_overrides, borrowed_chars_used).
        """
        primary = self.get(font_id)
        borrow_id = self._builtin_default_id
        primary_bytes, resolved_weight, primary_path = self.verify_and_read_font_bytes(
            primary,
            weight=weight,
            verify_sha256=verify_sha256,
            require_sha256=(primary.source == "user" or primary.font_id == borrow_id),
        )

        nfc_text = unicodedata.normalize("NFC", text)
        required_chars = [ch for ch in dict.fromkeys(nfc_text) if not ch.isspace()]
        if not required_chars:
            return primary.font_id, {}, ()

        primary_cmap = self._get_cmap_from_bytes(primary_path, primary_bytes)
        missing_nonspace = [ch for ch in required_chars if ord(ch) not in primary_cmap]

        declared_borrowed = frozenset(primary.borrowed_chars.get(resolved_weight, ()))
        punct_in_text = [ch for ch in required_chars if ch in BORROWABLE_COMIC_PUNCT_SET]
        broken_punct: frozenset[str] = frozenset()
        if punct_in_text and primary.font_id != borrow_id:
            if any(ord(ch) in primary_cmap for ch in punct_in_text):
                broken_punct = self._get_broken_borrowable_punct_from_bytes(
                    primary_path, primary_bytes, primary_cmap
                )

        borrow_candidates = [
            ch for ch in punct_in_text
            if (ord(ch) not in primary_cmap) or (ch in broken_punct) or (ch in declared_borrowed)
        ]
        non_borrowable_missing = [ch for ch in missing_nonspace if ch not in BORROWABLE_COMIC_PUNCT_SET]

        if not non_borrowable_missing and not borrow_candidates:
            return primary.font_id, {}, ()

        if not non_borrowable_missing and borrow_candidates:
            if primary.font_id == borrow_id:
                raise FontRegistryError(
                    f"Unsupported rare punctuation {sorted(borrow_candidates)[:10]} in built-in font '{primary.font_id}'."
                )
            verified_borrow_id = self.verify_borrow_fallback(
                borrow_candidates, weight=weight, verify_sha256=verify_sha256
            )
            overrides = {ch: verified_borrow_id for ch in borrow_candidates}
            ordered_borrowed = tuple(ch for ch in BORROWABLE_COMIC_PUNCT if ch in overrides)
            return primary.font_id, overrides, ordered_borrowed

        # Non-borrowable glyph is missing: preserve whole-region fallback_ids semantics
        # while verifying integrity AND rejecting candidates with blank/tofu comic punctuation.
        chain: list[str] = list(dict.fromkeys([primary.font_id, *primary.fallback_ids]))
        required_cps = {ord(ch) for ch in required_chars}
        last_missing = sorted(non_borrowable_missing)
        for fid in chain[1:]:
            if fid not in self._entries:
                continue
            cand = self._entries[fid]
            cand_bytes, _, cand_path = self.verify_and_read_font_bytes(
                cand,
                weight=weight,
                verify_sha256=verify_sha256,
                require_sha256=(cand.source == "user" or cand.font_id == borrow_id),
            )
            cand_cmap = self._get_cmap_from_bytes(cand_path, cand_bytes)
            missing = sorted(chr(cp) for cp in (required_cps - cand_cmap))
            if missing:
                last_missing = missing
                continue
            if punct_in_text:
                cand_broken = self._get_broken_borrowable_punct_from_bytes(
                    cand_path, cand_bytes, cand_cmap
                )
                broken_in_cand = sorted(ch for ch in punct_in_text if ch in cand_broken)
                if broken_in_cand:
                    last_missing = broken_in_cand
                    continue
            return cand.font_id, {}, ()
        raise FontRegistryError(
            f"Unsupported glyph(s) for font chain {chain}: {last_missing[:10]}"
        )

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
        raw_bytes, _, font_path = self.verify_and_read_font_bytes(
            entry,
            weight=weight,
            verify_sha256=verify_sha256,
        )
        return ImageFont.truetype(io.BytesIO(raw_bytes), size=max(1, int(size))), entry, font_path
