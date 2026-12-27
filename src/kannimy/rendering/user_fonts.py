"""Per-user custom font storage, strict TTF/OTF validation, and CLI management helpers."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Iterator
import unicodedata

from ..workspace import PathSecurityError, _is_reparse_point, ensure_within_dir
from .font_registry import (
    BORROWABLE_COMIC_PUNCT_SET,
    MAX_FONT_FILE_BYTES,
    SUPPORTED_FONT_EXTENSIONS,
    FontEntry,
    FontRegistry,
    FontRegistryError,
    detect_rejected_font_magic,
    inspect_sfnt_tables,
    read_sfnt_family_name,
    verify_font_vietnamese_coverage_bytes,
)

USER_FONT_REGISTRY_SCHEMA = "kannimy-user-font-registry/1.0"
VALID_WEIGHTS: tuple[str, ...] = ("regular", "bold")
_FONT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_WIN_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def get_user_fonts_dir(override: str | Path | None = None) -> Path:
    """Resolve per-user custom font storage directory (never inside repo or installed wheel)."""
    if override is not None:
        return Path(override).expanduser()
    env_dir = os.environ.get("KANNIMY_USER_FONTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return Path(local_app) / "kannimy" / "fonts"
        return Path.home() / ".kannimy" / "fonts"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "kannimy" / "fonts"
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "kannimy" / "fonts"


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".kannimy_font_", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(dest: Path, payload: dict[str, Any]) -> None:
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(dest, raw)


def _check_not_reparse(path: Path, label: str) -> None:
    if (path.exists() or path.is_symlink()) and _is_reparse_point(path):
        raise FontRegistryError(f"Refusing symlink/junction for {label}: {path}")


def _check_no_reparse_ancestors(path: Path, label: str) -> None:
    """Reject symlinks/junctions on every prefix of `path` WITHOUT collapsing '..' segments."""
    raw = os.fspath(path)
    if not raw:
        return
    drive, rest = os.path.splitdrive(raw)
    sep = "\\" if os.name == "nt" else "/"
    norm_rest = rest.replace("/", sep) if os.name == "nt" else rest
    if norm_rest.startswith(sep):
        prefix = (drive + sep) if drive else sep
        parts = [p for p in norm_rest.split(sep) if p and p != "."]
    elif drive:
        base = os.path.abspath(drive + ".")
        b_drive, b_rest = os.path.splitdrive(base)
        prefix = b_drive + sep
        parts = [p for p in b_rest.split(sep) if p and p != "."] + [
            p for p in norm_rest.split(sep) if p and p != "."
        ]
    else:
        cwd_str = os.getcwd()
        c_drive, c_rest = os.path.splitdrive(cwd_str)
        prefix = (c_drive + sep) if c_drive else sep
        parts = [p for p in c_rest.split(sep) if p and p != "."] + [
            p for p in norm_rest.split(sep) if p and p != "."
        ]

    cur_str = prefix.rstrip(sep) or prefix
    _check_not_reparse(Path(prefix), label)
    for seg in parts:
        cur_str = (cur_str.rstrip(sep) + sep + seg) if cur_str != sep else (sep + seg)
        _check_not_reparse(Path(cur_str), label)


def _read_bounded_bytes(path: Path, max_bytes: int) -> bytes:
    """Read at most max_bytes + 1 directly from the open handle (never trusts stat alone)."""
    with path.open("rb") as fh:
        data = fh.read(max_bytes + 1)
    return data


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise FontRegistryError(f"Duplicate JSON key in user font registry: {k!r}")
        obj[k] = v
    return obj


@contextmanager
def _locked_user_registry(user_fonts_dir: Path, *, timeout_s: float = 10.0) -> Iterator[None]:
    """Serialize read-modify-write updates to user_fonts_dir/registry.json via exclusive lockfile."""
    _check_no_reparse_ancestors(user_fonts_dir, "user_fonts_dir")
    user_fonts_dir.mkdir(parents=True, exist_ok=True)
    lock_path = user_fonts_dir / "registry.lock"
    _check_no_reparse_ancestors(lock_path, "user font registry.lock")
    deadline = time.monotonic() + timeout_s
    fd: int | None = None
    while fd is None:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(fd, f"pid={os.getpid()}\n".encode("ascii"))
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise FontRegistryError(
                    f"User font registry is busy (lock held at {lock_path}). Retry shortly."
                )
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _validate_safe_rel_path(root: Path, rel: str, label: str) -> Path:
    if not isinstance(rel, str) or not rel.strip() or "\x00" in rel:
        raise FontRegistryError(f"Invalid relative path for {label}: {rel!r}")
    p = Path(rel)
    if p.is_absolute() or p.drive or ".." in p.parts:
        raise FontRegistryError(f"Unsafe relative path for {label}: {rel!r}")
    candidate = root / p
    _check_no_reparse_ancestors(candidate, label)
    try:
        return ensure_within_dir(candidate, root, label=label)
    except PathSecurityError as exc:
        raise FontRegistryError(str(exc)) from exc


def slugify_font_id(raw: str) -> str:
    """Turn a family name or filename stem into a safe lowercase font_id slug."""
    norm = unicodedata.normalize("NFC", str(raw or "")).replace("đ", "d").replace("Đ", "D")
    ascii_str = unicodedata.normalize("NFKD", norm).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_str.lower()).strip("_")
    slug = slug[:40].strip("_")
    if not slug:
        slug = "custom_font"
    if slug.split("_")[0].upper() in _WIN_RESERVED_NAMES or slug.upper() in _WIN_RESERVED_NAMES:
        slug = f"{slug}_font"
    return slug


def validate_font_id(font_id: str) -> str:
    """Validate an explicit font_id against safe identifier rules."""
    cleaned = str(font_id or "").strip().lower()
    if not _FONT_ID_RE.match(cleaned):
        raise FontRegistryError(
            f"Invalid font_id {font_id!r}. Use 1-48 chars: lowercase letters, digits, '_' or '-' (starting with letter/digit)."
        )
    if cleaned.split(".")[0].upper() in _WIN_RESERVED_NAMES:
        raise FontRegistryError(f"Reserved device name rejected as font_id: {font_id!r}")
    return cleaned


def _empty_user_registry() -> dict[str, Any]:
    return {
        "schema_version": USER_FONT_REGISTRY_SCHEMA,
        "active_default_font_id": None,
        "fonts": {},
    }


def load_user_registry_data(user_fonts_dir: Path) -> dict[str, Any]:
    """Load and validate user font registry.json; missing file returns an empty registry."""
    _check_no_reparse_ancestors(user_fonts_dir, "user_fonts_dir")
    reg_path = user_fonts_dir / "registry.json"
    if not (reg_path.exists() or reg_path.is_symlink()):
        return _empty_user_registry()
    _check_not_reparse(reg_path, "user font registry.json")
    try:
        raw_text = reg_path.read_text(encoding="utf-8")
        raw = json.loads(raw_text, object_pairs_hook=_no_duplicate_keys_hook)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FontRegistryError(f"User font registry is unreadable or corrupt: {reg_path} ({exc})") from exc
    if not isinstance(raw, dict):
        raise FontRegistryError(f"User font registry must be a JSON object: {reg_path}")
    if raw.get("schema_version") != USER_FONT_REGISTRY_SCHEMA:
        raise FontRegistryError(
            f"Unsupported user font registry schema_version: {raw.get('schema_version')!r} "
            f"(expected {USER_FONT_REGISTRY_SCHEMA!r})."
        )
    fonts = raw.get("fonts")
    if not isinstance(fonts, dict):
        raise FontRegistryError(f"Malformed 'fonts' map in user font registry: {reg_path}")
    active_default = raw.get("active_default_font_id")
    if active_default is not None and (not isinstance(active_default, str) or not active_default.strip()):
        raise FontRegistryError(f"Invalid 'active_default_font_id' in user font registry: {active_default!r}")
    return {
        "schema_version": USER_FONT_REGISTRY_SCHEMA,
        "active_default_font_id": active_default.strip().lower() if isinstance(active_default, str) else None,
        "fonts": fonts,
    }


def load_user_font_entries(
    user_fonts_dir: Path,
    *,
    reserved_ids: frozenset[str] = frozenset(),
) -> tuple[dict[str, FontEntry], str | None]:
    """Load validated user FontEntry objects and active_default_font_id from user_fonts_dir."""
    data = load_user_registry_data(user_fonts_dir)
    entries: dict[str, FontEntry] = {}
    for raw_id, info in data["fonts"].items():
        if not isinstance(info, dict):
            continue
        try:
            fid = validate_font_id(str(raw_id))
        except FontRegistryError:
            continue
        if fid in reserved_ids:
            continue
        weights_raw = info.get("weights")
        sha_raw = info.get("sha256")
        if not isinstance(weights_raw, dict) or not weights_raw or not isinstance(sha_raw, dict):
            continue
        fallback_raw = info.get("fallback_ids", [])
        if not isinstance(fallback_raw, list) or not all(isinstance(x, str) for x in fallback_raw):
            continue
        borrowed_raw = info.get("borrowed_chars", {})
        if not isinstance(borrowed_raw, dict):
            continue
        family_raw = info.get("family")
        if family_raw is not None and not isinstance(family_raw, str):
            continue
        weights: dict[str, Path] = {}
        sha_map: dict[str, str] = {}
        borrowed_map: dict[str, tuple[str, ...]] = {}
        valid_entry = True
        try:
            for bw_key, bw_chars in borrowed_raw.items():
                bwk = str(bw_key).lower().strip()
                if bwk not in VALID_WEIGHTS:
                    valid_entry = False
                    break
                if not isinstance(bw_chars, list) or not all(
                    isinstance(c, str) and len(c) == 1 and c in BORROWABLE_COMIC_PUNCT_SET for c in bw_chars
                ):
                    valid_entry = False
                    break
                borrowed_map[bwk] = tuple(dict.fromkeys(bw_chars))
            if not valid_entry:
                continue
            for w_key, rel_path in weights_raw.items():
                wk = str(w_key).lower().strip()
                if wk not in VALID_WEIGHTS:
                    continue
                sha_val = sha_raw.get(wk)
                if not isinstance(sha_val, str) or not _SHA256_RE.match(sha_val.strip()):
                    valid_entry = False
                    break
                weights[wk] = _validate_safe_rel_path(user_fonts_dir, str(rel_path), f"font '{fid}' ({wk})")
                sha_map[wk] = sha_val.strip().lower()
        except FontRegistryError:
            continue
        if not valid_entry or not weights:
            continue
        entries[fid] = FontEntry(
            font_id=fid,
            family=(family_raw.strip() if isinstance(family_raw, str) and family_raw.strip() else fid),
            license=str(info.get("license") or "USER_PROVIDED"),
            weights=weights,
            sha256=sha_map,
            fallback_ids=tuple(x.strip().lower() for x in fallback_raw if x.strip()),
            license_path=None,
            source="user",
            borrowed_chars=borrowed_map,
        )
    return entries, data["active_default_font_id"]


def _inspect_custom_font_internal(font_path: str | Path) -> tuple[dict[str, Any], bytes | None]:
    """Validate a candidate local font file strictly and return (report_dict, raw_bytes_or_None)."""
    base_report: dict[str, Any] = {
        "ok": False,
        "accepted_formats": list(SUPPORTED_FONT_EXTENSIONS),
        "reason_code": None,
        "error": None,
        "detected_format": None,
        "extension": None,
        "family": None,
        "is_variable": False,
        "sha256": None,
        "file_size_bytes": None,
        "coverage_ratio": None,
        "required_coverage_ratio": None,
        "total_chars": None,
        "required_total_chars": None,
        "missing_chars": [],
        "required_missing_chars": [],
        "borrowed_chars": [],
        "borrowed_from_font_id": None,
        "warnings": [],
    }
    raw_str = str(font_path or "").strip()
    if not raw_str:
        base_report["reason_code"] = "empty_path"
        base_report["error"] = "No font file path was provided."
        return base_report, None

    p = Path(raw_str).expanduser()
    base_report["extension"] = p.suffix.lower()

    try:
        _check_no_reparse_ancestors(p, "font path")
    except FontRegistryError as exc:
        base_report["reason_code"] = "symlink_rejected"
        base_report["error"] = str(exc)
        return base_report, None
    if not p.exists():
        base_report["reason_code"] = "file_not_found"
        base_report["error"] = f"Font file does not exist: {p}"
        return base_report, None
    if not p.is_file():
        base_report["reason_code"] = "not_a_file"
        base_report["error"] = f"Provided path is not a regular file: {p}"
        return base_report, None

    ext = p.suffix.lower()
    if ext not in SUPPORTED_FONT_EXTENSIONS:
        base_report["reason_code"] = "unsupported_extension"
        base_report["error"] = (
            f"Unsupported file extension '{ext or '(none)'}'. "
            f"Accepted formats: {', '.join(SUPPORTED_FONT_EXTENSIONS)}."
        )
        return base_report, None

    try:
        raw_bytes = _read_bounded_bytes(p, MAX_FONT_FILE_BYTES)
    except OSError as exc:
        base_report["reason_code"] = "read_error"
        base_report["error"] = f"Cannot read font file: {exc}"
        return base_report, None

    file_size = len(raw_bytes)
    base_report["file_size_bytes"] = file_size
    if file_size <= 0:
        base_report["reason_code"] = "empty_file"
        base_report["error"] = "Font file is empty (0 bytes)."
        return base_report, None
    if file_size > MAX_FONT_FILE_BYTES:
        base_report["reason_code"] = "file_too_large"
        base_report["error"] = f"Font file exceeds {MAX_FONT_FILE_BYTES // (1024 * 1024)} MiB size limit."
        return base_report, None

    rejected_magic = detect_rejected_font_magic(raw_bytes)
    if rejected_magic is not None:
        base_report["detected_format"] = rejected_magic
        base_report["reason_code"] = "unsupported_format_magic"
        base_report["error"] = (
            f"File content is '{rejected_magic}', not a valid static TrueType/OpenType (.ttf/.otf) font."
        )
        return base_report, None

    try:
        sfnt_kind, tables = inspect_sfnt_tables(raw_bytes, label=p.name)
    except FontRegistryError as exc:
        base_report["reason_code"] = "invalid_font_structure"
        base_report["error"] = str(exc)
        return base_report, None

    base_report["detected_format"] = sfnt_kind
    base_report["is_variable"] = b"fvar" in tables
    base_report["family"] = read_sfnt_family_name(raw_bytes, tables) or p.stem
    base_report["sha256"] = hashlib.sha256(raw_bytes).hexdigest().lower()

    # Enforce strict extension <-> SFNT outline table pairing (.ttf = TrueType glyf, .otf = CFF/CFF2).
    if ext == ".otf" and (sfnt_kind != "opentype_cff" or (b"CFF " not in tables and b"CFF2" not in tables)):
        base_report["reason_code"] = "extension_format_mismatch"
        base_report["error"] = (
            "File has '.otf' extension but does not contain OpenType CFF outlines (likely a renamed .ttf)."
        )
        return base_report, None
    if ext == ".ttf" and (sfnt_kind != "truetype" or b"glyf" not in tables):
        base_report["reason_code"] = "extension_format_mismatch"
        base_report["error"] = (
            "File has '.ttf' extension but does not contain TrueType 'glyf' outlines (likely a renamed .otf)."
        )
        return base_report, None

    if base_report["is_variable"]:
        base_report["reason_code"] = "variable_font_unsupported"
        base_report["error"] = (
            "Variable fonts (containing an 'fvar' table) are not accepted; provide static .ttf or .otf font files."
        )
        return base_report, None

    try:
        coverage = verify_font_vietnamese_coverage_bytes(raw_bytes, label=p.name)
    except FontRegistryError as exc:
        base_report["reason_code"] = "invalid_font_data"
        base_report["error"] = str(exc)
        return base_report, None

    base_report["coverage_ratio"] = coverage.coverage_ratio
    base_report["total_chars"] = coverage.total_chars
    base_report["required_total_chars"] = coverage.required_total
    req_ratio = (
        (coverage.required_total - len(coverage.required_missing)) / coverage.required_total
        if coverage.required_total
        else 0.0
    )
    base_report["required_coverage_ratio"] = round(req_ratio, 4)
    missing = list(dict.fromkeys([*coverage.missing_cmap, *coverage.missing_render]))
    base_report["missing_chars"] = missing
    base_report["required_missing_chars"] = list(coverage.required_missing)
    base_report["borrowed_chars"] = list(coverage.borrowed_punct)

    if not coverage.accepted_with_fallback:
        base_report["reason_code"] = "missing_vietnamese_glyphs"
        sample = " ".join(coverage.required_missing[:20])
        base_report["error"] = (
            f"Font lacks complete required Vietnamese/ASCII glyph coverage "
            f"({req_ratio * 100:.1f}%, missing {len(coverage.required_missing)} required char(s): {sample})."
        )
        return base_report, None

    base_report["ok"] = True
    return base_report, raw_bytes


def _borrow_warning_message(borrowed_chars: list[str], borrow_id: str) -> str:
    borrowed_sample = " ".join(borrowed_chars)
    return (
        f"Font lacks {len(borrowed_chars)} rare comic punctuation glyph(s) ({borrowed_sample}); "
        f"Kannimy will borrow them from '{borrow_id}' at the same font size with baseline alignment."
    )


def validate_custom_font_file(
    font_path: str | Path,
    *,
    weight: str = "regular",
    builtin_registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only strict validation of a user-supplied .ttf/.otf font file."""
    norm_weight = str(weight or "regular").strip().lower()
    report, _ = _inspect_custom_font_internal(font_path)
    if norm_weight not in VALID_WEIGHTS:
        report["ok"] = False
        report["reason_code"] = "invalid_weight"
        report["borrowed_from_font_id"] = None
        report["warnings"] = []
        report["error"] = f"Unsupported weight {weight!r}. Expected one of: {', '.join(VALID_WEIGHTS)}."
        return report
    if report.get("ok") and report.get("borrowed_chars"):
        try:
            breg = FontRegistry(registry_path=builtin_registry_path, include_user_fonts=False)
            borrow_id = breg.verify_borrow_fallback(
                report["borrowed_chars"],
                weight=norm_weight,
                verify_sha256=True,
            )
            report["borrowed_from_font_id"] = borrow_id
            report["warnings"].append(_borrow_warning_message(report["borrowed_chars"], borrow_id))
        except FontRegistryError as exc:
            report["ok"] = False
            report["reason_code"] = "builtin_fallback_unavailable"
            report["borrowed_from_font_id"] = None
            report["warnings"] = []
            report["error"] = (
                f"Built-in fallback font is unavailable or failed integrity verification: {exc}"
            )
    return report


def _rejected_payload(
    report: dict[str, Any],
    *,
    registry: FontRegistry,
    user_fonts_dir: Path,
    reason_code: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "status": "REJECTED",
        "added": False,
        "fallback_used": True,
        "reason_code": reason_code or report.get("reason_code"),
        "error": error or report.get("error"),
        "accepted_formats": list(SUPPORTED_FONT_EXTENSIONS),
        "detected_format": report.get("detected_format"),
        "coverage_ratio": report.get("coverage_ratio"),
        "required_coverage_ratio": report.get("required_coverage_ratio"),
        "missing_chars": report.get("missing_chars", []),
        "required_missing_chars": report.get("required_missing_chars", []),
        "borrowed_chars": report.get("borrowed_chars", []),
        "borrowed_from_font_id": None,
        "warnings": [],
        "builtin_default_font_id": registry.builtin_default_font_id,
        "active_default_font_id": registry.default_font_id,
        "user_default_font_id": registry.user_default_font_id,
        "user_fonts_dir": str(user_fonts_dir),
    }


def _choose_auto_font_id(
    base_slug: str,
    raw_sha256: str,
    weight: str,
    resolved_family: str,
    *,
    builtin_ids: frozenset[str],
    user_fonts: dict[str, Any],
) -> str:
    candidate = f"{base_slug}_custom" if base_slug in builtin_ids else base_slug
    if candidate not in user_fonts:
        return candidate
    existing = user_fonts[candidate] if isinstance(user_fonts[candidate], dict) else {}
    existing_weights = existing.get("weights") if isinstance(existing.get("weights"), dict) else {}
    existing_sha_map = existing.get("sha256") if isinstance(existing.get("sha256"), dict) else {}
    existing_sha = str(existing_sha_map.get(weight, "")).lower()
    # Idempotent re-add of the exact same bytes for the same weight.
    if existing_sha == raw_sha256:
        return candidate
    # Attach missing bold weight only when family matches and bold slot is currently empty.
    if (
        weight == "bold"
        and "bold" not in existing_weights
        and "regular" in existing_weights
        and str(existing.get("family") or "").strip().lower() == resolved_family.lower()
    ):
        return candidate
    idx = 2
    while True:
        alt = f"{candidate[:42]}_{idx}"
        if alt not in builtin_ids:
            if alt not in user_fonts:
                return alt
            alt_entry = user_fonts[alt] if isinstance(user_fonts[alt], dict) else {}
            alt_sha_map = alt_entry.get("sha256")
            alt_sha = str(alt_sha_map.get(weight, "")).lower() if isinstance(alt_sha_map, dict) else ""
            if alt_sha == raw_sha256:
                return alt
        idx += 1


def _validate_existing_entry_for_update(target_id: str, existing_entry: Any) -> dict[str, Any]:
    """Validate nested maps of an existing registry entry BEFORE writing any font binary."""
    if not isinstance(existing_entry, dict):
        raise FontRegistryError(
            f"Existing registry entry '{target_id}' is malformed (expected object); refusing to update."
        )
    for map_key in ("weights", "sha256", "original_filenames"):
        if map_key in existing_entry and not isinstance(existing_entry[map_key], dict):
            raise FontRegistryError(
                f"Existing registry entry '{target_id}' has malformed '{map_key}' map; refusing to update."
            )
    weights_map = existing_entry.get("weights")
    if isinstance(weights_map, dict) and any(not isinstance(k, str) or not isinstance(v, str) for k, v in weights_map.items()):
        raise FontRegistryError(
            f"Existing registry entry '{target_id}' contains non-string 'weights' entry; refusing to update."
        )
    sha_map = existing_entry.get("sha256")
    if isinstance(sha_map, dict) and any(not isinstance(k, str) or not isinstance(v, str) for k, v in sha_map.items()):
        raise FontRegistryError(
            f"Existing registry entry '{target_id}' contains non-string 'sha256' entry; refusing to update."
        )
    if "fallback_ids" in existing_entry:
        fb_val = existing_entry["fallback_ids"]
        if not isinstance(fb_val, list) or not all(isinstance(x, str) for x in fb_val):
            raise FontRegistryError(
                f"Existing registry entry '{target_id}' has malformed 'fallback_ids' list; refusing to update."
            )
    if "borrowed_chars" in existing_entry:
        bc_val = existing_entry["borrowed_chars"]
        if not isinstance(bc_val, dict):
            raise FontRegistryError(
                f"Existing registry entry '{target_id}' has malformed 'borrowed_chars' map; refusing to update."
            )
        for bw_key, bw_chars in bc_val.items():
            if not isinstance(bw_key, str) or bw_key.strip().lower() not in VALID_WEIGHTS:
                raise FontRegistryError(
                    f"Existing registry entry '{target_id}' has invalid weight key {bw_key!r} in 'borrowed_chars'."
                )
            if not isinstance(bw_chars, list) or not all(
                isinstance(c, str) and len(c) == 1 and c in BORROWABLE_COMIC_PUNCT_SET for c in bw_chars
            ):
                raise FontRegistryError(
                    f"Existing registry entry '{target_id}' has malformed 'borrowed_chars' list for weight '{bw_key}'."
                )
    fam_val = existing_entry.get("family")
    if fam_val is not None and not isinstance(fam_val, str):
        raise FontRegistryError(
            f"Existing registry entry '{target_id}' has malformed 'family' field; refusing to update."
        )
    existing_entry.setdefault("weights", {})
    existing_entry.setdefault("sha256", {})
    existing_entry.setdefault("original_filenames", {})
    existing_entry.setdefault("fallback_ids", [])
    existing_entry.setdefault("borrowed_chars", {})
    return existing_entry


def add_user_font(
    font_path: str | Path,
    *,
    font_id: str | None = None,
    family: str | None = None,
    weight: str = "regular",
    set_default: bool = True,
    user_fonts_dir: str | Path | None = None,
    builtin_registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Validate and install a user-supplied .ttf/.otf font into the per-user font registry.
    Never modifies repo assets/ or installed wheel files. On rejection, leaves registry untouched.
    """
    uf_dir = get_user_fonts_dir(user_fonts_dir)
    reg = FontRegistry(
        registry_path=builtin_registry_path,
        user_fonts_dir=uf_dir,
        include_user_fonts=True,
    )

    norm_weight = str(weight or "regular").strip().lower()
    if norm_weight not in VALID_WEIGHTS:
        return _rejected_payload(
            {},
            registry=reg,
            user_fonts_dir=uf_dir,
            reason_code="invalid_weight",
            error=f"Unsupported weight {weight!r}. Expected one of: {', '.join(VALID_WEIGHTS)}.",
        )

    report, raw_bytes = _inspect_custom_font_internal(font_path)
    if not report["ok"] or raw_bytes is None:
        return _rejected_payload(report, registry=reg, user_fonts_dir=uf_dir)

    borrow_id = reg.builtin_default_font_id
    borrowed_chars = list(report.get("borrowed_chars", []))
    if borrowed_chars:
        try:
            borrow_id = reg.verify_borrow_fallback(
                borrowed_chars,
                weight=norm_weight,
                verify_sha256=True,
            )
            report["borrowed_from_font_id"] = borrow_id
            report["warnings"].append(_borrow_warning_message(borrowed_chars, borrow_id))
        except FontRegistryError as exc:
            return _rejected_payload(
                report,
                registry=reg,
                user_fonts_dir=uf_dir,
                reason_code="builtin_fallback_unavailable",
                error=f"Built-in fallback font '{borrow_id}' is unavailable or failed integrity verification: {exc}",
            )

    try:
        with _locked_user_registry(uf_dir):
            created_new_file: Path | None = None
            committed = False
            old_weight_rel: str | None = None
            referenced_before: set[str] = set()
            try:
                user_data = load_user_registry_data(uf_dir)

                resolved_family = (family or report["family"] or Path(str(font_path)).stem).strip()
                if font_id is not None:
                    try:
                        target_id = validate_font_id(font_id)
                    except FontRegistryError as exc:
                        return _rejected_payload(
                            report,
                            registry=reg,
                            user_fonts_dir=uf_dir,
                            reason_code="invalid_font_id",
                            error=str(exc),
                        )
                    if target_id in reg.builtin_font_ids:
                        return _rejected_payload(
                            report,
                            registry=reg,
                            user_fonts_dir=uf_dir,
                            reason_code="builtin_id_conflict",
                            error=f"Font ID '{target_id}' is reserved for a built-in Kannimy font. Choose another ID.",
                        )
                else:
                    target_id = _choose_auto_font_id(
                        slugify_font_id(resolved_family),
                        report["sha256"],
                        norm_weight,
                        resolved_family,
                        builtin_ids=reg.builtin_font_ids,
                        user_fonts=user_data["fonts"],
                    )

                # Validate existing entry schema BEFORE writing any new font binary (A04).
                if target_id in user_data["fonts"]:
                    existing_entry = _validate_existing_entry_for_update(target_id, user_data["fonts"][target_id])
                else:
                    existing_entry = {
                        "family": resolved_family,
                        "license": "USER_PROVIDED",
                        "weights": {},
                        "sha256": {},
                        "original_filenames": {},
                        "fallback_ids": [borrow_id],
                        "borrowed_chars": {},
                    }
                if family is not None or not existing_entry.get("family"):
                    existing_entry["family"] = resolved_family

                ext = report["extension"]
                sha12 = report["sha256"][:12]
                rel_font_file = f"files/{target_id}/{norm_weight}-{sha12}{ext}"
                _check_no_reparse_ancestors(uf_dir, "user_fonts_dir")
                dest_file = uf_dir / "files" / target_id / f"{norm_weight}-{sha12}{ext}"
                _check_no_reparse_ancestors(dest_file, f"user font destination '{dest_file.name}'")
                ensure_within_dir(dest_file, uf_dir, label="user font destination")

                # Collect every currently referenced relative file path while holding the lock.
                for f_info in user_data["fonts"].values():
                    if isinstance(f_info, dict) and isinstance(f_info.get("weights"), dict):
                        for rv in f_info["weights"].values():
                            if isinstance(rv, str):
                                referenced_before.add(rv.replace("\\", "/"))

                if dest_file.exists():
                    if not dest_file.is_file():
                        raise FontRegistryError(f"Font destination path is not a regular file: {dest_file.name}")
                    existing_dest_sha = hashlib.sha256(
                        _read_bounded_bytes(dest_file, MAX_FONT_FILE_BYTES)
                    ).hexdigest().lower()
                    if existing_dest_sha != report["sha256"]:
                        raise FontRegistryError(
                            f"Existing content-addressed font file hash mismatch for '{dest_file.name}'."
                        )
                else:
                    _atomic_write_bytes(dest_file, raw_bytes)
                    created_new_file = dest_file
                    written_sha = hashlib.sha256(
                        _read_bounded_bytes(dest_file, MAX_FONT_FILE_BYTES)
                    ).hexdigest().lower()
                    if written_sha != report["sha256"]:
                        raise FontRegistryError("Written font binary SHA-256 verification failed before registry commit.")

                old_weights = existing_entry["weights"]
                if isinstance(old_weights.get(norm_weight), str):
                    old_weight_rel = old_weights[norm_weight].replace("\\", "/")

                existing_entry["weights"][norm_weight] = rel_font_file
                existing_entry["sha256"][norm_weight] = report["sha256"]
                existing_entry["original_filenames"][norm_weight] = Path(str(font_path)).name
                existing_entry["borrowed_chars"][norm_weight] = borrowed_chars
                fb_norm = [x.strip().lower() for x in existing_entry.get("fallback_ids", []) if x.strip()]
                if borrow_id not in fb_norm:
                    fb_norm.append(borrow_id)
                existing_entry["fallback_ids"] = fb_norm
                existing_entry["detected_format"] = report["detected_format"]
                existing_entry["is_variable"] = False
                existing_entry["vietnamese_coverage"] = {
                    "ratio": report["coverage_ratio"],
                    "required_ratio": report["required_coverage_ratio"],
                    "total_chars": report["total_chars"],
                    "required_total": report["required_total_chars"],
                }
                existing_entry["updated_at"] = datetime.now(timezone.utc).isoformat()
                user_data["fonts"][target_id] = existing_entry

                if set_default:
                    user_data["active_default_font_id"] = target_id

                # Single commit point: registry.json flips atomically only AFTER the new binary is verified on disk.
                _atomic_write_json(uf_dir / "registry.json", user_data)
                committed = True

                # Best-effort cleanup of the superseded binary only AFTER registry commit succeeded.
                if old_weight_rel and old_weight_rel != rel_font_file:
                    still_used = False
                    for f_info in user_data["fonts"].values():
                        if isinstance(f_info, dict) and isinstance(f_info.get("weights"), dict):
                            if any(
                                isinstance(rv, str) and rv.replace("\\", "/") == old_weight_rel
                                for rv in f_info["weights"].values()
                            ):
                                still_used = True
                                break
                    if not still_used:
                        try:
                            old_path = _validate_safe_rel_path(uf_dir, old_weight_rel, "old user font binary")
                            if old_path.is_file():
                                old_path.unlink(missing_ok=True)
                        except (FontRegistryError, OSError):
                            pass
            except BaseException:
                # Roll back ONLY inside the write lock so a concurrent committed add cannot lose its binary (A03).
                if (
                    not committed
                    and created_new_file is not None
                    and rel_font_file not in referenced_before
                    and created_new_file.is_file()
                    and not _is_reparse_point(created_new_file)
                ):
                    try:
                        created_new_file.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise
    except FontRegistryError as exc:
        msg_l = str(exc).lower()
        reason = "registry_corrupt" if ("registry" in msg_l or "malformed" in msg_l) else "storage_error"
        return _rejected_payload(
            report,
            registry=reg,
            user_fonts_dir=uf_dir,
            reason_code=reason,
            error=str(exc),
        )
    except (PathSecurityError, OSError) as exc:
        return _rejected_payload(
            report,
            registry=reg,
            user_fonts_dir=uf_dir,
            reason_code="storage_error",
            error=str(exc),
        )

    refreshed = FontRegistry(
        registry_path=builtin_registry_path,
        user_fonts_dir=uf_dir,
        include_user_fonts=True,
    )
    env_override = refreshed.env_default_font_override
    return {
        "status": "OK",
        "added": True,
        "font_id": target_id,
        "family": existing_entry["family"],
        "weight": norm_weight,
        "detected_format": report["detected_format"],
        "extension": ext,
        "sha256": report["sha256"],
        "stored_path": str(dest_file),
        "coverage_ratio": report["coverage_ratio"],
        "required_coverage_ratio": report["required_coverage_ratio"],
        "borrowed_chars": borrowed_chars,
        "borrowed_from_font_id": borrow_id if borrowed_chars else None,
        "is_variable": bool(report["is_variable"]),
        "set_as_default": bool(set_default),
        "active_default_font_id": refreshed.default_font_id,
        "builtin_default_font_id": refreshed.builtin_default_font_id,
        "env_override_active": bool(env_override and set_default and env_override != target_id),
        "env_override_font_id": env_override,
        "warnings": list(report["warnings"]),
        "user_fonts_dir": str(uf_dir),
    }


def list_fonts(
    *,
    user_fonts_dir: str | Path | None = None,
    builtin_registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """List built-in and user-installed fonts along with effective default resolution."""
    uf_dir = get_user_fonts_dir(user_fonts_dir)
    reg = FontRegistry(
        registry_path=builtin_registry_path,
        user_fonts_dir=uf_dir,
        include_user_fonts=True,
    )
    effective_default = reg.default_font_id
    items: list[dict[str, Any]] = []
    for fid in reg.available_fonts():
        entry = reg.get(fid)
        files_ok = all(p.is_file() for p in entry.weights.values())
        items.append({
            "font_id": entry.font_id,
            "family": entry.family,
            "source": entry.source,
            "license": entry.license,
            "weights": sorted(entry.weights),
            "fallback_ids": list(entry.fallback_ids),
            "borrowed_chars": {k: list(v) for k, v in sorted(entry.borrowed_chars.items())},
            "files_ok": files_ok,
            "is_default": entry.font_id == effective_default,
            "is_builtin_default": entry.font_id == reg.builtin_default_font_id,
        })
    return {
        "status": "OK",
        "accepted_formats": list(SUPPORTED_FONT_EXTENSIONS),
        "active_default_font_id": effective_default,
        "builtin_default_font_id": reg.builtin_default_font_id,
        "user_default_font_id": reg.user_default_font_id,
        "env_override_font_id": reg.env_default_font_override,
        "user_fonts_dir": str(uf_dir),
        "user_registry_error": reg.user_registry_error,
        "fallback_notice": reg.default_fallback_notice,
        "fonts": items,
    }


def set_active_default_font(
    font_id: str,
    *,
    user_fonts_dir: str | Path | None = None,
    builtin_registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Set the active default font ID (built-in or user-installed) inside the write lock."""
    uf_dir = get_user_fonts_dir(user_fonts_dir)
    target_id = str(font_id or "").strip().lower()
    with _locked_user_registry(uf_dir):
        reg = FontRegistry(
            registry_path=builtin_registry_path,
            user_fonts_dir=uf_dir,
            include_user_fonts=True,
        )
        entry = reg.get(target_id)
        for w_key in entry.weights:
            reg.load_pillow_font(16, font_id=entry.font_id, weight=w_key, verify_sha256=True)

        user_data = load_user_registry_data(uf_dir)
        user_data["active_default_font_id"] = (
            None if entry.font_id == reg.builtin_default_font_id else entry.font_id
        )
        _atomic_write_json(uf_dir / "registry.json", user_data)

    refreshed = FontRegistry(
        registry_path=builtin_registry_path,
        user_fonts_dir=uf_dir,
        include_user_fonts=True,
    )
    return {
        "status": "OK",
        "active_default_font_id": refreshed.default_font_id,
        "selected_font_id": entry.font_id,
        "builtin_default_font_id": refreshed.builtin_default_font_id,
        "env_override_font_id": refreshed.env_default_font_override,
        "user_fonts_dir": str(uf_dir),
    }


def reset_active_default_font(
    *,
    user_fonts_dir: str | Path | None = None,
    builtin_registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Reset the active default font back to Kannimy's built-in default (keeps installed user fonts)."""
    uf_dir = get_user_fonts_dir(user_fonts_dir)
    _check_no_reparse_ancestors(uf_dir, "user_fonts_dir")
    reg_path = uf_dir / "registry.json"
    if reg_path.exists() or reg_path.is_symlink():
        with _locked_user_registry(uf_dir):
            user_data = load_user_registry_data(uf_dir)
            user_data["active_default_font_id"] = None
            _atomic_write_json(reg_path, user_data)
    refreshed = FontRegistry(
        registry_path=builtin_registry_path,
        user_fonts_dir=uf_dir,
        include_user_fonts=True,
    )
    return {
        "status": "OK",
        "active_default_font_id": refreshed.default_font_id,
        "builtin_default_font_id": refreshed.builtin_default_font_id,
        "env_override_font_id": refreshed.env_default_font_override,
        "user_fonts_dir": str(uf_dir),
    }


def _verify_removal_tree_safe(font_dir: Path, uf_dir: Path, target_id: str) -> None:
    """Validate folder and every descendant before registry commit so remove never fails half-way."""
    _check_no_reparse_ancestors(font_dir, f"user font dir '{target_id}'")
    ensure_within_dir(font_dir, uf_dir, label="user font removal dir")
    if font_dir.is_dir():
        for root_str, dirnames, filenames in os.walk(font_dir, followlinks=False):
            root_p = Path(root_str)
            for name in (*dirnames, *filenames):
                child = root_p / name
                _check_not_reparse(child, f"user font entry '{child.name}'")
                ensure_within_dir(child, uf_dir, label="user font removal entry")


def remove_user_font(
    font_id: str,
    *,
    user_fonts_dir: str | Path | None = None,
    builtin_registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Remove a user-installed font after pre-commit path safety checks and reset default if active."""
    uf_dir = get_user_fonts_dir(user_fonts_dir)
    target_id = validate_font_id(font_id)
    cleanup_warning: str | None = None
    with _locked_user_registry(uf_dir):
        reg = FontRegistry(
            registry_path=builtin_registry_path,
            user_fonts_dir=uf_dir,
            include_user_fonts=True,
        )
        if target_id in reg.builtin_font_ids:
            raise FontRegistryError(f"Cannot remove built-in Kannimy font '{target_id}'.")

        user_data = load_user_registry_data(uf_dir)
        if target_id not in user_data["fonts"]:
            raise FontRegistryError(f"User font '{target_id}' not found in {uf_dir}.")

        font_dir = uf_dir / "files" / target_id
        if font_dir.exists() or font_dir.is_symlink():
            _verify_removal_tree_safe(font_dir, uf_dir, target_id)

        user_data["fonts"].pop(target_id, None)
        was_default = user_data.get("active_default_font_id") == target_id
        if was_default:
            user_data["active_default_font_id"] = None
        _atomic_write_json(uf_dir / "registry.json", user_data)

        if font_dir.is_dir():
            try:
                shutil.rmtree(font_dir)
            except OSError as exc:
                cleanup_warning = f"Registry updated, but font directory could not be deleted yet: {exc}"

    refreshed = FontRegistry(
        registry_path=builtin_registry_path,
        user_fonts_dir=uf_dir,
        include_user_fonts=True,
    )
    payload: dict[str, Any] = {
        "status": "OK",
        "removed_font_id": target_id,
        "was_default": was_default,
        "active_default_font_id": refreshed.default_font_id,
        "builtin_default_font_id": refreshed.builtin_default_font_id,
        "user_fonts_dir": str(uf_dir),
    }
    if cleanup_warning:
        payload["cleanup_warning"] = cleanup_warning
    return payload
