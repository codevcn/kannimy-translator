"""Centralized configuration, credential loading, and secret redaction."""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import Any, Literal, Mapping

from dotenv import dotenv_values

ProviderScope = Literal["modal", "kaggle", "huggingface"]

KNOWN_ENV_KEYS = (
    "MODAL_PROFILE",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_APP_NAME",
    "MODAL_VOLUME_NAME",
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "KAGGLE_CACHE_DATASET",
    "KAGGLE_WORKER_KERNEL",
    "HF_TOKEN",
    "HUGGING_FACE_ACCESS_TOKEN",
    "KANNIMY_DEFAULT_AGENT",
    "KANNIMY_DEFAULT_FONT",
    "KANNIMY_TARGET_LANG",
)

# Keys intentionally NOT loaded from .env into os.environ (managed by `kannimy fonts`;
# explicit shell env vars or CLI flags still override).
_NON_LOADED_DOTENV_KEYS = frozenset({"KANNIMY_DEFAULT_FONT"})

SECRET_ENV_KEYS = frozenset({
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
    "HF_TOKEN",
    "HUGGING_FACE_ACCESS_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
})

# Explicit allowlists per external provider subprocess (case-normalized uppercase).
_PROVIDER_ALLOWED_ENV: dict[ProviderScope, frozenset[str]] = {
    "modal": frozenset({"MODAL_PROFILE", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"}),
    "kaggle": frozenset({"KAGGLE_USERNAME", "KAGGLE_KEY"}),
    "huggingface": frozenset({"HF_TOKEN"}),
}

# Safe non-secret runtime variables allowed in extra_env for provider subprocesses.
_SAFE_EXTRA_ENV_KEYS = frozenset({
    "PYTHONUTF8",
    "PYTHONIOENCODING",
    "HF_HUB_DISABLE_TELEMETRY",
    "HF_HUB_OFFLINE",
    "KANNIMY_LOG_LEVEL",
    "KANNIMY_JOB_ID",
})

# Safe OS/runtime variables forwarded from host to child processes on Windows.
# Intentionally excludes PYTHONPATH so host paths/modules do not leak into isolated subprocesses.
_BASE_SAFE_ENV_KEYS = frozenset({
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOCALAPPDATA",
    "APPDATA",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "PYTHONUTF8",
    "PYTHONIOENCODING",
})

_SECRET_NAME_HINT_RE = re.compile(r"(TOKEN|SECRET|KEY|PASSWORD|CREDENTIAL|AUTH)", re.IGNORECASE)

_SECRET_PATTERNS = (
    re.compile(r"\b(ak-[A-Za-z0-9_\-]{12,})\b"),
    re.compile(r"\b(as-[A-Za-z0-9_\-]{12,})\b"),
    re.compile(r"\b(hf_[A-Za-z0-9]{16,})\b"),
    re.compile(r"\b(KGAT_[A-Za-z0-9]{16,})\b"),
)


class CredentialError(ValueError):
    """Raised when credential configuration is invalid or conflicting."""


def _normalize_env_map(env_map: Mapping[str, str]) -> dict[str, str]:
    """Normalize environment variable names uppercase (matching Windows semantics)."""
    normalized: dict[str, str] = {}
    for key, val in env_map.items():
        if not key or val is None:
            continue
        k_up = str(key).upper()
        v_str = str(val)
        if k_up in normalized and normalized[k_up] != v_str and k_up in SECRET_ENV_KEYS:
            raise CredentialError(f"Case-variant conflict detected for sensitive env key '{k_up}'.")
        normalized[k_up] = v_str
    return normalized


def find_project_root(start: Path | None = None) -> Path:
    """Locate the kannimy-translator repository root."""
    candidates = [start.resolve()] if start else [Path.cwd().resolve(), Path(__file__).resolve()]
    for base in candidates:
        for current in (base, *base.parents):
            if (current / "pyproject.toml").is_file() and (current / "configs" / "default.toml").is_file():
                return current
    raise FileNotFoundError("Could not locate kannimy-translator project root (missing pyproject.toml/configs/default.toml).")


def load_toml_config(path: str | Path) -> dict[str, Any]:
    """Load a UTF-8 TOML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    return tomllib.loads(cfg_path.read_text(encoding="utf-8"))


def load_default_render_min_font_size(config_path: str | Path | None = None) -> int:
    """Resolve canonical [rendering].min_font_size from configs/default.toml (C2)."""
    if config_path:
        path = Path(config_path)
    else:
        from .resources import resolve_resource_path

        path = resolve_resource_path("configs", "default.toml")
    raw = load_toml_config(path)
    rendering = raw.get("rendering")
    if not isinstance(rendering, dict) or "min_font_size" not in rendering:
        raise ValueError(f"Missing [rendering].min_font_size in {path}")
    val = rendering["min_font_size"]
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"Invalid [rendering].min_font_size in {path}: {val!r} (expected positive integer).")
    return val


def read_env_file(env_path: str | Path | None = None, *, root: Path | None = None) -> dict[str, str]:
    """Read key/value pairs from .env without mutating global os.environ."""
    path = Path(env_path) if env_path is not None else find_project_root(root) / ".env"
    if not path.is_file():
        return {}
    raw = dotenv_values(path, encoding="utf-8")
    return {str(k): str(v) for k, v in raw.items() if k and v is not None}


def resolve_hf_token(env_map: Mapping[str, str]) -> str | None:
    """
    Resolve canonical HF_TOKEN and fail fast if alias keys conflict.
    Checks case-insensitively across HF_TOKEN, HUGGING_FACE_ACCESS_TOKEN, and HUGGINGFACE_HUB_TOKEN.
    """
    norm = _normalize_env_map(env_map)
    found: dict[str, str] = {}
    for key in ("HF_TOKEN", "HUGGING_FACE_ACCESS_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = norm.get(key, "").strip()
        if val:
            found[key] = val
    if len(set(found.values())) > 1:
        raise CredentialError(
            "Conflicting values detected between Hugging Face token variables "
            f"({', '.join(sorted(found.keys()))}). Keep them identical or set only HF_TOKEN."
        )
    return next(iter(found.values()), None)


def load_kannimy_env(
    env_path: str | Path | None = None,
    *,
    root: Path | None = None,
    override: bool = False,
) -> dict[str, bool]:
    """
    Load .env BEFORE importing cloud provider SDKs (modal, kaggle, huggingface_hub).

    Returns only boolean presence flags for all 14 KNOWN_ENV_KEYS — never returns or logs secret values.
    """
    values = _normalize_env_map(read_env_file(env_path, root=root))
    host_norm = _normalize_env_map(os.environ)
    merged = {**host_norm, **values} if override else {**values, **host_norm}
    hf_token = resolve_hf_token(merged)

    for key, val in values.items():
        if key in _NON_LOADED_DOTENV_KEYS:
            continue
        if override or key not in host_norm:
            os.environ[key] = val

    if hf_token:
        if override or "HF_TOKEN" not in host_norm:
            os.environ["HF_TOKEN"] = hf_token

    return credential_presence_report(os.environ)


def credential_presence_report(env_map: Mapping[str, str] | None = None) -> dict[str, bool]:
    """Return boolean presence map for all 14 canonical KNOWN_ENV_KEYS without leaking values."""
    source = _normalize_env_map(env_map if env_map is not None else os.environ)
    return {k: bool(source.get(k, "").strip()) for k in KNOWN_ENV_KEYS}


def build_provider_env(
    provider: ProviderScope,
    env_map: Mapping[str, str] | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """
    Construct a minimal subprocess environment scoped strictly to one provider.
    Uses a strict case-insensitive allowlist for both host forwarding and extra_env.
    """
    if provider not in _PROVIDER_ALLOWED_ENV:
        raise ValueError(f"Unsupported provider scope: {provider!r}")

    source = _normalize_env_map(env_map if env_map is not None else os.environ)
    host_env = _normalize_env_map(base_env if base_env is not None else os.environ)

    scoped: dict[str, str] = {}
    for key in _BASE_SAFE_ENV_KEYS:
        if key in host_env:
            scoped[key] = host_env[key]
    scoped["PYTHONUTF8"] = "1"
    scoped["PYTHONIOENCODING"] = "utf-8"

    if provider == "huggingface":
        hf_token = resolve_hf_token(source)
        if hf_token:
            scoped["HF_TOKEN"] = hf_token
    else:
        for key in _PROVIDER_ALLOWED_ENV[provider]:
            val = source.get(key, "").strip()
            if val:
                scoped[key] = val

    if extra_env:
        allowed_extra = _PROVIDER_ALLOWED_ENV[provider] | _SAFE_EXTRA_ENV_KEYS
        for raw_key, val in extra_env.items():
            key_up = str(raw_key).upper()
            if key_up not in allowed_extra:
                raise CredentialError(
                    f"Refusing to inject disallowed env key '{raw_key}' into '{provider}' subprocess env."
                )
            scoped[key_up] = str(val)

    return scoped


def collect_secret_values(env_map: Mapping[str, str] | None = None) -> list[str]:
    """Return non-empty secret values (length >= 6) for internal redaction only."""
    source = env_map if env_map is not None else os.environ
    secrets: list[str] = []
    for key, val in source.items():
        k_up = str(key).upper()
        if k_up in SECRET_ENV_KEYS:
            s_val = str(val).strip()
            if len(s_val) >= 6:
                secrets.append(s_val)
    return sorted(set(secrets), key=len, reverse=True)


def redact_secrets(text: str, env_map: Mapping[str, str] | None = None) -> str:
    """Replace known secret values and common token prefixes with [REDACTED]."""
    out = str(text)
    for secret in collect_secret_values(env_map):
        if secret in out:
            out = out.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub("[REDACTED]", out)
    return out


def redact_mapping(data: Any, env_map: Mapping[str, str] | None = None) -> Any:
    """Recursively redact secrets inside nested dicts/lists for safe logging or reporting."""
    if isinstance(data, str):
        return redact_secrets(data, env_map)
    if isinstance(data, dict):
        sanitized: dict[Any, Any] = {}
        for k, v in data.items():
            if isinstance(k, str) and (k.upper() in SECRET_ENV_KEYS or _SECRET_NAME_HINT_RE.search(k)):
                sanitized[k] = "[REDACTED]" if v else ""
            else:
                sanitized[k] = redact_mapping(v, env_map)
        return sanitized
    if isinstance(data, list):
        return [redact_mapping(item, env_map) for item in data]
    if isinstance(data, tuple):
        return tuple(redact_mapping(item, env_map) for item in data)
    return data
