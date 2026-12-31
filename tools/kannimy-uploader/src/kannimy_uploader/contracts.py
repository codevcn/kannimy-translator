"""Provider-agnostic upload contracts and unified result models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field

ChapterStatus = Literal[
    "PLANNED",
    "UPLOADED",
    "DUPLICATE",
    "SKIPPED",
    "FAILED",
    "UNCERTAIN",
    "NOT_ATTEMPTED",
]

LedgerStatus = Literal[
    "PACKED",
    "UPLOADING",
    "SESSION_OPEN",
    "SCAN_PENDING",
    "UPLOADED",
    "DUPLICATE",
    "FAILED_RETRYABLE",
    "FAILED_PERMANENT",
    "CONFLICT",
    "UNCERTAIN",
]

BatchStatus = Literal[
    "OK",
    "DRY_RUN",
    "GATE_FAILED",
    "PARTIAL_FAILURE",
    "FAILED",
    "UNCERTAIN",
]


def canonicalize_server_identity(raw: str) -> str:
    """Canonicalize scheme/host/default-port while preserving case-sensitive URL path segments."""
    clean = (raw or "").strip()
    if not clean:
        return ""
    parts = urlsplit(clean)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if not scheme or not host:
        return clean.rstrip("/")
    port = parts.port
    default_port = 443 if scheme == "https" else 80 if scheme == "http" else None
    host_fmt = f"[{host}]" if ":" in host else host
    netloc = f"{host_fmt}:{port}" if (port is not None and port != default_port) else host_fmt
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, parts.query, parts.fragment))


class ProviderCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supports_dry_run: bool = True
    supports_resume: bool = False
    supports_wait_scan: bool = False
    supports_overwrite: bool = False
    supports_targets: bool = False
    supports_duplicate_detection: bool = False
    artifact_format: str = "archive"
    auth_modes: list[str] = Field(default_factory=list)


class ProviderAvailability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    available: bool
    binary_path: str | None = None
    version: str | None = None
    reason: str | None = None
    compatible: bool = False


class AuthStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    authenticated: bool
    auth_type: str | None = None
    server_url: str | None = None
    username: str | None = None
    credential_store: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class UploadTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_id: str
    name: str
    target_type: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class UploadDestination(BaseModel):
    """Canonical destination identity used for ledger partitioning and staging paths."""

    model_config = ConfigDict(extra="forbid")

    provider_id: str = Field(min_length=1)
    server: str = ""
    profile: str = "default"
    target_id: str = ""

    def destination_key(self) -> str:
        """Deterministic filesystem-safe key preserving case-sensitive server base paths."""
        payload = {
            "provider_id": self.provider_id.strip().lower(),
            "server": canonicalize_server_identity(self.server),
            "profile": self.profile.strip().lower() or "default",
            "target_id": self.target_id.strip(),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]


class ChapterSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    series_dir: Path
    output_ns: str
    chapter_id: str | None = None
    chapter_ids: list[str] | None = None
    select_all: bool = False


class ValidatedChapter(BaseModel):
    """Immutable snapshot of a chapter that passed the fail-closed Pre-Upload Gate."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    series_dir: Path
    series_slug: str
    series_title: str
    chapter_id: str
    chapter_number: str
    chapter_title: str | None = None
    output_ns: str
    provider: str
    job_id: str
    artifact_sha256: str
    handoff_revision_sha256: str
    input_fingerprint: str
    page_count: int
    translated_files: list[str]
    translated_sha256: dict[str, str]
    has_cover: bool = False
    cover_filename: str | None = None
    cover_sha256: str | None = None
    preserved_region_count: int = 0
    needs_review_count: int = 0
    needs_review_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class UploadOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wait_scan: bool = True
    overwrite: bool = False
    keep_pack: bool = True
    continue_on_error: bool = False
    allow_needs_review: bool = False
    dry_run: bool = False
    timeout_pack_s: float = 300.0
    timeout_upload_s: float = 1800.0
    timeout_meta_s: float = 60.0


class PreparedArtifact(BaseModel):
    """Opaque provider-produced upload payload verified prior to remote mutation."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    provider_id: str
    artifact_path: Path
    relative_path: str
    archive_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=1)
    page_count: int = Field(ge=1)
    has_cover: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class DestinationUploadRecord(BaseModel):
    """Single destination entry inside `kannimy-upload-state/1.0` ledger (never stores secrets)."""

    model_config = ConfigDict(extra="forbid")

    destination_key: str
    provider_id: str
    server: str
    profile: str
    target_id: str
    series_slug: str
    chapter_id: str
    chapter_number: str
    output_ns: str
    source_artifact_sha256: str
    handoff_revision_sha256: str
    input_fingerprint: str
    archive_sha256: str | None = None
    archive_size_bytes: int | None = None
    archive_relative_path: str | None = None
    archive_pruned: bool = False
    overwrite_requested: bool = False
    upload_id: str | None = None
    status: LedgerStatus
    scan_status: str | None = None
    remote_receipt: dict[str, Any] | None = None
    last_error: str | None = None
    attempt_count: int = Field(default=0, ge=0)
    created_at: str
    updated_at: str


class UploadStateFile(BaseModel):
    """Per-chapter-namespace upload ledger persisted atomically."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["kannimy-upload-state/1.0"] = "kannimy-upload-state/1.0"
    provider_id: str
    series_slug: str
    chapter_id: str
    output_ns: str
    destinations: dict[str, DestinationUploadRecord] = Field(default_factory=dict)


class UploadResult(BaseModel):
    """Normalized outcome returned by provider `upload()` or `resume()`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "UPLOADED",
        "DUPLICATE",
        "SESSION_OPEN",
        "SCAN_PENDING",
        "FAILED_RETRYABLE",
        "FAILED_PERMANENT",
        "CONFLICT",
        "UNCERTAIN",
    ]
    upload_id: str | None = None
    archive_sha256: str | None = None
    scan_status: str | None = None
    remote_receipt: dict[str, Any] | None = None
    reason_code: str | None = None
    message: str | None = None
    global_stop: bool = False
    exit_code: int = 0


class ChapterUploadResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chapter_id: str
    chapter_number: str
    status: ChapterStatus
    reason_code: str | None = None
    message: str | None = None
    archive_sha256: str | None = None
    upload_id: str | None = None
    destination_key: str | None = None
    scan_status: str | None = None
    preserved_region_count: int = 0
    needs_review_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    remote_receipt: dict[str, Any] | None = None


class BatchSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requested: int
    planned: int = 0
    uploaded: int = 0
    duplicate: int = 0
    skipped: int = 0
    failed: int = 0
    uncertain: int = 0
    not_attempted: int = 0


class BatchUploadResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    service: str
    status: BatchStatus
    output_ns: str
    destination_key: str | None = None
    destination_summary: dict[str, str] | None = None
    warnings: list[str] = Field(default_factory=list)
    summary: BatchSummary
    results: list[ChapterUploadResult]
    exit_code: int = 0


@runtime_checkable
class UploadProvider(Protocol):
    """Plugin interface implemented by each external upload service."""

    provider_id: str
    capabilities: ProviderCapabilities

    def availability(self) -> ProviderAvailability: ...

    def resolve_destination(
        self,
        *,
        server: str | None,
        profile: str | None,
        target: str | None,
        require_target: bool = True,
    ) -> UploadDestination: ...

    def auth_status(self, destination: UploadDestination, *, timeout_s: float = 60.0) -> AuthStatus: ...

    def list_targets(self, destination: UploadDestination, *, timeout_s: float = 60.0) -> list[UploadTarget]: ...

    def prepare(
        self,
        chapter: ValidatedChapter,
        staging_dir: Path,
        *,
        timeout_s: float = 300.0,
    ) -> PreparedArtifact: ...

    def verify_artifact(self, chapter: ValidatedChapter, artifact: PreparedArtifact) -> None: ...

    def upload(
        self,
        artifact: PreparedArtifact,
        destination: UploadDestination,
        options: UploadOptions,
    ) -> UploadResult: ...

    def resume(
        self,
        state: DestinationUploadRecord,
        artifact_path: Path,
        destination: UploadDestination,
        options: UploadOptions,
    ) -> UploadResult: ...
