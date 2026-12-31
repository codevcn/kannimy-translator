"""Typed error hierarchy and exit-code mapping for kannimy-uploader."""

from __future__ import annotations

from typing import Any

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_INVALID = 2
EXIT_AUTH = 3
EXIT_REJECTED = 4
EXIT_UNCERTAIN = 6


class UploaderError(Exception):
    """Base error carrying structured CLI exit code, reason code, and locality semantics."""

    exit_code: int = EXIT_RUNTIME
    reason_code: str = "runtime_error"
    global_stop: bool = False
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        reason_code: str | None = None,
        exit_code: int | None = None,
        global_stop: bool | None = None,
        retryable: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        if reason_code is not None:
            self.reason_code = reason_code
        if exit_code is not None:
            self.exit_code = exit_code
        if global_stop is not None:
            self.global_stop = global_stop
        if retryable is not None:
            self.retryable = retryable
        self.details = dict(details) if details else {}

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error_type": type(self).__name__,
            "reason_code": self.reason_code,
            "message": self.message,
            "retryable": self.retryable,
            "global_stop": self.global_stop,
        }
        if self.provider:
            payload["provider"] = self.provider
        if self.details:
            payload.update(self.details)
        return payload


class InvalidArgumentError(UploaderError, ValueError):
    exit_code = EXIT_INVALID
    reason_code = "invalid_argument"
    global_stop = True


class PreUploadGateError(UploaderError):
    exit_code = EXIT_INVALID
    reason_code = "preflight_failed"
    global_stop = True


class NeedsReviewError(PreUploadGateError):
    exit_code = EXIT_INVALID
    reason_code = "needs_review"
    global_stop = True


class PathSecurityError(PreUploadGateError):
    exit_code = EXIT_INVALID
    reason_code = "path_security_violation"
    global_stop = True


class IntegrityError(PreUploadGateError):
    exit_code = EXIT_INVALID
    reason_code = "integrity_violation"
    global_stop = True


class UnsupportedCapabilityError(UploaderError):
    exit_code = EXIT_INVALID
    reason_code = "unsupported_capability"
    global_stop = True


class AuthRequiredError(UploaderError):
    exit_code = EXIT_AUTH
    reason_code = "auth_required"
    global_stop = True


class RemoteRejectedError(UploaderError):
    exit_code = EXIT_REJECTED
    reason_code = "remote_rejected"
    global_stop = False


class RemoteConflictError(RemoteRejectedError):
    exit_code = EXIT_REJECTED
    reason_code = "remote_conflict"
    global_stop = False


class InsufficientStorageError(RemoteRejectedError):
    exit_code = EXIT_REJECTED
    reason_code = "insufficient_storage"
    global_stop = True


class ServiceUnavailableError(RemoteRejectedError):
    exit_code = EXIT_REJECTED
    reason_code = "service_unavailable"
    global_stop = True
    retryable = True


class UncertainStateError(UploaderError):
    exit_code = EXIT_UNCERTAIN
    reason_code = "uncertain_state"
    global_stop = True


class UploadLockError(UploaderError):
    exit_code = EXIT_RUNTIME
    reason_code = "chapter_locked"
    global_stop = False


class BinaryNotFoundError(UploaderError):
    exit_code = EXIT_RUNTIME
    reason_code = "binary_not_found"
    global_stop = True


class BinaryIncompatibleError(UploaderError):
    exit_code = EXIT_RUNTIME
    reason_code = "binary_incompatible"
    global_stop = True


class SubprocessTimeoutError(UploaderError):
    exit_code = EXIT_RUNTIME
    reason_code = "subprocess_timeout"
    global_stop = False
    retryable = True


class BackendParseError(UploaderError):
    exit_code = EXIT_RUNTIME
    reason_code = "backend_parse_error"
    global_stop = False


class ArchiveValidationError(UploaderError):
    exit_code = EXIT_INVALID
    reason_code = "archive_invalid"
    global_stop = False


class UpdateAvailableError(UploaderError):
    exit_code = EXIT_RUNTIME
    reason_code = "update_available"
    global_stop = True
