"""Typed error hierarchy and exit-code mapping for kannimy-crawler."""

from __future__ import annotations

from typing import Any

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_AMBIGUOUS = 2
EXIT_BLOCKED = 3


class CrawlerError(Exception):
    """Base error with structured CLI exit code and retryability metadata."""

    exit_code: int = EXIT_ERROR
    status_label: str = "ERROR"
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        retryable: bool | None = None,
        exit_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        if retryable is not None:
            self.retryable = retryable
        if exit_code is not None:
            self.exit_code = exit_code
        self.details = dict(details) if details else {}

    def to_payload(self, *, provider: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status_label,
            "error_type": type(self).__name__,
            "retryable": self.retryable,
            "message": self.message,
        }
        resolved_provider = provider or self.provider
        if resolved_provider:
            payload["provider"] = resolved_provider
        if self.details:
            payload.update(self.details)
        return payload


class InvalidArgumentError(CrawlerError, ValueError):
    """Invalid CLI argument or malformed input URL."""

    exit_code = EXIT_AMBIGUOUS
    status_label = "ERROR"
    retryable = False


class UnsupportedUrlError(CrawlerError, ValueError):
    """URL is valid HTTP(S) or input syntax but matches no registered provider."""

    exit_code = EXIT_AMBIGUOUS
    status_label = "ERROR"
    retryable = False


class UnsupportedCapabilityError(CrawlerError):
    """Provider does not support the requested operation."""

    exit_code = EXIT_AMBIGUOUS
    status_label = "ERROR"
    retryable = False


class AmbiguousTargetError(CrawlerError):
    """Multiple providers, chapters, or scanlation groups match the target."""

    exit_code = EXIT_AMBIGUOUS
    status_label = "AMBIGUOUS"
    retryable = False


class ChapterCollisionError(CrawlerError):
    """Two distinct chapter identities resolve to the same destination folder."""

    exit_code = EXIT_AMBIGUOUS
    status_label = "ERROR"
    retryable = False


class ChallengeBlockedError(CrawlerError):
    """Target site returned CAPTCHA, Cloudflare, or anti-bot challenge."""

    exit_code = EXIT_BLOCKED
    status_label = "BLOCKED"
    retryable = False


class InteractionRequiredError(CrawlerError):
    """External tool/site requires interactive browser action."""

    exit_code = EXIT_BLOCKED
    status_label = "BLOCKED"
    retryable = False


class AuthRequiredError(CrawlerError):
    """Target site requires user authentication/login."""

    exit_code = EXIT_BLOCKED
    status_label = "BLOCKED"
    retryable = False


class BinaryNotFoundError(CrawlerError):
    """Required external CLI binary is missing from env override and PATH."""

    exit_code = EXIT_ERROR
    status_label = "ERROR"
    retryable = False


class SubprocessTimeoutError(CrawlerError):
    """External CLI backend timed out and was terminated."""

    exit_code = EXIT_ERROR
    status_label = "ERROR"
    retryable = True


class BackendParseError(CrawlerError):
    """External CLI backend produced invalid or unexpected output."""

    exit_code = EXIT_ERROR
    status_label = "ERROR"
    retryable = False


class StagingValidationError(CrawlerError):
    """Fetched staging directory failed safety, ordering, or image validation."""

    exit_code = EXIT_ERROR
    status_label = "ERROR"
    retryable = False
