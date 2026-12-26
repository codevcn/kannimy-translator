"""Strict 1-to-1 region_id translation response validator (C12, T1-B06)."""

from __future__ import annotations

import json
import unicodedata
from typing import Any

from pydantic import ValidationError

from ..contracts import (
    PronounUpdateProposal,
    TranslationRequest,
    TranslationResponse,
    TranslationResponseItem,
)

UNCONTROLLED_PROSE_INDICATORS = (
    "here is your translation",
    "here are the translations",
    "sure, i can help",
    "certainly!",
    "hope this helps",
    "as requested",
    "i have translated",
    "dưới đây là bản dịch",
    "bản dịch của bạn đây",
)


class TranslationValidationError(ValueError):
    """Base error for strict translation response validation failures."""


class MissingRegionIdError(TranslationValidationError):
    pass


class UnknownRegionIdError(TranslationValidationError):
    pass


class DuplicateRegionIdError(TranslationValidationError):
    pass


class MalformedJsonError(TranslationValidationError):
    pass


class StaleResponseError(TranslationValidationError):
    pass


class InvalidTranslationTypeError(TranslationValidationError):
    pass


class UncontrolledProseError(TranslationValidationError):
    pass


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise MalformedJsonError(f"Duplicate JSON object key detected: '{k}'")
        obj[k] = v
    return obj


class StrictTranslationValidator:
    """
    Enforces strict 1-to-1 mapping by region_id (NEVER array index).
    - Requires schema_version == 'kannimy-translation-response/1.0'
    - Requires exact request_id and artifact_sha256 match
    - Rejects duplicate JSON keys, malformed JSON, leading/trailing prose, wrong types
    - Rejects empty / whitespace-only translation strings (T1-B06)
    - Rejects missing, unknown, and duplicate region_ids
    - Preserves valid translations identical to source_text (e.g. 'Hinoka', 'OK')
    """

    @classmethod
    def clean_json_payload(cls, raw_output: str) -> str:
        cleaned = raw_output.strip()
        if not cleaned:
            raise MalformedJsonError("Empty translation response.")

        lines = cleaned.splitlines()
        first_line = lines[0].strip().lower()
        last_line = lines[-1].strip().lower()

        if any(ind in first_line for ind in UNCONTROLLED_PROSE_INDICATORS):
            raise UncontrolledProseError(f"Leading conversational prose rejected: '{first_line[:60]}'")
        if any(ind in last_line for ind in UNCONTROLLED_PROSE_INDICATORS):
            raise UncontrolledProseError(f"Trailing conversational prose rejected: '{last_line[:60]}'")

        if cleaned.startswith("```"):
            if lines[-1].strip() != "```":
                raise UncontrolledProseError("Trailing prose detected after closing code fence.")
            fence_body = "\n".join(lines[1:-1]).strip()
            if "```" in fence_body:
                raise UncontrolledProseError("Multiple or embedded markdown code fences rejected.")
            cleaned = fence_body

        if not cleaned.startswith("{") or not cleaned.endswith("}"):
            raise UncontrolledProseError("Response must be a single JSON object with no surrounding prose.")
        return cleaned

    @classmethod
    def parse_and_validate(
        cls,
        request: TranslationRequest,
        raw_or_parsed: str | dict[str, Any] | TranslationResponse,
    ) -> TranslationResponse:
        if isinstance(raw_or_parsed, TranslationResponse):
            parsed: dict[str, Any] = raw_or_parsed.model_dump()
        elif isinstance(raw_or_parsed, dict):
            parsed = raw_or_parsed
        elif isinstance(raw_or_parsed, str):
            cleaned = cls.clean_json_payload(raw_or_parsed)
            try:
                loaded = json.loads(cleaned, object_pairs_hook=_reject_duplicate_json_keys)
            except MalformedJsonError:
                raise
            except json.JSONDecodeError as exc:
                raise MalformedJsonError(f"Invalid JSON in translation response: {exc}") from exc
            if not isinstance(loaded, dict):
                raise MalformedJsonError(f"Expected JSON object at root, got {type(loaded).__name__}")
            parsed = loaded
        else:
            raise InvalidTranslationTypeError(f"Unsupported response type: {type(raw_or_parsed).__name__}")

        if parsed.get("schema_version") != "kannimy-translation-response/1.0":
            raise StaleResponseError(
                f"Invalid or missing schema_version: expected 'kannimy-translation-response/1.0', got {parsed.get('schema_version')!r}"
            )
        if parsed.get("request_id") != request.request_id:
            raise StaleResponseError(
                f"request_id mismatch: expected '{request.request_id}', got {parsed.get('request_id')!r}"
            )
        if str(parsed.get("artifact_sha256", "")).lower() != request.artifact_sha256.lower():
            raise StaleResponseError(
                f"Stale or mismatched artifact_sha256: expected '{request.artifact_sha256}', got {parsed.get('artifact_sha256')!r}"
            )

        extra_root = set(parsed.keys()) - {
            "schema_version",
            "request_id",
            "artifact_sha256",
            "translations",
            "pronoun_updates",
        }
        if extra_root:
            raise MalformedJsonError(f"Unexpected root keys in translation response: {sorted(extra_root)}")

        raw_items = parsed.get("translations")
        if not isinstance(raw_items, list):
            raise MalformedJsonError(f"'translations' must be a list, got {type(raw_items).__name__}")

        expected_ids = set(request.region_ids)
        seen_ids: set[str] = set()
        validated_items: list[TranslationResponseItem] = []

        for item in raw_items:
            if not isinstance(item, dict):
                raise MalformedJsonError(f"Each translation entry must be a JSON object, got {type(item).__name__}")
            rid = item.get("region_id")
            if not rid or not isinstance(rid, str):
                raise MalformedJsonError(f"Missing or non-string 'region_id': {item!r}")
            if rid not in expected_ids:
                raise UnknownRegionIdError(f"Unknown region_id '{rid}' not in request '{request.request_id}'.")
            if rid in seen_ids:
                raise DuplicateRegionIdError(f"Duplicate region_id '{rid}' in response.")
            seen_ids.add(rid)

            trans = item.get("translation")
            if trans is None or not isinstance(trans, str):
                raise InvalidTranslationTypeError(
                    f"'translation' for '{rid}' must be a string, got {type(trans).__name__}"
                )
            trans_nfc = unicodedata.normalize("NFC", trans).strip()
            if not trans_nfc:
                raise InvalidTranslationTypeError(
                    f"'translation' for '{rid}' cannot be empty or whitespace-only."
                )

            cont_from = item.get("continues_from")
            if cont_from is not None and (not isinstance(cont_from, str) or not cont_from.strip()):
                raise InvalidTranslationTypeError(
                    f"'continues_from' for '{rid}' must be a nonempty string or null, got {type(cont_from).__name__}"
                )

            validated_items.append(
                TranslationResponseItem(
                    region_id=rid,
                    translation=trans_nfc,
                    speaker=item.get("speaker"),
                    semantic_role=item.get("semantic_role"),
                    continues_from=cont_from.strip() if isinstance(cont_from, str) else None,
                )
            )

        missing = expected_ids - seen_ids
        if missing:
            sample = ", ".join(sorted(missing)[:5])
            raise MissingRegionIdError(
                f"Missing {len(missing)} requested region_id(s): [{sample}{'...' if len(missing) > 5 else ''}]"
            )

        raw_updates = parsed.get("pronoun_updates", [])
        if not isinstance(raw_updates, list):
            raise MalformedJsonError("'pronoun_updates' must be a list.")
        validated_updates: list[PronounUpdateProposal] = []
        for upd in raw_updates:
            try:
                validated_updates.append(PronounUpdateProposal.model_validate(upd))
            except ValidationError as exc:
                raise MalformedJsonError(f"Invalid pronoun_updates entry: {exc}") from exc

        return TranslationResponse(
            schema_version="kannimy-translation-response/1.0",
            request_id=request.request_id,
            artifact_sha256=request.artifact_sha256,
            translations=validated_items,
            pronoun_updates=validated_updates,
        )
