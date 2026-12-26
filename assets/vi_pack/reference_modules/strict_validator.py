"""Strict Structured Contract Validation for Chapter Translation Responses."""

import json
import re
from typing import Any

from kannan.translation.contracts import (
    BubbleTranslationItem,
    ChapterTranslationResponse,
    TranslationRequest,
)


class TranslationValidationError(Exception):
    """Base exception for all structured translation validation failures."""
    pass


class MissingBubbleIdError(TranslationValidationError):
    """Raised when one or more requested bubble IDs are missing from the LLM output."""
    pass


class UnknownBubbleIdError(TranslationValidationError):
    """Raised when the LLM hallucinates an unknown bubble ID not present in the request."""
    pass


class DuplicateBubbleIdError(TranslationValidationError):
    """Raised when the LLM outputs multiple translations for the same bubble ID."""
    pass


class MalformedJsonError(TranslationValidationError):
    """Raised when the LLM output contains invalid or unparseable JSON syntax."""
    pass


class ChapterIdMismatchError(TranslationValidationError):
    """Raised when the output chapter_id does not match the requested chapter_id."""
    pass


class InvalidTranslationTypeError(TranslationValidationError):
    """Raised when translated_text is not a string (e.g., null, array, integer)."""
    pass


class UncontrolledProseError(TranslationValidationError):
    """Raised when uncontrolled conversational prose preambles or postambles corrupt the output."""
    pass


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


class StrictTranslationValidator:
    """
    Enforces Gate P3.3: Strict Structured Contract Validation.

    - 1-to-1 correspondence between requested bubble_id and response bubble_id.
    - Zero tolerance for mapping translations by array index.
    - Rejection of missing, unknown, duplicate IDs, malformed JSON, wrong chapter, uncontrolled prose.
    """

    @classmethod
    def clean_json_payload(cls, raw_output: str) -> str:
        """Strip markdown fences if cleanly wrapped, while rejecting conversational prose."""
        cleaned = raw_output.strip()

        # Check for conversational preambles before JSON or markdown block
        first_line = cleaned.splitlines()[0].strip().lower() if cleaned.splitlines() else ""
        if any(indicator in first_line for indicator in UNCONTROLLED_PROSE_INDICATORS):
            raise UncontrolledProseError(
                f"Uncontrolled prose preamble detected in LLM output: '{first_line[:60]}...'"
            )

        # Strip standard markdown code blocks ```json ... ```
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        # Verify no trailing conversational prose after JSON
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

        return cleaned

    @classmethod
    def parse_and_validate(
        cls,
        request: TranslationRequest,
        raw_or_parsed_response: str | dict[str, Any] | ChapterTranslationResponse,
    ) -> ChapterTranslationResponse:
        """
        Validate raw string, raw dict, or ChapterTranslationResponse against the TranslationRequest.

        Returns:
            Validated ChapterTranslationResponse.

        Raises:
            MissingBubbleIdError, UnknownBubbleIdError, DuplicateBubbleIdError,
            MalformedJsonError, ChapterIdMismatchError, InvalidTranslationTypeError,
            UncontrolledProseError.
        """
        parsed_dict: dict[str, Any]

        if isinstance(raw_or_parsed_response, ChapterTranslationResponse):
            parsed_dict = raw_or_parsed_response.model_dump()
        elif isinstance(raw_or_parsed_response, dict):
            parsed_dict = raw_or_parsed_response
        elif isinstance(raw_or_parsed_response, str):
            cleaned = cls.clean_json_payload(raw_or_parsed_response)
            try:
                parsed_dict = json.loads(cleaned)
            except json.JSONDecodeError as e:
                raise MalformedJsonError(f"Failed to parse LLM output as JSON: {e}") from e
            if not isinstance(parsed_dict, dict):
                raise MalformedJsonError(f"Expected top-level JSON object, got {type(parsed_dict).__name__}")
        else:
            raise InvalidTranslationTypeError(
                f"Unsupported response type: {type(raw_or_parsed_response).__name__}"
            )

        # 1. Validate chapter_id
        resp_chapter_id = parsed_dict.get("chapter_id")
        if resp_chapter_id != request.chapter_id:
            raise ChapterIdMismatchError(
                f"Chapter ID mismatch: expected '{request.chapter_id}', got '{resp_chapter_id}'"
            )

        # 2. Extract translations list
        raw_translations = parsed_dict.get("translations")
        if not isinstance(raw_translations, list):
            raise MalformedJsonError(
                f"'translations' field must be a JSON array, got {type(raw_translations).__name__}"
            )

        expected_ids: set[str] = set(request.bubble_ids)
        seen_ids: set[str] = set()
        validated_items: list[BubbleTranslationItem] = []

        # 3. Check each item for unknown, duplicate, or invalid translation types
        for item in raw_translations:
            if not isinstance(item, dict):
                raise MalformedJsonError(f"Each translation item must be a JSON object, got {type(item).__name__}")

            bubble_id = item.get("bubble_id")
            if not bubble_id or not isinstance(bubble_id, str):
                raise MalformedJsonError(f"Missing or non-string 'bubble_id' in translation item: {item}")

            # Check unknown ID
            if bubble_id not in expected_ids:
                raise UnknownBubbleIdError(
                    f"Unknown bubble ID '{bubble_id}' not present in translation request ({len(expected_ids)} expected)"
                )

            # Check duplicate ID
            if bubble_id in seen_ids:
                raise DuplicateBubbleIdError(
                    f"Duplicate translation item for bubble ID '{bubble_id}'"
                )
            seen_ids.add(bubble_id)

            # Check translated_text type (must be str)
            trans_text = item.get("translated_text")
            if trans_text is None or not isinstance(trans_text, str):
                raise InvalidTranslationTypeError(
                    f"translated_text for bubble '{bubble_id}' must be a string, got {type(trans_text).__name__}"
                )

            validated_items.append(
                BubbleTranslationItem(
                    bubble_id=bubble_id,
                    translated_text=trans_text,
                    semantic_role=item.get("semantic_role"),
                    speaker=item.get("speaker"),
                )
            )

        # 4. Check for missing IDs
        missing_ids = expected_ids - seen_ids
        if missing_ids:
            sorted_missing = sorted(list(missing_ids))
            sample = ", ".join(sorted_missing[:5])
            raise MissingBubbleIdError(
                f"Missing {len(missing_ids)} requested bubble ID(s): [{sample}{'...' if len(missing_ids) > 5 else ''}]"
            )

        return ChapterTranslationResponse(
            schema_version=parsed_dict.get("schema_version", "kannan-translation-response/1.0"),
            chapter_id=request.chapter_id,
            translations=validated_items,
        )
