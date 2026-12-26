"""Directional character pronoun registry with guarded transitions (C11).

Clean adaptation from assets/vi_pack/reference_modules/characters.py without ComicIR:
- Fixes get_state(a, b) to stay strictly directional (no reverse (b, a) fallback).
- Displays directed relationships with '->' instead of '↔'.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class PronounTransitionRecord(BaseModel):
    from_pair: str
    to_pair: str
    reason: str
    at: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str | None = None


class PronounState(BaseModel):
    speaker: str
    listener: str
    speaker_form: str
    listener_form: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    established_at: str | None = None
    status: Literal["established", "transitioned"] = "established"
    transition_history: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def pair_str(self) -> str:
        return f"{self.speaker_form} / {self.listener_form}"


VALID_PRONOUN_TRANSITION_REASONS = frozenset({
    "intimacy_escalation",
    "formal_to_intimate",
    "conflict_shift",
    "private_context",
    "emotional_distance",
    "hierarchy_reveal",
    "relationship_change",
    "hostility_escalation",
    "alienation",
    "status_shift",
    "sarcastic_shift",
})

RECIPROCAL_PRONOUN_MAP: dict[str, str] = {
    "anh / em": "em / anh",
    "em / anh": "anh / em",
    "chị / em": "em / chị",
    "em / chị": "chị / em",
    "tớ / cậu": "cậu / tớ",
    "cậu / tớ": "tớ / cậu",
    "mình / cậu": "cậu / mình",
    "cậu / mình": "mình / cậu",
    "mày / tao": "tao / mày",
    "tao / mày": "mày / tao",
    "ông / bà": "bà / ông",
    "bà / ông": "ông / bà",
    "con / mẹ": "mẹ / con",
    "mẹ / con": "con / mẹ",
    "con / ba": "ba / con",
    "ba / con": "con / ba",
    "con / bố": "bố / con",
    "bố / con": "con / bố",
    "thần / điện hạ": "ta / ngươi",
    "ta / ngươi": "thần / điện hạ",
    "thần / bệ hạ": "trẫm / khanh",
    "trẫm / khanh": "thần / bệ hạ",
    "thần / vương gia": "bản vương / khanh",
    "bản vương / khanh": "thần / vương gia",
    "tôi / cô": "tôi / anh",
    "tôi / anh": "tôi / cô",
    "tôi / bạn": "tôi / bạn",
    "ta / nàng": "chàng / thiếp",
    "chàng / thiếp": "ta / nàng",
}


def derive_reciprocal_pronoun_pair(clean_pair: str) -> str:
    norm = clean_pair.strip().lower()
    if norm in RECIPROCAL_PRONOUN_MAP:
        return RECIPROCAL_PRONOUN_MAP[norm]
    if "/" in clean_pair:
        parts = [p.strip() for p in clean_pair.split("/", 1)]
        return f"{parts[1]} / {parts[0]}"
    return clean_pair


class PronounTransitionRejectedError(ValueError):
    """Raised when an unmotivated or low-confidence pronoun shift is rejected."""


def _parse_pair(clean_pair: str) -> tuple[str, str]:
    if "/" in clean_pair:
        parts = [p.strip() for p in clean_pair.split("/", 1)]
        return parts[0], parts[1]
    return clean_pair, clean_pair


class PronounRelationshipRegistry:
    """Persistent directional address pairs across chunks of a chapter."""

    def __init__(self) -> None:
        self._states: dict[tuple[str, str], PronounState] = {}

    def set_relationship(
        self,
        char_a: str,
        char_b: str,
        pronoun_pair: str,
        *,
        established_at: str | None = None,
        confidence: float = 1.0,
        register_reciprocal: bool = True,
        symmetric: bool = False,
    ) -> None:
        a = char_a.strip().lower()
        b = char_b.strip().lower()
        clean_pair = pronoun_pair.strip()
        spk_form, lst_form = _parse_pair(clean_pair)
        self._states[(a, b)] = PronounState(
            speaker=a,
            listener=b,
            speaker_form=spk_form,
            listener_form=lst_form,
            confidence=confidence,
            established_at=established_at,
            status="established",
        )
        if register_reciprocal and (b, a) not in self._states:
            # Peer-symmetric pairs (e.g. classmates Yuu & Suzu both using 'tớ / cậu') keep the same pair;
            # hierarchical/asymmetric pairs (e.g. 'em / chị') invert via RECIPROCAL_PRONOUN_MAP.
            recip = clean_pair if symmetric else derive_reciprocal_pronoun_pair(clean_pair)
            r_spk, r_lst = _parse_pair(recip)
            self._states[(b, a)] = PronounState(
                speaker=b,
                listener=a,
                speaker_form=r_spk,
                listener_form=r_lst,
                confidence=confidence,
                established_at=established_at,
                status="established",
            )

    def transition_relationship(
        self,
        char_a: str,
        char_b: str,
        new_pronoun_pair: str,
        reason: str,
        at: str,
        *,
        confidence: float = 1.0,
        evidence: str | None = None,
        raise_on_reject: bool = False,
        symmetric: bool = False,
    ) -> bool:
        """
        Guarded transition strictly for direction (char_a -> char_b).
        Opposite direction (char_b -> char_a) remains untouched on transitions;
        on initial creation, `symmetric=True` mirrors the same pair for peer relationships.
        """
        a = char_a.strip().lower()
        b = char_b.strip().lower()
        clean_pair = new_pronoun_pair.strip()
        state = self._states.get((a, b))
        if state is None:
            self.set_relationship(
                char_a,
                char_b,
                clean_pair,
                established_at=at,
                confidence=confidence,
                symmetric=symmetric,
            )
            return True
        if state.pair_str == clean_pair:
            return True

        reason_clean = (reason or "").strip().lower()
        if reason_clean not in VALID_PRONOUN_TRANSITION_REASONS or confidence < 0.7:
            if raise_on_reject:
                raise PronounTransitionRejectedError(
                    f"Pronoun transition '{state.pair_str}' -> '{clean_pair}' rejected: "
                    f"reason='{reason}', confidence={confidence}"
                )
            return False

        new_spk, new_lst = _parse_pair(clean_pair)
        record = PronounTransitionRecord(
            from_pair=state.pair_str,
            to_pair=clean_pair,
            reason=reason_clean,
            at=at,
            confidence=confidence,
            evidence=evidence,
        )
        state.transition_history.append(record.model_dump())
        state.speaker_form = new_spk
        state.listener_form = new_lst
        state.confidence = confidence
        state.status = "transitioned"
        return True

    def get_state(self, char_a: str, char_b: str) -> PronounState | None:
        """Strictly directional lookup for char_a speaking to char_b (no reverse fallback)."""
        return self._states.get((char_a.strip().lower(), char_b.strip().lower()))

    def get_relationship(self, char_a: str, char_b: str) -> str | None:
        a = char_a.strip().lower()
        b = char_b.strip().lower()
        state = self._states.get((a, b))
        if state is not None:
            return state.pair_str
        return None

    def all_relationships(self) -> dict[str, str]:
        """Directed display map ('speaker -> listener': 'pair (STATUS)')."""
        out: dict[str, str] = {}
        for (a, b), state in sorted(self._states.items()):
            tag = "LOCKED" if state.status == "established" else "TRANSITIONED"
            out[f"{a} -> {b}"] = f"{state.pair_str} ({tag})"
        return out

    def export_state(self) -> dict[str, dict[str, Any]]:
        return {f"{a} -> {b}": state.model_dump() for (a, b), state in sorted(self._states.items())}

    def load_state(self, snapshot: dict[str, dict[str, Any]]) -> None:
        self._states.clear()
        for key, raw in snapshot.items():
            state = PronounState.model_validate(raw)
            self._states[(state.speaker.lower(), state.listener.lower())] = state
