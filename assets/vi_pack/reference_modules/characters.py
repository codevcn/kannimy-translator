from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field
from kannan.comic_ir.models import ComicIRDocument
from kannan.translation.contracts import CharacterProfile


class PronounTransitionRecord(BaseModel):
    """Immutable audit record of a contextual address shift."""

    from_pair: str = Field(description="Previous pronoun pair e.g. 'tôi / cô'")
    to_pair: str = Field(description="New pronoun pair e.g. 'anh / em'")
    reason: str = Field(description="Contextual justification: intimacy_escalation, formal_to_intimate, conflict_shift, etc.")
    at: str = Field(description="Stable bubble ID or slice identifier where transition occurred e.g. 'p0042-r0007'")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str | None = Field(default=None, description="Optional textual evidence or scene context")


class PronounState(BaseModel):
    """Stateful, sticky, but transitionable character pronoun relationship."""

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


VALID_PRONOUN_TRANSITION_REASONS = {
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
}


RECIPROCAL_PRONOUN_MAP: dict[str, str] = {
    "anh / em": "em / anh",
    "em / anh": "anh / em",
    "chị / em": "em / chị",
    "em / chị": "chị / em",
    "tớ / cậu": "cậu / tớ",
    "cậu / tớ": "tớ / cậu",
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
    """Derive reciprocal pronoun pair for opposite speaker direction."""
    norm = clean_pair.strip().lower()
    if norm in RECIPROCAL_PRONOUN_MAP:
        return RECIPROCAL_PRONOUN_MAP[norm]
    if "/" in clean_pair:
        parts = [p.strip() for p in clean_pair.split("/", 1)]
        return f"{parts[1]} / {parts[0]}"
    return clean_pair


class PronounTransitionRejectedError(ValueError):
    """Raised when an unmotivated or unevidenced pronoun transition is rejected."""
    pass


class PronounRelationshipRegistry:
    """
    Maintains persistent, non-drifting character address pairs across an entire chapter (Gate P3.8).
    Prevents unmotivated shifts (e.g. anh/em -> tôi/cô -> cậu/tớ), while supporting guarded transitions.
    Directional: maintains separate states for (speaker -> listener) and (listener -> speaker).
    """

    def __init__(self):
        # Key: (speaker, addressee) -> PronounState
        self._states: dict[tuple[str, str], PronounState] = {}
        # Backward compatibility aliases
        self._relationships: dict[tuple[str, str], str] = {}
        self._locked: dict[tuple[str, str], bool] = {}

    def set_relationship(
        self,
        char_a: str,
        char_b: str,
        pronoun_pair: str,
        locked: bool = True,
        established_at: str | None = None,
        confidence: float = 1.0,
    ) -> None:
        """Register or lock a pronoun relationship (char_a speaking to char_b)."""
        a = char_a.strip().lower()
        b = char_b.strip().lower()
        clean_pair = pronoun_pair.strip()

        if "/" in clean_pair:
            parts = [p.strip() for p in clean_pair.split("/", 1)]
            spk_form, lst_form = parts[0], parts[1]
        else:
            spk_form, lst_form = clean_pair, clean_pair

        state = PronounState(
            speaker=a,
            listener=b,
            speaker_form=spk_form,
            listener_form=lst_form,
            confidence=confidence,
            established_at=established_at,
            status="established",
        )
        self._states[(a, b)] = state
        self._relationships[(a, b)] = clean_pair
        self._locked[(a, b)] = locked

        # Automatically establish reciprocal for (b, a) if not already explicitly set
        if (b, a) not in self._states:
            recip_pair = derive_reciprocal_pronoun_pair(clean_pair)
            if "/" in recip_pair:
                r_parts = [p.strip() for p in recip_pair.split("/", 1)]
                r_spk, r_lst = r_parts[0], r_parts[1]
            else:
                r_spk, r_lst = recip_pair, recip_pair
            self._states[(b, a)] = PronounState(
                speaker=b,
                listener=a,
                speaker_form=r_spk,
                listener_form=r_lst,
                confidence=confidence,
                established_at=established_at,
                status="established",
            )
            self._relationships[(b, a)] = recip_pair
            self._locked[(b, a)] = locked

    def transition_relationship(
        self,
        char_a: str,
        char_b: str,
        new_pronoun_pair: str,
        reason: str,
        at: str,
        confidence: float = 1.0,
        evidence: str | None = None,
        raise_on_reject: bool = False,
    ) -> bool:
        """
        Guarded transition from an established pronoun pair to a new pair.
        Strictly directional: only updates the address state of char_a speaking to char_b.
        The opposite direction (char_b speaking to char_a) is preserved intact.
        Returns True if transition allowed, False if rejected (or raises PronounTransitionRejectedError).
        """
        a = char_a.strip().lower()
        b = char_b.strip().lower()
        new_pair_clean = new_pronoun_pair.strip()

        # Locate existing state strictly for direction (a, b)
        state = self._states.get((a, b))

        if state is None:
            # Register new directional relationship
            self.set_relationship(char_a, char_b, new_pair_clean, established_at=at, confidence=confidence)
            return True

        if state.pair_str == new_pair_clean:
            # Idempotent no-op
            return True

        reason_clean = (reason or "").strip().lower()
        if reason_clean not in VALID_PRONOUN_TRANSITION_REASONS or confidence < 0.7:
            if raise_on_reject:
                raise PronounTransitionRejectedError(
                    f"Pronoun transition from '{state.pair_str}' to '{new_pair_clean}' rejected: "
                    f"reason='{reason}', confidence={confidence}"
                )
            return False

        # Parse new forms
        if "/" in new_pair_clean:
            parts = [p.strip() for p in new_pair_clean.split("/", 1)]
            new_spk, new_lst = parts[0], parts[1]
        else:
            new_spk, new_lst = new_pair_clean, new_pair_clean

        # Record audit history on this directional state
        record = PronounTransitionRecord(
            from_pair=state.pair_str,
            to_pair=new_pair_clean,
            reason=reason,
            at=at,
            confidence=confidence,
            evidence=evidence,
        )
        state.transition_history.append(record.model_dump())
        state.speaker_form = new_spk
        state.listener_form = new_lst
        state.confidence = confidence
        state.status = "transitioned"

        # Update directional structures only
        self._relationships[(a, b)] = new_pair_clean
        self._locked[(a, b)] = True
        return True

    def get_state(self, char_a: str, char_b: str) -> PronounState | None:
        """Retrieve structured PronounState for char_a speaking to char_b."""
        a = char_a.strip().lower()
        b = char_b.strip().lower()
        return self._states.get((a, b)) or self._states.get((b, a))

    def get_relationship(self, char_a: str, char_b: str) -> str | None:
        """Retrieve established pronoun relationship for char_a speaking to char_b."""
        a = char_a.strip().lower()
        b = char_b.strip().lower()
        state = self._states.get((a, b))
        if state is not None:
            return state.pair_str
        if (b, a) in self._states:
            return derive_reciprocal_pronoun_pair(self._states[(b, a)].pair_str)
        return self._relationships.get((a, b))

    def is_locked(self, char_a: str, char_b: str) -> bool:
        """Check if relationship is sticky/locked in either direction."""
        a = char_a.strip().lower()
        b = char_b.strip().lower()
        return (a, b) in self._states or (b, a) in self._states or self._locked.get((a, b), self._locked.get((b, a), False))

    def all_relationships(self) -> dict[str, str]:
        """Format relationships for prompt injection."""
        result = {}
        for (a, b), state in self._states.items():
            status_tag = "LOCKED" if state.status == "established" else "TRANSITIONED"
            result[f"{a} ↔ {b}"] = f"{state.pair_str} ({status_tag})"
        # If legacy mappings exist without states, include them
        for (a, b), rel in self._relationships.items():
            k = f"{a} ↔ {b}"
            if k not in result:
                result[k] = f"{rel}{' (LOCKED)' if self._locked.get((a, b)) else ''}"
        return result


class CharacterMemoryManager:
    """
    Aggregates character profiles, speaker attributions, and pronoun relationships.
    """

    def __init__(
        self,
        initial_profiles: list[CharacterProfile] | None = None,
        pronoun_registry: PronounRelationshipRegistry | None = None,
    ):
        self._profiles: dict[str, CharacterProfile] = {}
        self.pronoun_registry = pronoun_registry or PronounRelationshipRegistry()

        if initial_profiles:
            for p in initial_profiles:
                self.add_profile(p)

    def add_profile(self, profile: CharacterProfile) -> None:
        """Register a character profile."""
        self._profiles[profile.id.lower().strip()] = profile
        if profile.name:
            self._profiles[profile.name.lower().strip()] = profile

        # Register any embedded relationships
        for other_id, rel in profile.relationships.items():
            self.pronoun_registry.set_relationship(profile.id, other_id, rel, locked=True)

    def get_profile(self, identifier: str) -> CharacterProfile | None:
        """Find profile by ID or name."""
        return self._profiles.get(identifier.lower().strip())

    def ingest_documents(self, documents: list[ComicIRDocument]) -> None:
        """Extract and index characters mentioned in ComicIR speaker attributes."""
        for doc in documents:
            for r in doc.regions:
                spk = r.speaker
                if spk and (spk.character_id or spk.character_name):
                    cid = spk.character_id or spk.character_name or ""
                    cname = spk.character_name or spk.character_id or ""
                    key = cid.lower().strip()
                    if key and key not in self._profiles:
                        profile = CharacterProfile(
                            id=cid,
                            name=cname,
                            role="cast",
                        )
                        self.add_profile(profile)

    def export_profiles(self) -> list[CharacterProfile]:
        """Export unique list of character profiles."""
        seen_ids = set()
        profiles = []
        for p in self._profiles.values():
            if p.id not in seen_ids:
                seen_ids.add(p.id)
                profiles.append(p)
        return profiles

    def transition_pronouns(
        self,
        char_a: str,
        char_b: str,
        new_pronoun_pair: str,
        reason: str,
        at: str,
        confidence: float = 1.0,
        evidence: str | None = None,
        raise_on_reject: bool = False,
    ) -> bool:
        """Forward pronoun transition to internal registry."""
        return self.pronoun_registry.transition_relationship(
            char_a=char_a,
            char_b=char_b,
            new_pronoun_pair=new_pronoun_pair,
            reason=reason,
            at=at,
            confidence=confidence,
            evidence=evidence,
            raise_on_reject=raise_on_reject,
        )

