"""Character definition: static, authored (or generated) data that never changes during play.

Runtime, per-playthrough data lives in :class:`~detectivia_core.models.npc_state.NPCState`.
"""

from __future__ import annotations

from collections.abc import Iterator
from enum import StrEnum

from pydantic import Field, model_validator

from .common import DomainModel, Emotion, Identifier, Multiplier, UnitFloat
from .conditions import AlwaysCondition, ReferenceKind, RevealCondition
from .interrogation import Tactic


class CharacterRole(StrEnum):
    SUSPECT = "suspect"
    WITNESS = "witness"
    BYSTANDER = "bystander"


class Personality(DomainModel):
    summary: str = Field(description="Two or three sentences the NPC prompt is built around.")
    traits: list[str] = Field(default_factory=list, description="e.g. ['proud', 'evasive']")
    speech_style: str = Field(description="How they talk: register, verbal tics, dialect.")

    # Big Five, for consistent behaviour and as features for the RL policy.
    openness: UnitFloat = 0.5
    conscientiousness: UnitFloat = 0.5
    extraversion: UnitFloat = 0.5
    agreeableness: UnitFloat = 0.5
    neuroticism: UnitFloat = 0.5

    # Starting emotional state for a new playthrough.
    baseline_trust: UnitFloat = 0.3
    baseline_fear: UnitFloat = 0.2
    baseline_suspicion: UnitFloat = 0.2

    # Per-tactic multiplier on the tactic's base effect. Missing tactics default to 1.0.
    # A proud character might have {"flattery": 1.8, "threat": 0.4}.
    tactic_susceptibility: dict[Tactic, Multiplier] = Field(default_factory=dict)

    def susceptibility(self, tactic: Tactic) -> float:
        return self.tactic_susceptibility.get(tactic, 1.0)


class Disclosure(StrEnum):
    VOLUNTEERED = "volunteered"  # shares readily when the topic comes up
    GUARDED = "guarded"  # answers truthfully only once the reveal condition is met
    SECRET = "secret"  # actively hides it, lying with the cover story until revealed


class KnowledgeItem(DomainModel):
    """Something the character knows, and when they'll say it."""

    id: Identifier
    content: str = Field(description="The truth, from the character's point of view.")
    topics: list[str] = Field(
        default_factory=list, description="Keywords that make this item relevant to a question."
    )
    disclosure: Disclosure = Disclosure.VOLUNTEERED
    reveal_condition: RevealCondition = Field(default_factory=AlwaysCondition)
    # Revealing this item hands the player this clue (testimonial evidence).
    clue_id: Identifier | None = None


class Secret(KnowledgeItem):
    """Knowledge the character hides on purpose — what they hide, why, and what they say."""

    disclosure: Disclosure = Disclosure.SECRET
    why_hidden: str = Field(description="Motivation for hiding it (protects someone, shame...).")
    cover_story: str | None = Field(
        default=None, description="The lie told about this topic until the secret is revealed."
    )
    # Secrets unrelated to the murder that make the character look guilty.
    red_herring_id: Identifier | None = None


class Alibi(DomainModel):
    claimed: str = Field(description="What the character says they were doing.")
    is_truthful: bool
    actual: str | None = Field(default=None, description="What really happened, if different.")
    corroborated_by: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def _actual_required_when_lying(self) -> Alibi:
        if not self.is_truthful and not self.actual:
            raise ValueError("a false alibi must state what actually happened in 'actual'")
        return self


class VoiceProfile(DomainModel):
    voice_id: str = Field(description="Voice identifier in the TTS provider.")
    provider: str | None = Field(default=None, description="e.g. 'elevenlabs', 'piper'.")
    language: str = "en"
    speaking_rate: float = Field(default=1.0, ge=0.5, le=2.0)
    style_notes: str | None = None


class Portrait(DomainModel):
    default: str = Field(description="Asset path or URL of the neutral portrait.")
    expressions: dict[Emotion, str] = Field(default_factory=dict)
    alt_text: str | None = None

    def for_emotion(self, emotion: Emotion) -> str:
        return self.expressions.get(emotion, self.default)


class Character(DomainModel):
    id: Identifier
    name: str
    age: int | None = Field(default=None, ge=0, le=130)
    occupation: str | None = None
    role: CharacterRole = CharacterRole.SUSPECT
    relationship_to_victim: str
    public_description: str = Field(description="What the player sees before talking to them.")
    personality: Personality
    alibi: Alibi | None = None
    knowledge: list[KnowledgeItem] = Field(default_factory=list)
    secrets: list[Secret] = Field(default_factory=list)
    voice: VoiceProfile
    portrait: Portrait

    def items(self) -> Iterator[KnowledgeItem]:
        """All knowledge items, secrets included."""
        yield from self.knowledge
        yield from self.secrets

    def get_item(self, item_id: str) -> KnowledgeItem | None:
        return next((i for i in self.items() if i.id == item_id), None)

    @model_validator(mode="after")
    def _check_internal_consistency(self) -> Character:
        ids = [i.id for i in self.items()]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"character {self.id!r}: duplicate knowledge/secret ids {dupes}")
        known = set(ids)
        for item in self.items():
            for kind, ref in item.reveal_condition.references():
                if kind is ReferenceKind.KNOWLEDGE and ref not in known:
                    raise ValueError(
                        f"character {self.id!r}: item {item.id!r} depends on unknown "
                        f"knowledge item {ref!r}"
                    )
                if kind is ReferenceKind.KNOWLEDGE and ref == item.id:
                    raise ValueError(f"character {self.id!r}: item {item.id!r} depends on itself")
        return self
