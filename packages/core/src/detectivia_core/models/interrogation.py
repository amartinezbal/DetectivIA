"""Interrogation taxonomy: the tactics a player can use and how a turn is recorded.

Every player utterance is classified into one or more :class:`Tactic` values (by an LLM
classifier at runtime). Each tactic has a base :class:`StateDelta` that the NPC engine
scales by the character's personality and any RL-applied strategy patches.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import Field

from .common import DomainModel, Emotion, Identifier, SignedUnitFloat, UnitFloat


class Tactic(StrEnum):
    EMPATHY = "empathy"
    PRESSURE = "pressure"
    ACCUSATION = "accusation"
    EVIDENCE = "evidence"
    BLUFF = "bluff"
    FLATTERY = "flattery"
    THREAT = "threat"
    CONTRADICTION = "contradiction"


class StateDelta(DomainModel):
    """A change to an NPC's emotional state. Applied with clamping to [0, 1]."""

    trust: SignedUnitFloat = 0.0
    fear: SignedUnitFloat = 0.0
    suspicion: SignedUnitFloat = 0.0

    def scaled(self, factor: float) -> StateDelta:
        return StateDelta(
            trust=_clamp(self.trust * factor, -1.0, 1.0),
            fear=_clamp(self.fear * factor, -1.0, 1.0),
            suspicion=_clamp(self.suspicion * factor, -1.0, 1.0),
        )

    def __add__(self, other: StateDelta) -> StateDelta:
        return StateDelta(
            trust=_clamp(self.trust + other.trust, -1.0, 1.0),
            fear=_clamp(self.fear + other.fear, -1.0, 1.0),
            suspicion=_clamp(self.suspicion + other.suspicion, -1.0, 1.0),
        )


class TacticSpec(DomainModel):
    """Definition of a tactic: used in the classifier prompt and as the default effect."""

    tactic: Tactic
    description: str
    examples: list[str]
    base_effect: StateDelta


# Default tuning. These are starting values for the game designer / RL environment, not
# gospel: personality susceptibility and strategy patches scale them per NPC.
TACTICS: dict[Tactic, TacticSpec] = {
    spec.tactic: spec
    for spec in [
        TacticSpec(
            tactic=Tactic.EMPATHY,
            description="Showing understanding, sympathy or shared feeling to build rapport.",
            examples=["This must be terribly hard for you.", "Take your time, I'm listening."],
            base_effect=StateDelta(trust=0.10, fear=-0.05, suspicion=-0.03),
        ),
        TacticSpec(
            tactic=Tactic.PRESSURE,
            description="Pushing persistently, demanding answers, refusing to let a topic go.",
            examples=["Answer the question.", "I'll ask again: where were you at nine?"],
            base_effect=StateDelta(trust=-0.05, fear=0.10, suspicion=0.05),
        ),
        TacticSpec(
            tactic=Tactic.ACCUSATION,
            description="Directly accusing the character of the crime or of lying.",
            examples=["You killed him.", "You're lying to me."],
            base_effect=StateDelta(trust=-0.15, fear=0.10, suspicion=0.15),
        ),
        TacticSpec(
            tactic=Tactic.EVIDENCE,
            description="Presenting a clue the player has actually found.",
            examples=["Explain this letter we found in your room."],
            base_effect=StateDelta(trust=0.0, fear=0.15, suspicion=0.05),
        ),
        TacticSpec(
            tactic=Tactic.BLUFF,
            description="Claiming to have evidence or knowledge the player does not have.",
            examples=["A witness saw you in the garden.", "We already know about the money."],
            base_effect=StateDelta(trust=0.0, fear=0.10, suspicion=0.10),
        ),
        TacticSpec(
            tactic=Tactic.FLATTERY,
            description="Praising or ingratiating to lower the character's guard.",
            examples=["Someone as sharp as you must have noticed something."],
            base_effect=StateDelta(trust=0.05, fear=0.0, suspicion=0.03),
        ),
        TacticSpec(
            tactic=Tactic.THREAT,
            description="Threatening consequences: arrest, exposure, harm to reputation.",
            examples=["Cooperate or you'll spend the night in a cell."],
            base_effect=StateDelta(trust=-0.20, fear=0.20, suspicion=0.10),
        ),
        TacticSpec(
            tactic=Tactic.CONTRADICTION,
            description="Pointing out an inconsistency with an earlier statement or a fact.",
            examples=["Earlier you said you were asleep, yet the cook saw you at ten."],
            base_effect=StateDelta(trust=-0.05, fear=0.15, suspicion=0.10),
        ),
    ]
}

# Extra effect when the NPC sees through a bluff (applied on top of the bluff's base effect).
BLUFF_DETECTED_EFFECT = StateDelta(trust=-0.20, fear=-0.10, suspicion=0.20)


class NPCAction(StrEnum):
    """What the policy decided the NPC does this turn; the LLM only voices it."""

    ANSWER = "answer"  # talks freely about what it may share
    REVEAL = "reveal"  # discloses a previously withheld item
    DEFLECT = "deflect"  # evades the question without lying
    LIE = "lie"  # tells the cover story of a secret
    REFUSE = "refuse"  # will not talk right now
    SUSPICIOUS = "suspicious"  # turns the question back, questions the detective's motives


class InputMode(StrEnum):
    VOICE = "voice"
    TEXT = "text"


class TacticClassification(DomainModel):
    tactic: Tactic
    confidence: UnitFloat


class PlayerAction(DomainModel):
    """What the player did this turn, before interpretation."""

    text: str = Field(min_length=1)
    input_mode: InputMode = InputMode.TEXT
    # Clues the player explicitly showed (must be in the player's inventory).
    presented_clue_ids: list[Identifier] = Field(default_factory=list)
    # Earlier NPC statements the player cites when pointing out a contradiction.
    cited_statement_ids: list[str] = Field(default_factory=list)


class InterrogationTurn(DomainModel):
    """A fully resolved exchange, persisted for replay, analytics and RL training data."""

    id: str
    case_id: Identifier
    character_id: Identifier
    turn_index: int = Field(ge=0)
    player: PlayerAction
    tactics: list[TacticClassification] = Field(default_factory=list)
    bluff_detected: bool = False
    delta: StateDelta = Field(default_factory=StateDelta)
    npc_action: NPCAction = NPCAction.ANSWER
    npc_reply: str
    npc_emotion: Emotion = Emotion.NEUTRAL
    revealed_item_ids: list[Identifier] = Field(default_factory=list)
    # Cover stories (lies) the NPC used this turn — referenced later by contradictions.
    lied_about_item_ids: list[Identifier] = Field(default_factory=list)
    # Leak check: did the first draft reveal something the policy withheld?
    leak_detected: bool = False
    leaked_item_ids: list[Identifier] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def statement_id(self) -> str:
        """Stable handle the player can cite in a later CONTRADICTION."""
        return f"{self.character_id}:{self.turn_index}"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
