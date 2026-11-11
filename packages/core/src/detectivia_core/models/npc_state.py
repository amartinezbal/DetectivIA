"""Per-playthrough runtime state of an NPC.

The case and character definitions are immutable; everything that changes while the
player interrogates someone lives here. It is small, serializable and deterministic so
it can be persisted per session and used as the observation for RL.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import Field

from .character import Character, KnowledgeItem
from .common import DomainModel, Emotion, Identifier, Multiplier, UnitFloat
from .interrogation import StateDelta, Tactic


class PatchSource(StrEnum):
    RL_POLICY = "rl_policy"  # learned counter-strategy against how this player plays
    DIFFICULTY = "difficulty"  # level-based scaling
    DESIGNER = "designer"  # hand-authored


class StrategyPatch(DomainModel):
    """An adjustment to how an NPC resists the player, layered on top of its personality.

    Patches are how difficulty rises between levels: if a player wins every case with
    flattery, the RL policy can emit a patch that makes NPCs resistant to flattery.
    """

    id: str
    description: str
    source: PatchSource
    level: int = Field(ge=0, description="Game level at which the patch was applied.")
    # Multiplies the tactic's effect after personality susceptibility. <1 = more resistant.
    tactic_resistance: dict[Tactic, Multiplier] = Field(default_factory=dict)
    # Raises "high" thresholds and lowers "low" ones in reveal conditions.
    threshold_shift: float = Field(default=0.0, ge=-0.5, le=0.5)
    # Probability of seeing through a bluff; the highest across patches wins.
    bluff_detection: UnitFloat | None = None
    # Behavioural instruction appended to the NPC's system prompt.
    prompt_directive: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RevealRecord(DomainModel):
    item_id: Identifier
    clue_id: Identifier | None = None
    turn_index: int = Field(ge=0)
    trigger: str = Field(description="Human-readable reason, e.g. 'trust>0.6'.")


DEFAULT_BLUFF_DETECTION = 0.25


class NPCState(DomainModel):
    case_id: Identifier
    character_id: Identifier

    trust: UnitFloat
    fear: UnitFloat
    suspicion: UnitFloat
    emotion: Emotion = Emotion.NEUTRAL

    turn_count: int = Field(default=0, ge=0)
    reveals: list[RevealRecord] = Field(default_factory=list)
    revealed_item_ids: set[Identifier] = Field(default_factory=set)
    revealed_clue_ids: set[Identifier] = Field(default_factory=set)
    # Clues the player has shown this NPC (drives evidence_presented conditions).
    evidence_seen: set[Identifier] = Field(default_factory=set)
    tactic_counts: dict[Tactic, int] = Field(default_factory=dict)
    contradictions_caught: int = Field(default=0, ge=0)
    bluffs_detected: int = Field(default=0, ge=0)
    # Cover stories already told; a CONTRADICTION is only valid once the NPC has lied.
    lied_item_ids: set[Identifier] = Field(default_factory=set)
    # Turns left refusing to talk (e.g. demands a lawyer). Always temporary: a permanent
    # shutdown could make a case unsolvable.
    shutdown_turns_left: int = Field(default=0, ge=0)

    patched_strategies: list[StrategyPatch] = Field(default_factory=list)

    @classmethod
    def initial(
        cls,
        case_id: str,
        character: Character,
        patches: list[StrategyPatch] | None = None,
    ) -> NPCState:
        p = character.personality
        return cls(
            case_id=case_id,
            character_id=character.id,
            trust=p.baseline_trust,
            fear=p.baseline_fear,
            suspicion=p.baseline_suspicion,
            patched_strategies=list(patches or []),
        )

    # --- derived values -------------------------------------------------------------

    @property
    def shut_down(self) -> bool:
        return self.shutdown_turns_left > 0

    def tactic_multiplier(self, tactic: Tactic, character: Character) -> float:
        factor = character.personality.susceptibility(tactic)
        return factor * math.prod(
            p.tactic_resistance.get(tactic, 1.0) for p in self.patched_strategies
        )

    def threshold_shift(self) -> float:
        total = sum(p.threshold_shift for p in self.patched_strategies)
        return max(-0.5, min(0.5, total))

    def bluff_detection_chance(self) -> float:
        values = [
            p.bluff_detection for p in self.patched_strategies if p.bluff_detection is not None
        ]
        return max(values, default=DEFAULT_BLUFF_DETECTION)

    def prompt_directives(self) -> list[str]:
        return [p.prompt_directive for p in self.patched_strategies if p.prompt_directive]

    def pending_items(self, character: Character) -> list[KnowledgeItem]:
        """Items not yet revealed whose condition is now met — the engine reveals these."""
        return [
            item
            for item in character.items()
            if item.id not in self.revealed_item_ids and item.reveal_condition.is_met(self)
        ]

    # --- mutations (used only by the game engine) ----------------------------------

    def apply_delta(self, delta: StateDelta) -> None:
        self.trust = _clamp01(self.trust + delta.trust)
        self.fear = _clamp01(self.fear + delta.fear)
        self.suspicion = _clamp01(self.suspicion + delta.suspicion)

    def record_tactic(self, tactic: Tactic) -> None:
        self.tactic_counts[tactic] = self.tactic_counts.get(tactic, 0) + 1

    def record_evidence(self, clue_id: str) -> None:
        self.evidence_seen.add(clue_id)

    def record_reveal(self, item: KnowledgeItem, trigger: str) -> None:
        if item.id in self.revealed_item_ids:
            return
        self.revealed_item_ids.add(item.id)
        if item.clue_id:
            self.revealed_clue_ids.add(item.clue_id)
        self.reveals.append(
            RevealRecord(
                item_id=item.id, clue_id=item.clue_id, turn_index=self.turn_count, trigger=trigger
            )
        )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
