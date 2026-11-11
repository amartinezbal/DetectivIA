"""Reveal conditions: a small, JSON-serializable rule language.

Example — "reveals the argument she overheard if trust > 0.6 or if confronted with the
torn letter"::

    {
      "type": "any_of",
      "conditions": [
        {"type": "threshold", "metric": "trust", "op": "gt", "value": 0.6},
        {"type": "evidence_presented", "clue_id": "torn_letter"}
      ]
    }

Conditions are evaluated deterministically against :class:`NPCState` by the game engine,
so the LLM only *voices* a reveal — it never decides whether one is allowed. That keeps
cases solvable and makes the rules a clean target for RL difficulty tuning.
"""

from __future__ import annotations

from collections.abc import Iterator
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field

from .common import DomainModel, Identifier, UnitFloat
from .interrogation import Tactic

if TYPE_CHECKING:
    from .npc_state import NPCState


class Metric(StrEnum):
    TRUST = "trust"
    FEAR = "fear"
    SUSPICION = "suspicion"


class Comparator(StrEnum):
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"


class ReferenceKind(StrEnum):
    CLUE = "clue"
    KNOWLEDGE = "knowledge"


class _ConditionBase(DomainModel):
    def is_met(self, state: NPCState) -> bool:
        raise NotImplementedError

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        """Optimistic static check used for solvability analysis.

        Assumes any emotional threshold or tactic count is reachable with enough play, so
        the only hard blockers are evidence/knowledge prerequisites and ``never``.
        """
        raise NotImplementedError

    def references(self) -> Iterator[tuple[ReferenceKind, str]]:
        return iter(())


class ThresholdCondition(_ConditionBase):
    type: Literal["threshold"] = "threshold"
    metric: Metric
    op: Comparator
    value: UnitFloat

    def is_met(self, state: NPCState) -> bool:
        current: float = getattr(state, self.metric.value)
        # Strategy patches make the NPC harder to crack: "high" thresholds go up,
        # "low" thresholds go down.
        shift = state.threshold_shift()
        if self.op in (Comparator.GT, Comparator.GTE):
            target = min(1.0, self.value + shift)
            return current > target if self.op is Comparator.GT else current >= target
        target = max(0.0, self.value - shift)
        return current < target if self.op is Comparator.LT else current <= target

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        return not (self.op is Comparator.GT and self.value >= 1.0) and not (
            self.op is Comparator.LT and self.value <= 0.0
        )


class EvidencePresentedCondition(_ConditionBase):
    type: Literal["evidence_presented"] = "evidence_presented"
    clue_id: Identifier

    def is_met(self, state: NPCState) -> bool:
        return self.clue_id in state.evidence_seen

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        return self.clue_id in available_clues

    def references(self) -> Iterator[tuple[ReferenceKind, str]]:
        yield ReferenceKind.CLUE, self.clue_id


class TacticUsedCondition(_ConditionBase):
    type: Literal["tactic_used"] = "tactic_used"
    tactic: Tactic
    min_count: int = Field(default=1, ge=1)

    def is_met(self, state: NPCState) -> bool:
        return state.tactic_counts.get(self.tactic, 0) >= self.min_count

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        return True


class KnowledgeRevealedCondition(_ConditionBase):
    """Met once this same character has already revealed another of their items."""

    type: Literal["knowledge_revealed"] = "knowledge_revealed"
    knowledge_id: Identifier

    def is_met(self, state: NPCState) -> bool:
        return self.knowledge_id in state.revealed_item_ids

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        return self.knowledge_id in revealed_items

    def references(self) -> Iterator[tuple[ReferenceKind, str]]:
        yield ReferenceKind.KNOWLEDGE, self.knowledge_id


class AlwaysCondition(_ConditionBase):
    type: Literal["always"] = "always"

    def is_met(self, state: NPCState) -> bool:
        return True

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        return True


class NeverCondition(_ConditionBase):
    type: Literal["never"] = "never"

    def is_met(self, state: NPCState) -> bool:
        return False

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        return False


class AllOfCondition(_ConditionBase):
    type: Literal["all_of"] = "all_of"
    conditions: list[RevealCondition] = Field(min_length=1)

    def is_met(self, state: NPCState) -> bool:
        return all(c.is_met(state) for c in self.conditions)

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        return all(c.can_be_satisfied(available_clues, revealed_items) for c in self.conditions)

    def references(self) -> Iterator[tuple[ReferenceKind, str]]:
        for c in self.conditions:
            yield from c.references()


class AnyOfCondition(_ConditionBase):
    type: Literal["any_of"] = "any_of"
    conditions: list[RevealCondition] = Field(min_length=1)

    def is_met(self, state: NPCState) -> bool:
        return any(c.is_met(state) for c in self.conditions)

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        return any(c.can_be_satisfied(available_clues, revealed_items) for c in self.conditions)

    def references(self) -> Iterator[tuple[ReferenceKind, str]]:
        for c in self.conditions:
            yield from c.references()


class NotCondition(_ConditionBase):
    type: Literal["not"] = "not"
    condition: RevealCondition

    def is_met(self, state: NPCState) -> bool:
        return not self.condition.is_met(state)

    def can_be_satisfied(self, available_clues: set[str], revealed_items: set[str]) -> bool:
        # The player can always avoid doing something, so a negation is never a hard blocker.
        return True

    def references(self) -> Iterator[tuple[ReferenceKind, str]]:
        yield from self.condition.references()


RevealCondition = Annotated[
    ThresholdCondition
    | EvidencePresentedCondition
    | TacticUsedCondition
    | KnowledgeRevealedCondition
    | AlwaysCondition
    | NeverCondition
    | AllOfCondition
    | AnyOfCondition
    | NotCondition,
    Field(discriminator="type"),
]

AllOfCondition.model_rebuild()
AnyOfCondition.model_rebuild()
NotCondition.model_rebuild()
