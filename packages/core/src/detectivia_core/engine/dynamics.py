"""Step 2: update the NPC's emotional state from the classified approach.

Pure, deterministic given the RNG, so it's unit-testable and usable as an RL environment.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..models import (
    BLUFF_DETECTED_EFFECT,
    TACTICS,
    Character,
    NPCState,
    StateDelta,
    Tactic,
    TacticClassification,
)
from .classifier import Classification

# Each repeat of the same tactic with the same NPC is less effective: 1 / (1 + k * uses).
REPEAT_DECAY = 0.25
# A contradiction with nothing to contradict (no lie told, no evidence shown) barely lands.
WEAK_CONTRADICTION_FACTOR = 0.3

HOSTILE_TACTICS = frozenset({Tactic.PRESSURE, Tactic.ACCUSATION, Tactic.THREAT})
SHUTDOWN_SUSPICION = 0.9
SHUTDOWN_TURNS = 2
# Suspicion is capped here when a shutdown ends, so the NPC doesn't immediately re-trigger.
SHUTDOWN_RECOVERY_SUSPICION = 0.6


@dataclass
class StateUpdate:
    delta: StateDelta
    applied: list[TacticClassification] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    bluff_detected: bool = False
    contradiction_valid: bool | None = None
    shutdown_started: bool = False
    shutdown_ended: bool = False


def apply_turn(
    state: NPCState,
    character: Character,
    classification: Classification,
    presented_clue_ids: Sequence[str],
    rng: random.Random,
) -> StateUpdate:
    """Mutates ``state`` and returns what happened. Does not touch reveals."""
    update = StateUpdate(delta=StateDelta())

    if state.shut_down:
        state.shutdown_turns_left -= 1
        if not state.shut_down:
            state.suspicion = min(state.suspicion, SHUTDOWN_RECOVERY_SUSPICION)
            update.shutdown_ended = True

    evidence = list(dict.fromkeys([*presented_clue_ids, *classification.referenced_clue_ids]))
    update.evidence_ids = evidence
    for clue_id in evidence:
        state.record_evidence(clue_id)

    tactics = {t.tactic: t.confidence for t in classification.tactics}
    if evidence:
        tactics[Tactic.EVIDENCE] = 1.0
    elif Tactic.EVIDENCE in tactics:
        # Talked about evidence without having/showing any: that's a bluff.
        confidence = tactics.pop(Tactic.EVIDENCE)
        tactics[Tactic.BLUFF] = max(tactics.get(Tactic.BLUFF, 0.0), confidence)

    total = StateDelta()
    for tactic, confidence in tactics.items():
        prior_uses = state.tactic_counts.get(tactic, 0)
        factor = (
            state.tactic_multiplier(tactic, character)
            * confidence
            / (1 + REPEAT_DECAY * prior_uses)
        )
        if tactic is Tactic.CONTRADICTION:
            valid = bool(state.lied_item_ids) or bool(evidence)
            update.contradiction_valid = valid
            if valid:
                state.contradictions_caught += 1
            else:
                factor *= WEAK_CONTRADICTION_FACTOR
        total = total + TACTICS[tactic].base_effect.scaled(factor)
        state.record_tactic(tactic)
        update.applied.append(TacticClassification(tactic=tactic, confidence=confidence))

    if Tactic.BLUFF in tactics and rng.random() < state.bluff_detection_chance():
        update.bluff_detected = True
        state.bluffs_detected += 1
        total = total + BLUFF_DETECTED_EFFECT

    state.apply_delta(total)
    update.delta = total

    if (
        not state.shut_down
        and state.suspicion >= SHUTDOWN_SUSPICION
        and HOSTILE_TACTICS & tactics.keys()
    ):
        state.shutdown_turns_left = SHUTDOWN_TURNS
        update.shutdown_started = True

    return update
