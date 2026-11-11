"""Step 3: decide what the NPC does this turn. Hand-written rules for now.

Invariants (covered by tests, because a bug here makes cases unsolvable or trivial):

1. An item is revealed only if its reveal condition is met *now*.
2. An item whose condition is met is revealed as soon as the player asks about one of its
   topics, shows evidence its condition depends on, or asks an open question.
3. A shutdown blocks everything, but it always ends (see ``dynamics``).
4. Everything not revealed now or before is reported as ``withheld`` so the leak check can
   verify the reply.

Swap this class for a learned policy later: the engine only depends on ``decide``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ..models import (
    Character,
    Disclosure,
    Emotion,
    KnowledgeItem,
    NPCAction,
    NPCState,
    Personality,
    ReferenceKind,
    Secret,
)
from .classifier import Classification
from .dynamics import HOSTILE_TACTICS

MAX_REVEALS_PER_TURN = 2
SUSPICIOUS_AT = 0.6
HOSTILE_SUSPICIOUS_AT = 0.75


@dataclass
class NPCDecision:
    action: NPCAction
    reveal: list[KnowledgeItem] = field(default_factory=list)
    # Secrets asked about whose cover story the NPC tells.
    lie: list[Secret] = field(default_factory=list)
    # Items asked about that stay hidden without a cover story.
    deflect: list[KnowledgeItem] = field(default_factory=list)
    # Everything the NPC may say this turn (earlier reveals, available volunteered items,
    # and this turn's reveals).
    shareable: list[KnowledgeItem] = field(default_factory=list)
    # Everything else. The leak check verifies the reply mentions none of these.
    withheld: list[KnowledgeItem] = field(default_factory=list)
    emotion: Emotion = Emotion.NEUTRAL
    reasons: dict[str, str] = field(default_factory=dict)  # item id -> why it was revealed


class Policy(Protocol):
    def decide(
        self,
        character: Character,
        state: NPCState,
        classification: Classification,
        evidence_ids: Sequence[str],
    ) -> NPCDecision: ...


class RulePolicy:
    def decide(
        self,
        character: Character,
        state: NPCState,
        classification: Classification,
        evidence_ids: Sequence[str],
    ) -> NPCDecision:
        items = list(character.items())
        already = [i for i in items if i.id in state.revealed_item_ids]

        if state.shut_down:
            return NPCDecision(
                action=NPCAction.REFUSE,
                shareable=already,
                withheld=[i for i in items if i.id not in state.revealed_item_ids],
                emotion=(
                    Emotion.AFRAID
                    if timidity(character.personality) >= TIMID_AT or state.fear > state.suspicion
                    else Emotion.ANGRY
                ),
            )

        pending = state.pending_items(character)  # condition met, not yet revealed
        evidence = set(evidence_ids)

        def asked_about(item: KnowledgeItem) -> bool:
            return bool({t.lower() for t in item.topics} & classification.topics)

        def triggered_by_evidence(item: KnowledgeItem) -> bool:
            return any(
                kind is ReferenceKind.CLUE and ref in evidence
                for kind, ref in item.reveal_condition.references()
            )

        reasons: dict[str, str] = {}
        candidates: list[KnowledgeItem] = []
        for item in pending:
            if triggered_by_evidence(item):
                reasons[item.id] = "evidence presented"
            elif asked_about(item):
                reasons[item.id] = "asked about it"
            else:
                continue
            candidates.append(item)
        if not candidates and classification.open_question:
            for item in pending:
                if item.disclosure is not Disclosure.VOLUNTEERED:
                    reasons[item.id] = "open question"
                    candidates.append(item)

        # Evidence-triggered first, then secrets before guarded before volunteered.
        rank = {Disclosure.SECRET: 0, Disclosure.GUARDED: 1, Disclosure.VOLUNTEERED: 2}
        candidates.sort(key=lambda i: (reasons[i.id] != "evidence presented", rank[i.disclosure]))
        reveal = candidates[:MAX_REVEALS_PER_TURN]
        reasons = {i.id: reasons[i.id] for i in reveal}
        reveal_ids = {i.id for i in reveal}

        pending_ids = {i.id for i in pending}
        # A cover story can't share a topic with a guarded/secret reveal this turn: "I heard
        # nothing" and "I heard them argue" in one reply is incoherent. Such secrets are
        # deflected instead. (Volunteered small talk doesn't conflict with a cover story.)
        revealing_topics = {
            t.lower()
            for i in reveal
            if i.disclosure is not Disclosure.VOLUNTEERED
            for t in i.topics
        }
        lie: list[Secret] = []
        deflect: list[KnowledgeItem] = []
        for item in items:
            if item.id in state.revealed_item_ids or item.id in reveal_ids:
                continue
            if item.id in pending_ids or not asked_about(item):
                continue
            conflicts = bool({t.lower() for t in item.topics} & revealing_topics)
            if isinstance(item, Secret) and item.cover_story and not conflicts:
                lie.append(item)
            else:
                deflect.append(item)

        # Volunteered items whose condition is met may be mentioned freely.
        free = [i for i in pending if i.disclosure is Disclosure.VOLUNTEERED]
        shareable = _unique([*already, *reveal, *free])
        shareable_ids = {i.id for i in shareable}

        hostile = bool(HOSTILE_TACTICS & {t.tactic for t in classification.tactics})
        if reveal and any(i.disclosure is not Disclosure.VOLUNTEERED for i in reveal):
            action = NPCAction.REVEAL
        elif lie:
            action = NPCAction.LIE
        elif deflect:
            action = NPCAction.SUSPICIOUS if state.suspicion >= SUSPICIOUS_AT else NPCAction.DEFLECT
        elif hostile and state.suspicion >= HOSTILE_SUSPICIOUS_AT:
            action = NPCAction.SUSPICIOUS
        else:
            action = NPCAction.ANSWER

        return NPCDecision(
            action=action,
            reveal=reveal,
            lie=lie,
            deflect=deflect,
            shareable=shareable,
            withheld=[i for i in items if i.id not in shareable_ids],
            emotion=_emotion(action, state, character, classification),
            reasons=reasons,
        )


# timidity >= this: hostility frightens the character; below it, hostility angers them.
TIMID_AT = 1.0


def timidity(personality: Personality) -> float:
    """How a character takes hostility: high = cowers, low = bristles."""
    p = personality
    return p.agreeableness + p.neuroticism - p.extraversion


def _emotion(
    action: NPCAction, state: NPCState, character: Character, classification: Classification
) -> Emotion:
    """Mood from state *and* personality, so the same push lands differently on a timid
    maid than on a proud aristocrat."""
    p = character.personality
    timid = timidity(p) >= TIMID_AT
    hostile = bool(HOSTILE_TACTICS & {t.tactic for t in classification.tactics})
    if state.fear >= 0.7:
        return Emotion.AFRAID
    if hostile:
        return Emotion.AFRAID if timid or state.fear >= 0.5 else Emotion.ANGRY
    if action is NPCAction.SUSPICIOUS:
        return Emotion.DEFENSIVE
    if action is NPCAction.REVEAL:
        return Emotion.RELIEVED if state.trust >= 0.6 else Emotion.NERVOUS
    if action is NPCAction.LIE:
        return Emotion.NERVOUS if p.neuroticism >= 0.5 or state.fear >= 0.5 else Emotion.CALM
    if state.suspicion >= 0.5:
        return Emotion.DEFENSIVE
    if state.fear >= 0.5:
        return Emotion.NERVOUS
    if state.trust >= 0.6:
        return Emotion.CALM
    return Emotion.NEUTRAL


def _unique(items: list[KnowledgeItem]) -> list[KnowledgeItem]:
    seen: set[str] = set()
    out = []
    for i in items:
        if i.id not in seen:
            seen.add(i.id)
            out.append(i)
    return out
