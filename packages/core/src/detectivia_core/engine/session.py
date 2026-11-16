"""A playthrough of one case: search, interrogate, present evidence, accuse.

Each ``talk`` runs the full turn pipeline:

    classify -> update state -> policy decides -> LLM voices -> leak check -> commit
"""

from __future__ import annotations

import random
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..llm import (
    PROFILE_CLASSIFIER,
    PROFILE_JUDGE,
    PROFILE_NPC,
    LLMError,
    LLMProvider,
    get_llm,
)
from ..models import (
    Case,
    Clue,
    InterrogationTurn,
    NPCState,
    PlayerAction,
    StrategyPatch,
)
from .classifier import Classification, TacticClassifier
from .dynamics import StateUpdate, apply_turn
from .leak_check import LeakChecker, LeakCheckResult
from .policy import NPCDecision, Policy, RulePolicy
from .scoring import Accusation, AccusationScore, score_accusation
from .variety import (
    TurnStyle,
    choose_style,
    least_repetitive,
    repeated_reply,
    wrong_language,
)
from .voice import NPCVoice, fallback_line

# Voice attempts per turn: the first, up to two cheap "style" retries (wrong language or
# repeating itself; detected in code), and one retry for a failed judge check.
MAX_STYLE_RETRIES = 2
MAX_VOICE_ATTEMPTS = 1 + MAX_STYLE_RETRIES + 1


class GameError(Exception):
    """Invalid player action (unknown character, clue not held, game over...)."""


@dataclass
class TurnResult:
    turn: InterrogationTurn
    classification: Classification
    update: StateUpdate
    decision: NPCDecision
    leak_checks: list[LeakCheckResult] = field(default_factory=list)
    new_clues: list[Clue] = field(default_factory=list)
    # Places this turn gave the detective a reason to search (again).
    new_leads: list[str] = field(default_factory=list)
    used_fallback_line: bool = False
    style: TurnStyle | None = None
    # A draft was too close to something the NPC already said and was regenerated.
    repetition_retry: bool = False
    # A draft was in the wrong language and was regenerated.
    language_retry: bool = False

    @property
    def reply(self) -> str:
        return self.turn.npc_reply


class GameSession:
    def __init__(
        self,
        case: Case,
        *,
        classifier_llm: LLMProvider,
        npc_llm: LLMProvider,
        judge_llm: LLMProvider | None,
        policy: Policy | None = None,
        patches: dict[str, list[StrategyPatch]] | None = None,
        seed: int | None = None,
    ) -> None:
        self.case = case
        self.classifier = TacticClassifier(classifier_llm)
        self.voice = NPCVoice(npc_llm, case)
        self.leak_checker = LeakChecker(judge_llm) if judge_llm else None
        self.judge_llm = judge_llm
        self.policy: Policy = policy or RulePolicy()
        self.rng = random.Random(seed)

        self.states: dict[str, NPCState] = {
            c.id: NPCState.initial(case.id, c, (patches or {}).get(c.id)) for c in case.characters
        }
        self.history: dict[str, list[InterrogationTurn]] = {c.id: [] for c in case.characters}
        self._last_delivery: dict[str, str] = {}
        # Every word of every proper name in the case, for the judge's invented-fact filter.
        self._known_names = _name_words(case)
        self.inventory: dict[str, Clue] = {}
        self.searched: set[str] = set()
        self.result: AccusationScore | None = None

    @classmethod
    def from_settings(cls, case: Case, **kwargs: object) -> GameSession:
        """Build with the configured LLM profiles (see detectivia_core.llm.config)."""
        return cls(
            case,
            classifier_llm=get_llm(PROFILE_CLASSIFIER),
            npc_llm=get_llm(PROFILE_NPC),
            judge_llm=get_llm(PROFILE_JUDGE),
            **kwargs,  # type: ignore[arg-type]
        )

    # --- exploration ------------------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self.result is not None

    @property
    def locations(self) -> list[str]:
        return list(self.case.setting.locations)

    def search(self, location: str) -> list[Clue]:
        self._ensure_playing()
        if location not in self.case.setting.locations:
            raise GameError(f"unknown location {location!r}")
        self.searched.add(location)
        found = [c for c in self._findable() if c.location == location]
        for clue in found:
            self.inventory[clue.id] = clue
        return found

    def _findable(self) -> list[Clue]:
        """Clues a search would find now: not held yet, and either in plain sight or
        pointed out by something a character has told the detective."""
        told = {i for state in self.states.values() for i in state.revealed_item_ids}
        return [
            c
            for c in self.case.clues
            if c.location
            and c.id not in self.inventory
            and (not c.unlocked_by or told & set(c.unlocked_by))
        ]

    def leads(self) -> list[str]:
        """Places where something a character pointed out is still to be found."""
        places = {c.location for c in self._findable() if c.unlocked_by and c.location}
        return [loc for loc in self.locations if loc in places]

    # --- interrogation ----------------------------------------------------------------

    async def talk(self, character_id: str, text: str, present: Sequence[str] = ()) -> TurnResult:
        self._ensure_playing()
        try:
            character = self.case.character(character_id)
        except KeyError:
            raise GameError(f"unknown character {character_id!r}") from None
        missing = [c for c in present if c not in self.inventory]
        if missing:
            raise GameError(f"you don't have: {', '.join(missing)}")
        text = text.strip() or "..."

        state = self.states[character_id]
        history = self.history[character_id]

        # 1. classify the approach
        classification = await self.classifier.classify(
            text, character, list(self.inventory.values()), history
        )
        # 2. update NPC state (also records evidence seen)
        update = apply_turn(state, character, classification, present, self.rng)
        # 3. policy decides
        decision = self.policy.decide(character, state, classification, update.evidence_ids)
        # 4. voice it (varied by mood and personality), 5. check it
        shown = [self.inventory[c] for c in update.evidence_ids]
        style = choose_style(
            self.rng,
            character,
            decision.emotion,
            previous_emotion=state.emotion if history else None,
            last_delivery=self._last_delivery.get(character_id),
            recent_replies=[t.npc_reply for t in history],
        )
        self._last_delivery[character_id] = style.delivery
        voiced = await self._voice_checked(character_id, decision, text, shown, style)
        reply, checks = voiced.reply, voiced.checks

        # commit
        leads_before = set(self.leads())
        new_clues: list[Clue] = []
        for item in decision.reveal:
            state.record_reveal(item, trigger=decision.reasons.get(item.id, "policy"))
            if item.clue_id and item.clue_id not in self.inventory:
                clue = self.case.clue(item.clue_id)
                self.inventory[clue.id] = clue
                new_clues.append(clue)
        for secret in decision.lie:
            state.lied_item_ids.add(secret.id)
        state.emotion = decision.emotion

        leaked = [i.id for c in checks for i in c.leaked]
        turn = InterrogationTurn(
            id=uuid.uuid4().hex,
            case_id=self.case.id,
            character_id=character_id,
            turn_index=state.turn_count,
            player=PlayerAction(text=text, presented_clue_ids=list(present)),
            tactics=update.applied,
            bluff_detected=update.bluff_detected,
            delta=update.delta,
            npc_action=decision.action,
            npc_reply=reply,
            npc_emotion=decision.emotion,
            revealed_item_ids=[i.id for i in decision.reveal],
            lied_about_item_ids=[s.id for s in decision.lie],
            leak_detected=bool(leaked),
            leaked_item_ids=list(dict.fromkeys(leaked)),
        )
        state.turn_count += 1
        history.append(turn)
        return TurnResult(
            turn=turn,
            classification=classification,
            update=update,
            decision=decision,
            leak_checks=checks,
            new_clues=new_clues,
            new_leads=[loc for loc in self.leads() if loc not in leads_before],
            used_fallback_line=voiced.used_fallback,
            style=style,
            repetition_retry=voiced.repetition_retry,
            language_retry=voiced.language_retry,
        )

    async def _voice_checked(
        self,
        character_id: str,
        decision: NPCDecision,
        text: str,
        shown: list[Clue],
        style: TurnStyle,
    ) -> _Voiced:
        character = self.case.character(character_id)
        state = self.states[character_id]
        history = self.history[character_id]
        recent = style.recent_replies
        out = _Voiced()
        avoid: list[str] = []
        insist: list[str] = []
        retract: list[str] = []
        repeated: str | None = None
        judge_retry_used = False
        known = self._known_context(character_id, text, shown)

        wrong_lang = False
        style_retries = 0
        repeating_drafts: list[str] = []

        for _attempt in range(MAX_VOICE_ATTEMPTS):
            try:
                reply = await self.voice.speak(
                    character,
                    state,
                    decision,
                    history,
                    text,
                    shown,
                    style=style,
                    avoid_topics=avoid,
                    insist_on=insist,
                    repeated=repeated,
                    retract=retract,
                    wrong_language=wrong_lang,
                )
            except LLMError:
                break
            if not reply:
                continue

            # Cheap checks first (no LLM call): language, then repetition.
            wrong_lang = wrong_language(reply, style.language)
            if wrong_lang:
                out.language_retry = True
                if style_retries < MAX_STYLE_RETRIES:
                    style_retries += 1
                    continue
                break  # never voice a reply the player may not understand
            duplicate = repeated_reply(reply, recent)
            if duplicate:
                out.repetition_retry = True
                repeating_drafts.append(reply)
                if style_retries < MAX_STYLE_RETRIES:
                    style_retries += 1
                    repeated = duplicate
                    continue
                reply = least_repetitive(repeating_drafts, recent)
            repeated = None
            out.reply = reply

            if self.leak_checker is None:
                return out
            check = await self.leak_checker.check(
                character.name,
                reply,
                decision.withheld,
                decision.shareable,
                decision.reveal,
                known=known,
                known_names=self._known_names,
            )
            out.checks.append(check)
            if check.ok or judge_retry_used:
                break
            judge_retry_used = True
            # Avoid the leaked items' topics, except those the NPC is allowed to talk about
            # (otherwise a regeneration could suppress this turn's reveal).
            allowed = {t for i in decision.shareable for t in i.topics}
            avoid = sorted({t for i in check.leaked for t in i.topics} - allowed)
            if check.leaked and not avoid:
                avoid = ["anything you were not told to say"]
            insist = [i.content for i in check.missing]
            retract = check.invented

        last = out.checks[-1] if out.checks else None
        if not out.reply or (last and (last.leaked or last.invented)):
            out.reply = fallback_line(decision, self.rng, avoid=recent, language=style.language)
            out.used_fallback = True
        elif last and last.missing:
            # No leak, but a decided reveal still wasn't voiced: add it in the NPC's words
            # (item contents are written in the first person).
            out.reply = " ".join([out.reply, *(i.content for i in last.missing)])
            out.used_fallback = True
        return out

    def _known_context(self, character_id: str, text: str, shown: list[Clue]) -> list[str]:
        """What the character may legitimately refer to besides its knowledge items."""
        character = self.case.character(character_id)
        known = [
            f"{e.time:%H:%M} {e.description}" for e in self.case.timeline if e.is_public_knowledge
        ]
        known += [
            f"{c.name} is in the house ({c.relationship_to_victim})" for c in self.case.characters
        ]
        known.append(f"The victim: {self.case.victim.name}, {self.case.victim.cause_of_death}")
        if character.alibi:
            known.append(f"{character.name}'s own account: {character.alibi.claimed}")
        known += [f"Evidence just shown: {c.name}: {c.description}" for c in shown]
        known.append(f'The detective just said: "{text}"')
        return known

    # --- accusation -------------------------------------------------------------------

    async def accuse(self, accusation: Accusation) -> AccusationScore:
        self._ensure_playing()
        if accusation.suspect_id not in self.states:
            raise GameError(f"unknown character {accusation.suspect_id!r}")
        self.result = await score_accusation(
            self.case, accusation, self.inventory.keys(), self.judge_llm
        )
        return self.result

    def _ensure_playing(self) -> None:
        if self.finished:
            raise GameError("the case is closed")


@dataclass
class _Voiced:
    reply: str = ""
    checks: list[LeakCheckResult] = field(default_factory=list)
    used_fallback: bool = False
    repetition_retry: bool = False
    language_retry: bool = False


def _name_words(case: Case) -> set[str]:
    texts = [c.name for c in case.characters] + [case.victim.name, case.setting.place]
    texts += [*case.setting.locations, case.setting.era]
    return {w.lower() for t in texts for w in re.findall(r"[^\W\d_]+", t.replace("_", " "))}
