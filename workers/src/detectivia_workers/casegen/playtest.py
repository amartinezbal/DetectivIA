"""A scripted detective that plays a case through the real engine, with no LLM.

It proves that the engine (policy + dynamics) can actually reach every clue the static
analysis says is reachable, and counts the interrogation turns it needed. That count is
the case's "par": a structural measure of difficulty used to judge the player's pace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from detectivia_core.engine import GameSession
from detectivia_core.llm import LLMConfig
from detectivia_core.llm.providers.fake import FakeProvider
from detectivia_core.models import Case, KnowledgeItem, Tactic, reachable_clues


@dataclass
class PlaytestResult:
    solved: bool
    turns: int
    missing_clues: list[str] = field(default_factory=list)


def _tactics_for(condition: dict[str, Any]) -> dict[str, float]:
    """The approach a competent detective would take to satisfy a condition."""
    out: dict[str, float] = {}
    kind = condition.get("type")
    if kind == "threshold":
        if condition["metric"] == "trust":
            out[Tactic.EMPATHY.value] = 1.0
            out[Tactic.FLATTERY.value] = 1.0
        elif condition["metric"] == "fear":
            out[Tactic.PRESSURE.value] = 1.0
        else:
            out[Tactic.ACCUSATION.value] = 1.0
    elif kind == "tactic_used":
        out[condition["tactic"]] = 1.0
    for child in condition.get("conditions", []):
        out.update(_tactics_for(child))
    return out


def _approach(item: KnowledgeItem) -> str:
    tactics = _tactics_for(item.reveal_condition.model_dump(mode="json"))
    return json.dumps(
        {
            "tactics": [{"tactic": t, "confidence": c} for t, c in tactics.items()],
            "topics": item.topics,
            "referenced_clue_ids": [],
            "open_question": False,
        }
    )


async def playtest(case: Case, *, max_rounds: int = 40, seed: int = 0) -> PlaytestResult:
    config = LLMConfig(provider="fake", model="playtest")
    classifier = FakeProvider(config)
    session = GameSession(
        case,
        classifier_llm=classifier,
        npc_llm=FakeProvider(config, default="..."),
        judge_llm=None,
        seed=seed,
    )
    for location in session.locations:
        session.search(location)
    goal = reachable_clues(case)
    turns = 0
    for _ in range(max_rounds):
        for character in case.characters:
            for item in character.items():
                if goal <= set(session.inventory):
                    return PlaytestResult(True, turns)
                if item.id in session.states[character.id].revealed_item_ids:
                    continue
                classifier.queue(_approach(item))
                await session.talk(character.id, "Tell me.", present=list(session.inventory))
                turns += 1
                for location in session.leads():
                    session.search(location)
    missing = sorted(goal - set(session.inventory))
    return PlaytestResult(not missing, turns, missing)
