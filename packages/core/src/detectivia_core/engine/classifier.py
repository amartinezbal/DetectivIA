"""Step 1: classify the player's approach (LLM call + deterministic clean-up).

The LLM labels tactics and topics. Everything it returns is then filtered against
closed vocabularies (tactics, the character's topic keywords, the player's inventory), so a
hallucinated label can't unlock anything. Keyword matching is merged in as well, which means
a failing or weak classifier degrades the experience but never blocks a reveal.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..llm import LLMError, LLMProvider
from ..models import TACTICS, Character, Clue, InterrogationTurn, Tactic, TacticClassification

logger = logging.getLogger(__name__)

# Topics every character can be asked about, on top of their own items' topics.
GENERIC_TOPICS = ("alibi", "victim", "evening", "relationship")

# Phrases that signal "tell me anything else you know", which can trigger pending reveals.
_OPEN_QUESTION = re.compile(
    r"\b(anything else|what else|tell me (more|everything)|is there something|"
    r"what do you know|hiding something|what aren't you telling)\b",
    re.IGNORECASE,
)


NEUTRAL = "neutral"


class _TacticScore(BaseModel):
    model_config = ConfigDict(extra="ignore")
    # "neutral" is offered explicitly: small models otherwise force a tactic onto every
    # plain question. The engine drops it.
    tactic: Tactic | Literal["neutral"]
    confidence: float = Field(ge=0.0, le=1.0)


class ClassifierOutput(BaseModel):
    """Schema the classifier LLM must return."""

    model_config = ConfigDict(extra="ignore")
    tactics: list[_TacticScore] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    referenced_clue_ids: list[str] = Field(default_factory=list)
    open_question: bool = False


@dataclass
class Classification:
    tactics: list[TacticClassification] = field(default_factory=list)
    topics: set[str] = field(default_factory=set)
    # Inventory clues the player talked about ("explain this letter") without /show.
    referenced_clue_ids: list[str] = field(default_factory=list)
    open_question: bool = False
    used_fallback: bool = False

    def confidence(self, tactic: Tactic) -> float:
        return max((t.confidence for t in self.tactics if t.tactic is tactic), default=0.0)


def topic_vocabulary(character: Character) -> list[str]:
    topics = {t.lower() for item in character.items() for t in item.topics}
    return sorted(topics | set(GENERIC_TOPICS))


def keyword_topics(text: str, vocabulary: Sequence[str]) -> set[str]:
    lowered = text.lower()
    return {t for t in vocabulary if re.search(rf"\b{re.escape(t)}", lowered)}


_WORD = re.compile(r"[a-z]+")
_COMMON = frozenset(
    [
        "will",
        "with",
        "from",
        "this",
        "that",
        "have",
        "been",
        "what",
        "when",
        "where",
        "your",
        "their",
        "about",
        "there",
        "were",
        "said",
        "tell",
        "know",
        "draft",
    ]
)


def clue_anchors(clue: Clue) -> set[str]:
    """Words that must appear in the player's text for a clue to count as referenced."""
    words = set(_WORD.findall(clue.name.lower().replace("'s", "")))
    words |= set(clue.id.split("_"))
    return {w for w in words if len(w) >= 3 and w not in _COMMON}


def mentions_clue(text: str, clue: Clue) -> bool:
    tokens = _WORD.findall(text.lower().replace("'s", ""))
    for anchor in clue_anchors(clue):
        for token in tokens:
            if token == anchor or (len(anchor) >= 4 and token.startswith(anchor)):
                return True
    return False


class TacticClassifier:
    def __init__(self, llm: LLMProvider, min_confidence: float = 0.6) -> None:
        self.llm = llm
        self.min_confidence = min_confidence

    async def classify(
        self,
        text: str,
        character: Character,
        inventory: Sequence[Clue],
        history: Sequence[InterrogationTurn] = (),
    ) -> Classification:
        vocabulary = topic_vocabulary(character)
        try:
            raw = await self.llm.generate_structured(
                self._prompt(text, character, inventory, history, vocabulary),
                ClassifierOutput,
                system=_SYSTEM,
                max_tokens=400,
            )
            used_fallback = False
        except LLMError as exc:
            logger.warning("classifier failed, using keyword fallback: %s", exc)
            raw = ClassifierOutput()
            used_fallback = True

        best: dict[Tactic, float] = {}
        for score in raw.tactics:
            # EVIDENCE is decided by the engine from what is actually shown or named.
            if not isinstance(score.tactic, Tactic) or score.tactic is Tactic.EVIDENCE:
                continue
            if score.confidence >= self.min_confidence:
                best[score.tactic] = max(best.get(score.tactic, 0.0), score.confidence)

        vocab = set(vocabulary)
        topics = {t.lower().strip() for t in raw.topics} & vocab
        topics |= keyword_topics(text, vocabulary)

        # A clue counts as referenced only if the LLM says so AND the text names it, so
        # an over-eager classifier can't present the whole inventory on the player's behalf.
        by_id = {c.id: c for c in inventory}
        referenced = [
            cid
            for cid in dict.fromkeys(raw.referenced_clue_ids)
            if cid in by_id and mentions_clue(text, by_id[cid])
        ]

        return Classification(
            tactics=[TacticClassification(tactic=t, confidence=c) for t, c in best.items()],
            topics=topics,
            referenced_clue_ids=referenced,
            open_question=raw.open_question or bool(_OPEN_QUESTION.search(text)),
            used_fallback=used_fallback,
        )

    @staticmethod
    def _prompt(
        text: str,
        character: Character,
        inventory: Sequence[Clue],
        history: Sequence[InterrogationTurn],
        vocabulary: Sequence[str],
    ) -> str:
        tactics = (
            f"- {NEUTRAL}: a plain question or remark with no particular tactic\n"
            + "\n".join(
                f"- {spec.tactic.value}: {spec.description}"
                for spec in TACTICS.values()
                if spec.tactic is not Tactic.EVIDENCE
            )
        )
        clues = "\n".join(f"- {c.id}: {c.name}" for c in inventory) or "- (none)"
        last = f'\nLast thing {character.name} said: "{history[-1].npc_reply}"' if history else ""
        return f"""A detective is interrogating {character.name} ({character.relationship_to_victim}).{last}

Detective says: "{text}"

Tactics:
{tactics}

Topic keywords (use only these): {", ".join(vocabulary)}

Evidence the detective holds:
{clues}

Return JSON with:
- "tactics": the tactics present, with confidence in [0, 1]. Most questions are just
  "neutral". "pressure" needs insistence or demands, not just a question. "contradiction"
  needs an explicit inconsistency being pointed out. "bluff" is claiming proof or knowledge
  that is NOT in the evidence list ("we already know...", "a witness saw you...").
- "topics": up to 3 keywords for what the detective explicitly asks or talks about.
  Greetings and small talk have none.
- "referenced_clue_ids": ids of evidence the detective explicitly mentions in this line.
  Usually empty.
- "open_question": true only for a general "what else do you know / what are you hiding".

Examples:
"Where were you at ten o'clock?" -> {{"tactics": [{{"tactic": "neutral", "confidence": 0.9}}], "topics": ["alibi", "evening"], "referenced_clue_ids": [], "open_question": false}}
"Did you notice anything odd?" -> {{"tactics": [{{"tactic": "neutral", "confidence": 0.9}}], "topics": [], "referenced_clue_ids": [], "open_question": false}}
"I know this is hard. Take your time." -> {{"tactics": [{{"tactic": "empathy", "confidence": 0.9}}], "topics": [], "referenced_clue_ids": [], "open_question": false}}
"Someone as sharp as you must have seen something." -> {{"tactics": [{{"tactic": "flattery", "confidence": 0.8}}], "topics": [], "referenced_clue_ids": [], "open_question": false}}
"Stop lying and answer me!" -> {{"tactics": [{{"tactic": "pressure", "confidence": 0.8}}, {{"tactic": "accusation", "confidence": 0.6}}], "topics": [], "referenced_clue_ids": [], "open_question": false}}
"We already know you were in the garden." (no such evidence) -> {{"tactics": [{{"tactic": "bluff", "confidence": 0.9}}], "topics": [], "referenced_clue_ids": [], "open_question": false}}
"You said you were asleep, yet the cook saw you at ten." -> {{"tactics": [{{"tactic": "contradiction", "confidence": 0.9}}], "topics": ["alibi"], "referenced_clue_ids": [], "open_question": false}}"""


_SYSTEM = (
    "You label a detective's interrogation approach for a game engine. "
    "Answer with JSON only, following the requested fields exactly."
)
