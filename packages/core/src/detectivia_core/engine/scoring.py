"""Accusation scoring: right killer first, then motive, method and supporting evidence.

Points (100 total):
    correct killer   50   (wrong suspect = 0 overall, case not solved)
    motive           20   (partial: 10), graded by an LLM judge against the truth
    method (means)   20   (partial: 10), graded by an LLM judge against the truth
    evidence         10   share of the solution's required clues cited and actually held
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from ..llm import LLMError, LLMProvider
from ..models import Case

logger = logging.getLogger(__name__)

KILLER_POINTS = 50
MOTIVE_POINTS = 20
METHOD_POINTS = 20
EVIDENCE_POINTS = 10


class Accusation(BaseModel):
    suspect_id: str
    motive: str = ""
    method: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class Grade(StrEnum):
    CORRECT = "correct"
    PARTIAL = "partial"
    WRONG = "wrong"


_GRADE_FACTOR = {Grade.CORRECT: 1.0, Grade.PARTIAL: 0.5, Grade.WRONG: 0.0}


class _Judgement(BaseModel):
    model_config = ConfigDict(extra="ignore")
    motive: Grade
    method: Grade


@dataclass
class AccusationScore:
    correct_killer: bool
    motive: Grade
    method: Grade
    evidence_cited: list[str]
    evidence_required: list[str]
    points: int
    judged_by: str  # "llm" | "heuristic" | "none"

    @property
    def solved(self) -> bool:
        return self.correct_killer

    @property
    def rank(self) -> str:
        if not self.correct_killer:
            return "Case failed"
        if self.points >= 90:
            return "Master detective"
        if self.points >= 70:
            return "Inspector"
        return "Constable"


async def score_accusation(
    case: Case,
    accusation: Accusation,
    inventory: Collection[str],
    judge: LLMProvider | None,
) -> AccusationScore:
    required = list(case.solution.required_clue_ids)
    cited = [c for c in dict.fromkeys(accusation.evidence_ids) if c in inventory]

    if accusation.suspect_id != case.truth.killer_id:
        return AccusationScore(
            correct_killer=False,
            motive=Grade.WRONG,
            method=Grade.WRONG,
            evidence_cited=cited,
            evidence_required=required,
            points=0,
            judged_by="none",
        )

    motive, method, judged_by = await _grade(case, accusation, judge)
    evidence_share = len(set(cited) & set(required)) / len(required)
    points = (
        KILLER_POINTS
        + round(MOTIVE_POINTS * _GRADE_FACTOR[motive])
        + round(METHOD_POINTS * _GRADE_FACTOR[method])
        + round(EVIDENCE_POINTS * evidence_share)
    )
    return AccusationScore(
        correct_killer=True,
        motive=motive,
        method=method,
        evidence_cited=cited,
        evidence_required=required,
        points=points,
        judged_by=judged_by,
    )


async def _grade(
    case: Case, accusation: Accusation, judge: LLMProvider | None
) -> tuple[Grade, Grade, str]:
    if not accusation.motive.strip() and not accusation.method.strip():
        return Grade.WRONG, Grade.WRONG, "none"
    if judge is not None:
        try:
            j = await judge.generate_structured(
                _judge_prompt(case, accusation),
                _Judgement,
                system="You grade a detective's accusation against the true facts. JSON only.",
                max_tokens=200,
            )
            motive = j.motive if accusation.motive.strip() else Grade.WRONG
            method = j.method if accusation.method.strip() else Grade.WRONG
            return motive, method, "llm"
        except LLMError as exc:
            logger.warning("accusation judge failed, using heuristic: %s", exc)
    return (
        _overlap_grade(accusation.motive, case.truth.motive),
        _overlap_grade(accusation.method, case.truth.means),
        "heuristic",
    )


def _judge_prompt(case: Case, a: Accusation) -> str:
    t = case.truth
    return f"""TRUE MOTIVE: {t.motive}
TRUE METHOD: {t.means}

DETECTIVE'S MOTIVE: {a.motive or "(none given)"}
DETECTIVE'S METHOD: {a.method or "(none given)"}

Grade each as "correct" (captures the essential point, wording may differ), "partial"
(on the right track but missing or wrong on a key element) or "wrong".
Return JSON {{"motive": ..., "method": ...}}."""


_WORD = re.compile(r"[a-z]{4,}")


def _overlap_grade(guess: str, truth: str) -> Grade:
    """Crude fallback when no judge is available: share of the truth's content words used."""
    truth_words = set(_WORD.findall(truth.lower()))
    if not truth_words or not guess.strip():
        return Grade.WRONG
    share = len(truth_words & set(_WORD.findall(guess.lower()))) / len(truth_words)
    return Grade.CORRECT if share >= 0.4 else Grade.PARTIAL if share >= 0.15 else Grade.WRONG
