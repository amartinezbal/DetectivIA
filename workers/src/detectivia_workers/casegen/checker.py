"""Review of a generated case: cheap deterministic checks, then a checker LLM.

``Case`` validation already guarantees references and solvability. On top of that:

- ``lint``: generator-specific rules in code (suspect cap, evidence the player can name,
  topics that make reveals reachable in conversation).
- ``LLMChecker``: narrative review in narrow questions: does public text give the killer
  away, does each key clue prove what it must, do the characters' statements agree with
  the story, does the timeline agree with the story.

A small model's review is noisy, so, like the in-game judge, every contradiction must come
with an exact quote that code finds in the text under review. Unverifiable findings are
dropped.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from detectivia_core.engine.classifier import clue_anchors
from detectivia_core.llm import LLMError, LLMProvider
from detectivia_core.models import Case, CharacterRole, Disclosure, TruthAspect

from .difficulty import MAX_SUSPECTS
from .stages import StageError, Stats, ask

logger = logging.getLogger(__name__)

Severity = Literal["major", "minor"]


class Finding(BaseModel):
    """A problem in one text of the case. ``target`` says what to regenerate:
    ``synopsis``, ``public:<character>``, ``item:<character>/<item>``, ``alibi:<character>``,
    ``clue:<clue>`` or ``event:<event>``."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)
    target: str
    problem: str
    quote: str = ""
    severity: Severity = "major"
    check: str = ""


class _Verdict(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)
    target: str
    ok: bool
    quote: str = ""
    problem: str = ""
    severity: Severity = "major"


class _Verdicts(BaseModel):
    """One verdict per text under review. Asking for a verdict on every text, rather than
    for a list of problems, matters with a small model: given the choice it returns an
    empty list."""

    model_config = ConfigDict(extra="ignore")
    verdicts: list[_Verdict] = Field(default_factory=list)


# --- deterministic ---------------------------------------------------------------------------


def lint(case: Case, max_suspects: int = MAX_SUSPECTS) -> tuple[list[str], list[str]]:
    """(errors, warnings). Errors make the case unusable; warnings are reported."""
    errors: list[str] = []
    warnings = list(case.lint())
    suspects = [c for c in case.characters if c.role is CharacterRole.SUSPECT]
    if len(suspects) > max_suspects:
        errors.append(f"{len(suspects)} suspects; the maximum is {max_suspects}")
    if len(suspects) < 2:
        errors.append("a case needs at least two suspects")
    killer = case.killer
    if killer.alibi is None or killer.alibi.is_truthful:
        errors.append("the killer's alibi must be false")
    for clue in case.clues:
        if not clue_anchors(clue):
            errors.append(f"clue {clue.id!r} has no usable word in its name to refer to it by")
    for ch in case.characters:
        for item in ch.items():
            if len(item.topics) < 2:
                warnings.append(f"{ch.id}/{item.id}: fewer than two topics; hard to bring up")
    return errors, warnings


# --- LLM review ------------------------------------------------------------------------------


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def quote_in(quote: str, text: str, min_chars: int = 8) -> bool:
    q = _norm(quote)
    return len(q) >= min_chars and q in _norm(text)


_SYSTEM = (
    "You are a meticulous editor reviewing a murder-mystery game case for mistakes. Judge "
    "each text on its own, strictly but fairly. Answer with one JSON object only."
)

_VERDICT_FORMAT = """

Return one verdict for EVERY id listed, in order: target (the id before the colon, copied exactly), ok (true or false), and when ok is false: quote (the exact words from that text that are wrong, copied character for character), problem (one sentence saying what is wrong and what the story says instead), severity ("major" if it changes who did what, when or where, or gives the solution away; otherwise "minor")."""


def _story(case: Case) -> str:
    t = case.truth
    lines = [
        f"THE STORY (ground truth). Victim: {case.victim.name}; {case.victim.cause_of_death}; "
        f"found in {case.victim.found_at} at {_clock(case.victim.found_time)}.",
        f"Killer: {case.killer.name}. Motive: {t.motive} Means: {t.means} Opportunity: {t.opportunity}",
        f"Full story: {t.summary}",
    ]
    for h in case.red_herrings:
        who = ", ".join(case.character(c).name for c in h.implicates)
        lines.append(f"{who} is innocent. {h.explanation}")
    lines.append("TIMELINE:")
    names = {c.id: c.name for c in case.characters}
    for e in case.timeline:
        who = ", ".join(names[p] for p in e.participant_ids) or "-"
        seen = (
            f"; witnessed by {', '.join(names[w] for w in e.witness_ids)}" if e.witness_ids else ""
        )
        lines.append(f"- {_clock(e.time)} {e.location}: {e.description} ({who}{seen})")
    return "\n".join(lines)


def _clock(when: datetime) -> str:
    """Both forms: characters speak in 12-hour time, and a small reviewer otherwise reads
    "a quarter past eleven" against 23:15 as a contradiction."""
    return f"{when:%H:%M} ({when.strftime('%I:%M %p').lstrip('0').lower()})"


_TIME_NOTE = (
    'People speak in 12-hour time: "a quarter past eleven" at night is 23:15, "half past '
    'ten" is 22:30, "a quarter to ten" is 21:45. The same moment said differently is NOT '
    'a contradiction; nor is a vague word like "late" or "early", nor a time within ten '
    "minutes of the story's, nor a time inside a range the story gives."
)


def _listing(texts: dict[str, str]) -> str:
    return "\n".join(f'- {target}: "{text}"' for target, text in texts.items())


@dataclass
class Review:
    findings: list[Finding] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)

    @property
    def major(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "major"]


class LLMChecker:
    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    async def review(self, case: Case, stats: Stats) -> Review:
        review = Review()
        checks = [
            ("spoilers", self._spoilers(case, stats)),
            ("evidence", self._evidence(case, stats)),
            ("timeline", self._timeline(case, stats)),
            *((f"statements:{c.id}", self._statements(case, c.id, stats)) for c in case.characters),
        ]
        for name, coroutine in checks:
            try:
                for finding in await coroutine:
                    finding.check = name
                    review.findings.append(finding)
            except (StageError, LLMError) as exc:
                # Fail open, like the in-game judge: a broken reviewer must not block cases.
                logger.warning("check %s failed: %s", name, exc)
                review.failed_checks.append(name)
        return review

    async def _verdicts(
        self,
        prompt: str,
        texts: dict[str, str],
        stats: Stats,
        stage: str,
        *,
        need_quote: bool = True,
    ) -> list[Finding]:
        """Findings for the texts judged not ok. With ``need_quote`` the model must point at
        the offending words, and code checks they are really in that text."""
        out = await ask(
            self.llm,
            _Verdicts,
            prompt + _VERDICT_FORMAT,
            system=_SYSTEM,
            stats=stats,
            stage=stage,
            max_tokens=1400,
            temperature=0.0,
            attempts=2,
        )
        kept = []
        for v in out.verdicts:
            if v.ok or v.target not in texts:
                continue
            if need_quote and not quote_in(v.quote, texts[v.target]):
                continue
            kept.append(
                Finding(
                    target=v.target,
                    problem=v.problem or "does not do its job",
                    quote=v.quote,
                    severity=v.severity,
                )
            )
        return kept

    async def _spoilers(self, case: Case, stats: Stats) -> list[Finding]:
        texts = {"synopsis": case.synopsis}
        for c in case.characters:
            texts[f"public:{c.id}"] = c.public_description
            if c.id == case.truth.killer_id:
                continue
            for item in c.items():
                if item.disclosure is Disclosure.VOLUNTEERED:
                    texts[f"item:{c.id}/{item.id}"] = item.content
        prompt = f"""{_story(case)}

The texts below are available to the player from the very start, before any investigation:
{_listing(texts)}

Does each text keep the solution hidden? ok is false if the text states or clearly implies that {case.killer.name} is the killer, or reveals the hidden motive or the method. ok is true otherwise: mentioning {case.killer.name} in a neutral way is fine, and the cause of death is public."""
        return await self._verdicts(prompt, texts, stats, "check:spoilers")

    async def _evidence(self, case: Case, stats: Stats) -> list[Finding]:
        truth = case.truth
        claims: dict[str, str] = {}
        required = set(case.solution.required_clue_ids)
        facts = {
            TruthAspect.MOTIVE: truth.motive,
            TruthAspect.MEANS: truth.means,
            TruthAspect.OPPORTUNITY: truth.opportunity,
        }
        for clue in case.clues:
            if clue.id in required:
                aspects = [a for a in clue.establishes if a in facts]
                claim = " and ".join(f"the {a.value} ({facts[a]})" for a in aspects)
                claims[f"clue:{clue.id}"] = (
                    f"must be evidence of {claim} against {case.killer.name}"
                )
        for h in case.red_herrings:
            who = ", ".join(case.character(c).name for c in h.implicates)
            for cid in h.debunked_by:
                claims[f"clue:{cid}"] = f"must show that {who} is innocent ({h.explanation})"
        lines = []
        for target, claim in claims.items():
            clue = case.clue(target.split(":", 1)[1])
            lines.append(f'- {target}: "{clue.name}: {clue.description}" -> {claim}')
        prompt = f"""{_story(case)}

Each piece of evidence below has a job. Decide, for each one, whether its description does that job and agrees with the story (same people, times and places).
{chr(10).join(lines)}

ok is true if the evidence does its job and agrees with the story. It does not need to prove the whole crime, only its own job; circumstantial support is enough."""
        texts = {t: case.clue(t.split(":", 1)[1]).description for t in claims}
        return await self._verdicts(prompt, texts, stats, "check:evidence", need_quote=False)

    async def _timeline(self, case: Case, stats: Stats) -> list[Finding]:
        names = {c.id: c.name for c in case.characters}
        texts = {
            f"event:{e.id}": f"{_clock(e.time)} in {e.location}: {e.description} "
            f"(taking part: {', '.join(names[p] for p in e.participant_ids) or 'nobody listed'})"
            for e in case.timeline
        }
        t = case.truth
        prompt = f"""THE STORY (ground truth). Killer: {case.killer.name}. Means: {t.means} Opportunity: {t.opportunity}
Full story: {t.summary}
The body is found in {case.victim.found_at} at {_clock(case.victim.found_time)}.

TIMELINE EVENTS to review:
{_listing(texts)}

Does each event agree with the story? ok is false if the event gives a different time or place for something the story describes, or has a different person doing it. ok is true if it agrees, or if the story simply doesn't mention it. {_TIME_NOTE}"""
        return await self._verdicts(prompt, texts, stats, "check:timeline")

    async def _statements(self, case: Case, character_id: str, stats: Stats) -> list[Finding]:
        c = case.character(character_id)
        texts: dict[str, str] = {}
        if c.alibi and c.alibi.is_truthful:
            texts[f"alibi:{c.id}"] = c.alibi.claimed
        for item in c.items():
            texts[f"item:{c.id}/{item.id}"] = item.content
        if not texts:
            return []
        lie = ""
        if c.alibi and not c.alibi.is_truthful:
            lie = f" (Their claimed alibi is a deliberate lie and is not listed; what they really did: {c.alibi.actual})"
        prompt = f"""{_story(case)}

Below is what {c.name} ({c.relationship_to_victim}) truthfully tells the detective once they decide to talk.{lie}
{_listing(texts)}

Does each statement agree with the story and the timeline? ok is false if it gives a wrong time, place or person for something in the story, describes something {c.name} could not have seen from where the timeline puts them, or has an innocent person confessing. ok is true if it agrees; small personal details the story doesn't mention are fine. {_TIME_NOTE}"""
        return await self._verdicts(prompt, texts, stats, f"check:statements:{c.id}")
