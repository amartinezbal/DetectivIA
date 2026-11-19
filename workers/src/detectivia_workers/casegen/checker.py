"""Review of a generated case: cheap deterministic checks, then a checker LLM.

``Case`` validation already guarantees references and solvability. On top of that:

- ``lint``: generator-specific rules in code (suspect cap, evidence the player can name,
  topics that make reveals reachable in conversation), and the Z3 checks of ``logic.py``
  (a possible timeline, exactly one suspect the obtainable clues can convict).
- ``text_findings``: what code can read in the texts themselves: clock times that are not
  moments of the timeline, and people placed in a room the timeline does not have them in.
- ``LLMChecker``: what code cannot read, in narrow questions: does public text give the
  killer away, does each key clue prove what it must, do the characters' statements agree
  with the story, does the timeline agree with the story.

A small model's review is noisy, so, like the in-game judge, every contradiction must come
with an exact quote that code finds in the text under review. Unverifiable findings are
dropped. A check the model could not answer is not a pass: the case is not accepted.

After a repair only the texts that changed are reviewed again; the checker is by far the
slowest part of generating a case.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from detectivia_core.engine.classifier import clue_anchors
from detectivia_core.llm import LLMError, LLMProvider
from detectivia_core.models import Case, Character, CharacterRole, Disclosure, TruthAspect

from .difficulty import MAX_SUSPECTS
from .logic import logic_check
from .schedule import Schedule, misplaced, misplaced_rooms, unknown_times
from .stages import StageError, Stats, ask, together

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


class _Issue(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)
    target: str
    quote: str = ""
    problem: str = ""
    severity: Severity = "major"


class _Issues(BaseModel):
    """The other way of asking: only the texts with a problem. Kept so that the two can
    be measured against each other (``detectivia-casegen eval-checker --style issues``)."""

    model_config = ConfigDict(extra="ignore")
    problems: list[_Issue] = Field(default_factory=list)


Style = Literal["verdicts", "issues"]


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
    errors += two_places(case)
    logic_errors, logic_warnings = logic_check(case)  # Z3: timeline and a unique killer
    return [*errors, *logic_errors], [*warnings, *logic_warnings]


def two_places(case: Case) -> list[str]:
    """Nobody takes part in two events at the same minute in different places."""
    seen: dict[tuple[str, datetime], str] = {}
    problems = []
    for e in case.timeline:
        for who in e.participant_ids:
            other = seen.setdefault((who, e.time), e.location)
            if other != e.location:
                problems.append(f"{who} is in {other} and in {e.location} at {e.time:%H:%M}")
    return problems


def grid_of(case: Case) -> Schedule:
    """Where the timeline puts each person at each of its moments ("" where it does not
    say), in the form the schedule checks read."""
    before = [e for e in case.timeline if e.time < case.victim.found_time]
    times = sorted({e.time for e in before})
    where = {c.id: [""] * len(times) for c in case.characters}
    for e in before:
        for who in (*e.participant_ids, *e.witness_ids):
            where[who][times.index(e.time)] = e.location
    return Schedule(times, [], where, case.victim.found_at, case.victim.found_time, {})


def true_texts(case: Case) -> dict[str, tuple[str, str | None]]:
    """Every text that must agree with the timeline, by target, with who says "I" in it.
    Lies (false alibis, cover stories) are not here."""
    out: dict[str, tuple[str, str | None]] = {
        f"event:{e.id}": (e.description, None) for e in case.timeline
    }
    for clue in case.clues:
        out[f"clue:{clue.id}"] = (f"{clue.name}. {clue.description}", None)
    for c in case.characters:
        if c.alibi and c.alibi.is_truthful:
            out[f"alibi:{c.id}"] = (c.alibi.claimed, c.id)
        for item in c.items():
            out[f"item:{c.id}/{item.id}"] = (item.content, c.id)
    return out


def text_findings(case: Case, *, generated: bool = True) -> list[Finding]:
    """What code can check in the texts of a case.

    In a generated case every clock time is a moment of the timeline, so one that is not
    is a certain error: major. A case written by hand may mention other times, so there it
    is minor. The two checks of who was where are heuristics (see
    ``schedule.misplaced_rooms``) and are always minor: reported, never the reason a case
    is lost."""
    grid = grid_of(case)
    names = {c.id: c.name for c in case.characters}
    locations = case.setting.locations
    found: list[Finding] = []
    for target, (text, speaker) in true_texts(case).items():
        for written in unknown_times(text, grid.clocks()):
            found.append(
                Finding(
                    target=target,
                    problem=f"{written} is not a time of the timeline ({grid.clock_list()})",
                    quote=written,
                    severity="major" if generated else "minor",
                    check="code:times",
                )
            )
        places = misplaced_rooms(grid, text, locations, names, speaker)
        people = misplaced(grid, speaker, text, names) if speaker else []
        for problem in (*places, *people):
            found.append(
                Finding(target=target, problem=problem, severity="minor", check="code:places")
            )
    if generated and (words := names_killer(case)):
        found.append(
            Finding(
                target="synopsis",
                problem=f"the briefing names {case.killer.name}, and not the other suspects",
                quote=" ".join(words),
                severity="major",
                check="code:briefing",
            )
        )
    return found


def names_killer(case: Case) -> list[str]:
    """The words of the briefing that single out the killer: part of their name, when the
    briefing does not name every other suspect too. The briefing of a generated case is
    written before anyone has a name, so this only happens when it is rewritten."""
    said = set(_norm(case.synopsis).split())

    def own(c: Character) -> set[str]:
        others = [o.name for o in case.characters if o.id != c.id] + [case.victim.name]
        shared = {w for name in others for w in _norm(name).split()}
        return {w for w in _norm(c.name).split() if len(w) >= 3} - shared

    suspects = [c for c in case.characters if c.role is CharacterRole.SUSPECT]
    if all(own(c) & said for c in suspects if c.id != case.killer.id):
        return []
    return sorted(own(case.killer) & said)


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

_ISSUE_FORMAT = """

Return "problems": one entry for each text that is NOT ok, and only for those; an empty list if every text is ok. Each entry: target (the id before the colon, copied exactly), quote (the exact words from that text that are wrong, copied character for character), problem (one sentence saying what is wrong and what the story says instead), severity ("major" if it changes who did what, when or where, or gives the solution away; otherwise "minor")."""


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
    names = {c.id: c.name for c in case.characters}
    lines.append(
        f"PEOPLE. Nobody else was there that day: {', '.join(names.values())}, and the "
        f"victim, {case.victim.name}."
    )
    lines.append(
        f"TIMELINE (the people listed are the only ones there besides, where marked, "
        f"{case.victim.name}):"
    )
    for e in case.timeline:
        present = [names[p] for p in e.participant_ids]
        if e.involves_victim:
            present.append(f"{case.victim.name}, the victim")
        seen = (
            f"; watched from nearby, unnoticed, by {', '.join(names[w] for w in e.witness_ids)}"
            if e.witness_ids
            else ""
        )
        lines.append(
            f"- {_clock(e.time)} {e.location}: {e.description} ({', '.join(present) or '-'}{seen})"
        )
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
_ALONE_NOTE = (
    'The victim counts as present wherever the timeline lists them. "Alone" said of the '
    'victim before the killer comes in, or of the killer "alone with" the victim, is NOT a '
    "contradiction; nor is a witness who watched from nearby without being noticed."
)


_PEOPLE_NOTE = (
    "A text that has someone who is not in the PEOPLE list present at, or witnessing, "
    'what it describes is NOT ok, and that is "major".'
)


def _listing(texts: dict[str, str]) -> str:
    return "\n".join(f'- {target}: "{text}"' for target, text in texts.items())


@dataclass
class Review:
    findings: list[Finding] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    calls: int = 0  # checks actually put to the model in this review

    @property
    def major(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "major"]

    @property
    def passed(self) -> bool:
        """No serious problem, and every check was answered."""
        return not self.major and not self.failed_checks


def reviewed_texts(case: Case) -> dict[str, str]:
    """Every text the checker judges, by target. Used to tell what a repair changed."""
    out = {"synopsis": case.synopsis}
    for c in case.characters:
        out[f"public:{c.id}"] = c.public_description
    out.update({target: text for target, (text, _) in true_texts(case).items()})
    return out


_Check = Callable[[Case, Stats], Awaitable["list[Finding] | None"]]


class LLMChecker:
    def __init__(self, llm: LLMProvider, style: Style = "verdicts") -> None:
        self.llm = llm
        self.style: Style = style
        self._skip: set[str] = set()

    async def review(
        self,
        case: Case,
        stats: Stats,
        *,
        previous: tuple[Case, Review] | None = None,
        only: set[str] | None = None,
    ) -> Review:
        """Review the case. With ``previous`` (the case as last reviewed, and that review),
        only the texts that changed since are put to the model again; the findings on the
        others are carried over. If the story itself changed, everything is reviewed.
        ``only`` limits the review to the named checks ("evidence", "statements:<id>")."""
        review = Review()
        self._skip = set()
        # A review with a check that failed is not built upon: everything is asked again.
        if previous and not previous[1].failed_checks and _story(previous[0]) == _story(case):
            before, now = reviewed_texts(previous[0]), reviewed_texts(case)
            self._skip = {t for t, text in now.items() if before.get(t) == text}
            review.findings += [
                f
                for f in previous[1].findings
                if f.target in self._skip and not f.check.startswith("code:")
            ]
        checks: list[tuple[str, _Check]] = [
            ("spoilers", self._spoilers),
            ("evidence", self._evidence),
            ("timeline", self._timeline),
            *(
                (f"statements:{c.id}", partial(self._statements, character_id=c.id))
                for c in case.characters
            ),
        ]
        selected = [(n, c) for n, c in checks if only is None or n in only]

        async def run(check: _Check) -> list[Finding] | Exception | None:
            try:
                return await check(case, stats)
            except (StageError, LLMError) as exc:
                return exc

        # The checks only read the case: all of them are asked at once, results kept in order.
        results = await together(*(run(check) for _, check in selected))
        for (name, _), found in zip(selected, results, strict=True):
            if isinstance(found, Exception):
                # Not a pass: a case whose review could not be completed is not accepted.
                logger.warning("check %s failed: %s", name, found)
                review.failed_checks.append(name)
                continue
            if found is None:
                continue  # nothing of this check's changed
            review.calls += 1
            for finding in found:
                finding.check = name
                review.findings.append(finding)
        return review

    def _pending(self, texts: dict[str, str]) -> dict[str, str]:
        return {t: text for t, text in texts.items() if t not in self._skip}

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
        # The profile's temperature if it sets one; otherwise deterministic.
        temperature = None if self.llm.config.temperature is not None else 0.0
        verdicts: list[_Verdict]
        if self.style == "issues":
            listed = await ask(
                self.llm,
                _Issues,
                prompt + _ISSUE_FORMAT,
                system=_SYSTEM,
                stats=stats,
                stage=stage,
                max_tokens=1400,
                temperature=temperature,
                attempts=2,
            )
            verdicts = [_Verdict(ok=False, **p.model_dump()) for p in listed.problems]
        else:
            out = await ask(
                self.llm,
                _Verdicts,
                prompt + _VERDICT_FORMAT,
                system=_SYSTEM,
                stats=stats,
                stage=stage,
                max_tokens=1400,
                temperature=temperature,
                attempts=2,
            )
            verdicts = out.verdicts
        kept = []
        for v in verdicts:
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

    async def _spoilers(self, case: Case, stats: Stats) -> list[Finding] | None:
        texts = {"synopsis": case.synopsis}
        for c in case.characters:
            texts[f"public:{c.id}"] = c.public_description
            if c.id == case.truth.killer_id:
                continue
            for item in c.items():
                if item.disclosure is Disclosure.VOLUNTEERED:
                    texts[f"item:{c.id}/{item.id}"] = item.content
        texts = self._pending(texts)
        if not texts:
            return None
        prompt = f"""{_story(case)}

The texts below are available to the player from the very start, before any investigation:
{_listing(texts)}

Does each text keep the solution hidden? ok is false if the text states or clearly implies that {case.killer.name} is the killer, or reveals the hidden motive or the method. ok is true otherwise: mentioning {case.killer.name} in a neutral way is fine, and the cause of death, the place and the time the body was found are public. This check is only about giving the solution away: a text that merely seems odd or inaccurate is ok here."""
        findings = await self._verdicts(prompt, texts, stats, "check:spoilers")
        # A small reviewer also reports texts it merely finds odd. Giving the culprit away
        # means pointing at them: unless the quoted words name the killer (or the text is
        # the killer's own description), the finding is kept but does not block the case.
        name = {w for w in _norm(case.killer.name).split() if len(w) >= 3}
        for f in findings:
            if f.target != f"public:{case.killer.id}" and not name & set(_norm(f.quote).split()):
                f.severity = "minor"
        return findings

    async def _evidence(self, case: Case, stats: Stats) -> list[Finding] | None:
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
        claims = self._pending(claims)
        if not claims:
            return None
        lines = []
        for target, claim in claims.items():
            clue = case.clue(target.split(":", 1)[1])
            lines.append(f'- {target}: "{clue.name}: {clue.description}" -> {claim}')
        prompt = f"""{_story(case)}

Each piece of evidence below has a job. Decide, for each one, whether its description does that job and agrees with the story (same people, times and places).
{chr(10).join(lines)}

ok is true if the evidence does its job and agrees with the story. It does not need to prove the whole crime, only its own job; circumstantial support is enough, and so is wording that claims a little more than it shows. ok is false only if it names a different person, time or place from the story, or does not support its job at all. {_ALONE_NOTE} {_PEOPLE_NOTE}"""
        texts = {t: case.clue(t.split(":", 1)[1]).description for t in claims}
        return await self._verdicts(prompt, texts, stats, "check:evidence", need_quote=False)

    async def _timeline(self, case: Case, stats: Stats) -> list[Finding] | None:
        names = {c.id: c.name for c in case.characters}
        texts = {
            f"event:{e.id}": f"{_clock(e.time)} in {e.location}: {e.description} "
            f"(taking part: {', '.join(names[p] for p in e.participant_ids) or 'nobody listed'})"
            for e in case.timeline
            # Someone on their own elsewhere (an alibi) is not part of the story of the
            # crime, and a small reviewer reads "nobody else was there" against it.
            # The discovery is already stated as a fact above the list.
            if (e.involves_victim or e.witness_ids or e.is_public_knowledge)
            and e.time < case.victim.found_time
        }
        texts = self._pending(texts)
        if not texts:
            return None
        t = case.truth
        prompt = f"""THE STORY (ground truth). Killer: {case.killer.name}. Means: {t.means} Opportunity: {t.opportunity}
Full story: {t.summary}
The body is found in {case.victim.found_at} at {_clock(case.victim.found_time)}.

TIMELINE EVENTS to review:
{_listing(texts)}

Does each event agree with the story? ok is false if the event gives a different time or place for something the story describes, or has a different person doing it. ok is true if it agrees, or if the story simply doesn't mention it. {_TIME_NOTE} {_ALONE_NOTE} {_PEOPLE_NOTE}"""
        return await self._verdicts(prompt, texts, stats, "check:timeline")

    async def _statements(
        self, case: Case, stats: Stats, *, character_id: str
    ) -> list[Finding] | None:
        c = case.character(character_id)
        texts: dict[str, str] = {}
        if c.alibi and c.alibi.is_truthful:
            texts[f"alibi:{c.id}"] = c.alibi.claimed
        for item in c.items():
            texts[f"item:{c.id}/{item.id}"] = item.content
        texts = self._pending(texts)
        if not texts:
            return None
        lie = ""
        if c.alibi and not c.alibi.is_truthful:
            lie = f" (Their claimed alibi is a deliberate lie and is not listed; what they really did: {c.alibi.actual})"
        prompt = f"""{_story(case)}

Below is what {c.name} ({c.relationship_to_victim}) truthfully tells the detective once they decide to talk.{lie}
{_listing(texts)}

Does each statement agree with the story and the timeline? ok is false if it gives a wrong time, place or person for something in the story, describes something {c.name} could not have seen from where the timeline puts them, or has an innocent person confessing. ok is true if it agrees; small personal details the story doesn't mention are fine. {_TIME_NOTE} {_ALONE_NOTE} {_PEOPLE_NOTE}"""
        return await self._verdicts(prompt, texts, stats, f"check:statements:{c.id}")
