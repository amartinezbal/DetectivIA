"""The LLM stages: each writes the fiction for one part of the blueprint.

    premise -> cast -> truth -> timeline -> clues -> knowledge (one call per character)

Times, places and who is present come from the schedule (``schedule.py``), built by code
after the premise. The stages write what happens. Every clock time and every room they
mention is checked here against the schedule.

Each stage is a small structured call, checked in code straight away. A failed check sends
the problems back to the model and asks again (``ask``): a small model gets a small JSON
object right far more often than a whole case, and can fix a named mistake. What it still
gets wrong on the last attempt is corrected by code where code knows the answer (a clock
time that is not in the schedule), and otherwise left for the checker.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel, Field, ValidationError

from detectivia_core.llm import LLMError, LLMProvider, LLMResponse
from detectivia_core.llm.base import strip_code_fence
from detectivia_core.models import CharacterRole, Metric, TruthAspect

from .blueprint import CharSlot, ClueRole, ClueSlot, ItemRole, ItemSlot
from .draft import (
    BeatsOut,
    CastMember,
    CastOut,
    CluesOut,
    Draft,
    EventOut,
    ItemOut,
    KnowledgeOut,
    PremiseOut,
    TextOut,
    TruthOut,
    confession_clue,
    parse_time,
    person_slug,
    say,
    slug,
    words,
)
from .schedule import (
    Beat,
    BeatKind,
    Schedule,
    clock_times,
    mentions,
    misplaced,
    misplaced_rooms,
    places_in,
    set_times,
    snap_times,
    unknown_times,
    without_misplaced,
    without_misplaced_rooms,
    wrong_place,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

THEMES = (
    "a 1920s English country house during a storm",
    "a present-day tech start-up office the night before a product launch",
    "a 1950s transatlantic ocean liner",
    "a snowed-in mountain hotel",
    "a Victorian London theatre on opening night",
    "an Antarctic research station",
    "a family vineyard in present-day Spain during the harvest",
    "a 1970s film set on location",
    "a university department during exam week",
    "a small fishing village during its summer festival",
    "a luxury sleeper train crossing Europe in the 1930s",
    "a medieval monastery",
    "a present-day hospital night shift",
    "a restaurant kitchen on the night of an important review",
    "a 1960s jazz club",
    "an archaeological dig in Egypt in the 1930s",
)

LANGUAGES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian"}


class StageError(Exception):
    """A stage could not produce usable output within its attempts."""


class Soft(str):
    """A problem worth a retry but not worth losing the case over: if only these are left
    on the last attempt, the answer is accepted, after the stage's ``fix`` has corrected
    what code can correct (and the checker LLM gets its say on the rest)."""


class ModelUse(BaseModel):
    """What one model did during a case, from the timings Ollama reports."""

    calls: int = 0
    output_tokens: int = 0
    generate_seconds: float = 0.0
    loads: int = Field(default=0, description="Times the model had to be loaded: a swap.")
    load_seconds: float = 0.0
    truncated_prompts: int = 0

    @property
    def tokens_per_second(self) -> float:
        return self.output_tokens / self.generate_seconds if self.generate_seconds else 0.0


# A call that spent longer than this loading the model found another one on the GPU.
SWAP_SECONDS = 1.0
# The writer's temperature when its profile sets none.
DEFAULT_WRITER_TEMPERATURE = 0.8


@dataclass
class Stats:
    calls: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    log: list[str] = field(default_factory=list)
    models: dict[str, ModelUse] = field(default_factory=dict)

    def record(self, model: str, response: LLMResponse) -> None:
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        use = self.models.setdefault(model, ModelUse())
        use.calls += 1
        use.truncated_prompts += response.prompt_truncated
        if response.timings:
            use.output_tokens += response.usage.output_tokens
            use.generate_seconds += response.timings.generate_s
            if response.timings.load_s >= SWAP_SECONDS:
                use.loads += 1
                use.load_seconds += response.timings.load_s


async def together(*calls: Awaitable[R]) -> list[R]:
    """Run independent LLM calls at once (vLLM batches them at little cost per call), in
    order. If one fails, the others are cancelled and that error is raised as it is, so
    callers catch ``StageError`` the same as for a single call."""
    tasks = [asyncio.ensure_future(c) for c in calls]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def ask(
    llm: LLMProvider,
    output_type: type[T],
    prompt: str,
    *,
    system: str,
    stats: Stats,
    stage: str,
    validate: Callable[[T], list[str]] | None = None,
    max_tokens: int = 2048,
    temperature: float | None = None,
    warmth: float | None = None,
    attempts: int = 3,
    fix: Callable[[T], None] | None = None,
) -> T:
    """Structured call with a repair loop: problems are fed back and the model retries.

    ``warmth`` sets the temperature relative to the one configured for the model's
    profile: inventing a premise wants more of it than copying facts into a timeline.
    ``fix`` corrects the answer in place when it is accepted with ``Soft`` problems left."""
    if warmth is not None:
        base = llm.config.temperature
        base = DEFAULT_WRITER_TEMPERATURE if base is None else base
        temperature = round(max(0.0, min(1.5, base + warmth)), 2)
    problems: list[str] = []
    for attempt in range(attempts):
        text = prompt
        if problems:
            stats.retries += 1
            text += (
                "\n\nYour previous answer was rejected for these reasons:\n"
                + "\n".join(f"- {p}" for p in problems[:8])
                + "\nWrite the whole JSON again with these fixed."
            )
        stats.calls += 1
        try:
            response = await llm.generate(
                text,
                system=system,
                max_tokens=max_tokens,
                temperature=temperature,
                json_schema=output_type.model_json_schema(),
            )
        except LLMError as exc:
            raise StageError(f"{stage}: LLM call failed: {exc}") from exc
        stats.record(llm.model, response)
        if response.truncated:
            problems = ["the answer was cut off for being too long; write shorter texts"]
        else:
            try:
                out = output_type.model_validate_json(strip_code_fence(response.text))
            except ValidationError as exc:
                problems = [
                    f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
                ]
            else:
                problems = validate(out) if validate else []
                last = attempt == attempts - 1
                if not problems or (last and all(isinstance(p, Soft) for p in problems)):
                    if problems:
                        stats.log.append(f"{stage}: accepted with: " + "; ".join(problems[:4]))
                        if fix:
                            fix(out)
                    return out
        stats.log.append(f"{stage} attempt {attempt + 1}: " + "; ".join(problems[:4]))
        logger.info("%s attempt %d rejected: %s", stage, attempt + 1, problems)
    raise StageError(f"{stage}: still invalid after {attempts} attempts: {problems[:4]}")


# --- shared context blocks ------------------------------------------------------------------


def system_prompt(draft: Draft) -> str:
    language = LANGUAGES.get(draft.spec.language, draft.spec.language)
    return (
        "You are the author of a murder-mystery case for an interrogation game. The player is "
        "a detective who searches places and questions the people involved.\n"
        "Write concrete, plausible, internally consistent fiction. Names, times and places "
        "that are already fixed must be used exactly as given; never change or contradict "
        "them.\n"
        f"Write every text in {language}. Keep the JSON keys and the ids as given.\n"
        "Answer with one JSON object only."
    )


def _premise_block(d: Draft) -> str:
    p = d.premise
    assert p
    return (
        f"CASE: {p.title}\n"
        f"Setting: {p.place}, {p.era}. {p.setting_description}\n"
        f"Locations: {', '.join(d.locations)}\n"
        f"Victim: {p.victim_name}, {p.victim_age}, {p.victim_occupation}. {p.victim_description}\n"
        f"Death: {p.cause_of_death}. Found in '{slug(p.found_at)}' at {d.found_time:%Y-%m-%d %H:%M}."
    )


def _cast_block(d: Draft) -> str:
    ids = d.char_ids
    lines = ["PEOPLE (id: name, who they are):"]
    for c in d.blueprint.characters:
        m = d.cast[c.slot]
        tag = "THE KILLER" if c.is_killer else c.role.value
        lines.append(
            f"- {ids[c.slot]}: {m.name}, {m.age}, {m.occupation}; {m.relationship_to_victim} [{tag}]"
        )
    return "\n".join(lines)


def _truth_block(d: Draft) -> str:
    t = d.truth
    assert t
    lines = [
        "WHAT REALLY HAPPENED (hidden from the player):",
        f"Killer: {d.name(d.blueprint.killer.slot)}",
        f"Motive: {t.motive}",
        f"Means: {t.means}",
        f"Opportunity: {t.opportunity}",
        f"Full story: {t.summary}",
    ]
    by_slot = {h.slot: h for h in t.red_herrings}
    for h in d.blueprint.herrings:
        text = by_slot[h.slot]
        lines.append(
            f"False lead on {d.name(h.target)} (innocent): {text.description} "
            f"The innocent truth: {text.explanation}"
        )
    return "\n".join(lines)


def _timeline_block(d: Draft) -> str:
    lines = ["TIMELINE:"]
    for e in sorted(d.timeline, key=lambda e: parse_time(e.time)):
        who = ", ".join(e.participants) or "-"
        seen = f"; seen by {', '.join(e.witnesses)}" if e.witnesses else ""
        lines.append(
            f"- {parse_time(e.time):%H:%M} {slug(e.location)}: {e.description} ({who}{seen})"
        )
    return "\n".join(lines)


def _clues_block(d: Draft) -> str:
    ids = d.clue_ids
    lines = ["EVIDENCE:"]
    for c in d.blueprint.clues:
        out = d.clues[c.slot]
        where = f"found in {slug(out.location or '')}" if c.searchable else "told by a person"
        lines.append(f"- {ids[c.slot]}: {out.name} ({where}). {out.description}")
    return "\n".join(lines)


def _schedule(d: Draft) -> Schedule:
    assert d.schedule
    return d.schedule


def _people(d: Draft, slots: list[str]) -> str:
    names = [d.name(s) for s in slots]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _beat_brief(d: Draft, b: Beat) -> str:
    """What must happen in a moment of the schedule, for the model to put into words."""
    killer = d.name(d.blueprint.killer.slot)
    seen = _people(d, b.witnesses) if b.witnesses else ""
    who = _people(d, b.participants)
    match b.kind:
        case BeatKind.GATHERING:
            return (
                f"everyone ({who}) is together with the victim; a public occasion they all remember"
            )
        case BeatKind.MOTIVE:
            return f"{killer} and the victim talk in private, and what is said shows the motive; {seen} overhears it all from just outside, and neither of them notices {seen}"
        case BeatKind.MEANS:
            return f"{killer} gets or prepares, here, what the killing will be done with; {seen} watches it from just outside, and {killer} does not notice {seen}"
        case BeatKind.APPROACH:
            return f"{killer} goes in to the victim, who is alone there; {seen} sees {killer} go in, then walks away, and {killer} does not notice {seen}"
        case BeatKind.MURDER:
            return f"THE MURDER: {killer} kills the victim; nobody else is there and nobody sees it"
        case BeatKind.FALSE_LEAD:
            return f"{who} (innocent) is here alone, doing the private thing they are ashamed of; nobody sees them"
        case _:
            many = len(b.participants) > 1
            return f"{who} (not involved) {'are here together' if many else 'is here alone'}, doing something ordinary"


def _plan_block(d: Draft) -> str:
    sch = _schedule(d)
    lines = ["THE PLAN (already decided; every time, place and person in it is final):"]
    for b in sch.beats:
        lines.append(f"- [{b.key}] {b.time:%H:%M} {b.location}: {_beat_brief(d, b)}")
    lines.append(f"- {sch.found_time:%H:%M} {sch.scene}: the body is found.")
    lines.append(_times_rule(d))
    return "\n".join(lines)


def _times_rule(d: Draft) -> str:
    return (
        f"The only clock times in this case are {_schedule(d).clock_list()}. Write them "
        f"exactly like that, in 24-hour digits, and never state any other clock time: "
        f"anything in between is told without one."
    )


def _time_problems(d: Draft, label: str, text: str) -> list[str]:
    """Soft: asked again, and if the model insists, ``_snap`` puts the nearest time of the
    plan in its place rather than losing the case."""
    sch = _schedule(d)
    bad = unknown_times(text, sch.clocks())
    if not bad:
        return []
    return [
        Soft(
            f"{label}: {', '.join(bad)} is not a time of the plan; the only clock times are "
            f"{sch.clock_list()} (tell anything else without a clock time)"
        )
    ]


def _snap(d: Draft, text: str) -> str:
    return snap_times(text, _schedule(d).clocks())


def _names(d: Draft) -> dict[str, str]:
    return {c.slot: d.name(c.slot) for c in d.blueprint.characters}


def _moment(d: Draft, b: Beat) -> int:
    return _schedule(d).times.index(b.time)


def _room_problems(d: Draft, label: str, text: str, speaker: str | None = None) -> list[str]:
    """A sentence with a clock time puts people in a room the plan does not have them in."""
    found = misplaced_rooms(_schedule(d), text, d.locations, _names(d), speaker)
    return [Soft(f"{label}: {p}") for p in found]


def _beat_room_problems(d: Draft, label: str, text: str, b: Beat) -> list[str]:
    """A text about one moment of the plan names rooms, and none is where it happens."""
    found = wrong_place(_schedule(d), text, d.locations, b.present, _moment(d, b), _names(d))
    return [Soft(f"{label}: {found}; the plan has this in {b.location}")] if found else []


# "unseen by Luca Rossi", of the very person the plan has watching.
_UNSEEN = (
    "unseen by", "unnoticed by", "unobserved by", "not seen by", "not noticed by",
    "sin ser visto por", "sin ser vista por", "sin que lo viera", "sin que la viera",
)  # fmt: skip


def _denied_witness(d: Draft, b: Beat, text: str) -> list[str]:
    low = text.lower()
    problems: list[str] = []
    for w in b.witnesses:
        name = d.name(w)
        parts = [p.lower() for p in name.split() if len(p) >= 3]
        for phrase in _UNSEEN:
            at = low.find(phrase)
            if at >= 0 and any(p in low[at : at + len(phrase) + len(name) + 12] for p in parts):
                problems.append(
                    Soft(
                        f'{b.key}: it says "{phrase} {name}", but {name} is the one who '
                        f"sees it; say that {name} watches without being noticed"
                    )
                )
                break
    return problems


def _beat_text(d: Draft) -> dict[str, str]:
    """Description of each moment, once the timeline stage has written them."""
    return {b.key: e.description for b, e in zip(_schedule(d).beats, d.timeline, strict=True)}


# --- 1. premise ---------------------------------------------------------------------------------


async def premise(llm: LLMProvider, d: Draft, stats: Stats, rng: random.Random) -> None:
    bp = d.blueprint
    theme = d.spec.theme or rng.choice(THEMES)
    people = len(bp.characters)
    avoid = (
        "It must be clearly different from these existing cases: "
        + "; ".join(d.spec.avoid_titles[-12:])
        + "\n"
        if d.spec.avoid_titles
        else ""
    )
    prompt = f"""Invent the premise of a new murder case set in: {theme}.
{avoid}
Besides the victim, exactly {people} people are involved ({bp.params.suspects} suspects and {bp.params.witnesses} witnesses). Do not name them yet.

Fields:
- title: a short evocative title.
- synopsis: 2-3 sentences briefing the detective: who died, where and when the body was found, and how many people were at the place that day. It must not hint at who did it or why, nor say who was with the victim.
- place, era, setting_description (1-2 sentences of atmosphere).
- locations: 5 to 7 places the detective can search, each a lowercase snake_case name of one or two words (e.g. "study", "boat_deck").
- victim_name, victim_age, victim_occupation, victim_description (1-2 sentences: character and what made people resent them).
- cause_of_death: the physical cause, one sentence, without naming a culprit.
- found_at: one of the locations, copied exactly.
- found_time: when the body was found, in the form YYYY-MM-DDTHH:MM:SS, with a year that fits the era."""

    def check(out: PremiseOut) -> list[str]:
        problems = []
        locs = list(dict.fromkeys(slug(x) for x in out.locations if slug(x)))
        if not 5 <= len(locs) <= 8:
            problems.append("locations must list 5 to 7 different places")
        if slug(out.found_at) not in locs:
            problems.append(f"found_at must be exactly one of the locations: {locs}")
        try:
            parse_time(out.found_time)
        except ValueError:
            problems.append("found_time must have the form YYYY-MM-DDTHH:MM:SS")
        if out.title.strip().lower() in {t.lower() for t in d.spec.avoid_titles}:
            problems.append("that title already exists; invent a different one")
        return problems

    d.premise = await ask(
        llm,
        PremiseOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage="premise",
        validate=check,
        max_tokens=900,
        warmth=0.2,
    )


# --- 2. cast ---------------------------------------------------------------------------------------


def _cast_note(d: Draft, c: CharSlot) -> str:
    opens = (
        "opens up to kindness and respect, clams up when bullied"
        if c.lever is Metric.TRUST
        else "gives way under pressure and hard evidence, unmoved by sympathy"
    )
    if c.is_killer:
        role = "suspect; secretly THE KILLER, outwardly helpful and composed"
    elif c.herring:
        role = "suspect; innocent, but hiding something unrelated that makes them look guilty"
    elif c.role is CharacterRole.SUSPECT:
        role = "suspect; innocent"
    else:
        role = "witness; not a suspect, but saw or heard something that matters"
    return f"- {c.slot}: {role}; {opens}"


async def cast(llm: LLMProvider, d: Draft, stats: Stats) -> None:
    bp = d.blueprint
    assert d.premise
    prompt = f"""{_premise_block(d)}

Invent the {len(bp.characters)} people involved. One entry per slot, in this order:
{chr(10).join(_cast_note(d, c) for c in bp.characters)}

For each: slot (copied), name (full name, all different, different from the victim's), age, occupation, relationship_to_victim, public_description (one sentence: what the detective sees at first glance; never hints at guilt), personality_summary (2 sentences the character's dialogue will be built on, including how they react to being questioned), traits (3 adjectives), speech_style (register, verbal habits), and the Big Five as numbers from 0 to 1 (openness, conscientiousness, extraversion, agreeableness, neuroticism) that fit the personality.
Make them different from each other in age, class and temperament. Every suspect needs a plausible reason to have wanted the victim dead."""

    def check(out: CastOut) -> list[str]:
        problems = []
        wanted = [c.slot for c in bp.characters]
        got = [m.slot for m in out.characters]
        if sorted(got) != sorted(wanted):
            problems.append(f"characters must have exactly these slots, once each: {wanted}")
        names = [m.name.strip().lower() for m in out.characters]
        if len(set(names)) != len(names):
            problems.append("every name must be different")
        slugs = [person_slug(m.name) for m in out.characters]
        if len(set(slugs)) != len(slugs) or not all(slugs):
            problems.append("names must differ in more than the title")
        assert d.premise
        if d.premise.victim_name.strip().lower() in names:
            problems.append("the victim cannot be one of the characters")
        first = [s.split("_")[0] for s in slugs]
        if len(set(first)) != len(first):
            problems.append("give everyone a different first name")
        return problems

    out = await ask(
        llm,
        CastOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage="cast",
        validate=check,
        max_tokens=2600,
        warmth=0.1,
    )
    by_slot = {m.slot: m for m in out.characters}
    d.cast = {c.slot: by_slot[c.slot] for c in bp.characters}


def _cast_intro(d: Draft) -> str:
    """Cast for the truth stage (ids are final once the cast exists)."""
    lines = [_cast_block(d), "", "Personalities:"]
    for c in d.blueprint.characters:
        m = d.cast[c.slot]
        lines.append(f"- {m.name}: {m.personality_summary}")
    return "\n".join(lines)


# --- 3. truth ----------------------------------------------------------------------------------------


def _proof_note(d: Draft, aspect: TruthAspect) -> str:
    clue = d.blueprint.required_clue(aspect)
    if clue.searchable:
        return f"the {aspect.value} will be proven by an object or document found by searching"
    assert clue.holder
    beat = _schedule(d).proof(aspect)
    assert beat
    return (
        f"the {aspect.value} will be proven by what {d.name(clue.holder)} saw or heard at "
        f"{beat.time:%H:%M} in {beat.location}"
    )


async def truth(
    llm: LLMProvider, d: Draft, stats: Stats, feedback: list[str] | None = None
) -> None:
    bp, sch = d.blueprint, _schedule(d)
    killer = d.name(bp.killer.slot)
    murder = sch.murder_time
    herrings = ""
    if bp.herrings:
        herrings = "\nred_herrings: one entry per false lead, with the slot copied:\n" + "\n".join(
            f"- {h.slot}: {d.name(h.target)} is innocent but looks guilty. description = why "
            f"they look guilty (one sentence, no clock time); explanation = the innocent "
            f"truth: what they were really doing, alone, in "
            f"{sch.at_murder(h.target)} at {murder:%H:%M} (one sentence)."
            for h in bp.herrings
        )
    got = sch.proof(TruthAspect.MEANS)
    means_note = (
        f" What it was done with was got or prepared in {got.location} and used in {sch.scene}."
        if got
        else ""
    )
    prompt = f"""{_premise_block(d)}

{_cast_intro(d)}

{_plan_block(d)}

Write the story behind the plan. The killer is {killer}, acting alone.
- motive: why {killer} killed the victim (1-2 sentences, specific, no clock time).
- means: exactly how, consistent with the cause of death (1-2 sentences).{means_note}
- opportunity: that {killer} was alone with the victim in {sch.scene} at {murder:%H:%M}, and why nobody noticed (1-2 sentences, with that clock time).
- summary: the plan told as a story in 4-7 sentences, in order: who did what, where and why, each moment with its clock time copied from the plan. Plain facts only. Add reasons and details, never a moment, a place or a clock time that the plan does not have.
Design it so that it can be proven this way: {"; ".join(_proof_note(d, a) for a in (TruthAspect.MOTIVE, TruthAspect.MEANS, TruthAspect.OPPORTUNITY))}.{herrings}{_feedback(feedback)}"""

    def check(out: TruthOut) -> list[str]:
        problems = []
        wanted = [h.slot for h in bp.herrings]
        # Extra false leads the model invents are dropped; only a missing one is a problem.
        out.red_herrings = [h for h in out.red_herrings if h.slot in wanted]
        if sorted(h.slot for h in out.red_herrings) != sorted(wanted):
            problems.append(f"red_herrings must have exactly these slots: {wanted}")
        # By first name or surname: either identifies them (first names are all different).
        if not set(person_slug(killer).split("_")) & set(words(out.summary)):
            problems.append(f"the summary must name the killer, {killer}")
        clock = (murder.hour, murder.minute)
        if not mentions(out.summary, clock):
            problems.append(f"the summary must give the time of the murder, {murder:%H:%M}")
        if not mentions(out.opportunity, clock):
            problems.append(f"opportunity must give the time of the murder, {murder:%H:%M}")
        texts = {
            "motive": out.motive,
            "means": out.means,
            "opportunity": out.opportunity,
            "summary": out.summary,
        }
        for h in out.red_herrings:
            texts[f"red_herrings {h.slot}"] = f"{h.description} {h.explanation}"
        for label, text in texts.items():
            problems += _time_problems(d, label, text)
        problems += _room_problems(d, "summary", out.summary)
        for h in out.red_herrings:
            target = next(x.target for x in bp.herrings if x.slot == h.slot)
            found = wrong_place(
                sch, h.explanation, d.locations, [target], len(sch.times) - 1, _names(d)
            )
            if found:
                problems.append(Soft(f"red_herrings {h.slot}: explanation: {found}"))
        return problems

    def fix(out: TruthOut) -> None:
        out.motive, out.means = _snap(d, out.motive), _snap(d, out.means)
        out.opportunity, out.summary = _snap(d, out.opportunity), _snap(d, out.summary)
        for h in out.red_herrings:
            h.description, h.explanation = _snap(d, h.description), _snap(d, h.explanation)

    d.truth = await ask(
        llm,
        TruthOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage="truth",
        validate=check,
        max_tokens=1300,
        warmth=0.0,
        fix=fix,
    )


def _feedback(feedback: list[str] | None) -> str:
    if not feedback:
        return ""
    return "\n\nA reviewer found these problems in the previous version; fix them:\n" + "\n".join(
        f"- {f}" for f in feedback[:6]
    )


# --- 4. timeline -----------------------------------------------------------------------------------


async def timeline(
    llm: LLMProvider, d: Draft, stats: Stats, feedback: list[str] | None = None
) -> None:
    """The events are the schedule's moments: code has the time, the place and the people;
    the model writes one sentence saying what happens in each."""
    sch = _schedule(d)
    ids = d.char_ids
    keys = [b.key for b in sch.beats]
    prompt = f"""{_premise_block(d)}

{_cast_block(d)}

{_truth_block(d)}

{_plan_block(d)}

Write what happens in each moment of the plan: one entry per key (the word in square brackets), with the key copied. The discovery of the body needs no entry.
description: one concrete sentence telling what happens there, naming the people, consistent with the full story above. Leave the clock time out of the sentence; if it names a place, it is the place of that moment in the plan. The gathering is public, so its sentence must not give away anything secret.{_feedback(feedback)}"""

    def check(out: BeatsOut) -> list[str]:
        problems = []
        # Entries the plan has no moment for (the discovery, a moment written twice) are
        # dropped; only a missing one is a problem.
        first = {e.key: e for e in reversed(out.events) if e.key in keys}
        out.events = [first[k] for k in keys if k in first]
        missing = [k for k in keys if k not in first]
        if missing:
            problems.append(
                f"events must have exactly these keys, once each: {keys}; missing: {missing}"
            )
            return problems
        for e in out.events:
            if len(e.description) < 20:
                problems.append(f"{e.key}: description too thin")
            problems += _time_problems(d, e.key, e.description)
            beat = sch.beat(e.key)
            problems += _beat_room_problems(d, e.key, e.description, beat)
            problems += _denied_witness(d, beat, e.description)
        return problems

    def fix(out: BeatsOut) -> None:
        for e in out.events:
            e.description = _snap(d, e.description)

    out = await ask(
        llm,
        BeatsOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage="timeline",
        validate=check,
        max_tokens=1600,
        warmth=-0.2,
        fix=fix,
    )
    text = {e.key: e.description for e in out.events}
    d.timeline = [
        EventOut(
            time=b.time.isoformat(),
            location=b.location,
            description=text[b.key],
            participants=[ids[s] for s in b.participants],
            witnesses=[ids[s] for s in b.witnesses],
            involves_victim=b.involves_victim,
            is_public=b.is_public,
        )
        for b in sch.beats
    ]


# --- 5. clues ----------------------------------------------------------------------------------------


def _clue_note(d: Draft, c: ClueSlot) -> str:
    bp, t, sch = d.blueprint, d.truth, _schedule(d)
    assert t
    killer = d.name(bp.killer.slot)
    found = f" Found by searching {sch.clue_places[c.slot]}." if c.searchable else ""
    if c.searchable and bp.lead_to(c.slot):
        found += " It is out of sight there: say what it is behind, under or inside."
    if c.role is ClueRole.REQUIRED:
        assert c.aspect
        fact = getattr(t, c.aspect.value)
        if c.searchable:
            return (
                f"- {c.slot}: an object, document or trace. It must prove the "
                f"{c.aspect.value} ({fact}) and point at {killer}.{found}"
            )
        assert c.holder
        who = d.name(c.holder)
        beat = sch.proof(c.aspect)
        assert beat
        return (
            f"- {c.slot}: TESTIMONY. What {who} personally saw or heard at {beat.time:%H:%M} "
            f'in {beat.location} ("{_beat_text(d)[beat.key]}"), which proves the '
            f"{c.aspect.value} ({fact}) and points at {killer}. Name it like "
            f'"{who.split()[-1]}\'s account of ..."; describe it in the third person with '
            f"that time and that place, and no other clock time. kind is testimonial."
        )
    if c.role is ClueRole.PROMPT:
        assert c.about
        who = d.name(bp.clue(c.about).holder or "")
        base = (
            f"- {c.slot}: a small object or document tied to what {who} witnessed in {c.about}. "
            f"On its own it proves nothing, but {who} cannot deny what they saw once shown it."
        )
        if c.searchable:
            return base + found
        return base + f" {d.name(c.holder or '')} has it and hands it over."
    herring = next(h for h in bp.herrings if h.slot == c.about)
    text = next(h for h in t.red_herrings if h.slot == herring.slot)
    target = d.name(herring.target)
    if c.role is ClueRole.MISLEADING:
        return (
            f"- {c.slot}: it seems to give {target} a motive ({text.description}) "
            f"without mentioning the innocent explanation.{found}"
        )
    return (
        f"- {c.slot}: it proves {target} could not have done it: it shows they were in "
        f"{sch.at_murder(herring.target)} at {sch.murder_time:%H:%M} ({text.explanation}).{found}"
    )


async def clues(
    llm: LLMProvider, d: Draft, stats: Stats, feedback: list[str] | None = None
) -> None:
    bp, sch = d.blueprint, _schedule(d)
    wanted = [c for c in bp.clues if c.role is not ClueRole.CONFESSION]
    prompt = f"""{_premise_block(d)}

{_cast_block(d)}

{_truth_block(d)}

{_timeline_block(d)}

Write the evidence. One entry per slot, with the slot copied:
{chr(10).join(_clue_note(d, c) for c in wanted)}

Each entry: slot, name (2-4 words, distinctive, all different; the detective refers to evidence by name), description (1-2 sentences saying exactly what it is and what it shows, with names, places and clock times copied from the timeline above), kind (physical, documentary, forensic, digital or testimonial).
Where each piece of evidence is found is already decided and given above: the description must fit that place and must not say it was found anywhere else. That place is only where the detective finds it: it does not mean anyone was there at any moment, so never write that a person was in a place at a clock time unless the timeline above has them there then. {_times_rule(d)}{_feedback(feedback)}"""

    def proof_beat(c: ClueSlot) -> Beat | None:
        """The moment of the plan a testimony is about."""
        if c.role is ClueRole.REQUIRED and not c.searchable and c.aspect:
            return sch.proof(c.aspect)
        return None

    def check(out: CluesOut) -> list[str]:
        problems = []
        slots = [c.slot for c in wanted]
        if sorted(c.slot for c in out.clues) != sorted(slots):
            problems.append(f"clues must have exactly these slots, once each: {slots}")
            return problems
        by_slot = {c.slot: c for c in out.clues}
        raw = [slug(by_slot[s].name, max_words=4) for s in slots]
        if len(set(raw)) != len(raw) or not all(raw):
            problems.append("every clue needs a different, non-empty name")
        for c in wanted:
            o = by_slot[c.slot]
            if len(o.name) > 60:
                problems.append(Soft(f"{c.slot}: name too long; use 2-4 words"))
            if len(o.description) < 25:
                problems.append(f"{c.slot}: description too thin")
            text = f"{o.name}. {o.description}"
            problems += _time_problems(d, c.slot, text)
            problems += _room_problems(d, c.slot, o.description)
            if beat := proof_beat(c):
                clock = (beat.time.hour, beat.time.minute)
                others = [w for w, means in clock_times(text) if clock not in means]
                if others or not mentions(text, clock):
                    problems.append(
                        Soft(
                            f"{c.slot}: this is about what happened at {beat.time:%H:%M} in "
                            f"{beat.location}; give that clock time and no other"
                        )
                    )
                problems += _beat_room_problems(d, c.slot, o.description, beat)
            elif c.role is ClueRole.DEBUNK:
                target = next(h.target for h in bp.herrings if h.slot == c.about)
                found = wrong_place(
                    sch, o.description, d.locations, [target], len(sch.times) - 1, _names(d)
                )
                if found:
                    problems.append(Soft(f"{c.slot}: {found}"))
        return problems

    def fix(out: CluesOut) -> None:
        by_slot = {c.slot: c for c in out.clues}
        for c in wanted:
            o = by_slot[c.slot]
            if len(o.name) > 60:
                o.name = " ".join(o.name.split()[:4])[:60]
            if beat := proof_beat(c):
                clock = (beat.time.hour, beat.time.minute)
                o.name, o.description = set_times(o.name, clock), set_times(o.description, clock)
            else:
                o.name, o.description = _snap(d, o.name), _snap(d, o.description)
                if c.role is not ClueRole.DEBUNK:
                    # Evidence that has someone in a room when they were in another.
                    o.description = without_misplaced_rooms(
                        sch, o.description, d.locations, _names(d)
                    )

    out = await ask(
        llm,
        CluesOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage="clues",
        validate=check,
        max_tokens=2200,
        warmth=-0.2,
        fix=fix,
    )
    by_slot = {c.slot: c for c in out.clues}
    d.clues = {c.slot: by_slot[c.slot] for c in wanted}
    for c in wanted:
        # Where it is found is the schedule's, whatever the model wrote.
        d.clues[c.slot].location = sch.clue_places.get(c.slot)
    d.clues["c_confession"] = confession_clue(d)


# --- 6. knowledge (one call per character) ----------------------------------------------------------


def _row_block(d: Draft, c: CharSlot) -> str:
    """The character's own row of the schedule: where they were at each moment, with whom,
    and what they saw. This is all they can truthfully say about times and places."""
    sch, name, text = _schedule(d), d.name(c.slot), _beat_text(d)
    lines = [f"WHERE {name.upper()} WAS (fixed; the truth about {name}'s evening):"]
    for moment, when in enumerate(sch.times):
        place = sch.where[c.slot][moment]
        beat = next((b for b in sch.beats if b.time == when and c.slot in b.present), None)
        if beat and c.slot in beat.witnesses:
            lines.append(
                f"- {when:%H:%M} just outside {place}, unnoticed, and saw or overheard this: "
                f"{text[beat.key]}"
            )
        elif beat:
            lines.append(f"- {when:%H:%M} in {place}: {text[beat.key]}")
        else:
            others = sch.companions(c.slot, moment)
            company = f"with {_people(d, others)}" if others else "alone"
            lines.append(f"- {when:%H:%M} in {place}, {company}; nothing notable happened")
    lines.append(
        f"- {sch.found_time:%H:%M} the body is found in {sch.scene}. {name} was not in "
        f"{sch.scene} at any other time than listed above."
    )
    return "\n".join(lines)


def _item_note(d: Draft, c: CharSlot, item: ItemSlot) -> str:
    bp, t, sch = d.blueprint, d.truth, _schedule(d)
    assert t
    name = d.name(c.slot)
    clue = d.clues[item.clue] if item.clue else None
    match item.role:
        case ItemRole.SMALLTALK:
            if c.is_killer and bp.herrings:
                other = d.name(bp.herrings[0].target)
                what = (
                    f"a true fact that makes {other} look suspicious (why they look guilty is "
                    f"in the false lead above), told as something {name} saw or heard earlier, "
                    f"or knows from before that day. {name} was not with {other} at the time "
                    f"of the murder and does not know where {other} was or what {other} did "
                    f"then; never mention the innocent explanation; no clock time and no room"
                )
            elif c.is_killer:
                what = "a true, harmless fact about the victim that makes the killer sound helpful; no clock time"
            else:
                what = (
                    "a true, harmless fact about the victim or the household that they share "
                    "freely; it must not say who the killer is; no clock time"
                )
            return f"- {item.slot} (shared freely): {what}."
        case ItemRole.OBSERVATION:
            return f"- {item.slot} (held back at first): a small true thing {name} noticed in one of the places they were in (see where {name} was); it must not identify the killer."
        case ItemRole.WARMUP:
            seen = sch.witnessed(c.slot)
            near = f" (near {seen[0].location} at {seen[0].time:%H:%M})" if seen else ""
            return f"- {item.slot} (held back at first): {name} admits they were near where something happened{near} and noticed something was wrong, without yet saying what they saw."
        case ItemRole.TESTIMONY | ItemRole.HANDOVER:
            assert clue
            verb = "tells" if item.role is ItemRole.TESTIMONY else "produces and explains"
            return f'- {item.slot} (held back at first): {name} {verb} this evidence: "{clue.name}: {clue.description}" Same facts, same time and place, in their own voice.'
        case ItemRole.LEAD:
            hidden = d.clues[item.unlocks or ""]
            room = sch.clue_places[item.unlocks or ""]
            return (
                f"- {item.slot} (held back at first): A LEAD. {name} tells the detective that "
                f"{room} is worth searching: earlier that day {name} noticed something out of "
                f'place there (what the detective will then find: "{hidden.name}: '
                f'{hidden.description}"). {name} names {room} and says roughly where to look, '
                f"without knowing what it proves. No clock time. topics include the place."
            )
        case ItemRole.MOTIVE_SECRET:
            return f"- {item.slot} (SECRET): admits the motive, not yet the murder: {t.motive} cover_story: a smooth denial that there was any trouble with the victim."
        case ItemRole.CONFESSION:
            return f"- {item.slot} (SECRET): the full confession: {t.means} {t.opportunity} cover_story: flatly repeats the false alibi."
        case ItemRole.HERRING_SECRET:
            text = next(h for h in t.red_herrings if h.slot == item.herring)
            return f"- {item.slot} (SECRET): the innocent truth they are ashamed of: {text.explanation} cover_story: the false alibi, said convincingly."
        case _:
            return f"- {item.slot} (SECRET): an embarrassing private secret that has nothing to do with the murder or with that evening (invent it: an affair, a debt, a lie...). It involves nobody else on the list of people and has no clock time. cover_story: a bland denial."


async def knowledge(
    llm: LLMProvider, d: Draft, c: CharSlot, stats: Stats, feedback: list[str] | None = None
) -> None:
    bp, sch = d.blueprint, _schedule(d)
    member: CastMember = d.cast[c.slot]
    slots = bp.items_of(c.slot)
    murder = sch.murder_time
    if not c.alibi_truthful:
        covers = "hides the opportunity" if c.is_killer else "covers their secret"
        alibi = (
            f"alibi_claimed is a LIE that {covers}: {member.name} says they were in "
            f"{sch.claimed[c.slot]} at {murder:%H:%M}, alone. alibi_actual is the truth: they "
            f"were in {sch.at_murder(c.slot)}, and what they were doing there."
        )
    else:
        others = sch.companions(c.slot)
        company = f"with {_people(d, others)}" if others else "alone"
        alibi = (
            f"alibi_claimed is true: at {murder:%H:%M} they were in {sch.at_murder(c.slot)}, "
            f"{company}. It is about that moment only; they were in other places earlier, so "
            f'never "all evening" or "all night". alibi_actual is "".'
        )
    names = {x.slot: d.name(x.slot) for x in bp.characters}
    prompt = f"""{_premise_block(d)}

{_cast_block(d)}

{_truth_block(d)}

{_timeline_block(d)}

{_row_block(d, c)}

Write what {member.name} ({d.char_ids[c.slot]}) knows and says. Personality: {member.personality_summary} Speech: {member.speech_style}

alibi_claimed: one first-person sentence, what {member.name} tells the detective they were doing at the time of the murder. {alibi}

items: one entry per slot, with the slot copied:
{chr(10).join(_item_note(d, c, i) for i in slots)}

Each item:
- content: 1-2 first-person sentences in {member.name}'s voice, exactly as they would say it aloud once they decide to tell. Concrete: names and places. No stage directions.
- topics: 4-6 single lowercase words a detective would naturally use when asking about this (people's first names, objects, places, "argument", "money"...).
- why_hidden: for SECRET items, why they hide it, one short sentence; otherwise \"\".
- cover_story: for SECRET items, the first-person lie they tell instead until they give in; otherwise \"\".
{member.name} only knows what they did, saw or heard themselves, where they were. They never place themselves, or anyone else, somewhere the lists above do not. {_times_rule(d)}{_feedback(feedback)}"""

    def check(out: KnowledgeOut) -> list[str]:
        problems: list[str] = []
        wanted = [i.slot for i in slots]
        if sorted(i.slot for i in out.items) != sorted(wanted):
            problems.append(f"items must have exactly these slots, once each: {wanted}")
            return problems
        by_slot = {i.slot: i for i in out.items}
        true_texts = {i.slot: by_slot[i.slot].content for i in slots}
        if c.alibi_truthful:
            true_texts["alibi_claimed"] = out.alibi_claimed
        else:
            true_texts["alibi_actual"] = out.alibi_actual
        for item in slots:
            o = by_slot[item.slot]
            if len(o.content) < 15:
                problems.append(f"{item.slot}: content is too short")
            if item.is_secret and len(o.cover_story) < 8:
                problems.append(f"{item.slot}: a SECRET item needs a cover_story")
            if item.is_secret and o.cover_story.strip().lower() == o.content.strip().lower():
                problems.append(f"{item.slot}: the cover_story must be a lie, not the content")
        if not c.alibi_truthful and len(out.alibi_actual) < 8:
            problems.append("alibi_actual must say what they really did")
        if len(out.alibi_claimed) < 8:
            problems.append("alibi_claimed is missing")
        for item in slots:
            if item.role is ItemRole.LEAD:
                room = sch.clue_places[item.unlocks or ""]
                if room not in places_in(by_slot[item.slot].content, d.locations):
                    problems.append(
                        Soft(f"{item.slot}: it must tell the detective to look in {room}")
                    )
        # What they say truthfully must fit the schedule (their lies need not).
        for label, text in true_texts.items():
            problems += _time_problems(d, label, text)
            problems += [Soft(f"{label}: {p}") for p in misplaced(sch, c.slot, text, names)]
            problems += _room_problems(d, label, text, speaker=c.slot)
        # The alibi is about the moment of the murder, whether or not it gives the time.
        label, text = next(reversed(true_texts.items()))
        found = wrong_place(sch, text, d.locations, [c.slot], len(sch.times) - 1, names)
        if found:
            problems.append(Soft(f"{label}: {found}"))
        return problems

    def fix(out: KnowledgeOut) -> None:
        # Lies too: a false alibi with a time nobody else mentions only confuses.
        out.alibi_claimed, out.alibi_actual = (
            _snap(d, out.alibi_claimed),
            _snap(d, out.alibi_actual),
        )
        for i in out.items:
            i.content, i.cover_story = _snap(d, i.content), _snap(d, i.cover_story)
            # What they could not have seen from where they were is left out.
            i.content = without_misplaced(sch, c.slot, i.content, d.locations, names)
        for item in slots:
            if item.role is ItemRole.LEAD:
                _point_at(d, by_item(out, item.slot), sch.clue_places[item.unlocks or ""])

    d.knowledge[c.slot] = await ask(
        llm,
        KnowledgeOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage=f"knowledge:{c.slot}",
        validate=check,
        max_tokens=1500,
        warmth=-0.1,
        fix=fix,
    )


def by_item(out: KnowledgeOut, slot: str) -> ItemOut:
    return next(i for i in out.items if i.slot == slot)


def _point_at(d: Draft, item: ItemOut, room: str) -> None:
    """A lead is no use unless it names the place and can be asked about by it."""
    words = room.replace("_", " ")
    if room not in places_in(item.content, d.locations):
        item.content = f"{item.content.rstrip()} {say(d.spec.language, 'look_in', room=words)}"
    for word in words.split():
        if len(word) >= 3 and word.lower() not in (t.lower() for t in item.topics):
            item.topics.append(word.lower())


# --- small rewrites used by the repair loop --------------------------------------------------------


async def rewrite(llm: LLMProvider, d: Draft, stats: Stats, text: str, problem: str) -> str:
    prompt = f"""{_premise_block(d)}

This text is shown to the player before they investigate:
\"\"\"{text}\"\"\"

Problem: {problem}

Rewrite it at about the same length so the problem is gone. It must not hint at who the killer is, their motive or the method. Return {{"text": "..."}}."""
    out = await ask(
        llm,
        TextOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage="rewrite",
        validate=lambda o: [] if len(o.text) >= 20 else ["too short"],
        max_tokens=400,
        warmth=-0.3,
    )
    return out.text
