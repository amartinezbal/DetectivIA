"""The LLM stages: each writes the fiction for one part of the blueprint.

    premise -> cast -> truth -> timeline -> clues -> knowledge (one call per character)

Each stage is a small structured call, checked in code straight away. A failed check sends
the problems back to the model and asks again (``ask``): an 8B model gets a small JSON
object right far more often than a whole case, and can fix a named mistake.
"""

from __future__ import annotations

import logging
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from detectivia_core.llm import LLMError, LLMProvider
from detectivia_core.llm.base import strip_code_fence
from detectivia_core.models import CharacterRole, Metric, TruthAspect

from .blueprint import CharSlot, ClueRole, ClueSlot, ItemRole, ItemSlot
from .draft import (
    CastMember,
    CastOut,
    CluesOut,
    Draft,
    EventOut,
    KnowledgeOut,
    PremiseOut,
    TextOut,
    TimelineOut,
    TruthOut,
    coerce_time,
    confession_clue,
    parse_time,
    person_slug,
    slug,
    words,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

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


@dataclass
class Stats:
    calls: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    log: list[str] = field(default_factory=list)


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
    attempts: int = 3,
) -> T:
    """Structured call with a repair loop: problems are fed back and the model retries."""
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
        stats.input_tokens += response.usage.input_tokens
        stats.output_tokens += response.usage.output_tokens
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
                if not problems:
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
- synopsis: 2-3 sentences briefing the detective: who died, where, when, how many people were around. It must not hint at who did it or why.
- place, era, setting_description (1-2 sentences of atmosphere).
- locations: 5 to 7 places the detective can search, each a lowercase snake_case name of one or two words (e.g. "study", "boat_deck").
- victim_name, victim_age, victim_occupation, victim_description (1-2 sentences: character and what made people resent them).
- cause_of_death: the physical cause, one sentence, without naming a culprit.
- found_at: one of the locations, copied exactly.
- found_time: when the body was found, in the form YYYY-MM-DDTHH:MM:SS, with a year that fits the era."""

    def check(out: PremiseOut) -> list[str]:
        problems = []
        locs = list(dict.fromkeys(slug(x) for x in out.locations if slug(x)))
        if not 4 <= len(locs) <= 8:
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
        temperature=1.0,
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
        temperature=0.9,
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
    return f"the {aspect.value} will be proven by something {d.name(clue.holder)} saw or heard"


async def truth(
    llm: LLMProvider, d: Draft, stats: Stats, feedback: list[str] | None = None
) -> None:
    bp = d.blueprint
    killer = d.name(bp.killer.slot)
    herrings = ""
    if bp.herrings:
        herrings = "\nred_herrings: one entry per false lead, with the slot copied:\n" + "\n".join(
            f"- {h.slot}: {d.name(h.target)} is innocent but looks guilty. description = why "
            f"they look guilty (one sentence); explanation = the innocent truth, including "
            f"where they really were at the time of the murder (one sentence)."
            for h in bp.herrings
        )
    prompt = f"""{_premise_block(d)}

{_cast_intro(d)}

Decide what really happened. The killer is {killer}, acting alone.
- motive: why {killer} killed the victim (1-2 sentences, specific).
- means: exactly how, consistent with the cause of death (1-2 sentences).
- opportunity: when and where {killer} was alone with the victim or had access, with clock times (1-2 sentences).
- summary: the full story in 4-6 sentences, in order, each key moment with its 24-hour clock time (like 22:30), all before the body is found at {d.found_time:%H:%M}. Plain facts only: who did what, where, when. These times are final; everything else in the case will copy them.
Design it so that it can be proven this way: {"; ".join(_proof_note(d, a) for a in (TruthAspect.MOTIVE, TruthAspect.MEANS, TruthAspect.OPPORTUNITY))}.{herrings}{_feedback(feedback)}"""

    def check(out: TruthOut) -> list[str]:
        problems = []
        wanted = [h.slot for h in bp.herrings]
        # Extra false leads the model invents are dropped; only a missing one is a problem.
        out.red_herrings = [h for h in out.red_herrings if h.slot in wanted]
        if sorted(h.slot for h in out.red_herrings) != sorted(wanted):
            problems.append(f"red_herrings must have exactly these slots: {wanted}")
        last = words(killer)[-1]
        if last not in words(out.summary):
            problems.append(f"the summary must name the killer, {killer}")
        if len(re.findall(r"\b\d{1,2}[:.]\d{2}\b", out.summary)) < 2:
            problems.append("the summary must give clock times (like 22:30) for the key moments")
        if not re.search(r"\b\d{1,2}[:.]\d{2}\b", out.opportunity):
            problems.append("opportunity must give the clock time (like 22:30)")
        return problems

    d.truth = await ask(
        llm,
        TruthOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage="truth",
        validate=check,
        max_tokens=1300,
        temperature=0.8,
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
    bp = d.blueprint
    ids = d.char_ids
    known = set(ids.values())
    locations = d.locations
    killer_id = ids[bp.killer.slot]
    must = []
    for clue in bp.clues:
        if clue.required and clue.holder:
            must.append(
                f"- an event that proves the {clue.aspect.value if clue.aspect else ''} and "
                f"lists {ids[clue.holder]} in witnesses (they saw or overheard it)"
            )
    for h in bp.herrings:
        must.append(
            f"- an event showing where {ids[h.target]} really was around the time of the murder"
        )
    prompt = f"""{_premise_block(d)}

{_cast_block(d)}

{_truth_block(d)}

Write the timeline of the day as 6 to 9 events in chronological order. Every moment of the full story above must appear with exactly the same clock time, place and people. Do NOT include the discovery of the body; it is added automatically.
Each event: time (ISO date-time on the same date as the discovery, before {d.found_time:%H:%M}), location (one of: {", ".join(locations)}), description (one sentence, concrete), participants (ids of the people taking part), witnesses (ids of people who saw or overheard it without taking part), involves_victim (true if the victim takes part), is_public (true only if everyone present knows it happened, like a dinner or an announcement; anything secret or incriminating is false).
Use only these ids: {", ".join(sorted(known))}. The victim has no id; set involves_victim instead.
It must include:
- the murder itself, with {killer_id} as participant, involves_victim true, is_public false
{chr(10).join(must)}
- one public event early on that gathers most people{_feedback(feedback)}"""

    victim = person_slug(d.premise.victim_name) if d.premise else ""

    def resolve(refs: list[str], event: EventOut) -> list[str]:
        """Ids as written, or recovered from a name. The model often lists the victim as a
        participant: that becomes ``involves_victim``. Anything else unknown is dropped."""
        out: list[str] = []
        for ref in refs:
            key = person_slug(ref)
            if key and (key == victim or key in victim.split("_")):
                event.involves_victim = True
                continue
            match = ref if ref in known else key if key in known else None
            if match is None:
                starts = [k for k in known if key and k.split("_")[0] == key.split("_")[0]]
                match = starts[0] if len(starts) == 1 else None
            if match and match not in out:
                out.append(match)
        return out

    def check(out: TimelineOut) -> list[str]:
        problems = []
        if not 4 <= len(out.events) <= 12:
            problems.append("write 6 to 9 events")
        for n, e in enumerate(out.events, 1):
            e.participants = resolve(e.participants, e)
            e.witnesses = resolve(e.witnesses, e)
            try:
                when = coerce_time(e.time, d.found_time)
            except ValueError:
                problems.append(f"event {n}: time must be ISO like {d.found_time.isoformat()}")
                continue
            # A body found after midnight: evening events belong to the day before.
            if when > d.found_time and when - timedelta(days=1) <= d.found_time:
                when -= timedelta(days=1)
            e.time = when.isoformat()
            if when > d.found_time:
                problems.append(f"event {n} is after the body is found ({d.found_time:%H:%M})")
            if (d.found_time - when).days >= 2:
                problems.append(f"event {n}: keep events within a day of the discovery")
            if slug(e.location) not in locations:
                problems.append(f"event {n}: location must be one of {locations}")
        if not any(killer_id in e.participants and e.involves_victim for e in out.events):
            problems.append(f"no event has {killer_id} as participant with involves_victim true")
        for clue in bp.clues:
            if clue.required and clue.holder:
                holder = ids[clue.holder]
                if not any(holder in e.witnesses or holder in e.participants for e in out.events):
                    problems.append(f"{holder} must be listed as a witness of some event")
        return problems

    out = await ask(
        llm,
        TimelineOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage="timeline",
        validate=check,
        max_tokens=2000,
        temperature=0.6,
    )
    d.timeline = sorted(out.events, key=lambda e: parse_time(e.time))


# --- 5. clues ----------------------------------------------------------------------------------------


def _clue_note(d: Draft, c: ClueSlot) -> str:
    bp, t = d.blueprint, d.truth
    assert t
    killer = d.name(bp.killer.slot)
    if c.role is ClueRole.REQUIRED:
        assert c.aspect
        fact = getattr(t, c.aspect.value)
        if c.searchable:
            return (
                f"- {c.slot}: an object, document or trace the detective finds by searching. It "
                f"must prove the {c.aspect.value} ({fact}) and point at {killer}."
            )
        assert c.holder
        who = d.name(c.holder)
        return (
            f"- {c.slot}: TESTIMONY. What {who} personally saw or heard that proves the "
            f"{c.aspect.value} ({fact}) and points at {killer}. Name it like \"{who.split()[-1]}'s "
            f'account of ..."; describe it in the third person with the time and place. '
            f"location is null, kind is testimonial."
        )
    if c.role is ClueRole.PROMPT:
        assert c.about
        who = d.name(bp.clue(c.about).holder or "")
        base = (
            f"- {c.slot}: a small object or document tied to what {who} witnessed in {c.about}. "
            f"On its own it proves nothing, but {who} cannot deny what they saw once shown it."
        )
        if c.searchable:
            return base + " Found by searching."
        return base + f" {d.name(c.holder or '')} has it and hands it over; location is null."
    herring = next(h for h in bp.herrings if h.slot == c.about)
    text = next(h for h in t.red_herrings if h.slot == herring.slot)
    target = d.name(herring.target)
    if c.role is ClueRole.MISLEADING:
        return (
            f"- {c.slot}: found by searching. It seems to give {target} a motive "
            f"({text.description}) without mentioning the innocent explanation."
        )
    return (
        f"- {c.slot}: found by searching. It proves {target} could not have done it "
        f"({text.explanation}), with a concrete time or place."
    )


async def clues(
    llm: LLMProvider, d: Draft, stats: Stats, feedback: list[str] | None = None
) -> None:
    bp = d.blueprint
    locations = d.locations
    wanted = [c for c in bp.clues if c.role is not ClueRole.CONFESSION]
    prompt = f"""{_premise_block(d)}

{_cast_block(d)}

{_truth_block(d)}

{_timeline_block(d)}

Write the evidence. One entry per slot, with the slot copied:
{chr(10).join(_clue_note(d, c) for c in wanted)}

Each entry: slot, name (2-4 words, distinctive, all different; the detective refers to evidence by name), description (1-2 sentences saying exactly what it is and what it shows, with names and clock times copied from the timeline above; never a time or place the timeline doesn't have), kind (physical, documentary, forensic, digital or testimonial), location (for evidence found by searching: the one place among {", ".join(locations)} where it would plausibly be; otherwise null).
Spread the searchable evidence over different locations.{_feedback(feedback)}"""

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
            if c.searchable and slug(o.location or "") not in locations:
                problems.append(f"{c.slot}: location must be one of {locations}")
            if len(o.name) > 60:
                problems.append(f"{c.slot}: name too long; use 2-4 words")
            if len(o.description) < 25:
                problems.append(f"{c.slot}: description too thin")
        return problems

    out = await ask(
        llm,
        CluesOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage="clues",
        validate=check,
        max_tokens=2200,
        temperature=0.6,
    )
    by_slot = {c.slot: c for c in out.clues}
    d.clues = {c.slot: by_slot[c.slot] for c in wanted}
    for c in wanted:
        if not c.searchable:
            d.clues[c.slot].location = None
    d.clues["c_confession"] = confession_clue(d)


# --- 6. knowledge (one call per character) ----------------------------------------------------------


def _item_note(d: Draft, c: CharSlot, item: ItemSlot) -> str:
    bp, t = d.blueprint, d.truth
    assert t
    name = d.name(c.slot)
    clue = d.clues[item.clue] if item.clue else None
    match item.role:
        case ItemRole.SMALLTALK:
            if c.is_killer and bp.herrings:
                other = d.name(bp.herrings[0].target)
                what = (
                    f"a true fact that makes {other} look suspicious (why they look guilty is "
                    f"in the false lead above); never mention the innocent explanation"
                )
            elif c.is_killer:
                what = "a true, harmless fact about the victim that makes the killer sound helpful"
            else:
                what = (
                    "a true, harmless fact about the victim or the household that they share "
                    "freely; it must not say who the killer is"
                )
            return f"- {item.slot} (shared freely): {what}."
        case ItemRole.OBSERVATION:
            return f"- {item.slot} (held back at first): a small true thing {name} noticed that day, consistent with the timeline; it must not identify the killer."
        case ItemRole.WARMUP:
            return f"- {item.slot} (held back at first): {name} admits they were near where something happened and noticed something was wrong, without yet saying what they saw."
        case ItemRole.TESTIMONY | ItemRole.HANDOVER:
            assert clue
            verb = "tells" if item.role is ItemRole.TESTIMONY else "produces and explains"
            return f'- {item.slot} (held back at first): {name} {verb} this evidence: "{clue.name}: {clue.description}" Same facts, in their own voice.'
        case ItemRole.MOTIVE_SECRET:
            return f"- {item.slot} (SECRET): admits the motive, not yet the murder: {t.motive} cover_story: a smooth denial that there was any trouble with the victim."
        case ItemRole.CONFESSION:
            return f"- {item.slot} (SECRET): the full confession: {t.means} {t.opportunity} cover_story: flatly repeats the false alibi."
        case ItemRole.HERRING_SECRET:
            text = next(h for h in t.red_herrings if h.slot == item.herring)
            return f"- {item.slot} (SECRET): the innocent truth they are ashamed of: {text.explanation} cover_story: the false alibi, said convincingly."
        case _:
            return f"- {item.slot} (SECRET): an embarrassing private secret that has nothing to do with the murder and fits the timeline (invent it: an affair, a debt, a lie...). cover_story: a bland denial."


async def knowledge(
    llm: LLMProvider, d: Draft, c: CharSlot, stats: Stats, feedback: list[str] | None = None
) -> None:
    bp = d.blueprint
    member: CastMember = d.cast[c.slot]
    slots = bp.items_of(c.slot)
    if c.is_killer:
        alibi = "alibi_claimed is a LIE that hides the opportunity; alibi_actual is what they really did, per the full story."
    elif not c.alibi_truthful:
        alibi = "alibi_claimed is a LIE covering their secret; alibi_actual is where they really were, per the innocent truth above."
    else:
        alibi = 'alibi_claimed is true and matches the timeline; alibi_actual is "".'
    prompt = f"""{_premise_block(d)}

{_cast_block(d)}

{_truth_block(d)}

{_timeline_block(d)}

Write what {member.name} ({d.char_ids[c.slot]}) knows and says. Personality: {member.personality_summary} Speech: {member.speech_style}

alibi_claimed: one first-person sentence, what {member.name} tells the detective they were doing around the time of the murder. {alibi}

items: one entry per slot, with the slot copied:
{chr(10).join(_item_note(d, c, i) for i in slots)}

Each item:
- content: 1-2 first-person sentences in {member.name}'s voice, exactly as they would say it aloud once they decide to tell. Concrete: names, clock times, places from the timeline. No stage directions.
- topics: 4-6 single lowercase words a detective would naturally use when asking about this (people's first names, objects, places, "argument", "money"...).
- why_hidden: for SECRET items, why they hide it, one short sentence; otherwise \"\".
- cover_story: for SECRET items, the first-person lie they tell instead until they give in; otherwise \"\".
Copy clock times and places from the timeline; never state a time or place it doesn't have. {member.name} only knows what they did, saw or heard themselves.{_feedback(feedback)}"""

    def check(out: KnowledgeOut) -> list[str]:
        problems = []
        wanted = [i.slot for i in slots]
        if sorted(i.slot for i in out.items) != sorted(wanted):
            problems.append(f"items must have exactly these slots, once each: {wanted}")
            return problems
        by_slot = {i.slot: i for i in out.items}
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
        return problems

    d.knowledge[c.slot] = await ask(
        llm,
        KnowledgeOut,
        prompt,
        system=system_prompt(d),
        stats=stats,
        stage=f"knowledge:{c.slot}",
        validate=check,
        max_tokens=1500,
        temperature=0.7,
    )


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
        temperature=0.5,
    )
    return out.text
