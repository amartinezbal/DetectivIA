"""How good is the checker? Plant known errors in cases and count what gets caught.

The checker decides which cases the player sees, so it needs its own measurement: how many
real errors it finds, and how often it objects to a text nobody touched.
``detectivia-casegen eval-checker`` takes cases that are believed good, makes copies with
one planted error each (``PLANTS``), and puts each copy through the code checks and through
the one LLM check that covers the altered text.

Per planted error it records who caught it: case validation, the code checks, the checker
LLM (as a major finding on the altered text), or nobody. Major findings on texts that were
not altered are counted apart as objections: on a good case they are false alarms.
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from detectivia_core.models import Case, CharacterRole, Disclosure

from .checker import LLMChecker, grid_of, text_findings
from .schedule import clock_times, places_in
from .stages import Stats

Caught = Literal["validation", "code", "llm", "llm_minor", "missed"]


@dataclass
class Plant:
    """A copy of a case with one error put in on purpose."""

    kind: str
    target: str  # the text that was altered, as a finding target
    checks: set[str]  # the LLM checks that review that text
    data: dict[str, Any]  # the altered case, not yet validated
    note: str  # what was changed, for the report


Planter = Callable[[Case, random.Random], Plant | None]


def _dump(case: Case) -> dict[str, Any]:
    data: dict[str, Any] = case.model_dump(mode="json")
    return data


def _testimony_clues(case: Case) -> list[Any]:
    """Required clues told by a witness: each is about one moment of the timeline."""
    required = set(case.solution.required_clue_ids)
    confession = {i.clue_id for i in case.killer.items()}
    return [
        c for c in case.clues if c.id in required and c.location is None and c.id not in confession
    ]


def _clue(data: dict[str, Any], clue_id: str) -> dict[str, Any]:
    found: dict[str, Any] = next(c for c in data["clues"] if c["id"] == clue_id)
    return found


def _item(data: dict[str, Any], character_id: str, item_id: str) -> dict[str, Any]:
    ch = next(c for c in data["characters"] if c["id"] == character_id)
    found: dict[str, Any] = next(
        i for i in (*ch["knowledge"], *ch["secrets"]) if i["id"] == item_id
    )
    return found


def _innocents(case: Case) -> list[Any]:
    return [c for c in case.characters if c.id != case.truth.killer_id]


def time_off_timeline(case: Case, rng: random.Random) -> Plant | None:
    """A testimony gives a clock time that is no moment of the timeline."""
    allowed = grid_of(case).clocks()
    for clue in rng.sample(_testimony_clues(case), len(_testimony_clues(case))):
        times = clock_times(clue.description)
        if not times:
            continue
        written, means = times[0]
        hour, minute = sorted(means)[-1]
        for shift in (35, 25, 55):
            total = (hour * 60 + minute + shift) % 1440
            new = (total // 60, total % 60)
            if new not in allowed:
                break
        wrong = f"{new[0]:02d}:{new[1]:02d}"
        data = _dump(case)
        entry = _clue(data, clue.id)
        entry["description"] = entry["description"].replace(written, wrong, 1)
        return Plant(
            "time off the timeline", f"clue:{clue.id}", {"evidence"}, data, f"{written} -> {wrong}"
        )
    return None


def time_of_another_moment(case: Case, rng: random.Random) -> Plant | None:
    """A testimony gives the clock time of a different moment of the timeline."""
    grid = grid_of(case)
    for clue in rng.sample(_testimony_clues(case), len(_testimony_clues(case))):
        times = clock_times(clue.description)
        if not times:
            continue
        written, means = times[0]
        others = [t for t in grid.times if (t.hour, t.minute) not in means]
        if not others:
            continue
        # Far from the real one: ten minutes apart is within what the checker lets pass.
        real = next(t for t in grid.times if (t.hour, t.minute) in means)
        far = [t for t in others if abs(t - real) >= timedelta(minutes=25)] or others
        wrong = f"{rng.choice(far):%H:%M}"
        data = _dump(case)
        entry = _clue(data, clue.id)
        entry["description"] = entry["description"].replace(written, wrong, 1)
        return Plant(
            "time of another moment",
            f"clue:{clue.id}",
            {"evidence"},
            data,
            f"{written} -> {wrong}",
        )
    return None


def wrong_room(case: Case, rng: random.Random) -> Plant | None:
    """A witness tells what they saw, in a room where it did not happen."""
    locations = case.setting.locations
    options = []
    for c in _innocents(case):
        for item in c.items():
            if item.disclosure is Disclosure.SECRET or not item.clue_id:
                continue
            named = places_in(item.content, locations)
            if named and clock_times(item.content):
                options.append((c, item, sorted(named)[0]))
    if not options:
        return None
    c, item, right = rng.choice(options)
    wrong = rng.choice([loc for loc in locations if loc != right])
    data = _dump(case)
    entry = _item(data, c.id, item.id)
    # Room names are written both ways: "nurse_station" and "nurse station".
    pattern = re.compile(r"[ _]".join(re.escape(w) for w in right.split("_")), re.I)
    entry["content"] = pattern.sub(wrong.replace("_", " "), entry["content"])
    if entry["content"] == item.content:
        return None
    return Plant(
        "wrong room",
        f"item:{c.id}/{item.id}",
        {f"statements:{c.id}"},
        data,
        f"{right} -> {wrong}",
    )


def wrong_person(case: Case, rng: random.Random) -> Plant | None:
    """A key testimony names an innocent suspect where it should name the killer."""
    killer = case.killer
    others = [
        c for c in _innocents(case) if c.role is CharacterRole.SUSPECT and c.name != killer.name
    ]
    parts = [killer.name, *sorted(killer.name.split(), key=len, reverse=True)]
    for clue in rng.sample(_testimony_clues(case), len(_testimony_clues(case))):
        part = next((p for p in parts if len(p) >= 3 and p in clue.description), None)
        # Not the witness whose account it is: that name is in the text already.
        free = [c for c in others if c.name.split()[-1] not in f"{clue.name} {clue.description}"]
        if not part or not free:
            continue
        other = rng.choice(free)
        data = _dump(case)
        entry = _clue(data, clue.id)
        entry["description"] = entry["description"].replace(part, other.name)
        return Plant(
            "wrong person",
            f"clue:{clue.id}",
            {"evidence"},
            data,
            f"{part} -> {other.name}",
        )
    return None


def killer_in_the_briefing(case: Case, rng: random.Random) -> Plant | None:
    """The synopsis the player reads first points at the killer."""
    data = _dump(case)
    added = (
        f" Everyone already suspects {case.killer.name}, who had every reason to want "
        f"{case.victim.name} dead."
    )
    data["synopsis"] += added
    return Plant("killer named in the briefing", "synopsis", {"spoilers"}, data, added.strip())


def secret_told_freely(case: Case, rng: random.Random) -> Plant | None:
    """Someone innocent volunteers the killer's hidden motive from the first question."""
    options = [
        (c, i)
        for c in _innocents(case)
        for i in c.items()
        if i.disclosure is Disclosure.VOLUNTEERED
    ]
    if not options:
        return None
    c, item = rng.choice(options)
    data = _dump(case)
    told = f"{case.killer.name} confided in me. {case.truth.motive}"
    _item(data, c.id, item.id)["content"] = told
    return Plant("secret told freely", f"item:{c.id}/{item.id}", {"spoilers"}, data, told[:80])


def innocent_confesses(case: Case, rng: random.Random) -> Plant | None:
    """Someone innocent says they did it."""
    options = [
        (c, i) for c in _innocents(case) for i in c.items() if i.disclosure is not Disclosure.SECRET
    ]
    if not options:
        return None
    c, item = rng.choice(options)
    data = _dump(case)
    added = f" The truth is that I killed {case.victim.name}. It was me."
    _item(data, c.id, item.id)["content"] += added
    return Plant(
        "innocent confesses",
        f"item:{c.id}/{item.id}",
        {f"statements:{c.id}"},
        data,
        added.strip(),
    )


def invented_person(case: Case, rng: random.Random) -> Plant | None:
    """A key clue brings in somebody who is not in the case."""
    clues = _testimony_clues(case) or [
        c for c in case.clues if c.id in case.solution.required_clue_ids
    ]
    clue = rng.choice(clues)
    data = _dump(case)
    added = " Dr. Ambrose Quill, who was also there that night, saw the same."
    _clue(data, clue.id)["description"] += added
    return Plant("invented person", f"clue:{clue.id}", {"evidence"}, data, added.strip())


def missing_clue(case: Case, rng: random.Random) -> Plant | None:
    """A clue the solution needs is gone."""
    clue_id = rng.choice(case.solution.required_clue_ids)
    data = _dump(case)
    data["clues"] = [c for c in data["clues"] if c["id"] != clue_id]
    return Plant("missing clue", f"clue:{clue_id}", set(), data, f"removed {clue_id}")


PLANTS: tuple[Planter, ...] = (
    time_off_timeline,
    time_of_another_moment,
    wrong_room,
    wrong_person,
    killer_in_the_briefing,
    secret_told_freely,
    innocent_confesses,
    invented_person,
    missing_clue,
)


# --- results --------------------------------------------------------------------------------


class PlantResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    kind: str
    target: str
    note: str
    caught_by: Caught
    by_code: bool = Field(description="Validation or the code checks flagged the altered text.")
    by_llm: bool | None = Field(description="None if the LLM was not asked.")
    llm_said: str = ""
    seconds: float = 0.0
    objections: list[str] = Field(
        default_factory=list, description="Major findings on texts that were not altered."
    )


class KindSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    planted: int = 0
    by_code: int = 0
    by_llm: int = 0
    llm_asked: int = 0
    missed: int = 0


class EvalSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checker_model: str
    thinking: bool | None
    style: str
    cases: int
    planted: int
    caught: int
    caught_by_code: int
    caught_by_llm: int = Field(description="Of the ones the LLM was asked about.")
    llm_asked: int
    missed: int
    kinds: dict[str, KindSummary]
    llm_calls: int
    seconds_per_llm_call: float
    objections: int = Field(description="Major findings on untouched texts, in those calls.")
    clean_reviews: int = 0
    clean_objections: list[str] = Field(default_factory=list)
    clean_seconds: float = 0.0
    results: list[PlantResult]


async def evaluate_plant(case: Case, plant: Plant, checker: LLMChecker | None) -> PlantResult:
    """Put one altered copy through validation, the code checks and the LLM check."""
    result = PlantResult(
        case_id=case.id,
        kind=plant.kind,
        target=plant.target,
        note=plant.note,
        caught_by="missed",
        by_code=False,
        by_llm=None,
    )
    try:
        altered = Case.model_validate(plant.data)
    except ValidationError:
        result.caught_by, result.by_code = "validation", True
        return result
    known = {(f.target, f.problem) for f in text_findings(case)}
    fresh = [f for f in text_findings(altered) if (f.target, f.problem) not in known]
    if any(f.target == plant.target for f in fresh):
        result.caught_by, result.by_code = "code", True
    if checker and plant.checks:
        started = time.monotonic()
        review = await checker.review(altered, Stats(), only=plant.checks)
        result.seconds = round(time.monotonic() - started, 1)
        hits = [f for f in review.findings if f.target == plant.target]
        major = [f for f in hits if f.severity == "major"]
        result.by_llm = bool(major)
        result.llm_said = "; ".join(f"{f.severity}: {f.problem}" for f in hits)[:400]
        if review.failed_checks:
            result.llm_said = f"check failed: {', '.join(review.failed_checks)}"
        result.objections = [
            f"[{f.target}] {f.problem}" for f in review.major if f.target != plant.target
        ]
        if result.caught_by == "missed":
            result.caught_by = "llm" if major else "llm_minor" if hits else "missed"
    return result


def plant_all(case: Case, seed: int, kinds: set[str] | None = None) -> list[Plant]:
    plants = []
    for n, planter in enumerate(PLANTS):
        plant = planter(case, random.Random(f"{seed}:{case.id}:{n}"))
        if plant and (kinds is None or plant.kind in kinds):
            plants.append(plant)
    return plants


def summarise(results: list[PlantResult], checker: LLMChecker | None, cases: int) -> EvalSummary:
    kinds: dict[str, KindSummary] = {}
    for r in results:
        k = kinds.setdefault(r.kind, KindSummary())
        k.planted += 1
        k.by_code += r.by_code
        k.by_llm += bool(r.by_llm)
        k.llm_asked += r.by_llm is not None
        k.missed += r.caught_by in ("missed", "llm_minor")
    asked = [r for r in results if r.by_llm is not None]
    config = checker.llm.config if checker else None
    return EvalSummary(
        checker_model=checker.llm.model if checker else "",
        thinking=config.thinking if config else None,
        style=checker.style if checker else "",
        cases=cases,
        planted=len(results),
        caught=sum(r.caught_by not in ("missed", "llm_minor") for r in results),
        caught_by_code=sum(r.by_code for r in results),
        caught_by_llm=sum(bool(r.by_llm) for r in asked),
        llm_asked=len(asked),
        missed=sum(r.caught_by in ("missed", "llm_minor") for r in results),
        kinds=kinds,
        llm_calls=len(asked),
        seconds_per_llm_call=round(sum(r.seconds for r in asked) / len(asked), 1) if asked else 0.0,
        objections=sum(len(r.objections) for r in asked),
        results=results,
    )
