"""Where everyone is, and when: the evening of the murder, decided by code.

The blueprint decides who knows what. This decides *where and when*: a handful of fixed
moments (a gathering, the scenes the witnesses saw, the murder) and, for each of them, the
place of every character. The LLM then writes what happens in each moment; it never picks a
time, a place or who is present.

Left to itself an 8B model gives a witness an alibi in the dining car and has her watch the
killer in the observation car at the same minute. Here a witness is someone the schedule
put in the right place, an alibi is a cell of the grid, and every clock time a text may
mention is one of a short known list, which code can check (``unknown_times``,
``misplaced``).

Characters are referred to by blueprint slot ("s0", "w1"); places by location slug.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

from detectivia_core.models import TruthAspect

from .blueprint import Blueprint, ClueRole

Clock = tuple[int, int]


class BeatKind(StrEnum):
    GATHERING = "gathering"  # public: everyone and the victim
    MOTIVE = "motive"  # killer and victim in private, overheard by the motive witness
    MEANS = "means"  # killer prepares the means, seen by the means witness
    APPROACH = "approach"  # killer goes in to the victim, seen by the opportunity witness
    MURDER = "murder"
    FALSE_LEAD = "false_lead"  # where a red-herring suspect really was, alone
    ELSEWHERE = "elsewhere"  # where the uninvolved were during the murder


@dataclass
class Beat:
    """One fixed moment. It becomes one timeline event."""

    key: str
    kind: BeatKind
    time: datetime
    location: str
    participants: list[str]
    witnesses: list[str] = field(default_factory=list)
    involves_victim: bool = False
    is_public: bool = False
    herring: str | None = None

    @property
    def present(self) -> list[str]:
        return [*self.participants, *self.witnesses]


@dataclass
class Schedule:
    times: list[datetime]  # the moments, in order; the last one is the murder
    beats: list[Beat]
    where: dict[str, list[str]]  # character -> location at each moment ("" if not known)
    scene: str  # where the murder happens and the body is found
    found_time: datetime
    claimed: dict[str, str]  # for those with a false alibi: where they say they were
    clue_places: dict[str, str] = field(default_factory=dict)  # searchable clue -> where found

    @property
    def murder_time(self) -> datetime:
        return self.times[-1]

    @property
    def murder(self) -> Beat:
        return next(b for b in self.beats if b.kind is BeatKind.MURDER)

    def beat(self, key: str) -> Beat:
        return next(b for b in self.beats if b.key == key)

    def witnessed(self, slot: str) -> list[Beat]:
        return [b for b in self.beats if slot in b.witnesses]

    def proof(self, aspect: TruthAspect) -> Beat | None:
        """The moment a testimony about this aspect describes, if there is one."""
        kind = {
            TruthAspect.MOTIVE: BeatKind.MOTIVE,
            TruthAspect.MEANS: BeatKind.MEANS,
            TruthAspect.OPPORTUNITY: BeatKind.APPROACH,
        }[aspect]
        return next((b for b in self.beats if b.kind is kind), None)

    def at_murder(self, slot: str) -> str:
        return self.where[slot][-1]

    def companions(self, slot: str, moment: int = -1) -> list[str]:
        """Who is in the same place at that moment."""
        here = self.where[slot][moment]
        return [s for s, row in self.where.items() if s != slot and row[moment] == here]

    def together(self, a: str, b: str, moment: int) -> bool:
        """Same place, or in the same scene (one of them may be watching from nearby).
        Also true when it is not known where one of them was."""
        here, there = self.where[a][moment], self.where[b][moment]
        if here == there or not here or not there:
            return True
        when = self.times[moment]
        return any(a in x.present and b in x.present for x in self.beats if x.time == when)

    def moment(self, clock: Clock) -> int | None:
        """Index of the moment at that clock time, if it is one."""
        for n, when in enumerate(self.times):
            if (when.hour, when.minute) == clock:
                return n
        return None

    def clocks(self) -> set[Clock]:
        """Every clock time a text of the case may state."""
        return {(t.hour, t.minute) for t in [*self.times, self.found_time]}

    def clock_list(self) -> str:
        return ", ".join(f"{t:%H:%M}" for t in [*self.times, self.found_time])


def min_locations(bp: Blueprint) -> int:
    """The scene, a place for each false lead to be alone in, and room for the others."""
    return max(4, len(bp.herrings) + 2)


def build_schedule(
    bp: Blueprint, locations: list[str], scene: str, found_time: datetime, rng: random.Random
) -> Schedule:
    if scene not in locations:
        raise ValueError(f"the scene {scene!r} is not one of the locations")
    if len(locations) < min_locations(bp):
        raise ValueError(f"this case needs at least {min_locations(bp)} locations")
    everyone = [c.slot for c in bp.characters]
    killer = bp.killer.slot
    # After the gathering, only the victim and the killer are ever at the scene.
    others = [loc for loc in locations if loc != scene]

    def holder(aspect: TruthAspect) -> str | None:
        return bp.required_clue(aspect).holder

    # Times, counted back from the discovery in round numbers.
    base = found_time.replace(second=0, microsecond=0)
    base -= timedelta(minutes=base.minute % 5)
    murder = base - timedelta(minutes=rng.choice((20, 30, 40, 50)))
    approach = murder - timedelta(minutes=10)
    means = murder - timedelta(minutes=rng.choice((30, 40, 50)))
    motive = means - timedelta(minutes=rng.choice((30, 45, 60)))
    gathering = motive - timedelta(minutes=rng.choice((45, 60, 90)))

    hall = rng.choice(others)
    private = [loc for loc in others if loc != hall] or others
    beats = [Beat("gathering", BeatKind.GATHERING, gathering, hall, everyone, [], True, True)]
    if w := holder(TruthAspect.MOTIVE):
        beats.append(
            Beat("motive", BeatKind.MOTIVE, motive, rng.choice(private), [killer], [w], True)
        )
    if w := holder(TruthAspect.MEANS):
        beats.append(Beat("means", BeatKind.MEANS, means, rng.choice(private), [killer], [w]))
    if w := holder(TruthAspect.OPPORTUNITY):
        beats.append(Beat("approach", BeatKind.APPROACH, approach, scene, [killer], [w], True))
    beats.append(Beat("murder", BeatKind.MURDER, murder, scene, [killer], [], True))

    # Each false lead was alone somewhere, from just before the murder until after it.
    hideouts = dict(
        zip([h.target for h in bp.herrings], rng.sample(others, len(bp.herrings)), strict=True)
    )
    for h in bp.herrings:
        beats.append(
            Beat(
                f"false_lead_{h.slot}",
                BeatKind.FALSE_LEAD,
                murder,
                hideouts[h.target],
                [h.target],
                herring=h.slot,
            )
        )

    times = sorted({b.time for b in beats})
    around_murder = {approach, murder}
    where: dict[str, list[str]] = {slot: [] for slot in everyone}
    for when in times:
        now = [b for b in beats if b.time == when and b.kind is not BeatKind.FALSE_LEAD]
        taken = {b.location for b in now}
        if when in around_murder:
            taken |= set(hideouts.values())
        free = [loc for loc in others if loc not in taken]
        for slot in everyone:
            row = where[slot]
            scene_now = next((b for b in now if slot in b.present), None)
            if scene_now:
                row.append(scene_now.location)
            elif slot in hideouts and when in around_murder:
                row.append(hideouts[slot])
            elif row and row[-1] in free and (when == murder or rng.random() < 0.6):
                row.append(row[-1])  # people mostly stay put; always in the last ten minutes
            else:
                row.append(rng.choice(free))

    # The uninvolved, grouped by where they were during the murder: their alibis.
    groups: dict[str, list[str]] = {}
    for slot in everyone:
        if slot != killer and slot not in hideouts:
            groups.setdefault(where[slot][-1], []).append(slot)
    for n, (loc, group) in enumerate(groups.items()):
        beats.append(Beat(f"elsewhere_{n}", BeatKind.ELSEWHERE, murder, loc, group))

    # False alibis: somewhere nobody else was, so nobody can simply say "no, you weren't".
    occupied = {row[-1] for row in where.values()}
    claimed: dict[str, str] = {}
    for slot in [killer, *hideouts]:
        empty = [loc for loc in others if loc not in occupied and loc not in claimed.values()]
        elsewhere = [loc for loc in others if loc != where[slot][-1]]
        claimed[slot] = rng.choice(empty or elsewhere)

    beats.sort(key=lambda b: b.time)
    schedule = Schedule(times, beats, where, scene, found_time, claimed)
    schedule.clue_places = _place_clues(bp, schedule, others, rng)
    return schedule


def _place_clues(
    bp: Blueprint, schedule: Schedule, others: list[str], rng: random.Random
) -> dict[str, str]:
    """Where each searchable clue is found. What the clue shows fixes some of them: the
    weapon and the trace of the killer's presence stay at the scene, and what clears a false
    lead is where that person really was. The rest are spread over the other places."""
    killer = bp.killer.slot
    targets = {h.slot: h.target for h in bp.herrings}
    spread: list[str] = []
    places: dict[str, str] = {}

    def somewhere(avoid: set[str]) -> str:
        nonlocal spread
        if not any(loc not in avoid for loc in spread):
            spread += rng.sample(others, len(others))  # every place used once: go round again
        pick = next(loc for loc in spread if loc not in avoid)
        spread.remove(pick)
        return pick

    for c in bp.clues:
        if not c.searchable:
            continue
        if c.role is ClueRole.REQUIRED and c.aspect in (TruthAspect.MEANS, TruthAspect.OPPORTUNITY):
            places[c.slot] = schedule.scene
        elif c.role is ClueRole.DEBUNK:
            places[c.slot] = schedule.at_murder(targets[c.about or ""])
        elif c.role is ClueRole.MISLEADING:
            # Not where they really were: that is where the clue that clears them is.
            places[c.slot] = somewhere({schedule.at_murder(targets[c.about or ""])})
        else:
            # Not where the killer says they were: the detective would find it too early.
            places[c.slot] = somewhere({schedule.claimed[killer]})
    return places


# --- checking texts against the schedule --------------------------------------------------

_CLOCK = re.compile(r"(?<![\d:.])(\d{1,2}):(\d{2})(?![\d:])(?:\s*([ap])\.?\s?m\b)?", re.I)


def clock_times(text: str) -> list[tuple[str, set[Clock]]]:
    """Clock times written in digits, each with the 24-hour times it can mean: "10:30" with
    no am/pm is 10:30 or 22:30. Times in words ("half past ten") are not read."""
    out: list[tuple[str, set[Clock]]] = []
    for m in _CLOCK.finditer(text):
        hour, minute, half = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
        if hour > 23 or minute > 59:
            continue
        if half == "p":
            means = {(hour % 12 + 12, minute)}
        elif half == "a":
            means = {(hour % 12, minute)}
        elif 1 <= hour <= 12:
            means = {(hour, minute), ((hour + 12) % 24, minute)}
        else:
            means = {(hour, minute)}
        out.append((m.group(0).strip(), means))
    return out


def unknown_times(text: str, allowed: set[Clock]) -> list[str]:
    """Clock times in the text that are not moments of the schedule."""
    return [written for written, means in clock_times(text) if not means & allowed]


def mentions(text: str, clock: Clock) -> bool:
    return any(clock in means for _, means in clock_times(text))


def snap_times(text: str, allowed: set[Clock]) -> str:
    """The text with every clock time that is not a moment of the schedule replaced by the
    nearest one that is. A last resort, after the model was asked to fix it and did not."""

    def minutes(clock: Clock) -> int:
        return clock[0] * 60 + clock[1]

    def gap(a: Clock, b: Clock) -> int:
        d = abs(minutes(a) - minutes(b))
        return min(d, 1440 - d)

    def fix(m: re.Match[str]) -> str:
        found = clock_times(m.group(0))
        if not found or found[0][1] & allowed:
            return m.group(0)
        near = min(sorted(allowed), key=lambda a: min(gap(a, c) for c in found[0][1]))
        return f"{near[0]:02d}:{near[1]:02d}"

    return _CLOCK.sub(fix, text) if allowed else text


def set_times(text: str, clock: Clock) -> str:
    """The text with every clock time replaced by this one: for a text about one moment."""
    return _CLOCK.sub(f"{clock[0]:02d}:{clock[1]:02d}", text)


def _plain(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.findall(r"[a-z0-9]+", plain))


def places_in(text: str, locations: list[str]) -> set[str]:
    """The locations the text names in full ("cook station" for ``cook_station``). A name
    inside a longer one ("kitchen" in "prep kitchen") counts only as the longer one."""
    plain = f" {_plain(text)} "
    found: set[str] = set()
    for loc in sorted(locations, key=len, reverse=True):
        phrase = f" {loc.replace('_', ' ')} "
        if phrase in plain:
            found.add(loc)
            plain = plain.replace(phrase, "  ")
    return found


def _identifiers(names: dict[str, str]) -> dict[str, str]:
    """Word -> the one person it identifies (words shared by two names identify nobody)."""
    by_word: dict[str, list[str]] = {}
    for slot, name in names.items():
        for word in _words(name):
            by_word.setdefault(word, []).append(slot)
    return {word: slots[0] for word, slots in by_word.items() if len(slots) == 1}


def wrong_place(
    schedule: Schedule,
    text: str,
    locations: list[str],
    people: list[str],
    moment: int,
    names: dict[str, str],
) -> str | None:
    """For a text about one moment and the people in it: it names places, and none of them
    is where any of those people were. Naming no place at all is fine."""
    named = places_in(text, locations)
    known = [s for s in people if schedule.where[s][moment]]
    actual = {schedule.where[s][moment] for s in known}
    if not named or len(known) < len(people) or named & actual:
        return None
    when = schedule.times[moment]
    who = ", ".join(f"{names[s]} was in {schedule.where[s][moment]}" for s in known[:2])
    return f"it says {', '.join(sorted(named))}, but at {when:%H:%M} {who}"


def misplaced_rooms(
    schedule: Schedule,
    text: str,
    locations: list[str],
    names: dict[str, str],
    speaker: str | None = None,
) -> list[str]:
    """Sentences that give a clock time of the schedule, name people and name places, none
    of which is where those people were then. ``speaker`` is who says "I" in the text.

    A heuristic, like ``misplaced``: it reads only clock times in digits and places named
    in full, and judges one sentence at a time."""
    ident = _identifiers(names)
    problems: list[str] = []
    for sentence in re.split(r"(?<=[.!?;])\s+", text):
        people = {ident[w] for w in _words(sentence) if w in ident}
        if speaker:
            people.add(speaker)
        if not people:
            continue
        for _written, means in clock_times(sentence):
            moments = {m for c in means if (m := schedule.moment(c)) is not None}
            if len(moments) != 1:
                continue
            problem = wrong_place(
                schedule, sentence, locations, sorted(people), moments.pop(), names
            )
            if problem:
                problems.append(problem)
    return list(dict.fromkeys(problems))


def without_misplaced(
    schedule: Schedule,
    speaker: str,
    text: str,
    locations: list[str],
    names: dict[str, str],
    least: int = 40,
) -> str:
    """``text`` without what ``misplaced`` or ``misplaced_rooms`` object to: what the
    speaker says of a moment when they, or the people they name, were elsewhere. The
    sentence is left out; if too little would remain to be worth saying, it stays and
    loses its clock time."""

    def wrong(sentence: str) -> bool:
        return bool(
            misplaced(schedule, speaker, sentence, names)
            or misplaced_rooms(schedule, sentence, locations, names, speaker)
        )

    return _without(text, wrong, least)


def _without(text: str, wrong: Callable[[str], bool], least: int) -> str:
    sentences = re.split(r"(?<=[.!?;])\s+", text)
    bad = [wrong(s) for s in sentences]
    if not any(bad):
        return text
    kept = " ".join(s for s, is_bad in zip(sentences, bad, strict=True) if not is_bad).strip()
    if len(kept) >= least:
        return kept
    vague = " ".join(
        without_times(s) if is_bad else s for s, is_bad in zip(sentences, bad, strict=True)
    ).strip()
    return vague if len(vague) >= least else text


_BEFORE_TIME = r"(?:\b(?:at|around|about|by|near|a las|a la|sobre las|hacia las)\s+)*"


def without_times(text: str) -> str:
    """The text with its clock times taken out, along with the "at" before them."""
    cut = re.sub(rf",?\s*{_BEFORE_TIME}{_CLOCK.pattern}", "", text, flags=_CLOCK.flags | re.I)
    cut = re.sub(r"\s+([.,;!?])", r"\1", re.sub(r"\s{2,}", " ", cut))
    cut = re.sub(r"([;:,])\s*,", r"\1", cut).strip(" ,;")
    return cut[:1].upper() + cut[1:]


def without_misplaced_rooms(
    schedule: Schedule, text: str, locations: list[str], names: dict[str, str], least: int = 25
) -> str:
    """The same for a piece of evidence, which nobody says: a sentence that puts people in
    a room at a time when they were in another. Without its clock time such a sentence
    says where something is and no longer when someone was there."""
    return _without(text, lambda s: bool(misplaced_rooms(schedule, s, locations, names)), least)


def _words(text: str) -> set[str]:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return {w for w in re.findall(r"[a-z0-9]+", plain) if len(w) >= 3}


def misplaced(schedule: Schedule, speaker: str, text: str, names: dict[str, str]) -> list[str]:
    """People the speaker puts beside them at a moment when the schedule has them apart.

    ``names`` maps each character slot to their name. Works sentence by sentence and only
    on clock times in digits, so it is a heuristic: it catches "at 02:00 I spoke with Elias
    in the refectory" when Elias was elsewhere, and can misfire on "at 02:00 I had not seen
    Elias for hours".
    """
    # A word identifies someone only if nobody else's name has it (titles, family names).
    ident = _identifiers(names)
    problems: list[str] = []
    for sentence in re.split(r"(?<=[.!?;])\s+", text):
        people = {ident[w] for w in _words(sentence) if w in ident} - {speaker}
        if not people:
            continue
        for written, means in clock_times(sentence):
            for moment, when in enumerate(schedule.times):
                if (when.hour, when.minute) not in means:
                    continue
                for other in sorted(people):
                    if not schedule.together(speaker, other, moment):
                        problems.append(
                            f"at {written} {names[other]} was in "
                            f"{schedule.where[other][moment]}, not with {names[speaker]} "
                            f"(who was in {schedule.where[speaker][moment]})"
                        )
    return list(dict.fromkeys(problems))
