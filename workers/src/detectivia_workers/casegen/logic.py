"""Logical checks of a case with the Z3 solver: no LLM, a proof or a counterexample.

Two questions, asked of the case's structure (not its texts):

- **Timeline.** Is there a way for everyone to be somewhere at every moment so that every
  timeline event, the murder and every truthful corroborated alibi hold at once? Each
  character gets one location per moment. If not, the unsat core names the events and
  alibis that cannot all be true.
- **Unique killer.** From the clues a player can actually obtain (``reachable_clues``),
  can anyone but the killer be the culprit? A suspect can be guilty only if no clue
  exonerates them and, for every aspect the solution asks for (motive, means,
  opportunity), an obtainable clue pins it on them, not counting the misleading clues of a
  red herring the player can debunk. Exactly one suspect is guilty. If the solver finds a
  model where someone else is, the case is ambiguous. The same is asked without
  confessions: a case that only a confession settles gets a warning.

``Case`` validation and ``checker.lint`` check references and reachability; this checks
that what is reachable adds up to one answer and that the timeline is possible.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import z3

from detectivia_core.models import Case, Clue, TimelineEvent, TruthAspect, reachable_clues


@dataclass
class LogicReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def murder_event(case: Case) -> TimelineEvent | None:
    """The killer's last moment with the victim before the body is found."""
    killer = case.truth.killer_id
    before = [
        e
        for e in case.timeline
        if e.involves_victim and killer in e.participant_ids and e.time < case.victim.found_time
    ]
    return max(before, key=lambda e: e.time, default=None)


# --- timeline -----------------------------------------------------------------------------


def timeline_errors(case: Case) -> list[str]:
    murder = murder_event(case)
    if murder is None:
        return [
            "timeline: no event before the body is found has the killer with the victim, "
            "so the murder has no time or place"
        ]
    errors = [
        f"timeline: event {e.id!r} involves the victim at {e.time:%H:%M}, after the body "
        f"was found at {case.victim.found_time:%H:%M}"
        for e in case.timeline
        if e.involves_victim and e.time > case.victim.found_time
    ]

    places = sorted({*case.setting.locations, *(e.location for e in case.timeline)})
    place = {name: n for n, name in enumerate(places)}
    moments = sorted({e.time for e in case.timeline})
    people = [c.id for c in case.characters]
    loc = {(p, t): z3.Int(f"loc[{p}@{t:%H:%M}]") for p in people for t in moments}

    solver = z3.Solver()
    solver.set(unsat_core=True)
    for var in loc.values():
        solver.add(var >= 0, var < len(places))
    reasons: dict[str, str] = {}

    def track(name: str, why: str, constraint: z3.BoolRef) -> None:
        reasons[name] = why
        solver.assert_and_track(constraint, z3.Bool(name))

    for e in case.timeline:
        present = [*e.participant_ids, *e.witness_ids]
        if present:
            track(
                f"event:{e.id}",
                f"event {e.id!r} puts {', '.join(present)} in {e.location!r} at {e.time:%H:%M}",
                z3.And([loc[p, e.time] == place[e.location] for p in present]),
            )
    killer = case.truth.killer_id
    track(
        "murder",
        f"the killer {killer!r} is in {murder.location!r} at {murder.time:%H:%M} "
        f"(event {murder.id!r})",
        loc[killer, murder.time] == place[murder.location],
    )
    for ch in case.characters:
        alibi = ch.alibi
        if alibi and alibi.is_truthful:
            for other in alibi.corroborated_by:
                track(
                    f"alibi:{ch.id}:{other}",
                    f"the truthful alibi of {ch.id!r} has them with {other!r} at {murder.time:%H:%M}",
                    loc[ch.id, murder.time] == loc[other, murder.time],
                )

    if solver.check() == z3.unsat:
        core = sorted(reasons[str(name)] for name in solver.unsat_core())
        errors.append("timeline: these cannot all be true: " + "; ".join(core))
    return errors


# --- unique killer ------------------------------------------------------------------------


def _void(case: Case, have: set[str]) -> set[str]:
    """Misleading clues of the red herrings the player can debunk."""
    return {
        cid for h in case.red_herrings if set(h.debunked_by) & have for cid in h.misleading_clue_ids
    }


def _alternative(case: Case, clues: Iterable[Clue]) -> tuple[bool, str | None]:
    """(the killer can be guilty, another suspect who can be guilty instead)."""
    have = list(clues)
    void = _void(case, {c.id for c in have})
    counting = [c for c in have if c.id not in void]
    suspects = [s.id for s in case.suspects]
    guilty = {s: z3.Bool(f"guilty[{s}]") for s in suspects}

    solver = z3.Solver()
    solver.add(z3.PbEq([(g, 1) for g in guilty.values()], 1))
    for s, g in guilty.items():
        if any(s in c.exonerates for c in have):
            solver.add(z3.Not(g))
        for aspect in case.solution.must_establish:
            pinned = any(s in c.implicates and aspect in c.establishes for c in counting)
            if not pinned:
                solver.add(z3.Not(g))

    killer = case.truth.killer_id
    possible = solver.check(guilty[killer]) == z3.sat
    other: str | None = None
    if solver.check(z3.Not(guilty[killer])) == z3.sat:
        model = solver.model()
        other = next(s for s, g in guilty.items() if z3.is_true(model.eval(g)))
    return possible, other


def _why_not(case: Case, suspect: str, clues: list[Clue]) -> str:
    void = _void(case, {c.id for c in clues})
    pinned = sorted(
        {
            a.value
            for c in clues
            if c.id not in void and suspect in c.implicates
            for a in c.establishes
            if a in case.solution.must_establish
        }
    )
    return f"clues pin {', '.join(pinned) or 'nothing'} on them and none exonerates them"


def killer_findings(case: Case) -> LogicReport:
    report = LogicReport()
    if case.truth.killer_id not in {s.id for s in case.suspects}:
        report.errors.append("killer: the killer is not one of the suspects")
        return report
    reachable = reachable_clues(case)
    obtainable = [c for c in case.clues if c.id in reachable]

    possible, other = _alternative(case, obtainable)
    if not possible:
        report.errors.append(
            "killer: the clues a player can obtain do not pin "
            f"{', '.join(a.value for a in case.solution.must_establish)} on the killer, "
            "or one of them exonerates the killer"
        )
    if other:
        report.errors.append(
            f"killer: {other!r} could be the culprit as well: "
            + _why_not(case, other, obtainable)
        )
    if possible and not other:
        no_confession = [c for c in obtainable if TruthAspect.IDENTITY not in c.establishes]
        possible, other = _alternative(case, no_confession)
        if not possible or other:
            report.warnings.append(
                "killer: only a confession settles the case; without it "
                + (f"{other!r} could be the culprit too" if other else "the killer is not pinned")
            )
    return report


def logic_check(case: Case) -> tuple[list[str], list[str]]:
    """(errors, warnings) of the timeline and unique-killer checks."""
    killer = killer_findings(case)
    return [*timeline_errors(case), *killer.errors], killer.warnings

