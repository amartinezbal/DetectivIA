"""Deterministic consistency and solvability checks for a :class:`Case`.

These run before (and are much cheaper than) the checker LLM. They catch structural
problems: dangling references, an unreachable required clue, a red herring that can never
be debunked. Narrative plausibility is left to the checker LLM.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from .character import CharacterRole, Disclosure
from .conditions import ReferenceKind

if TYPE_CHECKING:
    from .case import Case


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    severity: Severity
    code: str
    message: str


def validate_case(case: Case) -> list[Issue]:
    issues: list[Issue] = []

    def err(code: str, msg: str) -> None:
        issues.append(Issue(Severity.ERROR, code, msg))

    def warn(code: str, msg: str) -> None:
        issues.append(Issue(Severity.WARNING, code, msg))

    char_ids = {c.id for c in case.characters}
    clue_ids = {c.id for c in case.clues}
    event_ids = {e.id for e in case.timeline}
    herring_ids = {h.id for h in case.red_herrings}
    locations = set(case.setting.locations)
    item_ids = {i.id for ch in case.characters for i in ch.items()}
    free_ids = {
        i.id for ch in case.characters for i in ch.items() if i.disclosure is Disclosure.VOLUNTEERED
    }

    for label, ids in [
        ("character", [c.id for c in case.characters]),
        ("clue", [c.id for c in case.clues]),
        ("timeline event", [e.id for e in case.timeline]),
        ("red herring", [h.id for h in case.red_herrings]),
    ]:
        for dup, n in Counter(ids).items():
            if n > 1:
                err("duplicate_id", f"{label} id {dup!r} is used {n} times")

    def check_refs(owner: str, refs: Iterable[str], valid: set[str], kind: str) -> None:
        for ref in refs:
            if ref not in valid:
                err("dangling_reference", f"{owner} references unknown {kind} {ref!r}")

    # --- truth ---
    t = case.truth
    check_refs("truth.killer_id", [t.killer_id], char_ids, "character")
    check_refs("truth.accomplice_ids", t.accomplice_ids, char_ids, "character")
    if t.killer_id in t.accomplice_ids:
        err("killer_is_accomplice", "the killer cannot also be listed as an accomplice")
    if t.killer_id in char_ids and case.character(t.killer_id).role is not CharacterRole.SUSPECT:
        err("killer_not_suspect", f"killer {t.killer_id!r} must have role 'suspect'")
    if len(case.suspects) < 2:
        warn("few_suspects", "fewer than two suspects makes the case trivial")

    # --- timeline ---
    for e in case.timeline:
        check_refs(f"event {e.id!r}", e.participant_ids, char_ids, "character")
        check_refs(f"event {e.id!r}", e.witness_ids, char_ids, "character")
    if not any(e.involves_victim for e in case.timeline):
        warn("no_victim_event", "no timeline event involves the victim")
    if t.killer_id in char_ids and not any(t.killer_id in e.participant_ids for e in case.timeline):
        warn("killer_absent_from_timeline", "the killer takes part in no timeline event")

    # --- clues ---
    for c in case.clues:
        owner = f"clue {c.id!r}"
        check_refs(owner, c.implicates, char_ids, "character")
        check_refs(owner, c.exonerates, char_ids, "character")
        check_refs(owner, c.related_event_ids, event_ids, "timeline event")
        if set(c.implicates) & set(c.exonerates):
            err("clue_contradiction", f"{owner} both implicates and exonerates the same character")
        if c.location and locations and c.location not in locations:
            err("unknown_location", f"{owner} is at {c.location!r}, not in setting.locations")
        if t.killer_id in c.exonerates:
            err("clue_exonerates_killer", f"{owner} exonerates the real killer")
        if c.unlocked_by and not c.location:
            err("lead_without_location", f"{owner} has unlocked_by but no location to search")
        check_refs(owner, c.unlocked_by, item_ids, "knowledge item")
        for ref in c.unlocked_by:
            if ref in free_ids:
                # The engine only records what a character decides to reveal; what they
                # say freely is never recorded, so it would never unlock anything.
                err(
                    "lead_is_volunteered",
                    f"{owner} is unlocked by {ref!r}, which is volunteered; a lead must be "
                    "a guarded or secret item",
                )

    # --- characters ---
    for ch in case.characters:
        owner = f"character {ch.id!r}"
        if ch.alibi:
            check_refs(f"{owner} alibi", ch.alibi.corroborated_by, char_ids, "character")
        for item in ch.items():
            item_owner = f"{owner} item {item.id!r}"
            if item.clue_id:
                check_refs(item_owner, [item.clue_id], clue_ids, "clue")
            for kind, ref in item.reveal_condition.references():
                if kind is ReferenceKind.CLUE:
                    check_refs(f"{item_owner} reveal_condition", [ref], clue_ids, "clue")
        for s in ch.secrets:
            if s.red_herring_id:
                check_refs(
                    f"{owner} secret {s.id!r}", [s.red_herring_id], herring_ids, "red herring"
                )
    if t.killer_id in char_ids and not case.character(t.killer_id).secrets:
        warn("killer_has_no_secrets", "the killer hides nothing — interrogation will be trivial")

    # --- red herrings ---
    for h in case.red_herrings:
        owner = f"red herring {h.id!r}"
        check_refs(owner, h.implicates, char_ids, "character")
        check_refs(owner, h.misleading_clue_ids, clue_ids, "clue")
        check_refs(owner, h.debunked_by, clue_ids, "clue")
        if t.killer_id in h.implicates:
            warn("herring_points_at_killer", f"{owner} implicates the real killer")

    # --- solution ---
    sol = case.solution
    check_refs("solution", sol.required_clue_ids, clue_ids, "clue")
    required = [c for c in case.clues if c.id in set(sol.required_clue_ids)]
    covered = {aspect for c in required for aspect in c.establishes}
    missing = [a.value for a in sol.must_establish if a not in covered]
    if missing:
        err("solution_incomplete", f"required clues do not establish: {', '.join(missing)}")
    if required and not any(t.killer_id in c.implicates for c in required):
        err("solution_no_killer_link", "no required clue implicates the killer")
    for c in required:
        if t.killer_id in c.exonerates:
            err("solution_exonerates_killer", f"required clue {c.id!r} exonerates the killer")

    # Stop here if references are broken; reachability would report noise.
    if any(i.severity is Severity.ERROR for i in issues):
        return issues

    # --- solvability ---
    reachable = reachable_clues(case)
    for cid in sol.required_clue_ids:
        if cid not in reachable:
            err("unreachable_required_clue", f"required clue {cid!r} can never be obtained")
    for h in case.red_herrings:
        if not set(h.debunked_by) & reachable:
            err("undebunkable_herring", f"red herring {h.id!r} can never be debunked")
    for c in case.clues:
        if c.id not in reachable:
            warn("unreachable_clue", f"clue {c.id!r} can never be obtained")

    return issues


def reachable_clues(case: Case) -> set[str]:
    """Clues obtainable under optimistic play, computed as a fixpoint.

    Start with every clue found by searching a location, then repeatedly reveal any
    knowledge item whose condition can be satisfied with what is already available. A
    clue that needs a lead (``unlocked_by``) is found once one of those items is revealed.
    Evidence prerequisites that form a cycle are correctly reported as unreachable.
    """
    available = {c.id for c in case.clues if c.location and not c.unlocked_by}
    hidden = [c for c in case.clues if c.location and c.unlocked_by]
    revealed: dict[str, set[str]] = {ch.id: set() for ch in case.characters}

    changed = True
    while changed:
        changed = False
        told = set().union(*revealed.values())
        for clue in hidden:
            if clue.id not in available and told & set(clue.unlocked_by):
                available.add(clue.id)
                changed = True
        for ch in case.characters:
            for item in ch.items():
                if item.id in revealed[ch.id]:
                    continue
                if item.reveal_condition.can_be_satisfied(available, revealed[ch.id]):
                    revealed[ch.id].add(item.id)
                    if item.clue_id:
                        available.add(item.clue_id)
                    changed = True
    return available
