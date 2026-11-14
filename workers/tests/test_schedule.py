"""The schedule (who is where, when), the checks of texts against it, and the benchmark."""

import json
import random
from datetime import datetime

from casegen_fakes import LOCATIONS, ScriptedLLM

from detectivia_core.models import Case, CharacterRole, TimelineEvent, TruthAspect
from detectivia_workers.casegen import CaseGenerator, CaseSpec, Knobs, resolve
from detectivia_workers.casegen.bench import reason, summarise
from detectivia_workers.casegen.blueprint import build_blueprint
from detectivia_workers.casegen.checker import two_places
from detectivia_workers.casegen.difficulty import KNOB_NAMES
from detectivia_workers.casegen.schedule import (
    Schedule,
    build_schedule,
    clock_times,
    min_locations,
    misplaced,
    unknown_times,
)

FOUND = datetime(2024, 5, 5, 0, 40)


def murder_of(case: Case) -> TimelineEvent:
    alone = [e for e in case.timeline if e.participant_ids == [case.truth.killer_id]]
    return max(alone, key=lambda e: e.time)


def schedule_for(knobs: Knobs, seed: int):
    rng = random.Random(seed)
    bp = build_blueprint(resolve(knobs), rng)
    return bp, build_schedule(bp, LOCATIONS, "cellar", FOUND, rng)


def test_schedule_is_consistent_for_any_knobs() -> None:
    rng = random.Random(11)
    for seed in range(200):
        knobs = Knobs.from_vector([rng.random() for _ in KNOB_NAMES])
        bp, sch = schedule_for(knobs, seed)
        killer = bp.killer.slot
        assert sch.times == sorted(set(sch.times)) and sch.murder_time < FOUND
        assert sch.murder.location == "cellar" and sch.murder.participants == [killer]
        for moment, when in enumerate(sch.times):
            for beat in (b for b in sch.beats if b.time == when):
                # Whoever takes part in a moment, or watches it, is there.
                assert all(sch.where[s][moment] == beat.location for s in beat.present)
            if moment == 0:
                continue
            # After the gathering only the killer, or someone watching the killer, is at
            # the scene of the crime.
            at_scene = {s for s in sch.where if sch.where[s][moment] == "cellar"}
            watching = {s for b in sch.beats if b.time == when for s in b.witnesses}
            assert at_scene <= {killer} | watching
        # Each testimony about the crime has its moment, seen by the person who holds it.
        for aspect in (TruthAspect.MOTIVE, TruthAspect.MEANS, TruthAspect.OPPORTUNITY):
            holder, beat = bp.required_clue(aspect).holder, sch.proof(aspect)
            assert (beat is None) == (holder is None)
            if beat:
                assert beat.witnesses == [holder] and killer in beat.participants
        # A false lead is alone during the murder; the killer was not where they claim.
        for h in bp.herrings:
            assert sch.companions(h.target) == []
            assert sch.claimed[h.target] != sch.at_murder(h.target)
        assert sch.claimed[killer] != "cellar"
        # Everyone is accounted for at the time of the murder, exactly once.
        then = [s for b in sch.beats if b.time == sch.murder_time for s in b.participants]
        assert sorted(then) == sorted(sch.where)


def test_worst_case_fits_in_the_fewest_locations() -> None:
    hard = Knobs.from_vector([1.0] * len(KNOB_NAMES))
    bp = build_blueprint(resolve(hard), random.Random(0))
    assert min_locations(bp) == 5 == len(LOCATIONS)


def test_clock_times_are_read_in_both_forms() -> None:
    allowed = {(22, 30), (0, 10)}
    assert unknown_times("At 22:30 and again at 10:30 pm, then 12:10 am.", allowed) == []
    assert unknown_times("I left at 10:30.", allowed) == []  # no am/pm: could be 22:30
    assert unknown_times("About 21:45, or 9:45 PM.", allowed) == ["21:45", "9:45 PM"]
    assert unknown_times("He owed 3.50 and it was half past ten in 1926.", allowed) == []
    assert [means for _, means in clock_times("at 7:05 a.m.")] == [{(7, 5)}]


def _two_rooms() -> Schedule:
    when = [datetime(2024, 5, 4, 21, 0), datetime(2024, 5, 4, 22, 30)]
    where = {"s0": ["hall", "cellar"], "s1": ["hall", "kitchen"], "w0": ["hall", "kitchen"]}
    return Schedule(when, [], where, "cellar", FOUND, {})


def test_someone_placed_where_the_schedule_does_not_have_them_is_caught() -> None:
    names = {"s0": "Brother Elias Marsh", "s1": "Brother Leontius", "w0": "Greta Marsh"}
    sch = _two_rooms()
    wrong = "I spoke with Elias in the kitchen at 22:30 about the manuscripts."
    assert misplaced(sch, "s1", wrong, names) == [
        "at 22:30 Brother Elias Marsh was in cellar, not with Brother Leontius (who was in kitchen)"
    ]
    assert misplaced(sch, "s1", "At 22:30 I was in the kitchen with Greta.", names) == []
    assert misplaced(sch, "s1", "At 21:00 Elias sat beside me.", names) == []
    # A word shared by two names ("Brother", "Marsh") identifies nobody.
    assert misplaced(sch, "s1", "At 22:30 a Marsh came in, brother.", names) == []
    # A different sentence from the one with the time is not judged.
    assert misplaced(sch, "s1", "At 22:30 I was cooking. Elias had left by then.", names) == []


async def test_generated_case_follows_the_schedule() -> None:
    hard = Knobs.from_vector([1.0] * len(KNOB_NAMES))
    for seed in range(15):
        result = await CaseGenerator(ScriptedLLM(), None).generate(CaseSpec(knobs=hard, seed=seed))
        case = result.case
        assert result.accepted and case is not None, result.report.errors
        assert not two_places(case)
        murder = murder_of(case)
        assert murder.location == case.victim.found_at
        witnesses = {w for e in case.timeline for w in e.witness_ids}
        for ch in case.characters:
            # Whoever tells what they saw is a witness of some event.
            if any(i.clue_id in case.solution.required_clue_ids for i in ch.items()):
                assert ch.id in witnesses
            assert ch.alibi is not None
            if ch.role is CharacterRole.SUSPECT and not ch.alibi.is_truthful:
                assert ch.alibi.corroborated_by == []
            # Those who vouch for an alibi take part in the same event during the murder.
            for other in ch.alibi.corroborated_by:
                assert any(
                    {ch.id, other} <= set(e.participant_ids) and e.time == murder.time
                    for e in case.timeline
                )


async def test_a_time_that_is_not_in_the_schedule_is_sent_back() -> None:
    llm = ScriptedLLM()
    scripted = llm._KnowledgeOut

    def wrong_once(text: str):
        out = scripted(text)
        if "is not a time of the plan" not in text:
            out["items"][0]["content"] = "I saw him by the stairs at 03:17, I am sure of it."
        return out

    llm._KnowledgeOut = wrong_once  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec())
    assert result.accepted and result.case is not None
    assert result.report.llm_retries == len(result.case.characters)
    assert "03:17" not in result.case.model_dump_json()


async def test_a_misplaced_person_is_retried_but_does_not_lose_the_case() -> None:
    first = await CaseGenerator(ScriptedLLM(), None).generate(CaseSpec())
    assert first.case is not None
    murder = murder_of(first.case)
    killer = first.case.killer.name.split()[0]
    llm = ScriptedLLM()
    scripted = llm._KnowledgeOut

    def stubborn(text: str):
        # Nobody was with the killer then; the killer saying it about themselves is fine.
        out = scripted(text)
        out["items"][0]["content"] = f"At {murder.time:%H:%M} {killer} was right beside me."
        return out

    llm._KnowledgeOut = stubborn  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec())
    assert result.accepted
    assert result.report.llm_retries == 2 * (len(first.case.characters) - 1)
    assert any("accepted with" in line and "not with" in line for line in result.report.stage_log)


async def test_benchmark_summary_groups_the_losses() -> None:
    ok = (await CaseGenerator(ScriptedLLM(), None).generate(CaseSpec())).report
    broken = ScriptedLLM()
    broken.overrides["CastOut"] = ["{}"] * 3
    failed = (await CaseGenerator(broken, None).generate(CaseSpec())).report
    case = (await CaseGenerator(ScriptedLLM(), None).generate(CaseSpec())).case
    assert case is not None
    checker = ScriptedLLM()
    verdict = {"target": f"public:{case.killer.id}", "ok": False, "quote": "quiet and watchful"}
    checker.overrides["available to the player"] = [json.dumps({"verdicts": [verdict]})] * 3
    stubborn = ScriptedLLM()
    stubborn.overrides["TextOut"] = [json.dumps({"text": "Still quiet and watchful."})] * 3
    rejected = (await CaseGenerator(stubborn, checker).generate(CaseSpec())).report

    assert [reason(r) for r in (ok, failed, rejected)] == ["", "stage cast", "checker: spoilers"]
    summary = summarise([ok, ok, failed, rejected])
    assert (summary.accepted, summary.rejected, summary.failed) == (2, 1, 1)
    assert summary.acceptance_rate == 0.5
    assert summary.reasons == {"stage cast": 1, "checker: spoilers": 1}
