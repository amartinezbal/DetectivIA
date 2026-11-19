"""Case generation with a scripted LLM: structure, checks, repair loop, storage."""

import asyncio
import json
import random
from datetime import datetime
from pathlib import Path

import pytest
from casegen_fakes import ScriptedLLM
from pydantic import ValidationError

from detectivia_core.models import Case, CharacterRole, reachable_clues
from detectivia_workers.casegen import (
    MAX_SUSPECTS,
    CaseGenerator,
    CaseSpec,
    Knobs,
    Paths,
    lint,
    playtest,
    resolve,
    save,
)
from detectivia_workers.casegen.bench import reason
from detectivia_workers.casegen.blueprint import build_blueprint
from detectivia_workers.casegen.checker import quote_in
from detectivia_workers.casegen.difficulty import KNOB_NAMES
from detectivia_workers.casegen.draft import (
    clean_topics,
    person_slug,
    slug,
    unique_ids,
)

REFERENCE = Path(__file__).resolve().parents[2] / "data" / "cases" / "ashcombe_manor.json"


def all_knobs(value: float) -> Knobs:
    return Knobs.from_vector([value] * len(KNOB_NAMES))


async def generate(knobs: Knobs, seed: int = 0, checker: ScriptedLLM | None = None, **kwargs):
    llm = ScriptedLLM()
    generator = CaseGenerator(llm, checker, **kwargs)
    return await generator.generate(CaseSpec(knobs=knobs, seed=seed)), llm


# --- structure ----------------------------------------------------------------------------


@pytest.mark.parametrize("level", [0.0, 0.25, 0.5, 0.75, 1.0])
async def test_generated_case_is_valid_and_solvable_at_every_level(level: float) -> None:
    result, _ = await generate(all_knobs(level))
    assert result.accepted, result.report.errors
    case = result.case
    assert case is not None
    # Round-trips through the strict domain model.
    assert Case.model_validate_json(case.model_dump_json()) == case
    assert set(case.solution.required_clue_ids) <= reachable_clues(case)
    assert case.killer.alibi and not case.killer.alibi.is_truthful
    assert result.report.par_turns > 0


async def test_random_knobs_always_give_a_playable_case() -> None:
    rng = random.Random(7)
    for seed in range(40):
        knobs = Knobs.from_vector([rng.random() for _ in KNOB_NAMES])
        result, _ = await generate(knobs, seed)
        assert result.accepted, (knobs, result.report.errors)
        assert result.case is not None
        suspects = [c for c in result.case.characters if c.role is CharacterRole.SUSPECT]
        assert 2 <= len(suspects) <= MAX_SUSPECTS
        assert len(result.case.red_herrings) == result.report.params.red_herrings


def test_suspects_are_capped_at_five() -> None:
    assert MAX_SUSPECTS == 5
    assert resolve(all_knobs(1.0)).suspects == 5
    assert resolve(all_knobs(1.0), max_suspects=3).suspects == 3
    assert resolve(all_knobs(1.0), max_suspects=99).suspects == 5
    assert resolve(all_knobs(0.0)).suspects == 2
    with pytest.raises(ValidationError):
        CaseSpec(max_suspects=6)


def test_knobs_change_the_structure() -> None:
    easy, hard = resolve(all_knobs(0.0)), resolve(all_knobs(1.0))
    assert (easy.red_herrings, easy.testimonial_required, easy.chain_depth) == (0, 0, 0)
    assert (hard.red_herrings, hard.testimonial_required, hard.chain_depth) == (3, 3, 2)
    assert easy.gate < hard.gate
    assert easy.evidence_mode == "either" and hard.evidence_mode == "both"
    assert easy.level == 1 and hard.level == 10


def test_harder_blueprints_need_more_from_characters() -> None:
    easy = build_blueprint(resolve(all_knobs(0.0)), random.Random(0))
    hard = build_blueprint(resolve(all_knobs(1.0)), random.Random(0))
    assert all(c.searchable for c in easy.clues if c.required)
    assert not any(c.searchable for c in hard.clues if c.required)
    assert len(hard.items) > len(easy.items)


async def test_harder_cases_take_the_bot_longer() -> None:
    easy, _ = await generate(all_knobs(0.0))
    hard, _ = await generate(all_knobs(1.0))
    assert hard.report.par_turns > easy.report.par_turns


async def test_body_found_after_midnight_puts_the_evening_on_the_day_before() -> None:
    llm = ScriptedLLM()
    llm.overrides["PremiseOut"] = [
        json.dumps(llm._PremiseOut("") | {"found_time": "2024-05-05T00:40:00"})
    ]
    result = await CaseGenerator(llm, None).generate(CaseSpec(knobs=all_knobs(1.0)))
    assert result.accepted, result.report.errors
    assert result.case is not None
    times = [e.time for e in result.case.timeline]
    assert times == sorted(times) and times[-1] == datetime(2024, 5, 5, 0, 40)
    assert times[0].day == 4


async def test_false_leads_the_model_invents_are_dropped() -> None:
    llm = ScriptedLLM()
    scripted = llm._TruthOut
    invented = [{"slot": "h7", "description": "Invented.", "explanation": "None."}]
    llm._TruthOut = lambda text: scripted(text) | {"red_herrings": invented}  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec(knobs=all_knobs(0.0), seed=3))
    assert result.report.llm_retries == 0
    assert result.case is not None and result.case.red_herrings == []


# --- stage repair loop --------------------------------------------------------------------


async def test_invalid_stage_output_is_sent_back_with_the_problems() -> None:
    llm = ScriptedLLM()
    bad = llm._PremiseOut("") | {"found_at": "the moon"}
    llm.overrides["PremiseOut"] = ["not json at all", json.dumps(bad)]
    result = await CaseGenerator(llm, None).generate(CaseSpec())
    assert result.accepted
    assert result.report.llm_retries == 2
    retry_prompt = llm.calls[2]["messages"][-1].content
    assert "found_at must be exactly one of the locations" in retry_prompt


async def test_stage_that_never_recovers_fails_the_case() -> None:
    llm = ScriptedLLM()
    llm.overrides["CastOut"] = ["{}"] * 3
    result = await CaseGenerator(llm, None).generate(CaseSpec())
    assert result.report.status == "failed" and result.case is None
    assert "cast" in result.report.errors[0]


# --- checker ------------------------------------------------------------------------------

SPOILERS = "available to the player from the very start"
EVIDENCE = "has a job"


def verdict(target: str, quote: str = "", severity: str = "major") -> str:
    """A checker reply judging one text not ok."""
    return json.dumps(
        {
            "verdicts": [
                {
                    "target": target,
                    "ok": False,
                    "quote": quote,
                    "problem": "wrong",
                    "severity": severity,
                }
            ]
        }
    )


STATEMENTS = "truthfully tells the detective"


async def killer_description() -> tuple[str, str]:
    """(target, name) of the killer's public description in the default scripted case."""
    first, _ = await generate(Knobs())
    assert first.case is not None
    return f"public:{first.case.killer.id}", first.case.killer.name


async def test_verified_finding_triggers_a_targeted_rewrite() -> None:
    first, _ = await generate(Knobs())
    assert first.case is not None
    character = first.case.characters[0]  # the first whose statements are reviewed
    item = next(iter(character.items()))
    checker = ScriptedLLM()
    # The statements check flags that item, quoting words that are really in it.
    checker.overrides[STATEMENTS] = [verdict(f"item:{character.id}/{item.id}", item.content[:25])]

    result, llm = await generate(Knobs(), checker=checker)
    assert result.accepted
    assert result.report.repairs == [f"knowledge of {character.name}"]
    assert llm.stages.count("KnowledgeOut") == len(first.case.characters) + 1
    assert "A reviewer found these problems" in llm.calls[-1]["messages"][-1].content


async def test_finding_without_a_real_quote_is_ignored() -> None:
    target, _ = await killer_description()
    checker = ScriptedLLM()
    checker.overrides[SPOILERS] = [verdict(target, "words that are nowhere in the text")]
    result, _ = await generate(Knobs(), checker=checker)
    assert result.accepted and not result.report.repairs and not result.report.findings


async def test_spoiler_is_rewritten() -> None:
    target, name = await killer_description()
    checker = ScriptedLLM()
    checker.overrides[SPOILERS] = [verdict(target, "Quiet and watchful")]
    result, _ = await generate(Knobs(), checker=checker)
    assert result.accepted and result.report.repairs == [f"public description of {name}"]
    assert result.case is not None
    assert result.case.killer.public_description == "A rewritten, neutral description of the scene."


async def test_spoiler_finding_that_does_not_point_at_the_killer_does_not_block() -> None:
    checker = ScriptedLLM()
    checker.overrides[SPOILERS] = [verdict("synopsis", "found dead in the cellar")]
    result, _ = await generate(Knobs(), checker=checker)
    assert result.accepted and not result.report.repairs
    assert [(f.target, f.severity) for f in result.report.findings] == [("synopsis", "minor")]


async def test_problem_that_survives_the_repair_rounds_rejects_the_case() -> None:
    target, name = await killer_description()
    checker = ScriptedLLM()
    checker.overrides[SPOILERS] = [verdict(target, "quiet and watchful")] * 2
    llm = ScriptedLLM()
    # The rewrite keeps the offending words, so the second review flags it again.
    llm.overrides["TextOut"] = [json.dumps({"text": "Still quiet and watchful, as ever."})]
    result = await CaseGenerator(llm, checker, max_repair_rounds=1).generate(CaseSpec())
    assert result.report.status == "rejected" and result.case is not None
    assert result.report.repairs == [f"public description of {name}"]
    assert [f.target for f in result.report.findings] == [target]


async def test_minor_findings_do_not_block() -> None:
    checker = ScriptedLLM()
    checker.overrides[SPOILERS] = [verdict("synopsis", "found dead in the cellar", "minor")]
    result, _ = await generate(Knobs(), checker=checker)
    assert result.accepted and len(result.report.findings) == 1 and not result.report.repairs


async def test_evidence_verdict_regenerates_the_clues() -> None:
    first, _ = await generate(Knobs())
    assert first.case is not None
    clue_id = first.case.solution.required_clue_ids[0]
    checker = ScriptedLLM()
    checker.overrides[EVIDENCE] = [verdict(f"clue:{clue_id}")]  # no quote needed here
    result, llm = await generate(Knobs(), checker=checker)
    assert result.accepted
    assert result.report.repairs[0] == "clues"
    assert llm.stages.count("CluesOut") == 2


async def test_a_check_that_cannot_be_answered_is_not_a_pass() -> None:
    checker = ScriptedLLM()
    checker.overrides["_Verdicts"] = ["garbage"] * 200
    result, llm = await generate(Knobs(), checker=checker)
    assert result.report.status == "rejected" and not result.report.repairs
    assert "spoilers" in result.report.failed_checks
    assert reason(result.report) == "checker could not answer"
    # Nothing to repair, so neither the writer nor the checker is called again.
    assert result.report.reviews == 1 and llm.stages.count("KnowledgeOut") == 4


def test_quote_matching() -> None:
    assert quote_in("found DEAD, in the cellar", "He was found dead in the cellar.")
    assert not quote_in("dead", "He was found dead in the cellar.")
    assert not quote_in("found alive in the attic", "He was found dead in the cellar.")


# --- reference case, storage, helpers -----------------------------------------------------


async def test_reference_case_passes_the_deterministic_checks() -> None:
    case = Case.from_json_file(REFERENCE)
    errors, _ = lint(case)
    assert not errors
    result = await playtest(case)
    assert result.solved and result.turns > 0


async def test_accepted_and_rejected_cases_are_stored_apart(tmp_path: Path) -> None:
    paths = Paths(tmp_path)
    result, _ = await generate(Knobs())
    assert result.case is not None
    path = save(result, paths)
    assert path == paths.cases / f"{result.case.id}.json"
    assert Case.from_json_file(path) == result.case
    report = paths.report(result.case.id)
    assert report is not None and report.spec.knobs == Knobs()
    assert paths.titles() == [result.case.title]

    result.report.status = "rejected"
    assert save(result, paths) == paths.rejected / f"{result.case.id}.json"


def test_ids_and_topics() -> None:
    assert person_slug("Dr. Julian Hale") == "julian_hale"
    assert slug("The Half-burnt Letter") == "half_burnt_letter"
    assert unique_ids({"a": "x", "b": "x", "c": ""}) == {"a": "x", "b": "x_2", "c": "c"}
    topics = clean_topics(
        ["The Argument", "trust money"], "I heard Julian shouting about the solicitor.", ["julian"]
    )
    assert topics[:3] == ["argument", "trust", "money"]
    assert "julian" in topics and "solicitor" in topics


async def test_characters_knowledge_is_written_at_once() -> None:
    """Every character's knowledge is asked for together, not one call after another."""

    class Overlapping(ScriptedLLM):
        def __init__(self) -> None:
            super().__init__()
            self.in_flight = self.most_in_flight = 0

        async def generate(self, prompt, **kwargs):
            knowledge = (kwargs.get("json_schema") or {}).get("title") == "KnowledgeOut"
            if knowledge:
                self.in_flight += 1
                self.most_in_flight = max(self.most_in_flight, self.in_flight)
                await asyncio.sleep(0.01)
                self.in_flight -= 1
            return await super().generate(prompt, **kwargs)

    llm = Overlapping()
    result = await CaseGenerator(llm, None).generate(CaseSpec(knobs=all_knobs(0.5), seed=3))
    assert result.report.status == "accepted"
    characters = llm.stages.count("KnowledgeOut")
    assert characters >= 3
    assert llm.most_in_flight == characters
