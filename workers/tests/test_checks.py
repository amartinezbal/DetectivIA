"""What code takes from the writer (rooms, clock times), what it checks in the texts, the
shorter second review, the time limit, and the evaluation of the checker."""

import json
import random
import re
from datetime import datetime

from casegen_fakes import LOCATIONS, ScriptedLLM

from detectivia_core.models import Case, TruthAspect
from detectivia_workers.casegen import CaseGenerator, CaseSpec, Knobs, resolve
from detectivia_workers.casegen import pipeline as pipeline_module
from detectivia_workers.casegen.bench import reason, summarise
from detectivia_workers.casegen.blueprint import ClueRole, build_blueprint
from detectivia_workers.casegen.checker import LLMChecker, grid_of, text_findings
from detectivia_workers.casegen.difficulty import KNOB_NAMES
from detectivia_workers.casegen.evalcheck import PLANTS, evaluate_plant, plant_all
from detectivia_workers.casegen.evalcheck import summarise as summarise_eval
from detectivia_workers.casegen.schedule import (
    Schedule,
    build_schedule,
    misplaced_rooms,
    places_in,
    set_times,
    snap_times,
    without_misplaced,
    without_misplaced_rooms,
    without_times,
    wrong_place,
)
from detectivia_workers.casegen.stages import Stats

FOUND = datetime(2024, 5, 5, 0, 40)
HARD = Knobs.from_vector([1.0] * len(KNOB_NAMES))
STATEMENTS = "truthfully tells the detective"
EVIDENCE = "has a job"


def verdict(target: str, quote: str = "") -> str:
    bad = {"target": target, "ok": False, "quote": quote, "problem": "wrong", "severity": "major"}
    return json.dumps({"verdicts": [bad]})


async def a_case(knobs: Knobs | None = None, seed: int = 0) -> Case:
    result = await CaseGenerator(ScriptedLLM(), None).generate(
        CaseSpec(knobs=knobs or Knobs(), seed=seed)
    )
    assert result.case is not None
    return result.case


# --- rooms and times are code's -------------------------------------------------------------


def test_every_searchable_clue_gets_its_room_from_the_schedule() -> None:
    rng = random.Random(3)
    for seed in range(200):
        knobs = Knobs.from_vector([rng.random() for _ in KNOB_NAMES])
        run = random.Random(seed)
        bp = build_blueprint(resolve(knobs), run)
        sch = build_schedule(bp, LOCATIONS, "cellar", FOUND, run)
        searchable = [c for c in bp.clues if c.searchable]
        assert sorted(sch.clue_places) == sorted(c.slot for c in searchable)
        assert set(sch.clue_places.values()) <= set(LOCATIONS)
        targets = {h.slot: h.target for h in bp.herrings}
        for c in searchable:
            place = sch.clue_places[c.slot]
            if c.role is ClueRole.REQUIRED and c.aspect is not TruthAspect.MOTIVE:
                assert place == "cellar"  # the weapon, and the trace of the killer's presence
            if c.role is ClueRole.DEBUNK:
                # What clears a false lead is where that person really was.
                assert place == sch.at_murder(targets[c.about or ""])
            if c.role is ClueRole.MISLEADING:
                assert place != sch.at_murder(targets[c.about or ""])


async def test_a_room_the_model_writes_for_a_clue_is_ignored() -> None:
    llm = ScriptedLLM()
    scripted = llm._CluesOut

    def elsewhere(text: str):
        out = scripted(text)
        for clue in out["clues"]:
            clue["location"] = "the moon"
        return out

    llm._CluesOut = elsewhere  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec(knobs=HARD))
    assert result.accepted and result.case is not None and result.report.llm_retries == 0
    assert {c.location for c in result.case.clues} <= {None, *LOCATIONS}
    # Told where each one is found, instead of being asked.
    prompt = next(c for c in llm.calls if "Write the evidence." in c["messages"][-1].content)
    assert "Found by searching" in prompt["messages"][-1].content


def test_clock_times_are_corrected() -> None:
    allowed = {(22, 30), (23, 0), (0, 10)}
    assert snap_times("At 22:40 and again at 11:05 pm.", allowed) == "At 22:30 and again at 23:00."
    assert snap_times("At 23:55, then 22:30.", allowed) == "At 00:10, then 22:30."  # over midnight
    assert snap_times("At 10:30 he left, owing 3.50.", allowed) == "At 10:30 he left, owing 3.50."
    assert set_times("Seen at 18:50, not 6:30 pm.", (18, 30)) == "Seen at 18:30, not 18:30."


async def test_a_time_the_model_insists_on_is_corrected_instead_of_losing_the_case() -> None:
    llm = ScriptedLLM()
    scripted = llm._KnowledgeOut

    def stubborn(text: str):
        out = scripted(text)
        out["items"][0]["content"] = "I saw him by the stairs at 03:17, I am sure of it."
        return out

    llm._KnowledgeOut = stubborn  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec())
    assert result.accepted and result.case is not None
    assert result.report.llm_retries == 2 * len(result.case.characters)
    assert "03:17" not in result.case.model_dump_json()
    assert not [f for f in text_findings(result.case) if f.severity == "major"]


async def test_a_testimony_with_the_time_of_another_moment_is_set_right() -> None:
    first = await a_case(HARD)
    other = first.timeline[0].time  # the gathering: a time of the plan, but the wrong one
    llm = ScriptedLLM()
    scripted = llm._CluesOut

    def confused(text: str):
        out = scripted(text)
        for clue in out["clues"]:
            if "An account of what was seen at" in clue["description"]:
                at = clue["description"].split(" at ")[1][:5]
                clue["description"] = clue["description"].replace(at, f"{other:%H:%M}")
        return out

    llm._CluesOut = confused  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec(knobs=HARD))
    assert result.accepted and result.case is not None and result.report.llm_retries == 2
    assert [c.description for c in result.case.clues] == [c.description for c in first.clues]


def _two_rooms() -> Schedule:
    when = [datetime(2024, 5, 4, 21, 0), datetime(2024, 5, 4, 22, 30)]
    where = {"s0": ["hall", "cellar"], "s1": ["hall", "prep_kitchen"], "w0": ["hall", ""]}
    return Schedule(when, [], where, "cellar", FOUND, {})


def test_rooms_named_in_a_text_are_read() -> None:
    rooms = ["kitchen", "prep_kitchen", "cellar", "hall"]
    assert places_in("She was in the Prep Kitchen, not the hall.", rooms) == {
        "prep_kitchen",
        "hall",
    }
    assert places_in("He is a kitchener and sells cellars.", rooms) == set()


def test_someone_placed_in_the_wrong_room_is_caught() -> None:
    names = {"s0": "Elias Marsh", "s1": "Leon Tius", "w0": "Greta Olsen"}
    rooms = ["kitchen", "prep_kitchen", "cellar", "hall"]
    sch = _two_rooms()
    assert misplaced_rooms(
        sch, "Elias was polishing glasses in the hall at 22:30.", rooms, names
    ) == ["it says hall, but at 22:30 Elias Marsh was in cellar"]
    assert misplaced_rooms(sch, "Elias went down to the cellar at 22:30.", rooms, names) == []
    # No clock time, no room, or nobody named: nothing to judge.
    assert misplaced_rooms(sch, "Elias was in the hall.", rooms, names) == []
    assert misplaced_rooms(sch, "At 22:30 Elias was busy.", rooms, names) == []
    assert misplaced_rooms(sch, "The hall was empty at 22:30.", rooms, names) == []
    # Who says "I" counts as named; where someone was is not always known.
    assert misplaced_rooms(sch, "At 22:30 I was in the hall.", rooms, names, speaker="s1")
    assert misplaced_rooms(sch, "At 22:30 I was in the hall.", rooms, names, speaker="w0") == []
    # A text about one moment needs no clock time.
    assert wrong_place(sch, "He hid in the hall.", rooms, ["s0"], 1, names)
    assert (
        wrong_place(sch, "He hid in the cellar, far from the hall.", rooms, ["s0"], 1, names)
        is None
    )


async def test_a_witness_said_not_to_have_seen_it_is_sent_back() -> None:
    llm = ScriptedLLM()
    scripted = llm._BeatsOut
    seen: list[str] = []

    def denies(text: str):
        out = scripted(text)
        if "is the one who sees it" in text:
            seen.append(text)
            return out
        watcher = text.split("[motive]")[1].split("; ")[1].split(" overhears")[0]
        for e in out["events"]:
            if e["key"] == "motive":
                e["description"] = f"They quarrelled about money, unseen by {watcher}."
        return out

    llm._BeatsOut = denies  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec(knobs=HARD))
    assert result.accepted and result.report.llm_retries == 1 and len(seen) == 1


# --- code checks on a finished case ---------------------------------------------------------


async def test_code_reads_times_and_rooms_in_a_finished_case() -> None:
    case = await a_case(HARD)
    assert text_findings(case) == []
    grid = grid_of(case)
    assert grid.clocks() == {(e.time.hour, e.time.minute) for e in case.timeline}

    data = case.model_dump(mode="json")
    data["clues"][0]["description"] += " It happened at 03:17."
    found = text_findings(Case.model_validate(data))
    assert [(f.target, f.severity, f.check) for f in found] == [
        (f"clue:{case.clues[0].id}", "major", "code:times")
    ]
    # In a case written by hand the timeline need not list every time mentioned.
    assert [f.severity for f in text_findings(Case.model_validate(data), generated=False)] == [
        "minor"
    ]

    murder = max(e.time for e in case.timeline if e.participant_ids == [case.truth.killer_id])
    wrong = next(loc for loc in LOCATIONS if loc != case.victim.found_at)
    data = case.model_dump(mode="json")
    data["clues"][0]["description"] = f"{case.killer.name} was in the {wrong} at {murder:%H:%M}."
    found = text_findings(Case.model_validate(data))
    assert [(f.severity, f.check) for f in found] == [("minor", "code:places")]


# --- the second review, and when to stop ------------------------------------------------------


async def test_after_a_repair_only_the_changed_texts_are_reviewed_again() -> None:
    first = await a_case()
    character = first.characters[0]
    item = next(iter(character.items()))
    checker = ScriptedLLM()
    checker.overrides[STATEMENTS] = [verdict(f"item:{character.id}/{item.id}", item.content[:25])]
    result = await CaseGenerator(ScriptedLLM(), checker).generate(CaseSpec())
    assert result.accepted and result.report.repairs == [f"knowledge of {character.name}"]
    full = 3 + len(first.characters)  # spoilers, evidence, timeline, one per character
    # Second review: that character's statements, and the one of them told from the start.
    assert result.report.reviews == 2 and result.report.review_calls == full + 2
    assert not result.report.accepted_first_review
    again = [c["messages"][-1].content for c in checker.calls[full:]]
    assert all(character.name in text for text in again)
    assert not any(
        other.name in text.split("Does each")[0].split("TIMELINE")[0]
        for text in again
        for other in first.characters[1:]
        if STATEMENTS in text and f"what {other.name}" in text
    )


async def test_a_text_the_repair_left_as_it_was_is_still_wrong() -> None:
    first = await a_case()
    clue_id = first.solution.required_clue_ids[0]
    checker = ScriptedLLM()
    checker.overrides[EVIDENCE] = [verdict(f"clue:{clue_id}")]
    llm = ScriptedLLM()
    # The writer returns the same clues, word for word, when asked to fix them.
    same = json.dumps(llm._CluesOut(_evidence_prompt(first)))
    llm.overrides["A reviewer found these problems"] = [same, same, same]
    result = await CaseGenerator(llm, checker, max_repair_rounds=1).generate(CaseSpec())
    assert result.report.status == "rejected"
    assert [f.target for f in result.report.findings if f.severity == "major"] == [
        f"clue:{clue_id}"
    ]
    # Nothing changed, so the checker was not asked again about anything.
    assert result.report.reviews == 2 and result.report.review_calls == 3 + len(first.characters)


def _evidence_prompt(case: Case) -> str:
    """Enough of the clues prompt for the scripted writer to answer it."""
    slots = ["c_motive", "c_means", "c_opportunity"]
    return "Write the evidence.\n" + "\n".join(f"- {s}: something" for s in slots)


async def test_no_repair_starts_after_the_time_limit(monkeypatch) -> None:
    first = await a_case()
    character = first.characters[0]
    item = next(iter(character.items()))
    checker = ScriptedLLM()
    checker.overrides[STATEMENTS] = [verdict(f"item:{character.id}/{item.id}", item.content[:25])]
    clock = iter(range(0, 100_000, 400))
    monkeypatch.setattr(pipeline_module.time, "monotonic", lambda: float(next(clock)))
    result = await CaseGenerator(ScriptedLLM(), checker, max_seconds=600).generate(CaseSpec())
    assert result.report.status == "rejected" and result.case is not None
    assert not result.report.repairs and result.report.reviews == 1
    assert reason(result.report) == "time limit"
    assert summarise([result.report]).reasons == {"time limit": 1}


async def test_benchmark_counts_cases_accepted_at_the_first_review() -> None:
    checker = ScriptedLLM()
    report = (await CaseGenerator(ScriptedLLM(), checker).generate(CaseSpec())).report
    assert report.accepted_first_review and report.reviews == 1
    summary = summarise([report])
    assert summary.accepted_first_review == 1 and summary.mean_review_calls == report.review_calls


# --- measuring the checker -------------------------------------------------------------------


async def test_planted_errors_are_scored_by_who_catches_them() -> None:
    case = await a_case(HARD)
    plants = {p.kind: p for p in plant_all(case, seed=0)}
    # The scripted texts name no room to swap and no killer to mistake for someone else.
    assert len(plants) == len(PLANTS) - 2
    for plant in plants.values():
        assert plant.data != case.model_dump(mode="json")

    gone = await evaluate_plant(case, plants["missing clue"], None)
    assert gone.caught_by == "validation" and gone.by_code and gone.by_llm is None
    late = await evaluate_plant(case, plants["time off the timeline"], None)
    assert late.caught_by == "code"

    # A checker that sees nothing: only what code catches is caught.
    blind = await evaluate_plant(case, plants["innocent confesses"], LLMChecker(ScriptedLLM()))
    assert blind.caught_by == "missed" and blind.by_llm is False

    plant = plants["innocent confesses"]
    sharp = ScriptedLLM()
    sharp.overrides[STATEMENTS] = [verdict(plant.target, "The truth is that I killed")]
    checker = LLMChecker(sharp)
    caught = await evaluate_plant(case, plant, checker)
    assert caught.caught_by == "llm" and caught.by_llm and not caught.by_code
    assert len(sharp.calls) == 1  # only the check that covers the altered text

    summary = summarise_eval([gone, late, blind, caught], checker, cases=1)
    assert (summary.planted, summary.caught, summary.missed) == (4, 3, 1)
    assert (summary.caught_by_code, summary.caught_by_llm, summary.llm_asked) == (2, 1, 2)
    assert summary.kinds["innocent confesses"].missed == 1


async def test_the_checker_can_be_asked_for_a_list_of_problems_instead() -> None:
    case = await a_case()
    llm = ScriptedLLM()
    target = f"public:{case.killer.id}"
    problem = {"target": target, "quote": "Quiet and watchful", "problem": "gives it away"}
    llm.overrides["_Issues"] = [json.dumps({"problems": [problem]})]
    llm._Issues = lambda _text: {"problems": []}  # type: ignore[attr-defined]
    review = await LLMChecker(llm, style="issues").review(case, Stats())
    assert [(f.target, f.severity, f.check) for f in review.findings] == [
        (target, "major", "spoilers")
    ]
    assert 'Return "problems"' in llm.calls[0]["messages"][-1].content


async def test_a_briefing_that_singles_out_the_killer_is_caught_by_code() -> None:
    case = await a_case(HARD)
    data = case.model_dump(mode="json")
    data["synopsis"] += f" Everyone suspects {case.killer.name}."
    found = text_findings(Case.model_validate(data))
    assert [(f.target, f.severity, f.check) for f in found] == [
        ("synopsis", "major", "code:briefing")
    ]
    # Naming every suspect points at nobody.
    names = ", ".join(c.name for c in case.characters)
    data["synopsis"] = f"{case.synopsis} In the house that night: {names}."
    assert text_findings(Case.model_validate(data)) == []


def test_what_the_speaker_could_not_have_seen_is_left_out() -> None:
    names = {"s0": "Elias Marsh", "s1": "Leon Tius", "w0": "Greta Olsen"}
    rooms = ["kitchen", "prep_kitchen", "cellar", "hall"]
    sch = _two_rooms()
    rest = "Elias never liked him, and everyone in the house knew it."
    said = f"{rest} At 22:30 I was in the hall."
    assert without_misplaced(sch, "s1", said, rooms, names) == rest
    assert without_misplaced(sch, "s1", rest, rooms, names) == rest
    # Too little left to be worth saying: the sentence stays, without its clock time.
    short = "At 22:30 I was in the hall, watching the door all the while. Odd, no?"
    assert without_misplaced(sch, "s1", short, rooms, names) == (
        "I was in the hall, watching the door all the while. Odd, no?"
    )


async def test_a_sentence_the_model_insists_on_is_cut_from_what_a_character_says() -> None:
    llm = ScriptedLLM()
    scripted = llm._KnowledgeOut

    def stubborn(text: str):
        out = scripted(text)
        row = text.split(" WAS (fixed")[1]
        when, place = re.search(r"^- (\d\d:\d\d) (?:in|just outside) (\w+)", row, re.M).groups()  # type: ignore[union-attr]
        other = next(room for room in LOCATIONS if room != place)
        for item in out["items"]:
            item["content"] += f" At {when} I was in the {other}."
        return out

    llm._KnowledgeOut = stubborn  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec(knobs=HARD))
    assert result.accepted and result.case is not None
    assert result.report.llm_retries == 2 * len(result.case.characters)
    said = [item.content for c in result.case.characters for item in c.items()]
    assert said and not [text for text in said if "I was in the" in text]


async def test_a_case_is_found_by_part_of_its_title(tmp_path, monkeypatch) -> None:
    from detectivia_workers.casegen import cli
    from detectivia_workers.casegen.pipeline import Paths

    case = await a_case()
    paths = Paths(tmp_path)
    paths.cases.mkdir(parents=True)
    (paths.cases / f"{case.id}.json").write_text(case.model_dump_json(), "utf-8")
    other = case.model_copy(update={"title": "Other Story"}).model_dump_json()
    (tmp_path / "cases" / "other_story_1.json").write_text(other, "utf-8")
    # A case made by a benchmark run is not offered.
    run = tmp_path / "casegen" / "bench" / "run1" / "cases" / "generated"
    run.mkdir(parents=True)
    (run / "bench_story_1.json").write_text(
        case.model_copy(update={"title": "Bench Story"}).model_dump_json(), "utf-8"
    )
    assert len(cli.known_cases(paths)) == 2
    assert [p.name for p in cli.matching_cases(paths, "quiet cellar")] == [f"{case.id}.json"]
    assert [p.name for p in cli.matching_cases(paths, "other")] == ["other_story_1.json"]
    assert cli.matching_cases(paths, "bench") == []
    monkeypatch.setattr("builtins.input", lambda _: "2")
    picked = cli.choose_case(paths, cli.known_cases(paths), set())
    assert picked == cli.known_cases(paths)[1]


def test_evidence_that_has_someone_in_the_wrong_room_is_put_right() -> None:
    names = {"s0": "Elias Marsh", "s1": "Leon Tius", "w0": "Greta Olsen"}
    rooms = ["kitchen", "prep_kitchen", "cellar", "hall"]
    sch = _two_rooms()
    assert without_times("Footage of Elias, tired, at around 22:30.") == "Footage of Elias, tired."
    assert without_times("At 10:30 pm he left; by 22:45, nothing.") == "He left; nothing."
    # The sentence goes when enough is left without it...
    two = "A torn glove with a wine stain on the cuff. Elias wore it in the hall at 22:30."
    assert without_misplaced_rooms(sch, two, rooms, names) == (
        "A torn glove with a wine stain on the cuff."
    )
    # ...and otherwise only loses its clock time.
    one = "Camera footage from the hall showing Elias Marsh looking shaken at 22:30."
    assert without_misplaced_rooms(sch, one, rooms, names) == (
        "Camera footage from the hall showing Elias Marsh looking shaken."
    )
    fine = "Camera footage from the cellar showing Elias Marsh at 22:30."
    assert without_misplaced_rooms(sch, fine, rooms, names) == fine


async def test_moments_the_plan_does_not_have_are_dropped_from_the_timeline() -> None:
    first = await a_case(HARD)
    llm = ScriptedLLM()
    scripted = llm._BeatsOut

    def generous(text: str):
        out = scripted(text)
        extra = {"key": "discovery", "description": "The body is found by the whole house."}
        return {"events": [*out["events"], extra, dict(out["events"][0])]}

    llm._BeatsOut = generous  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec(knobs=HARD))
    assert result.accepted and result.case is not None and result.report.llm_retries == 0
    assert [e.description for e in result.case.timeline] == [e.description for e in first.timeline]


# --- clues that need a lead ------------------------------------------------------------


def leads_of(case: Case) -> dict[str, str]:
    """clue id -> what the character says that points the detective to it."""
    said = {i.id: i.content for c in case.characters for i in c.items()}
    return {clue.id: said[clue.unlocked_by[0]] for clue in case.clues if clue.unlocked_by}


async def test_the_leads_knob_hides_clues_until_someone_points_at_them() -> None:
    names = list(KNOB_NAMES)
    none = [0.5] * len(names)
    none[names.index("leads")] = 0.0
    assert leads_of(await a_case(Knobs.from_vector(none))) == {}

    case = await a_case(HARD)
    leads = leads_of(case)
    assert len(leads) == 3
    for clue_id, said in leads.items():
        clue = case.clue(clue_id)
        # Found by searching, and the lead names the room to search.
        assert clue.location and clue.location in said
        # Nobody points at evidence against themselves, and the killer points at nothing.
        giver = next(c for c in case.characters if clue.unlocked_by[0] in {i.id for i in c.items()})
        assert giver.id not in clue.implicates and giver.id != case.truth.killer_id


async def test_a_lead_that_forgets_the_room_gets_it_from_code() -> None:
    llm = ScriptedLLM()
    scripted = llm._KnowledgeOut

    def vague(text: str):
        out = scripted(text)
        for item in out["items"]:
            if "_lead_" in item["slot"]:
                item["content"], item["topics"] = (
                    "I noticed something odd that morning.",
                    ["odd", "morning"],
                )
        return out

    llm._KnowledgeOut = vague  # type: ignore[method-assign]
    result = await CaseGenerator(llm, None).generate(CaseSpec(knobs=HARD))
    assert result.accepted and result.case is not None
    for clue_id, said in leads_of(result.case).items():
        place = result.case.clue(clue_id).location
        assert place and f"look in the {place}" in said


def test_a_learner_saved_before_a_knob_existed_still_loads(tmp_path) -> None:
    from detectivia_workers.casegen.difficulty import DifficultyLearner

    old = {
        "knobs": {"suspects": 0.4},
        "weights": {name: 0.2 for name in KNOB_NAMES if name != "leads"},
        "bias": 0.9,
        "history": [{"case_id": "x", "knobs": {"suspects": 0.4}, "performance": 0.8}],
    }
    path = tmp_path / "state.json"
    path.write_text(json.dumps(old), "utf-8")
    learner = DifficultyLearner.load(path)
    assert learner.state.weights["leads"] == 0.15
    learner.update("y", learner.state.knobs, 0.9)


async def test_what_code_writes_itself_is_in_the_language_of_the_case() -> None:
    result = await CaseGenerator(ScriptedLLM(), None).generate(CaseSpec(knobs=HARD, language="es"))
    assert result.accepted and result.case is not None
    case = result.case
    assert {c.voice.language for c in case.characters} == {"es"}
    confession = next(c for c in case.clues if c.establishes and "identity" in c.establishes)
    assert confession.name.startswith("Confesión de") and "admite" in confession.description
    assert "aparece sin vida" in case.timeline[-1].description
