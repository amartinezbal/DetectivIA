import json

import pytest
from pydantic import ValidationError

from detectivia_core.models import (
    Case,
    NPCState,
    PatchSource,
    StateDelta,
    StrategyPatch,
    Tactic,
    reachable_clues,
)


def mutate(case_json: str, fn) -> dict:
    data = json.loads(case_json)
    fn(data)
    return data


def char(data: dict, cid: str) -> dict:
    return next(c for c in data["characters"] if c["id"] == cid)


# --- case integrity -----------------------------------------------------------------


def test_example_case_is_valid_and_fully_reachable(case: Case) -> None:
    assert case.killer.id == "dr_hale"
    assert case.lint() == []
    assert reachable_clues(case) == {c.id for c in case.clues}


def test_timeline_is_sorted(case: Case) -> None:
    times = [e.time for e in case.timeline]
    assert times == sorted(times)


def test_unknown_killer_rejected(case_json: str) -> None:
    data = mutate(case_json, lambda d: d["truth"].update(killer_id="nobody"))
    with pytest.raises(ValidationError, match="dangling_reference"):
        Case.model_validate(data)


def test_unknown_fields_rejected(case_json: str) -> None:
    data = mutate(case_json, lambda d: d.update(hallucinated_field=True))
    with pytest.raises(ValidationError, match="Extra inputs"):
        Case.model_validate(data)


def test_solution_must_cover_motive_means_opportunity(case_json: str) -> None:
    data = mutate(case_json, lambda d: d["solution"].update(required_clue_ids=["torn_letter"]))
    with pytest.raises(ValidationError, match="solution_incomplete"):
        Case.model_validate(data)


def test_required_clue_hidden_behind_cycle_is_unsolvable(case_json: str) -> None:
    def make_cycle(d: dict) -> None:
        # The gate log is no longer searchable: only Rosa knows it, and she'll only tell
        # if shown the gate log itself.
        next(c for c in d["clues"] if c["id"] == "gate_log")["location"] = None
        char(d, "rosa")["knowledge"].append(
            {
                "id": "knows_gate_log",
                "content": "The gatekeeper logged the doctor's car late.",
                "disclosure": "guarded",
                "reveal_condition": {"type": "evidence_presented", "clue_id": "gate_log"},
                "clue_id": "gate_log",
            }
        )

    with pytest.raises(ValidationError, match="unreachable_required_clue"):
        Case.model_validate(mutate(case_json, make_cycle))


def test_undebunkable_red_herring_rejected(case_json: str) -> None:
    def hide_receipt(d: dict) -> None:
        next(c for c in d["clues"] if c["id"] == "pub_receipt")["location"] = None

    with pytest.raises(ValidationError, match="undebunkable_herring"):
        Case.model_validate(mutate(case_json, hide_receipt))


def test_false_alibi_needs_actual(case_json: str) -> None:
    data = mutate(case_json, lambda d: char(d, "thomas")["alibi"].update(actual=None))
    with pytest.raises(ValidationError, match="false alibi"):
        Case.model_validate(data)


# --- reveal conditions & NPC state --------------------------------------------------


def test_rosa_reveals_on_trust_or_evidence(case: Case) -> None:
    rosa = case.character("rosa")
    state = NPCState.initial(case.id, rosa)
    pending = {i.id for i in state.pending_items(rosa)}
    assert pending == {"found_body"}

    state.record_evidence("torn_letter")
    assert "heard_study_argument" in {i.id for i in state.pending_items(rosa)}

    fresh = NPCState.initial(case.id, rosa)
    fresh.apply_delta(StateDelta(trust=0.35))  # 0.3 -> 0.65 > 0.6
    assert "heard_study_argument" in {i.id for i in fresh.pending_items(rosa)}


def test_chained_reveal_needs_prior_reveal(case: Case) -> None:
    rosa = case.character("rosa")
    state = NPCState.initial(case.id, rosa)
    state.apply_delta(StateDelta(trust=0.6))
    ids = {i.id for i in state.pending_items(rosa)}
    assert "saw_brandy_served" not in ids  # needs heard_study_argument first
    state.record_reveal(rosa.get_item("heard_study_argument"), trigger="trust")
    assert "saw_brandy_served" in {i.id for i in state.pending_items(rosa)}
    assert "overheard_argument" in state.revealed_clue_ids


def test_state_is_clamped(case: Case) -> None:
    state = NPCState.initial(case.id, case.character("rosa"))
    state.apply_delta(StateDelta(trust=1.0, fear=-1.0))
    assert state.trust == 1.0 and state.fear == 0.0


def test_strategy_patches_make_npc_harder(case: Case) -> None:
    rosa = case.character("rosa")
    patch = StrategyPatch(
        id="resist-empathy",
        description="Player wins with empathy; make it less effective.",
        source=PatchSource.RL_POLICY,
        level=3,
        tactic_resistance={Tactic.EMPATHY: 0.5},
        threshold_shift=0.2,
        bluff_detection=0.7,
    )
    state = NPCState.initial(case.id, rosa, patches=[patch])
    assert state.tactic_multiplier(Tactic.EMPATHY, rosa) == pytest.approx(1.6 * 0.5)
    assert state.bluff_detection_chance() == 0.7

    state.apply_delta(StateDelta(trust=0.35))  # trust 0.65, but threshold is now 0.8
    assert "heard_study_argument" not in {i.id for i in state.pending_items(rosa)}


def test_state_roundtrips_through_json(case: Case) -> None:
    state = NPCState.initial(case.id, case.character("dr_hale"))
    state.record_tactic(Tactic.PRESSURE)
    state.record_evidence("torn_letter")
    restored = NPCState.model_validate_json(state.model_dump_json())
    assert restored == state


def test_schema_export(tmp_path) -> None:
    from detectivia_core.schemas import export

    paths = export(tmp_path)
    assert {p.name for p in paths} >= {"case.schema.json", "npc_state.schema.json"}
