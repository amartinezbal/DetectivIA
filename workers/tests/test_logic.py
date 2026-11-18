"""Z3 checks: a sound case passes, and each planted contradiction is caught and named."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

from detectivia_core.models import Case
from detectivia_workers.casegen.logic import logic_check, murder_event

ASHCOMBE = Path(__file__).resolve().parents[2] / "data" / "cases" / "ashcombe_manor.json"


def _raw() -> dict[str, Any]:
    return Case.from_json_file(ASHCOMBE).model_dump(mode="json")


def _event(raw: dict[str, Any], event_id: str) -> dict[str, Any]:
    return next(e for e in raw["timeline"] if e["id"] == event_id)


def _clue(raw: dict[str, Any], clue_id: str) -> dict[str, Any]:
    return next(c for c in raw["clues"] if c["id"] == clue_id)


def test_sound_case_passes() -> None:
    case = Case.from_json_file(ASHCOMBE)
    assert murder_event(case) is not None and murder_event(case).id == "brandy_served"  # type: ignore[union-attr]
    assert logic_check(case) == ([], [])


def test_someone_in_two_places_at_once() -> None:
    raw = _raw()
    # Rosa witnesses the brandy in the study and is also in the hall at the same moment.
    hall = _event(raw, "thomas_leaves")
    hall["time"] = _event(raw, "brandy_served")["time"]
    hall["witness_ids"] = ["rosa"]
    errors, _ = logic_check(Case.model_validate(raw))
    assert len(errors) == 1 and "cannot all be true" in errors[0]
    assert "'thomas_leaves'" in errors[0] and "'brandy_served'" in errors[0]


def test_truthful_alibi_against_the_murder() -> None:
    raw = _raw()
    # The killer's alibi is made truthful and backed by Thomas, who is in the hall then.
    hale = next(c for c in raw["characters"] if c["id"] == "dr_hale")
    hale["alibi"] = {"claimed": "With Thomas.", "is_truthful": True, "corroborated_by": ["thomas"]}
    _event(raw, "thomas_leaves")["time"] = _event(raw, "brandy_served")["time"]
    errors, _ = logic_check(Case.model_validate(raw))
    assert len(errors) == 1
    assert "truthful alibi of 'dr_hale'" in errors[0] and "'thomas_leaves'" in errors[0]


def test_victim_seen_after_the_body_is_found() -> None:
    raw = _raw()
    found = Case.from_json_file(ASHCOMBE).victim.found_time
    _event(raw, "hale_departs")["involves_victim"] = True
    _event(raw, "hale_departs")["time"] = (found + timedelta(minutes=25)).isoformat()
    errors, _ = logic_check(Case.model_validate(raw))
    assert any("'hale_departs' involves the victim" in e for e in errors)


def test_a_herring_that_cannot_be_ruled_out_is_a_second_culprit() -> None:
    raw = _raw()
    # Thomas: the will gives him a motive; now also means and opportunity, and nothing
    # clears him: the receipt no longer exonerates him, and the will is no longer the
    # herring's misleading clue, so debunking the herring does not discount it.
    _clue(raw, "new_will")["establishes"] = ["motive", "means", "opportunity"]
    _clue(raw, "pub_receipt")["exonerates"] = []
    raw["red_herrings"][0]["misleading_clue_ids"] = []
    errors, _ = logic_check(Case.model_validate(raw))
    assert any("'thomas' could be the culprit" in e for e in errors)


def test_debunked_herring_does_not_count() -> None:
    raw = _raw()
    _clue(raw, "new_will")["establishes"] = ["motive", "means", "opportunity"]
    _clue(raw, "pub_receipt")["exonerates"] = []  # only the debunk clears him now
    assert logic_check(Case.model_validate(raw)) == ([], [])


def test_only_a_confession_settles_it() -> None:
    raw = _raw()
    # Without the gate log and the brandy witness, only the confession proves opportunity.
    for clue in ("gate_log", "brandy_witness"):
        _clue(raw, clue)["establishes"] = [
            a for a in _clue(raw, clue)["establishes"] if a != "opportunity"
        ]
    raw["solution"]["required_clue_ids"].append("hale_confession")
    errors, warnings = logic_check(Case.model_validate(raw))
    assert errors == []
    assert warnings and "only a confession" in warnings[0]
