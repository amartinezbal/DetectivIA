"""Reveal rules: policy + dynamics, without any LLM.

A bug here either makes a case unsolvable (a clue can never be revealed) or trivial
(a clue leaks early), so these tests pin down each rule and then fuzz the invariants.
"""

import random

import pytest

from detectivia_core.engine.classifier import Classification
from detectivia_core.engine.dynamics import (
    SHUTDOWN_TURNS,
    apply_turn,
)
from detectivia_core.engine.policy import MAX_REVEALS_PER_TURN, RulePolicy
from detectivia_core.models import (
    Case,
    NPCAction,
    NPCState,
    PatchSource,
    StateDelta,
    StrategyPatch,
    Tactic,
    TacticClassification,
)

policy = RulePolicy()


def ask(*topics: str, tactics: dict[Tactic, float] | None = None, open_q: bool = False):
    return Classification(
        tactics=[TacticClassification(tactic=t, confidence=c) for t, c in (tactics or {}).items()],
        topics=set(topics),
        open_question=open_q,
    )


def ids(items) -> set[str]:
    return {i.id for i in items}


def fresh(case: Case, cid: str, **values: float) -> NPCState:
    state = NPCState.initial(case.id, case.character(cid))
    for key, value in values.items():
        setattr(state, key, value)
    return state


def commit(state: NPCState, decision) -> None:
    """What the session does after a turn."""
    for item in decision.reveal:
        state.record_reveal(item, trigger="test")
    for s in decision.lie:
        state.lied_item_ids.add(s.id)


# --- rule 1: never reveal before the condition is met ----------------------------------


def test_guarded_item_not_revealed_at_baseline(case: Case) -> None:
    rosa = case.character("rosa")
    d = policy.decide(rosa, fresh(case, "rosa"), ask("argument"), [])
    assert "heard_study_argument" not in ids(d.reveal)
    assert "heard_study_argument" in ids(d.withheld)
    assert d.action in (NPCAction.DEFLECT, NPCAction.LIE, NPCAction.SUSPICIOUS)


def test_threshold_is_strict_greater_than(case: Case) -> None:
    rosa = case.character("rosa")
    # Condition is trust > 0.6: exactly 0.6 must not reveal.
    d = policy.decide(rosa, fresh(case, "rosa", trust=0.6), ask("argument"), [])
    assert "heard_study_argument" not in ids(d.reveal)
    d = policy.decide(rosa, fresh(case, "rosa", trust=0.61), ask("argument"), [])
    assert "heard_study_argument" in ids(d.reveal)


def test_all_of_requires_every_part(case: Case) -> None:
    hale = case.character("dr_hale")
    # embezzlement = torn_letter shown AND fear >= 0.6
    state = fresh(case, "dr_hale", fear=0.9)
    assert "embezzlement" not in ids(policy.decide(hale, state, ask("money"), []).reveal)
    state = fresh(case, "dr_hale", fear=0.3)
    state.record_evidence("torn_letter")
    assert "embezzlement" not in ids(policy.decide(hale, state, ask("money"), []).reveal)
    state.fear = 0.6
    assert "embezzlement" in ids(policy.decide(hale, state, ask("money"), []).reveal)


def test_chained_reveal_needs_previous_reveal(case: Case) -> None:
    rosa = case.character("rosa")
    state = fresh(case, "rosa", trust=0.75)
    d = policy.decide(rosa, state, ask("brandy"), [])
    assert "saw_brandy_served" not in ids(d.reveal)  # heard_study_argument not revealed yet
    commit(state, policy.decide(rosa, state, ask("argument"), []))
    d = policy.decide(rosa, state, ask("brandy"), [])
    assert "saw_brandy_served" in ids(d.reveal)


# --- rule 2: reveal as soon as the player can reach it ---------------------------------


def test_reveal_when_condition_met_and_asked(case: Case) -> None:
    rosa = case.character("rosa")
    # "hale" matches only the study argument (saw_brandy_served is chained behind it).
    d = policy.decide(rosa, fresh(case, "rosa", trust=0.7), ask("hale"), [])
    assert d.action is NPCAction.REVEAL
    assert ids(d.reveal) == {"heard_study_argument"}
    assert d.reasons["heard_study_argument"] == "asked about it"


def test_condition_met_but_off_topic_stays_hidden(case: Case) -> None:
    rosa = case.character("rosa")
    d = policy.decide(rosa, fresh(case, "rosa", trust=0.7), ask("victim"), [])
    assert "heard_study_argument" not in ids(d.reveal)
    assert "heard_study_argument" in ids(d.withheld)


def test_evidence_triggers_reveal_regardless_of_topic(case: Case) -> None:
    rosa = case.character("rosa")
    state = fresh(case, "rosa")
    state.record_evidence("torn_letter")
    d = policy.decide(rosa, state, ask(), ["torn_letter"])
    assert ids(d.reveal) == {"heard_study_argument"}
    assert d.reasons["heard_study_argument"] == "evidence presented"


def test_open_question_reveals_pending_secret(case: Case) -> None:
    thomas = case.character("thomas")
    state = fresh(case, "thomas", trust=0.7)
    d = policy.decide(thomas, state, ask(open_q=True), [])
    assert ids(d.reveal) == {"was_at_pub"}


def test_open_question_does_not_reveal_unmet_items(case: Case) -> None:
    thomas = case.character("thomas")
    d = policy.decide(thomas, fresh(case, "thomas"), ask(open_q=True), [])
    assert d.reveal == []


def test_reveals_are_capped_and_rest_come_next_turn(case: Case) -> None:
    rosa = case.character("rosa")
    state = fresh(case, "rosa", trust=0.9)
    commit(state, policy.decide(rosa, state, ask("hale"), []))  # unlocks the chain
    # brandy, margaret and the volunteered body item: three pending reveals now.
    topics = ("brandy", "margaret", "body")
    d1 = policy.decide(rosa, state, ask(*topics), [])
    assert len(d1.reveal) == MAX_REVEALS_PER_TURN
    commit(state, d1)
    d2 = policy.decide(rosa, state, ask(*topics), [])
    assert d2.reveal, "remaining reveals must still come out on the next turn"
    commit(state, d2)
    assert {"saw_brandy_served", "heard_margaret_argument", "found_body"} <= state.revealed_item_ids


def test_evidence_reveals_take_priority_over_topic_reveals(case: Case) -> None:
    rosa = case.character("rosa")
    state = fresh(case, "rosa", trust=0.9)
    commit(state, policy.decide(rosa, state, ask("argument"), []))
    state = fresh(case, "rosa", trust=0.55)
    state.record_evidence("torn_letter")
    d = policy.decide(rosa, state, ask("margaret", "body"), ["torn_letter"])
    assert d.reveal[0].id == "heard_study_argument"


# --- lies, deflection, volunteered -----------------------------------------------------


def test_secret_with_cover_story_is_lied_about(case: Case) -> None:
    thomas = case.character("thomas")
    d = policy.decide(thomas, fresh(case, "thomas"), ask("alibi"), [])
    assert d.action is NPCAction.LIE
    assert ids(d.lie) == {"was_at_pub"}
    assert "was_at_pub" in ids(d.withheld)


def test_guarded_item_without_cover_story_is_deflected(case: Case) -> None:
    rosa = case.character("rosa")
    d = policy.decide(rosa, fresh(case, "rosa"), ask("tray"), [])
    assert ids(d.deflect) == {"saw_brandy_served"}
    assert d.action is NPCAction.DEFLECT


def test_high_suspicion_turns_deflection_suspicious(case: Case) -> None:
    rosa = case.character("rosa")
    d = policy.decide(rosa, fresh(case, "rosa", suspicion=0.7), ask("tray"), [])
    assert d.action is NPCAction.SUSPICIOUS


def test_volunteered_items_are_shareable_from_the_start(case: Case) -> None:
    margaret = case.character("lady_margaret")
    d = policy.decide(margaret, fresh(case, "lady_margaret"), ask(), [])
    assert "hale_manages_trust" in ids(d.shareable)
    assert "wanted_separation" in ids(d.withheld)


def test_revealed_items_stay_shareable_and_are_not_lied_about(case: Case) -> None:
    thomas = case.character("thomas")
    state = fresh(case, "thomas")
    state.record_evidence("pub_receipt")
    commit(state, policy.decide(thomas, state, ask(), ["pub_receipt"]))
    state.trust = 0.0
    d = policy.decide(thomas, state, ask("alibi"), [])
    assert d.lie == []
    assert "was_at_pub" in ids(d.shareable)


# --- rule 3: shutdowns block reveals, but always end -----------------------------------


def test_shutdown_blocks_reveals_and_recovers(case: Case) -> None:
    thomas = case.character("thomas")
    state = fresh(case, "thomas", suspicion=0.85, trust=0.7)
    rng = random.Random(0)
    upd = apply_turn(state, thomas, ask(tactics={Tactic.ACCUSATION: 1.0}), [], rng)
    assert upd.shutdown_started and state.shut_down

    refused = 0
    for _ in range(SHUTDOWN_TURNS + 1):
        if state.shut_down:
            d = policy.decide(thomas, state, ask("alibi", open_q=True), [])
            assert d.action is NPCAction.REFUSE and d.reveal == []
            refused += 1
        apply_turn(state, thomas, ask(tactics={Tactic.EMPATHY: 1.0}), [], rng)
    assert refused == SHUTDOWN_TURNS
    assert not state.shut_down and state.suspicion <= 0.6
    state.trust = 0.7
    assert ids(policy.decide(thomas, state, ask("alibi"), []).reveal) == {"was_at_pub"}


# --- strategy patches ------------------------------------------------------------------


def test_threshold_patch_delays_reveal(case: Case) -> None:
    rosa = case.character("rosa")
    patch = StrategyPatch(
        id="p", description="harder", source=PatchSource.DIFFICULTY, level=2, threshold_shift=0.2
    )
    state = NPCState.initial(case.id, rosa, patches=[patch])
    state.trust = 0.7
    assert policy.decide(rosa, state, ask("hale"), []).reveal == []
    state.trust = 0.81
    assert ids(policy.decide(rosa, state, ask("hale"), []).reveal) == {"heard_study_argument"}
    # Evidence still works: patches never remove an evidence path.
    state = NPCState.initial(case.id, rosa, patches=[patch])
    state.record_evidence("torn_letter")
    assert policy.decide(rosa, state, ask(), ["torn_letter"]).reveal


# --- dynamics --------------------------------------------------------------------------


def test_evidence_claim_without_evidence_counts_as_bluff(case: Case) -> None:
    hale = case.character("dr_hale")
    state = fresh(case, "dr_hale")
    upd = apply_turn(state, hale, ask(tactics={Tactic.EVIDENCE: 0.9}), [], random.Random(1))
    assert {t.tactic for t in upd.applied} == {Tactic.BLUFF}
    assert state.evidence_seen == set()


def test_presented_evidence_is_recorded(case: Case) -> None:
    hale = case.character("dr_hale")
    state = fresh(case, "dr_hale")
    upd = apply_turn(state, hale, ask(), ["torn_letter"], random.Random(1))
    assert state.evidence_seen == {"torn_letter"}
    assert Tactic.EVIDENCE in {t.tactic for t in upd.applied}
    assert upd.delta.fear > 0


def test_bluff_detection_uses_patch_probability(case: Case) -> None:
    hale = case.character("dr_hale")
    patch = StrategyPatch(
        id="p", description="", source=PatchSource.RL_POLICY, level=1, bluff_detection=1.0
    )
    state = NPCState.initial(case.id, hale, patches=[patch])
    upd = apply_turn(state, hale, ask(tactics={Tactic.BLUFF: 1.0}), [], random.Random(0))
    assert upd.bluff_detected and state.bluffs_detected == 1
    assert upd.delta.trust < 0


def test_contradiction_only_lands_after_a_lie(case: Case) -> None:
    thomas = case.character("thomas")
    weak = fresh(case, "thomas")
    u1 = apply_turn(weak, thomas, ask(tactics={Tactic.CONTRADICTION: 1.0}), [], random.Random(0))
    strong = fresh(case, "thomas")
    strong.lied_item_ids.add("was_at_pub")
    u2 = apply_turn(strong, thomas, ask(tactics={Tactic.CONTRADICTION: 1.0}), [], random.Random(0))
    assert u1.contradiction_valid is False and u2.contradiction_valid is True
    assert u2.delta.fear > u1.delta.fear
    assert strong.contradictions_caught == 1


def test_repeating_a_tactic_has_diminishing_returns(case: Case) -> None:
    rosa = case.character("rosa")
    state = fresh(case, "rosa")
    gains = []
    for _ in range(3):
        before = state.trust
        apply_turn(state, rosa, ask(tactics={Tactic.EMPATHY: 1.0}), [], random.Random(0))
        gains.append(state.trust - before)
    assert gains[0] > gains[1] > gains[2] > 0


# --- fuzzed invariants -----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_policy_invariants_hold_for_random_states(case: Case, seed: int) -> None:
    rng = random.Random(seed)
    clue_ids = [c.id for c in case.clues]
    for _ in range(200):
        character = rng.choice(case.characters)
        state = NPCState.initial(case.id, character)
        state.apply_delta(
            StateDelta(
                trust=rng.uniform(-1, 1), fear=rng.uniform(-1, 1), suspicion=rng.uniform(-1, 1)
            )
        )
        state.evidence_seen = set(rng.sample(clue_ids, rng.randint(0, 3)))
        items = list(character.items())
        for item in rng.sample(items, rng.randint(0, len(items))):
            if item.reveal_condition.is_met(state):
                state.record_reveal(item, "fuzz")
        state.shutdown_turns_left = rng.choice([0, 0, 0, 1])
        topics = {t for i in items for t in i.topics}
        cls = ask(
            *rng.sample(sorted(topics), min(len(topics), rng.randint(0, 3))),
            open_q=rng.random() < 0.2,
        )
        shown = rng.sample(sorted(state.evidence_seen), min(1, len(state.evidence_seen)))

        d = policy.decide(character, state, cls, shown)

        for item in d.reveal:
            assert item.reveal_condition.is_met(state), f"{item.id} revealed before its condition"
            assert item.id not in state.revealed_item_ids
        assert len(d.reveal) <= MAX_REVEALS_PER_TURN
        assert ids(d.shareable).isdisjoint(ids(d.withheld))
        assert ids(d.shareable) | ids(d.withheld) == ids(items)
        assert ids(d.lie).isdisjoint(ids(d.shareable))
        if state.shut_down:
            assert d.action is NPCAction.REFUSE and not d.reveal


def test_no_cover_story_that_contradicts_this_turns_reveal(case: Case) -> None:
    """Regression: Rosa was told to reveal the study argument AND say 'I didn't hear
    anything' about Lady Margaret's argument in the same reply."""
    rosa = case.character("rosa")
    state = fresh(case, "rosa")
    state.record_evidence("torn_letter")
    d = policy.decide(rosa, state, ask("argument"), ["torn_letter"])
    assert ids(d.reveal) == {"heard_study_argument"}
    assert d.lie == []
    assert "heard_margaret_argument" in ids(d.deflect)
    assert "heard_margaret_argument" in ids(d.withheld)
