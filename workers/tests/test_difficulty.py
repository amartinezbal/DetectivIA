"""The difficulty learner: performance signal, direction of updates, convergence."""

import random
from pathlib import Path

from detectivia_workers.casegen import DifficultyLearner, Knobs, PlayOutcome
from detectivia_workers.casegen.difficulty import KNOB_NAMES


def outcome(**kwargs) -> PlayOutcome:
    return PlayOutcome(case_id="c", **{"solved": True, "points": 100, "turns": 10, **kwargs})


def test_performance_signal() -> None:
    assert outcome(solved=False, points=0).performance() == 0.0
    assert outcome(par_turns=10).performance() == 1.0
    assert outcome(points=60, par_turns=10).performance() == 0.7
    # Twice the bot's turns is still full pace; four times is half.
    assert outcome(turns=20, par_turns=10).performance() == 1.0
    assert outcome(turns=40, par_turns=10).performance() == 0.875


def test_winning_easily_raises_difficulty_and_losing_lowers_it() -> None:
    up, down = DifficultyLearner(), DifficultyLearner()
    start = Knobs()
    up.update("a", start, 1.0)
    down.update("a", start, 0.0)
    assert all(v > 0.25 for v in up.state.knobs.vector())
    assert all(v < 0.25 for v in down.state.knobs.vector())
    # Hitting the target exactly leaves the difficulty where it is.
    steady = DifficultyLearner()
    steady.update("a", start, steady.target)
    assert steady.state.knobs == start


def test_knobs_stay_in_range() -> None:
    learner = DifficultyLearner()
    for _ in range(50):
        learner.update("a", learner.state.knobs, 1.0)
    assert all(0.0 <= v <= 1.0 for v in learner.state.knobs.vector())
    for _ in range(80):
        learner.update("a", learner.state.knobs, 0.0)
    assert all(0.0 <= v <= 1.0 for v in learner.state.knobs.vector())


def simulate(player, plays: int = 60, seed: int = 0) -> tuple[DifficultyLearner, list[float]]:
    rng = random.Random(seed)
    learner = DifficultyLearner()
    scores = []
    for n in range(plays):
        knobs = learner.propose(rng)
        score = max(0.0, min(1.0, player(knobs) + rng.gauss(0, 0.05)))
        learner.update(f"case{n}", knobs, score)
        scores.append(score)
    return learner, scores


def test_converges_to_the_target_for_a_simulated_player() -> None:
    # This player is only troubled by high thresholds and by red herrings.
    def player(k: Knobs) -> float:
        return 1.0 - 0.5 * k.gates - 0.3 * k.red_herrings

    learner, scores = simulate(player)
    late = scores[-20:]
    assert abs(sum(late) / len(late) - learner.target) < 0.1
    # It started too easy, so the knobs that trouble this player went up.
    assert learner.state.knobs.gates > 0.3 and learner.state.knobs.red_herrings > 0.3


def test_learns_which_knobs_matter() -> None:
    def player(k: Knobs) -> float:
        return 1.0 - 0.8 * k.gates

    learner, _ = simulate(player, plays=150)
    weights = learner.state.weights
    assert weights["gates"] == max(weights.values())
    others = [weights[n] for n in KNOB_NAMES if n != "gates"]
    assert weights["gates"] > 1.5 * (sum(others) / len(others))


def test_state_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    learner = DifficultyLearner()
    learner.update("a", Knobs(), 0.9)
    learner.save(path)
    loaded = DifficultyLearner.load(path)
    assert loaded.state == learner.state
    assert DifficultyLearner.load(tmp_path / "missing.json").state.history == []
