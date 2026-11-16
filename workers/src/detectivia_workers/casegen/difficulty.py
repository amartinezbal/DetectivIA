"""Difficulty knobs for generated cases, and the learner that tunes them from play.

Every knob is a number in [0, 1] where higher means harder. ``resolve`` turns the knobs
into the concrete structure of a case (how many suspects, how strict the reveal
thresholds are...). The number of suspects is the only knob with a hard cap
(``MAX_SUSPECTS``); everything else is learned.

``DifficultyLearner`` adjusts the knobs after each playthrough so the player's
performance settles around a target (challenging, but winnable):

1. It keeps a small linear model of *this* player: ``performance ~ bias - weights . knobs``.
   Each case is generated with a little random noise on the knobs, which is what lets the
   model tell apart the knobs that actually trouble the player from those that don't.
2. After a playthrough it moves the knobs up (player did better than the target) or down
   (worse), and moves most the knobs the model says matter most.

It is deliberately tiny (eight numbers, a handful of plays to adapt). Its state is one
JSON file, so the backend can keep one per player later.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_SUSPECTS = 5
MIN_SUSPECTS = 2
MAX_RED_HERRINGS = 3

KNOB_NAMES: tuple[str, ...] = (
    "suspects",
    "red_herrings",
    "testimony",
    "gates",
    "chains",
    "evidence_gating",
    "guardedness",
    "leads",
)
MAX_HIDDEN_CLUES = 3


class Knobs(BaseModel):
    """Normalised difficulty knobs; 0 = easiest, 1 = hardest."""

    model_config = ConfigDict(extra="forbid")

    suspects: float = Field(default=0.25, ge=0, le=1, description="2 to MAX_SUSPECTS suspects.")
    red_herrings: float = Field(default=0.25, ge=0, le=1, description="0 to 3 false leads.")
    testimony: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description="How many of the three key clues must be coaxed out of a character "
        "instead of being found by searching.",
    )
    gates: float = Field(
        default=0.25, ge=0, le=1, description="How high the trust/fear thresholds are."
    )
    chains: float = Field(
        default=0.25, ge=0, le=1, description="How many reveals depend on earlier reveals."
    )
    evidence_gating: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description="Whether evidence is an alternative to rapport (easy) or needed on top "
        "of it (hard).",
    )
    guardedness: float = Field(
        default=0.25, ge=0, le=1, description="How wary characters start and how little they bend."
    )

    leads: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description="How many of the clues found by searching stay hidden until a character "
        "tells the detective where to look.",
    )

    def vector(self) -> list[float]:
        return [float(getattr(self, name)) for name in KNOB_NAMES]

    @classmethod
    def from_vector(cls, values: list[float]) -> Knobs:
        return cls(**{n: _clamp01(v) for n, v in zip(KNOB_NAMES, values, strict=True)})

    def mean(self) -> float:
        v = self.vector()
        return sum(v) / len(v)


EvidenceMode = Literal["either", "mixed", "both"]


class DifficultyParams(BaseModel):
    """Concrete structure derived from the knobs. This is what the blueprint consumes."""

    model_config = ConfigDict(extra="forbid")

    suspects: int = Field(ge=MIN_SUSPECTS, le=MAX_SUSPECTS)
    witnesses: int = Field(ge=1, le=2)
    red_herrings: int = Field(ge=0, le=MAX_RED_HERRINGS)
    testimonial_required: int = Field(ge=0, le=3)
    gate: float = Field(ge=0.3, le=0.85, description="Base threshold for guarded reveals.")
    chain_depth: int = Field(ge=0, le=2)
    evidence_mode: EvidenceMode
    guardedness: float = Field(ge=0, le=1)
    hidden_clues: int = Field(
        default=0, ge=0, le=MAX_HIDDEN_CLUES, description="Clues that need a lead; at most."
    )
    level: int = Field(ge=1, le=10, description="Written to Case.difficulty.")


def _steps(value: float, top: int) -> int:
    """Map [0, 1] onto 0..top (round half up; Python's round() is banker's rounding)."""
    return min(top, int(value * top + 0.5))


def resolve(knobs: Knobs, max_suspects: int = MAX_SUSPECTS) -> DifficultyParams:
    max_suspects = max(MIN_SUSPECTS, min(MAX_SUSPECTS, max_suspects))
    suspects = MIN_SUSPECTS + _steps(knobs.suspects, max_suspects - MIN_SUSPECTS)
    testimonial = _steps(knobs.testimony, 3)
    mode: EvidenceMode = (
        "either"
        if knobs.evidence_gating < 1 / 3
        else "mixed"
        if knobs.evidence_gating < 2 / 3
        else "both"
    )
    return DifficultyParams(
        suspects=suspects,
        witnesses=2 if testimonial >= 2 else 1,
        red_herrings=min(_steps(knobs.red_herrings, MAX_RED_HERRINGS), suspects - 1),
        testimonial_required=testimonial,
        gate=round(0.45 + 0.4 * knobs.gates, 2),
        chain_depth=_steps(knobs.chains, 2),
        evidence_mode=mode,
        guardedness=knobs.guardedness,
        hidden_clues=_steps(knobs.leads, MAX_HIDDEN_CLUES),
        level=1 + _steps(knobs.mean(), 9),
    )


# --- learning from play -------------------------------------------------------------------


class PlayOutcome(BaseModel):
    """What the learner needs to know about one finished playthrough."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    solved: bool
    points: int = Field(ge=0, le=100)
    turns: int = Field(ge=0, description="Interrogation turns the player used.")
    par_turns: int = Field(default=0, ge=0, description="Turns the playtest bot needed.")

    def performance(self) -> float:
        """0 = lost, 1 = perfect and quick. Score counts for 75%, pace for 25%.

        Pace is full marks up to twice the bot's turn count, then decays. A wrong
        accusation is 0 whatever the pace.
        """
        if not self.solved:
            return 0.0
        pace = 1.0
        if self.par_turns and self.turns:
            pace = min(1.0, 2 * self.par_turns / self.turns)
        return round(0.75 * self.points / 100 + 0.25 * pace, 3)


class PlayRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    knobs: Knobs
    performance: float


class LearnerState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    knobs: Knobs = Field(default_factory=Knobs)
    # Estimated drop in performance per unit of each knob, for this player.
    weights: dict[str, float] = Field(default_factory=lambda: dict.fromkeys(KNOB_NAMES, 0.15))
    bias: float = 0.9
    history: list[PlayRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _every_knob_has_a_weight(self) -> LearnerState:
        """A state saved before a knob existed gets that knob's starting weight."""
        for name in KNOB_NAMES:
            self.weights.setdefault(name, 0.15)
        return self


class DifficultyLearner:
    def __init__(
        self,
        state: LearnerState | None = None,
        *,
        target: float = 0.7,
        step: float = 0.4,
        model_rate: float = 0.5,
        exploration: float = 0.1,
    ) -> None:
        self.state = state or LearnerState()
        self.target = target
        self.step = step
        self.model_rate = model_rate
        self.exploration = exploration

    # --- persistence ---

    @classmethod
    def load(cls, path: Path) -> DifficultyLearner:
        if path.exists():
            return cls(LearnerState.model_validate_json(path.read_text("utf-8")))
        return cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.state.model_dump_json(indent=2), encoding="utf-8")

    # --- use ---

    def propose(self, rng: random.Random) -> Knobs:
        """Knobs for the next case: the current estimate plus a little exploration."""
        return Knobs.from_vector(
            [v + rng.gauss(0.0, self.exploration) for v in self.state.knobs.vector()]
        )

    def predict(self, knobs: Knobs) -> float:
        w = self.state.weights
        return self.state.bias - sum(
            w[n] * x for n, x in zip(KNOB_NAMES, knobs.vector(), strict=True)
        )

    def update(self, case_id: str, used: Knobs, performance: float) -> Knobs:
        """Learn from one playthrough of a case generated with ``used``. Returns the new knobs."""
        s = self.state
        x = used.vector()

        # 1. Player model: normalised least-mean-squares step on (bias, weights).
        error = performance - self.predict(used)
        gain = self.model_rate * error / (1.0 + sum(v * v for v in x))
        s.bias = max(0.0, min(1.5, s.bias + gain))
        for name, value in zip(KNOB_NAMES, x, strict=True):
            # Knobs are built so that higher is never easier, hence the floor at 0.
            s.weights[name] = max(0.0, min(1.5, s.weights[name] - gain * value))

        # 2. Difficulty: move toward the target, mostly along the knobs that matter.
        total = sum(s.weights.values())
        share = (
            {n: s.weights[n] / total for n in KNOB_NAMES}
            if total > 1e-9
            else dict.fromkeys(KNOB_NAMES, 1 / len(KNOB_NAMES))
        )
        push = self.step * (performance - self.target) * len(KNOB_NAMES)
        s.knobs = Knobs.from_vector(
            [v + push * share[n] for n, v in zip(KNOB_NAMES, s.knobs.vector(), strict=True)]
        )
        s.history.append(PlayRecord(case_id=case_id, knobs=used, performance=performance))
        return s.knobs


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
