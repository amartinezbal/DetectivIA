"""Shared primitives for all DetectivIA domain models."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Stable, human-readable IDs ("maid_rosa", "clue-torn-letter"). Case JSON is LLM-generated,
# so a strict format catches hallucinated references early and keeps IDs safe in URLs/keys.
Identifier = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z0-9][a-z0-9_\-]*$", min_length=1, max_length=64),
]

# A value in [0, 1] — used for trust/fear/suspicion and Big Five traits.
UnitFloat = Annotated[float, Field(ge=0.0, le=1.0)]

# A signed change in [-1, 1] — used for state deltas.
SignedUnitFloat = Annotated[float, Field(ge=-1.0, le=1.0)]

# Multiplier applied to a tactic's effect: 0 = immune, 1 = neutral, 3 = extremely susceptible.
Multiplier = Annotated[float, Field(ge=0.0, le=3.0)]


class DomainModel(BaseModel):
    """Base for every domain model.

    ``extra="forbid"`` rejects unknown keys so a generator LLM that invents fields fails
    validation loudly instead of having its output silently dropped.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=False,
    )


class Emotion(StrEnum):
    """Displayed emotional state; drives portrait expression and TTS style."""

    NEUTRAL = "neutral"
    CALM = "calm"
    NERVOUS = "nervous"
    DEFENSIVE = "defensive"
    ANGRY = "angry"
    AFRAID = "afraid"
    SAD = "sad"
    RELIEVED = "relieved"
    SMUG = "smug"
