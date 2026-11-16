"""The case: ground truth, timeline, clues, red herrings and cast.

A case JSON is the single input that defines a mystery. It will be produced by a generator
LLM and reviewed by a checker LLM, so this model does as much *deterministic* checking as
possible first (see :mod:`detectivia_core.models.validation`): any case that loads is
referentially consistent and provably solvable under optimistic play.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .character import Character, CharacterRole
from .common import DomainModel, Identifier

CASE_SCHEMA_VERSION: Literal["1.0"] = "1.0"


class TruthAspect(StrEnum):
    """What a clue helps establish. An accusation needs motive, means and opportunity."""

    MOTIVE = "motive"
    MEANS = "means"
    OPPORTUNITY = "opportunity"
    IDENTITY = "identity"  # directly ties the killer to the act
    ALIBI_BREAK = "alibi_break"  # disproves a claimed alibi


class Setting(DomainModel):
    place: str
    era: str = Field(description="e.g. '1920s England', 'present day'.")
    description: str
    locations: list[str] = Field(
        default_factory=list, description="Searchable places; clue locations must be in this list."
    )


class Victim(DomainModel):
    name: str
    age: int | None = Field(default=None, ge=0, le=130)
    occupation: str | None = None
    description: str
    cause_of_death: str
    found_at: str
    found_time: datetime


class Truth(DomainModel):
    """What actually happened. Never shown to the player or to NPC prompts verbatim."""

    killer_id: Identifier
    accomplice_ids: list[Identifier] = Field(default_factory=list)
    motive: str
    means: str
    opportunity: str
    summary: str = Field(description="Full narrative of the crime, for the checker LLM.")


class TimelineEvent(DomainModel):
    id: Identifier
    time: datetime
    location: str
    description: str
    participant_ids: list[Identifier] = Field(default_factory=list)
    involves_victim: bool = False
    witness_ids: list[Identifier] = Field(default_factory=list)
    is_public_knowledge: bool = False


class ClueKind(StrEnum):
    PHYSICAL = "physical"
    DOCUMENTARY = "documentary"
    FORENSIC = "forensic"
    TESTIMONIAL = "testimonial"
    DIGITAL = "digital"


class Clue(DomainModel):
    id: Identifier
    name: str
    description: str
    kind: ClueKind
    # Where it can be found by searching. None = only obtainable from a character.
    location: str | None = None
    unlocked_by: list[Identifier] = Field(
        default_factory=list,
        description="Knowledge item ids. If set, searching the location finds this clue only "
        "after a character has revealed one of them (a lead: 'look behind the casks'). "
        "They must be guarded or secret items: what is volunteered is not recorded. "
        "Empty: any search of the location finds it.",
    )
    implicates: list[Identifier] = Field(default_factory=list)
    exonerates: list[Identifier] = Field(default_factory=list)
    establishes: list[TruthAspect] = Field(default_factory=list)
    related_event_ids: list[Identifier] = Field(default_factory=list)
    is_critical: bool = False


class RedHerring(DomainModel):
    """A false lead. Must be resolvable: at least one clue debunks it."""

    id: Identifier
    description: str
    implicates: list[Identifier] = Field(min_length=1)
    misleading_clue_ids: list[Identifier] = Field(default_factory=list)
    debunked_by: list[Identifier] = Field(min_length=1, description="Clue ids that disprove it.")
    explanation: str = Field(description="The innocent truth behind the false lead.")


class SolutionCriteria(DomainModel):
    """What the player must present when accusing to win the level."""

    required_clue_ids: list[Identifier] = Field(min_length=1)
    must_establish: list[TruthAspect] = Field(
        default_factory=lambda: [TruthAspect.MOTIVE, TruthAspect.MEANS, TruthAspect.OPPORTUNITY]
    )


class Case(DomainModel):
    schema_version: Literal["1.0"] = CASE_SCHEMA_VERSION
    id: Identifier
    title: str
    synopsis: str = Field(description="Public briefing shown to the player at the start.")
    difficulty: int = Field(ge=1, le=10)
    setting: Setting
    victim: Victim
    truth: Truth
    timeline: list[TimelineEvent] = Field(min_length=1)
    clues: list[Clue] = Field(min_length=1)
    red_herrings: list[RedHerring] = Field(default_factory=list)
    characters: list[Character] = Field(min_length=2)
    solution: SolutionCriteria

    # --- lookups --------------------------------------------------------------------

    def character(self, character_id: str) -> Character:
        for c in self.characters:
            if c.id == character_id:
                return c
        raise KeyError(character_id)

    def clue(self, clue_id: str) -> Clue:
        for c in self.clues:
            if c.id == clue_id:
                return c
        raise KeyError(clue_id)

    @property
    def killer(self) -> Character:
        return self.character(self.truth.killer_id)

    @property
    def suspects(self) -> list[Character]:
        return [c for c in self.characters if c.role is CharacterRole.SUSPECT]

    # --- validation -----------------------------------------------------------------

    @model_validator(mode="after")
    def _validate_integrity(self) -> Case:
        from .validation import Severity, validate_case

        self.timeline.sort(key=lambda e: e.time)
        errors = [i for i in validate_case(self) if i.severity is Severity.ERROR]
        if errors:
            raise ValueError(
                "inconsistent case:\n" + "\n".join(f"  - [{i.code}] {i.message}" for i in errors)
            )
        return self

    def lint(self) -> list[str]:
        """Non-fatal warnings worth showing to the checker LLM / a designer."""
        from .validation import Severity, validate_case

        return [
            f"[{i.code}] {i.message}" for i in validate_case(self) if i.severity is Severity.WARNING
        ]

    # --- IO -------------------------------------------------------------------------

    @classmethod
    def from_json_file(cls, path: str | Path) -> Case:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
