"""What the browser is allowed to see. Nothing here carries the solution of a case, except
``Solution``, which is sent only once the game is over."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class View(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CaseCard(View):
    """A case in the menu."""

    id: str
    title: str
    synopsis: str
    place: str
    era: str
    suspects: int
    people: int
    language: str = Field(description='Language the case is written and played in: "en", "es".')
    origin: Literal["generated", "written by hand"]
    played: bool
    created_at: datetime


class ClueView(View):
    id: str
    name: str
    description: str
    kind: str
    # Where the player got it; the page words it in its own language.
    found_in: str | None = Field(default=None, description="Name of the place searched.")
    told_by: str | None = Field(default=None, description="Name of the person who told it.")


class TurnView(View):
    index: int
    player: str
    presented: list[str] = Field(default_factory=list, description="Names of clues shown.")
    reply: str
    emotion: str
    new_clues: list[str] = Field(default_factory=list, description="Names of clues gained.")
    new_leads: list[str] = Field(
        default_factory=list, description="Places this reply gave a reason to search."
    )
    flagged: bool = False


class PersonView(View):
    id: str
    name: str
    age: int | None
    occupation: str | None
    role: str
    relationship: str
    description: str
    emotion: str
    trust: float
    fear: float
    suspicion: float
    silent: bool = Field(description="Refusing to talk for the moment.")
    turns: list[TurnView]


class PlaceView(View):
    id: str
    name: str
    searched: bool
    lead: bool = Field(description="Someone pointed here and it has not been searched since.")


class VictimView(View):
    name: str
    age: int | None
    occupation: str | None
    description: str
    cause_of_death: str
    found_at: str
    found_time: datetime


class Solution(View):
    killer_id: str
    killer: str
    motive: str
    means: str
    opportunity: str
    summary: str


class ResultView(View):
    points: int
    rank: str
    correct_killer: bool
    accused: str
    motive: str
    method: str
    evidence_cited: list[str]
    evidence_required: list[str]
    solution: Solution
    next_case: Literal["harder", "easier"] | None = Field(
        default=None, description="What the result changes for the next generated case."
    )


class GameView(View):
    id: str
    case_id: str
    title: str
    language: str
    synopsis: str
    place: str
    era: str
    setting: str
    victim: VictimView
    people: list[PersonView]
    places: list[PlaceView]
    evidence: list[ClueView]
    result: ResultView | None = None


class NewGame(View):
    case_id: str


class SearchIn(View):
    place: str


class SearchOut(View):
    found: list[ClueView]
    game: GameView


class TalkIn(View):
    person: str
    text: str = Field(max_length=2000)
    show: list[str] = Field(default_factory=list, description="Ids of clues shown.")


class AccuseIn(View):
    person: str
    motive: str = Field(default="", max_length=2000)
    method: str = Field(default="", max_length=2000)
    evidence: list[str] = Field(default_factory=list)


class FlagIn(View):
    person: str
    turn: int
    note: str = Field(default="", max_length=2000)


Language = Literal["en", "es"]


class NewGeneration(View):
    theme: str | None = Field(default=None, max_length=200)
    language: Language = "en"


class GenerationView(View):
    state: Literal["running", "done", "failed"]
    stage: str = Field(description='What is being written now: "clues".')
    attempt: int
    attempts: int
    seconds: float
    language: str = "en"
    case_id: str | None = None
    title: str | None = None
    message: str | None = None
