"""The games being played, kept in memory, and the list of cases there are to play.

One process, one player at a time per game. Every game is also written to
``data/play/<game id>.json`` after each move, with what the engine decided on every turn,
so a conversation that went wrong can be read afterwards."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from detectivia_core.engine import Accusation, AccusationScore, GameSession
from detectivia_core.models import Case, CharacterRole, Clue
from detectivia_workers.casegen.cli import known_cases
from detectivia_workers.casegen.difficulty import DifficultyLearner, PlayOutcome
from detectivia_workers.casegen.pipeline import Paths

from .views import (
    CaseCard,
    ClueView,
    GameView,
    PersonView,
    PlaceView,
    ResultView,
    Solution,
    TurnView,
    VictimView,
)

SessionFactory = Callable[[Case], GameSession]


class NotFound(Exception):
    """No such case or game."""


def place_name(location: str) -> str:
    return location.replace("_", " ")


def language_of(case: Case) -> str:
    """The language a case is written in, which is the one its characters speak."""
    return case.characters[0].voice.language.split("-")[0].lower()


def played_ids(paths: Paths) -> set[str]:
    done = {h.case_id for h in DifficultyLearner.load(paths.learner).state.history}
    folder = paths.root / "play"
    if folder.exists():
        for path in folder.glob("*.json"):
            try:
                record = json.loads(path.read_text("utf-8"))
            except (OSError, ValueError):
                continue
            if record.get("result"):
                done.add(record.get("case_id", ""))
    return done


def case_cards(paths: Paths) -> list[CaseCard]:
    done = played_ids(paths)
    cards = []
    for path in known_cases(paths):
        case = Case.from_json_file(path)
        cards.append(
            CaseCard(
                id=case.id,
                title=case.title,
                synopsis=case.synopsis,
                place=case.setting.place,
                era=case.setting.era,
                suspects=sum(c.role is CharacterRole.SUSPECT for c in case.characters),
                people=len(case.characters),
                language=language_of(case),
                origin="generated" if path.parent == paths.cases else "written by hand",
                played=case.id in done,
                created_at=datetime.fromtimestamp(path.stat().st_mtime, UTC),
            )
        )
    return cards


def find_case(paths: Paths, case_id: str) -> Case:
    for path in known_cases(paths):
        if path.stem == case_id:
            return Case.from_json_file(path)
    for path in known_cases(paths):
        case = Case.from_json_file(path)
        if case.id == case_id:
            return case
    raise NotFound(f"no case {case_id!r}")


@dataclass
class Game:
    id: str
    session: GameSession
    started: datetime
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Where each clue came from: ("found", place name) or ("told", person's name).
    sources: dict[str, tuple[str, str]] = field(default_factory=dict)
    # (person, turn) -> names of the clues that turn gave.
    gained: dict[tuple[str, int], list[str]] = field(default_factory=dict)
    # (person, turn) -> places that turn gave a reason to search.
    pointed: dict[tuple[str, int], list[str]] = field(default_factory=dict)
    flags: dict[tuple[str, int], str] = field(default_factory=dict)
    accused: str = ""
    next_case: Literal["harder", "easier"] | None = None

    @property
    def case(self) -> Case:
        return self.session.case

    # --- moves --------------------------------------------------------------------------

    def search(self, place: str) -> list[Clue]:
        found = self.session.search(place)
        for clue in found:
            self.sources[clue.id] = ("found", place_name(place))
        return found

    async def talk(self, person: str, text: str, show: list[str]) -> None:
        async with self.lock:
            result = await self.session.talk(person, text, show)
        name = self.case.character(person).name
        for clue in result.new_clues:
            self.sources[clue.id] = ("told", name)
        self.gained[(person, result.turn.turn_index)] = [c.name for c in result.new_clues]
        self.pointed[(person, result.turn.turn_index)] = [
            place_name(loc) for loc in result.new_leads
        ]

    async def accuse(self, accusation: Accusation, paths: Paths) -> AccusationScore:
        async with self.lock:
            score = await self.session.accuse(accusation)
        self.accused = self.case.character(accusation.suspect_id).name
        self.next_case = _learn(self, score, paths)
        return score

    # --- what the player sees -----------------------------------------------------------

    def clue_view(self, clue: Clue) -> ClueView:
        how, name = self.sources.get(clue.id, ("", ""))
        return ClueView(
            id=clue.id,
            name=clue.name,
            description=clue.description,
            kind=clue.kind.value,
            found_in=name if how == "found" else None,
            told_by=name if how == "told" else None,
        )

    def view(self) -> GameView:
        case, s = self.case, self.session
        names = {c.id: c.name for c in case.clues}
        leads = set(s.leads())
        people = []
        for c in case.characters:
            state = s.states[c.id]
            people.append(
                PersonView(
                    id=c.id,
                    name=c.name,
                    age=c.age,
                    occupation=c.occupation,
                    role=c.role.value,
                    relationship=c.relationship_to_victim,
                    description=c.public_description,
                    emotion=state.emotion.value,
                    trust=round(state.trust, 2),
                    fear=round(state.fear, 2),
                    suspicion=round(state.suspicion, 2),
                    silent=state.shutdown_turns_left > 0,
                    turns=[
                        TurnView(
                            index=t.turn_index,
                            player=t.player.text,
                            presented=[names.get(i, i) for i in t.player.presented_clue_ids],
                            reply=t.npc_reply,
                            emotion=t.npc_emotion.value,
                            new_clues=self.gained.get((c.id, t.turn_index), []),
                            new_leads=self.pointed.get((c.id, t.turn_index), []),
                            flagged=(c.id, t.turn_index) in self.flags,
                        )
                        for t in s.history[c.id]
                    ],
                )
            )
        v = case.victim
        return GameView(
            id=self.id,
            case_id=case.id,
            title=case.title,
            language=language_of(case),
            synopsis=case.synopsis,
            place=case.setting.place,
            era=case.setting.era,
            setting=case.setting.description,
            victim=VictimView(
                name=v.name,
                age=v.age,
                occupation=v.occupation,
                description=v.description,
                cause_of_death=v.cause_of_death,
                found_at=place_name(v.found_at),
                found_time=v.found_time,
            ),
            people=people,
            places=[
                PlaceView(
                    id=loc, name=place_name(loc), searched=loc in s.searched, lead=loc in leads
                )
                for loc in s.locations
            ],
            evidence=[self.clue_view(c) for c in s.inventory.values()],
            result=self._result(),
        )

    def _result(self) -> ResultView | None:
        score = self.session.result
        if score is None:
            return None
        case, t = self.case, self.case.truth
        names = {c.id: c.name for c in case.clues}
        return ResultView(
            points=score.points,
            rank=score.rank,
            correct_killer=score.correct_killer,
            accused=self.accused,
            motive=score.motive.value,
            method=score.method.value,
            evidence_cited=[names.get(i, i) for i in score.evidence_cited],
            evidence_required=[names.get(i, i) for i in score.evidence_required],
            solution=Solution(
                killer_id=t.killer_id,
                killer=case.killer.name,
                motive=t.motive,
                means=t.means,
                opportunity=t.opportunity,
                summary=t.summary,
            ),
            next_case=self.next_case,
        )

    # --- the record on disk ---------------------------------------------------------------

    def record(self) -> dict[str, object]:
        """Everything about the game, including what the engine decided: for reading a
        conversation afterwards, never sent to the browser."""
        s = self.session
        result = self._result()
        return {
            "game_id": self.id,
            "case_id": self.case.id,
            "title": self.case.title,
            "started": self.started.isoformat(),
            "saved": datetime.now(UTC).isoformat(),
            "searched": sorted(s.searched),
            "evidence": {i: " ".join(self.sources.get(i, ("", ""))) for i in s.inventory},
            "conversations": {
                person: [t.model_dump(mode="json") for t in turns]
                for person, turns in s.history.items()
                if turns
            },
            "flags": [
                {"person": person, "turn": turn, "note": note}
                for (person, turn), note in self.flags.items()
            ],
            "result": result.model_dump(mode="json") if result else None,
        }

    def save(self, paths: Paths) -> None:
        folder = paths.root / "play"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.started:%Y%m%d_%H%M%S}_{self.id}.json"
        path.write_text(json.dumps(self.record(), indent=2, ensure_ascii=False), "utf-8")


def _learn(game: Game, score: AccusationScore, paths: Paths) -> Literal["harder", "easier"] | None:
    """A finished generated case tells the difficulty learner how the player did, as the
    terminal game does."""
    report = paths.report(game.case.id)
    if report is None:
        return None
    outcome = PlayOutcome(
        case_id=game.case.id,
        solved=score.solved,
        points=score.points,
        turns=sum(len(turns) for turns in game.session.history.values()),
        par_turns=report.par_turns,
    )
    learner = DifficultyLearner.load(paths.learner)
    performance = outcome.performance()
    learner.update(game.case.id, report.spec.knobs, performance)
    learner.save(paths.learner)
    return "harder" if performance > learner.target else "easier"


class Games:
    def __init__(self, paths: Paths, factory: SessionFactory | None = None) -> None:
        self.paths = paths
        self.factory: SessionFactory = factory or GameSession.from_settings
        self._games: dict[str, Game] = {}

    def start(self, case_id: str) -> Game:
        case = find_case(self.paths, case_id)
        game = Game(uuid.uuid4().hex[:12], self.factory(case), datetime.now(UTC))
        self._games[game.id] = game
        game.save(self.paths)
        return game

    def get(self, game_id: str) -> Game:
        try:
            return self._games[game_id]
        except KeyError:
            raise NotFound(
                f"no game {game_id!r}; it may have ended when the server restarted"
            ) from None
