"""The game over HTTP, with fake models: the menu, a whole game, and what the browser must
never be sent before the end."""

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from detectivia_backend import main
from detectivia_backend.games import Games
from detectivia_backend.generation import Generation
from detectivia_core.engine import GameSession
from detectivia_core.llm import LLMConfig
from detectivia_core.llm.providers.fake import FakeProvider
from detectivia_core.models import Case
from detectivia_workers.casegen.pipeline import Paths

REFERENCE = Path(__file__).resolve().parents[2] / "data" / "cases" / "ashcombe_manor.json"
NOTHING = json.dumps({"tactics": [], "topics": [], "referenced_clue_ids": []})


def fake(default: str) -> FakeProvider:
    return FakeProvider(LLMConfig(provider="fake", model="test"), default=default)


def session(case: Case) -> GameSession:
    return GameSession(
        case,
        classifier_llm=fake(NOTHING),
        npc_llm=fake("I have nothing to say about that."),
        judge_llm=None,
        seed=0,
    )


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    (tmp_path / "cases").mkdir()
    shutil.copy(REFERENCE, tmp_path / "cases" / REFERENCE.name)
    paths = Paths(tmp_path)
    monkeypatch.setattr(main, "games", Games(paths, session))
    monkeypatch.setattr(main, "generation", Generation(paths))
    return TestClient(main.app)


def test_the_menu_lists_cases_without_their_solution(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"
    cases = client.get("/cases").json()
    assert [c["id"] for c in cases] == ["ashcombe_manor"]
    card = cases[0]
    assert card["origin"] == "written by hand" and card["played"] is False
    assert card["language"] == "en"
    assert card["suspects"] >= 2 and card["people"] >= card["suspects"]
    assert "truth" not in card
    assert client.get("/generation").json() is None


def test_a_whole_game(client: TestClient, tmp_path) -> None:
    case = Case.from_json_file(REFERENCE)
    game = client.post("/games", json={"case_id": "ashcombe_manor"}).json()
    gid = game["id"]
    assert game["title"] == case.title and game["result"] is None
    assert [p["id"] for p in game["people"]] == [c.id for c in case.characters]
    # Nothing of the solution, and nothing the characters hide, reaches the browser.
    sent = json.dumps(game)
    assert case.truth.motive not in sent and case.truth.summary not in sent
    for c in case.characters:
        for secret in c.secrets:
            assert secret.content not in sent
    assert "killer" not in sent

    # Searching finds what is there, once.
    place = next(clue.location for clue in case.clues if clue.location)
    out = client.post(f"/games/{gid}/search", json={"place": place}).json()
    assert out["found"] and out["found"][0]["found_in"] == place.replace("_", " ")
    assert client.post(f"/games/{gid}/search", json={"place": place}).json()["found"] == []
    assert client.post(f"/games/{gid}/search", json={"place": "moon"}).status_code == 400
    held = out["found"][0]

    # Talking adds a turn to that person's conversation.
    person = case.characters[0].id
    body = {"person": person, "text": "Good evening.", "show": [held["id"]]}
    game = client.post(f"/games/{gid}/talk", json=body).json()
    turn = next(p for p in game["people"] if p["id"] == person)["turns"][0]
    assert turn["player"] == "Good evening." and turn["reply"]
    assert turn["presented"] == [held["name"]]
    body = {"person": person, "text": "And this?", "show": ["not_mine"]}
    assert client.post(f"/games/{gid}/talk", json=body).status_code == 400

    # A reply can be marked as making no sense.
    game = client.post(
        f"/games/{gid}/flag", json={"person": person, "turn": 0, "note": "odd"}
    ).json()
    assert next(p for p in game["people"] if p["id"] == person)["turns"][0]["flagged"]

    # The accusation ends the game and only then shows the solution.
    body = {"person": case.truth.killer_id, "motive": "", "method": "", "evidence": [held["id"]]}
    game = client.post(f"/games/{gid}/accuse", json=body).json()
    result = game["result"]
    assert result["correct_killer"] and result["points"] >= 50
    assert result["solution"]["killer"] == case.killer.name
    assert client.post(f"/games/{gid}/accuse", json=body).status_code == 400
    assert client.get(f"/games/{gid}").json()["result"]["points"] == result["points"]

    # The game is on disk with what the engine decided, and the menu marks it as played.
    record = json.loads(next((tmp_path / "play").glob("*.json")).read_text("utf-8"))
    assert record["conversations"][person][0]["npc_action"]
    assert record["flags"] == [{"person": person, "turn": 0, "note": "odd"}]
    assert client.get("/cases").json()[0]["played"] is True


def test_unknown_things_are_not_found(client: TestClient) -> None:
    assert client.post("/games", json={"case_id": "nope"}).status_code == 404
    assert client.get("/games/nope").status_code == 404


def test_a_lead_shows_on_the_place_it_points_to(tmp_path, monkeypatch) -> None:
    data = json.loads(REFERENCE.read_text("utf-8"))
    vial = next(c for c in data["clues"] if c["id"] == "arsenic_vial")
    vial["unlocked_by"] = ["heard_study_argument"]
    (tmp_path / "cases").mkdir()
    (tmp_path / "cases" / REFERENCE.name).write_text(json.dumps(data), "utf-8")

    def shown_the_letter(case: Case) -> GameSession:
        topics = json.dumps({"tactics": [], "topics": ["argument"], "referenced_clue_ids": []})
        return GameSession(
            case, classifier_llm=fake(topics), npc_llm=fake("Well..."), judge_llm=None, seed=0
        )

    paths = Paths(tmp_path)
    monkeypatch.setattr(main, "games", Games(paths, shown_the_letter))
    client = TestClient(main.app)
    gid = client.post("/games", json={"case_id": "ashcombe_manor"}).json()["id"]

    def place(game: dict) -> dict:
        return next(p for p in game["places"] if p["id"] == "conservatory")

    out = client.post(f"/games/{gid}/search", json={"place": "conservatory"}).json()
    assert out["found"] == [] and place(out["game"])["lead"] is False
    client.post(f"/games/{gid}/search", json={"place": "study"})
    body = {"person": "rosa", "text": "Explain this.", "show": ["torn_letter"]}
    game = client.post(f"/games/{gid}/talk", json=body).json()
    turn = next(p for p in game["people"] if p["id"] == "rosa")["turns"][0]
    assert turn["new_leads"] == ["conservatory"] and place(game)["lead"] is True
    out = client.post(f"/games/{gid}/search", json={"place": "conservatory"}).json()
    assert [c["id"] for c in out["found"]] == ["arsenic_vial"]
    assert place(out["game"])["lead"] is False


def test_cors_origins_come_from_a_comma_separated_list() -> None:
    assert main.cors_origins("") == []
    assert main.cors_origins(" https://a.pages.dev/ , https://b.example ,") == [
        "https://a.pages.dev",
        "https://b.example",
    ]
