"""DetectivIA game API: the menu of cases, writing a new case, and playing one."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from detectivia_core.engine import Accusation, GameError
from detectivia_core.llm import LLMError, close_all, get_settings
from detectivia_workers.casegen.pipeline import Paths

from .games import Game, Games, NotFound, case_cards
from .generation import Busy, Generation
from .views import (
    AccuseIn,
    CaseCard,
    FlagIn,
    GameView,
    GenerationView,
    NewGame,
    NewGeneration,
    SearchIn,
    SearchOut,
    TalkIn,
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    await close_all()


def cors_origins(value: str | None = None) -> list[str]:
    """Web pages on other sites that may call the API, from ``DETECTIVIA_CORS_ORIGINS``
    (comma-separated, e.g. ``https://detectivia.pages.dev``). Empty locally: there the page
    reaches the API through the Vite proxy, on its own origin."""
    raw = os.environ.get("DETECTIVIA_CORS_ORIGINS", "") if value is None else value
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


app = FastAPI(title="DetectivIA", version="0.2.0", lifespan=lifespan)
if origins := cors_origins():
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

paths = Paths.default()
games = Games(paths)
generation = Generation(paths)


def _game(game_id: str) -> Game:
    try:
        return games.get(game_id)
    except NotFound as exc:
        raise HTTPException(404, str(exc)) from exc


def _llm_down(exc: LLMError) -> HTTPException:
    llm = get_settings().llm
    return HTTPException(
        503,
        f"The characters' model is not answering ({llm.provider}/{llm.model}): {exc}. "
        "Start it with ./infra/ollama/serve.sh",
    )


@app.get("/health")
async def health() -> dict[str, str]:
    llm = get_settings().llm
    return {"status": "ok", "llm_provider": llm.provider, "llm_model": llm.model}


# --- menu ---------------------------------------------------------------------------------


@app.get("/cases")
async def list_cases() -> list[CaseCard]:
    return case_cards(games.paths)


@app.get("/generation")
async def generation_status() -> GenerationView | None:
    return generation.view()


@app.post("/generation")
async def generate_case(body: NewGeneration) -> GenerationView:
    try:
        return generation.start(body.theme, body.language)
    except Busy as exc:
        raise HTTPException(409, str(exc)) from exc


# --- a game -------------------------------------------------------------------------------


@app.post("/games")
async def start_game(body: NewGame) -> GameView:
    try:
        return games.start(body.case_id).view()
    except NotFound as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/games/{game_id}")
async def get_game(game_id: str) -> GameView:
    return _game(game_id).view()


@app.post("/games/{game_id}/search")
async def search(game_id: str, body: SearchIn) -> SearchOut:
    game = _game(game_id)
    try:
        found = game.search(body.place)
    except GameError as exc:
        raise HTTPException(400, str(exc)) from exc
    game.save(games.paths)
    return SearchOut(found=[game.clue_view(c) for c in found], game=game.view())


@app.post("/games/{game_id}/talk")
async def talk(game_id: str, body: TalkIn) -> GameView:
    game = _game(game_id)
    try:
        await game.talk(body.person, body.text, body.show)
    except GameError as exc:
        raise HTTPException(400, str(exc)) from exc
    except LLMError as exc:
        raise _llm_down(exc) from exc
    game.save(games.paths)
    return game.view()


@app.post("/games/{game_id}/accuse")
async def accuse(game_id: str, body: AccuseIn) -> GameView:
    game = _game(game_id)
    accusation = Accusation(
        suspect_id=body.person,
        motive=body.motive,
        method=body.method,
        evidence_ids=body.evidence,
    )
    try:
        await game.accuse(accusation, games.paths)
    except GameError as exc:
        raise HTTPException(400, str(exc)) from exc
    except LLMError as exc:
        raise _llm_down(exc) from exc
    game.save(games.paths)
    return game.view()


@app.post("/games/{game_id}/flag")
async def flag(game_id: str, body: FlagIn) -> GameView:
    """The player marks a reply that made no sense; kept in the game's record."""
    game = _game(game_id)
    turns = game.session.history.get(body.person)
    if turns is None or not 0 <= body.turn < len(turns):
        raise HTTPException(400, "no such reply")
    key = (body.person, body.turn)
    if key in game.flags and not body.note:
        del game.flags[key]
    else:
        game.flags[key] = body.note
    game.save(games.paths)
    return game.view()
