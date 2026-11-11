"""DetectivIA game API."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from detectivia_core.llm import close_all, get_settings
from detectivia_core.models import Case

CASES_DIR = Path(os.environ.get("DETECTIVIA_CASES_DIR", "data/cases"))


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    await close_all()


app = FastAPI(title="DetectivIA", version="0.1.0", lifespan=lifespan)


class CaseSummary(BaseModel):
    """Public view of a case — never includes the truth."""

    id: str
    title: str
    synopsis: str
    difficulty: int


@app.get("/health")
async def health() -> dict[str, str]:
    llm = get_settings().llm
    return {"status": "ok", "llm_provider": llm.provider, "llm_model": llm.model}


@app.get("/cases")
async def list_cases() -> list[CaseSummary]:
    cases = [Case.from_json_file(p) for p in sorted(CASES_DIR.glob("*.json"))]
    return [
        CaseSummary(id=c.id, title=c.title, synopsis=c.synopsis, difficulty=c.difficulty)
        for c in cases
    ]
