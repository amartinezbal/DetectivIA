"""Background jobs (arq on Redis).

Run with:  uv run arq detectivia_workers.main.WorkerSettings
"""

from __future__ import annotations

import os
import random
from typing import Any, ClassVar

from arq.connections import RedisSettings
from pydantic import ValidationError

from detectivia_core.llm import close_all
from detectivia_core.models import Case

from .casegen import CaseGenerator, CaseSpec, DifficultyLearner, Paths, save


async def check_case(ctx: dict[str, Any], case_json: str) -> list[dict[str, str]]:
    """Deterministic consistency/solvability check of any case JSON (hand-written or
    generated). ``generate_case`` runs the full pipeline."""
    try:
        case = Case.model_validate_json(case_json)
    except ValidationError as exc:
        # Includes every integrity/solvability error found by detectivia_core.models.validation.
        return [{"severity": "error", "code": "invalid_case", "message": str(exc)}]
    return [{"severity": "warning", "code": "lint", "message": w} for w in case.lint()]


async def generate_case(ctx: dict[str, Any], spec_json: str | None = None) -> dict[str, Any]:
    """Generate, check and store one case (see ``casegen/README.md``). Without a spec, the
    case is generated at the difficulty learned from play so far. Returns the report."""
    paths = Paths.default()
    if spec_json:
        spec = CaseSpec.model_validate_json(spec_json)
    else:
        seed = random.randrange(10**6)
        knobs = DifficultyLearner.load(paths.learner).propose(random.Random(seed))
        spec = CaseSpec(knobs=knobs, seed=seed, avoid_titles=paths.titles())
    result = await CaseGenerator.from_settings().generate(spec)
    save(result, paths)
    return result.report.model_dump(mode="json")


async def shutdown(ctx: dict[str, Any]) -> None:
    await close_all()


class WorkerSettings:
    functions: ClassVar[list[Any]] = [check_case, generate_case]
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(
        os.environ.get("DETECTIVIA_REDIS_URL", "redis://localhost:6379/0")
    )
