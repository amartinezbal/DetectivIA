"""Background jobs (arq on Redis).

Run with:  uv run arq detectivia_workers.main.WorkerSettings
"""

from __future__ import annotations

import os
from typing import Any, ClassVar

from arq.connections import RedisSettings
from pydantic import ValidationError

from detectivia_core.llm import close_all
from detectivia_core.models import Case


async def check_case(ctx: dict[str, Any], case_json: str) -> list[dict[str, str]]:
    """Deterministic consistency/solvability check. First stage of the case pipeline:
    generator LLM -> check_case -> checker LLM -> publish."""
    try:
        case = Case.model_validate_json(case_json)
    except ValidationError as exc:
        # Includes every integrity/solvability error found by detectivia_core.models.validation.
        return [{"severity": "error", "code": "invalid_case", "message": str(exc)}]
    return [{"severity": "warning", "code": "lint", "message": w} for w in case.lint()]


async def shutdown(ctx: dict[str, Any]) -> None:
    await close_all()


class WorkerSettings:
    functions: ClassVar[list[Any]] = [check_case]
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(
        os.environ.get("DETECTIVIA_REDIS_URL", "redis://localhost:6379/0")
    )
