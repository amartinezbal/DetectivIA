"""Writing a new case in the background, one at a time (the GPU holds one model)."""

from __future__ import annotations

import asyncio
import logging
import random
import time

from detectivia_core.llm import LLMError
from detectivia_workers.casegen.difficulty import DifficultyLearner
from detectivia_workers.casegen.draft import CaseSpec
from detectivia_workers.casegen.pipeline import CaseGenerator, Paths, save

from .views import GenerationView

logger = logging.getLogger(__name__)

ATTEMPTS = 3


class Busy(Exception):
    """A case is already being written."""


class Generation:
    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self._task: asyncio.Task[None] | None = None
        self._view: GenerationView | None = None
        self._started = 0.0

    def view(self) -> GenerationView | None:
        if self._view and self._view.state == "running":
            self._view.seconds = round(time.monotonic() - self._started, 1)
        return self._view

    def start(self, theme: str | None, language: str = "en") -> GenerationView:
        if self._task and not self._task.done():
            raise Busy("a case is already being written")
        self._started = time.monotonic()
        self._view = GenerationView(
            state="running",
            stage="starting",
            attempt=1,
            attempts=ATTEMPTS,
            seconds=0.0,
            language=language,
        )
        self._task = asyncio.create_task(self._run(theme, language))
        return self._view

    def _stage(self, message: str) -> None:
        if self._view:
            self._view.stage = message

    async def _run(self, theme: str | None, language: str) -> None:
        view = self._view
        assert view
        try:
            generator = CaseGenerator.from_settings(on_progress=self._stage)
            await generator.ensure_ready()
            learner = DifficultyLearner.load(self.paths.learner)
            rng = random.Random()
            knobs = learner.propose(rng)
            seed = rng.randrange(10**6)
            reason = "no acceptable case"
            for attempt in range(ATTEMPTS):
                view.attempt, view.stage = attempt + 1, "starting"
                spec = CaseSpec(
                    knobs=knobs,
                    seed=seed + attempt,
                    theme=theme or None,
                    language=language,
                    avoid_titles=self.paths.titles(),
                )
                result = await generator.generate(spec)
                save(result, self.paths)
                if result.accepted and result.case:
                    view.case_id, view.title = result.case.id, result.case.title
                    view.state = "done"
                    return
                problems = result.report.errors or [f.problem for f in result.report.findings]
                reason = problems[0] if problems else reason
            view.state = "failed"
            view.message = f"No acceptable case after {ATTEMPTS} attempts. Last problem: {reason}"
        except LLMError as exc:
            view.state, view.message = "failed", str(exc)
        except Exception as exc:  # shown to the player rather than lost in the task
            logger.exception("case generation failed")
            view.state, view.message = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            view.seconds = round(time.monotonic() - self._started, 1)
