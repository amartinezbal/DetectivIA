"""The case pipeline: blueprint -> LLM stages -> assemble -> checks -> repair -> store.

spec (difficulty knobs, seed, theme)
  -> blueprint            code decides the structure (always valid and solvable)
  -> schedule             code decides where everyone is at each moment (after the premise)
  -> stages               generator LLM writes the fiction, slot by slot
  -> assemble             strict ``Case`` validation (integrity + solvability)
  -> lint + playtest      code: generator rules; a bot plays it through the real engine
  -> checker LLM          narrative review; findings are sent back to the stage that
                          wrote the text, for a limited number of rounds and of minutes;
                          after a repair only the texts that changed are reviewed again
  -> accepted | rejected  with a report either way
"""

from __future__ import annotations

import logging
import os
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from detectivia_core.llm import (
    PROFILE_CASE_CHECKER,
    PROFILE_CASE_GENERATOR,
    LLMError,
    LLMProvider,
    get_llm,
)
from detectivia_core.models import Case

from . import stages
from .blueprint import ItemRole, build_blueprint
from .checker import Finding, LLMChecker, Review, lint, text_findings
from .difficulty import DifficultyParams, resolve
from .draft import CaseSpec, CastMember, Draft, assemble, item_ids, slug
from .playtest import playtest
from .schedule import build_schedule
from .stages import ModelUse, StageError, Stats

logger = logging.getLogger(__name__)

Status = Literal["accepted", "rejected", "failed"]
Progress = Callable[[str], None]


class GenerationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str | None = None
    status: Status
    spec: CaseSpec
    params: DifficultyParams
    par_turns: int = 0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list, description="Still open at the end.")
    repairs: list[str] = Field(default_factory=list)
    failed_checks: list[str] = Field(default_factory=list)
    stage_log: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    llm_retries: int = 0
    output_tokens: int = 0
    models: dict[str, ModelUse] = Field(
        default_factory=dict, description="Per model: calls, speed, loads (swaps) and load time."
    )
    seconds: float = 0.0
    seconds_writing: float = Field(default=0.0, description="Until the first review starts.")
    reviews: int = Field(default=0, description="Rounds of the checker LLM.")
    review_calls: int = Field(default=0, description="Checks put to the checker LLM.")
    accepted_first_review: bool = Field(
        default=False, description="Passed the checker with nothing sent back."
    )
    generator_model: str = ""
    checker_model: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


@dataclass
class GenerationResult:
    case: Case | None
    report: GenerationReport

    @property
    def accepted(self) -> bool:
        return self.report.status == "accepted"


@dataclass(frozen=True)
class Paths:
    """Where generated material lives, under the data directory."""

    root: Path

    @classmethod
    def default(cls) -> Paths:
        return cls(Path(os.environ.get("DETECTIVIA_DATA_DIR", "data")))

    @property
    def cases(self) -> Path:
        return self.root / "cases" / "generated"

    @property
    def reports(self) -> Path:
        return self.root / "casegen" / "reports"

    @property
    def rejected(self) -> Path:
        return self.root / "casegen" / "rejected"

    @property
    def learner(self) -> Path:
        return self.root / "casegen" / "difficulty_state.json"

    def report(self, case_id: str) -> GenerationReport | None:
        path = self.reports / f"{case_id}.json"
        if not path.exists():
            return None
        return GenerationReport.model_validate_json(path.read_text("utf-8"))

    def titles(self) -> list[str]:
        if not self.cases.exists():
            return []
        return [Case.from_json_file(p).title for p in sorted(self.cases.glob("*.json"))]


def save(result: GenerationResult, paths: Paths) -> Path | None:
    """Accepted cases go to the playable folder; rejected ones are kept for inspection."""
    report = result.report
    name = report.case_id or f"failed_{report.spec.seed}"
    paths.reports.mkdir(parents=True, exist_ok=True)
    (paths.reports / f"{name}.json").write_text(report.model_dump_json(indent=2), "utf-8")
    if result.case is None:
        return None
    folder = paths.cases if result.accepted else paths.rejected
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(result.case.model_dump_json(indent=2), "utf-8")
    return path


class CaseGenerator:
    def __init__(
        self,
        generator: LLMProvider,
        checker: LLMProvider | None,
        *,
        max_repair_rounds: int = 2,
        max_seconds: float = 600.0,
        on_progress: Progress | None = None,
    ) -> None:
        self.generator = generator
        self.checker = LLMChecker(checker) if checker else None
        self.max_repair_rounds = max_repair_rounds
        # No repair round starts after this long: a case that is still wrong by then is
        # cheaper to drop than to keep rewriting.
        self.max_seconds = max_seconds
        self._started = 0.0
        self._progress = on_progress or (lambda _msg: None)

    @classmethod
    def from_settings(cls, *, check: bool = True, **kwargs: object) -> CaseGenerator:
        """Writer and checker from the ``case_generator`` and ``case_checker`` profiles.
        A model reviewing its own text shares its blind spots, so a different checker is
        preferred; the hosted setup uses one model for both on purpose (Qwen3.8-27B with
        thinking, technical report §11), which is allowed with a warning. The Z3 checks
        (``logic.py``) do not depend on either model."""
        writer = get_llm(PROFILE_CASE_GENERATOR)
        checker = get_llm(PROFILE_CASE_CHECKER) if check else None
        if checker and checker.model == writer.model:
            logger.warning(
                "the case writer and the case checker are both %r: it reviews its own text",
                writer.model,
            )
        return cls(writer, checker, **kwargs)  # type: ignore[arg-type]

    async def ensure_ready(self) -> None:
        """Fail before any work if a model is missing (the error names the pull command)."""
        await self.generator.ensure_ready()
        if self.checker:
            await self.checker.llm.ensure_ready()

    async def generate(self, spec: CaseSpec) -> GenerationResult:
        started = time.monotonic()
        stats = Stats()
        params = resolve(spec.knobs, spec.max_suspects)
        report = GenerationReport(
            status="failed",
            spec=spec,
            params=params,
            generator_model=self.generator.model,
            checker_model=self.checker.llm.model if self.checker else "",
        )
        case: Case | None = None
        self._started = started
        try:
            case = await self._run(spec, params, stats, report)
        except StageError as exc:
            report.errors.append(str(exc))
        finally:
            # Leave the GPU to the writer's model, which also voices the characters.
            await self._use(self.generator)
        report.case_id = case.id if case else None
        report.stage_log = stats.log
        report.llm_calls, report.llm_retries = stats.calls, stats.retries
        report.output_tokens = stats.output_tokens
        report.models = stats.models
        report.seconds = round(time.monotonic() - started, 1)
        return GenerationResult(case, report)

    async def _use(self, llm: LLMProvider) -> None:
        """Give the GPU to this model: unload the other one first. Two models that do not
        fit together are otherwise both kept, the second mostly on the CPU."""
        other = self.checker.llm if self.checker and llm is self.generator else self.generator
        if other is not llm and other.model != llm.model:
            try:
                await other.unload()
            except LLMError as exc:
                logger.warning("could not unload %s: %s", other.model, exc)

    async def _run(
        self, spec: CaseSpec, params: DifficultyParams, stats: Stats, report: GenerationReport
    ) -> Case:
        rng = random.Random(spec.seed)
        await self._use(self.generator)
        blueprint = build_blueprint(params, rng)
        draft = Draft(spec, blueprint)
        llm = self.generator

        self._progress("premise")
        await stages.premise(llm, draft, stats, rng)
        assert draft.premise
        try:
            draft.schedule = build_schedule(
                blueprint, draft.locations, slug(draft.premise.found_at), draft.found_time, rng
            )
        except ValueError as exc:
            raise StageError(f"schedule: {exc}") from exc
        self._progress("cast")
        await stages.cast(llm, draft, stats)
        self._progress("truth")
        await stages.truth(llm, draft, stats)
        self._progress("timeline")
        await stages.timeline(llm, draft, stats)
        self._progress("clues")
        await stages.clues(llm, draft, stats)
        # Each character's knowledge reads only what is written above and their own row of
        # the schedule, so all of them are written at once.
        self._progress("knowledge")
        await stages.together(
            *(stages.knowledge(llm, draft, c, stats) for c in blueprint.characters)
        )

        case = await self._build(draft, spec, report)
        if report.errors:
            report.status = "rejected"
            return case

        report.seconds_writing = round(time.monotonic() - self._started, 1)
        review = Review()
        previous: tuple[Case, Review] | None = None
        if self.checker:
            for round_no in range(self.max_repair_rounds + 1):
                self._progress(f"review {round_no + 1}")
                await self._use(self.checker.llm)
                review = await self.checker.review(case, stats, previous=previous)
                report.reviews += 1
                report.review_calls += review.calls
                # Nothing to repair: passed, or a check went unanswered (already retried).
                if not review.major or round_no == self.max_repair_rounds:
                    break
                spent = time.monotonic() - self._started
                if spent > self.max_seconds:
                    report.errors.append(
                        f"time limit: still wrong after {spent:.0f}s (limit {self.max_seconds:.0f}s)"
                    )
                    break
                previous = (case, review)
                await self._use(self.generator)
                await self._repair(draft, review.major, stats, report)
                case = await self._build(draft, spec, report)
                if report.errors:
                    break
            report.accepted_first_review = review.passed and report.reviews == 1
        report.findings = [*text_findings(case), *review.findings]
        report.failed_checks = review.failed_checks
        accepted = not report.errors and review.passed
        report.status = "accepted" if accepted else "rejected"
        return case

    async def _build(self, draft: Draft, spec: CaseSpec, report: GenerationReport) -> Case:
        try:
            case = assemble(draft)
        except (ValidationError, ValueError, KeyError) as exc:
            raise StageError(f"assembly: {exc}") from exc
        report.errors, report.warnings = lint(case, spec.max_suspects)
        result = await playtest(case, seed=spec.seed)
        report.par_turns = result.turns
        if not result.solved:
            report.errors.append(f"the playtest bot could not obtain: {result.missing_clues}")
        return case

    async def _repair(
        self,
        draft: Draft,
        findings: list[Finding],
        stats: Stats,
        report: GenerationReport,
    ) -> None:
        """Send each finding back to the stage that wrote the text."""
        bp, llm = draft.blueprint, self.generator
        char_slot = {cid: slot for slot, cid in draft.char_ids.items()}
        clue_slot = {cid: slot for slot, cid in draft.clue_ids.items()}
        item_slot = {iid: slot for slot, iid in item_ids(draft).items()}

        timeline_notes: list[str] = []
        clue_notes: list[str] = []
        character_notes: dict[str, list[str]] = {}
        rewrites: list[Finding] = []
        for f in findings:
            kind, _, ref = f.target.partition(":")
            said = f' (it says: "{f.quote}")' if f.quote else ""
            if kind == "event":
                timeline_notes.append(f"{f.problem}{said}")
            elif kind == "clue" and ref in clue_slot:
                clue_notes.append(f"{clue_slot[ref]}: {f.problem}{said}")
            elif kind in ("item", "alibi"):
                cid, _, iid = ref.partition("/")
                if cid in char_slot:
                    where = item_slot.get(iid, "alibi_claimed")
                    character_notes.setdefault(char_slot[cid], []).append(
                        f"{where}: {f.problem}{said}"
                    )
                    # Testimony repeats its clue's text: fix the mistake at the source.
                    clue = next((i.clue for i in bp.items if i.slot == where and i.clue), None)
                    if clue and clue != "c_confession":
                        clue_notes.append(f"{clue}: {f.problem}")
            elif kind in ("synopsis", "public"):
                rewrites.append(f)

        async def attempt(label: str, action: Callable[[], Awaitable[None]]) -> None:
            self._progress(f"repair {label}")
            try:
                await action()
                report.repairs.append(label)
            except StageError as exc:
                report.repairs.append(f"{label} (failed: {exc})")

        for f in rewrites:
            kind, _, ref = f.target.partition(":")
            assert draft.premise
            if kind == "synopsis":

                async def fix_synopsis(f: Finding = f) -> None:
                    assert draft.premise
                    draft.premise.synopsis = await stages.rewrite(
                        llm, draft, stats, draft.premise.synopsis, f.problem
                    )

                await attempt("synopsis", fix_synopsis)
            elif ref in char_slot:
                member = draft.cast[char_slot[ref]]

                async def fix_public(f: Finding = f, member: CastMember = member) -> None:
                    member.public_description = await stages.rewrite(
                        llm, draft, stats, member.public_description, f.problem
                    )

                await attempt(f"public description of {member.name}", fix_public)

        if timeline_notes:
            await attempt("timeline", partial(stages.timeline, llm, draft, stats, timeline_notes))
        if clue_notes:
            await attempt("clues", partial(stages.clues, llm, draft, stats, clue_notes))
            # Testimony repeats its clue's text, so whoever holds one is rewritten too.
            for item in bp.items:
                if item.role in (ItemRole.TESTIMONY, ItemRole.HANDOVER):
                    character_notes.setdefault(item.owner, [])
        # After the timeline and clues: characters' knowledge is written from them. Each
        # attempt catches its own StageError, so one failed rewrite does not stop the rest.
        await stages.together(
            *(
                attempt(
                    f"knowledge of {draft.name(slot)}",
                    partial(stages.knowledge, llm, draft, bp.character(slot), stats, notes or None),
                )
                for slot, notes in character_notes.items()
            )
        )
