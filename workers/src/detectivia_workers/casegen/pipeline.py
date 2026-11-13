"""The case pipeline: blueprint -> LLM stages -> assemble -> checks -> repair -> store.

spec (difficulty knobs, seed, theme)
  -> blueprint            code decides the structure (always valid and solvable)
  -> stages               generator LLM writes the fiction, slot by slot
  -> assemble             strict ``Case`` validation (integrity + solvability)
  -> lint + playtest      code: generator rules; a bot plays it through the real engine
  -> checker LLM          narrative review; findings are sent back to the stage that
                          wrote the text, for a limited number of rounds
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

from detectivia_core.llm import PROFILE_CASE_CHECKER, PROFILE_CASE_GENERATOR, LLMProvider, get_llm
from detectivia_core.models import Case

from . import stages
from .blueprint import ItemRole, build_blueprint
from .checker import Finding, LLMChecker, Review, lint
from .difficulty import DifficultyParams, resolve
from .draft import CaseSpec, CastMember, Draft, assemble, item_ids
from .playtest import playtest
from .stages import StageError, Stats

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
    seconds: float = 0.0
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
        on_progress: Progress | None = None,
    ) -> None:
        self.generator = generator
        self.checker = LLMChecker(checker) if checker else None
        self.max_repair_rounds = max_repair_rounds
        self._progress = on_progress or (lambda _msg: None)

    @classmethod
    def from_settings(cls, *, check: bool = True, **kwargs: object) -> CaseGenerator:
        return cls(
            get_llm(PROFILE_CASE_GENERATOR),
            get_llm(PROFILE_CASE_CHECKER) if check else None,
            **kwargs,  # type: ignore[arg-type]
        )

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
        try:
            case = await self._run(spec, params, stats, report)
        except StageError as exc:
            report.errors.append(str(exc))
        report.case_id = case.id if case else None
        report.stage_log = stats.log
        report.llm_calls, report.llm_retries = stats.calls, stats.retries
        report.output_tokens = stats.output_tokens
        report.seconds = round(time.monotonic() - started, 1)
        return GenerationResult(case, report)

    async def _run(
        self, spec: CaseSpec, params: DifficultyParams, stats: Stats, report: GenerationReport
    ) -> Case:
        rng = random.Random(spec.seed)
        blueprint = build_blueprint(params, rng)
        draft = Draft(spec, blueprint)
        llm = self.generator

        self._progress("premise")
        await stages.premise(llm, draft, stats, rng)
        self._progress("cast")
        await stages.cast(llm, draft, stats)
        self._progress("truth")
        await stages.truth(llm, draft, stats)
        self._progress("timeline")
        await stages.timeline(llm, draft, stats)
        self._progress("clues")
        await stages.clues(llm, draft, stats)
        for c in blueprint.characters:
            self._progress(f"knowledge of {draft.name(c.slot)}")
            await stages.knowledge(llm, draft, c, stats)

        case = await self._build(draft, spec, report)
        if report.errors:
            report.status = "rejected"
            return case

        review = Review()
        if self.checker:
            for round_no in range(self.max_repair_rounds + 1):
                self._progress(f"review {round_no + 1}")
                review = await self.checker.review(case, stats)
                if not review.major or round_no == self.max_repair_rounds:
                    break
                await self._repair(draft, review.major, stats, report)
                case = await self._build(draft, spec, report)
                if report.errors:
                    break
        report.findings = review.findings
        report.failed_checks = review.failed_checks
        report.status = "rejected" if report.errors or review.major else "accepted"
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
        for slot, notes in character_notes.items():
            c = bp.character(slot)
            await attempt(
                f"knowledge of {draft.name(slot)}",
                partial(stages.knowledge, llm, draft, c, stats, notes or None),
            )
