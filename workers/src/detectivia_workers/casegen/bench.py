"""Benchmark of the generator: many single-attempt cases, and why the others were lost.

A change to a prompt or a stage is only an improvement if the acceptance rate over a batch
says so; a handful of runs cannot tell. ``detectivia-casegen bench`` generates ``n`` cases
with no retries, stores them apart from the playable ones and summarises the outcome.
The same ``--seed`` gives the same knobs, themes and seeds, so two versions of the
generator can be compared on the same work.
"""

from __future__ import annotations

import statistics
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from .pipeline import GenerationReport


def reason(report: GenerationReport) -> str:
    """Why a case was not accepted, as a short label that groups well."""
    if report.status == "accepted":
        return ""
    if report.status == "failed":
        # "knowledge:s1: still invalid after 3 attempts: ..." -> "stage knowledge"
        first = report.errors[0] if report.errors else "unknown"
        return f"stage {first.split(':', 1)[0].strip()}"
    if any(e.startswith("time limit") for e in report.errors):
        return "time limit"
    if report.errors:
        return "lint or playtest"
    checks = sorted({f.check.split(":", 1)[0] for f in report.findings if f.severity == "major"})
    if not checks and report.failed_checks:
        return "checker could not answer"
    return "checker: " + ", ".join(checks) if checks else "checker"


class BenchSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: int
    accepted: int
    rejected: int
    failed: int
    acceptance_rate: float
    reasons: dict[str, int] = Field(description="Cases lost, by cause.")
    accepted_first_review: int = Field(
        default=0, description="Accepted with nothing sent back by the checker."
    )
    mean_seconds: float
    mean_seconds_accepted: float
    median_seconds: float = 0.0
    p90_seconds: float = 0.0
    max_seconds: float = 0.0
    mean_seconds_writing: float = Field(default=0.0, description="Until the first review.")
    mean_reviews: float = 0.0
    mean_review_calls: float = Field(default=0.0, description="Checks put to the checker LLM.")
    mean_llm_calls: float
    mean_llm_retries: float
    mean_repairs: float
    generator_model: str = ""
    checker_model: str = ""
    mean_model_loads: float = Field(default=0.0, description="Model swaps per case.")
    mean_load_seconds: float = Field(default=0.0, description="Time per case spent loading.")
    tokens_per_second: dict[str, float] = Field(default_factory=dict)


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 1) if values else 0.0


def _speeds(reports: list[GenerationReport]) -> dict[str, float]:
    tokens: Counter[str] = Counter()
    seconds: Counter[str] = Counter()
    for r in reports:
        for model, use in r.models.items():
            tokens[model] += use.output_tokens
            seconds[model] += use.generate_seconds  # type: ignore[assignment]
    return {m: round(tokens[m] / seconds[m], 1) for m in tokens if seconds[m]}


def summarise(reports: list[GenerationReport]) -> BenchSummary:
    status = Counter(r.status for r in reports)
    accepted = [r for r in reports if r.status == "accepted"]
    seconds = sorted(r.seconds for r in reports)
    checked = [r for r in reports if r.reviews]
    return BenchSummary(
        accepted_first_review=sum(r.accepted_first_review for r in reports),
        median_seconds=round(statistics.median(seconds), 1) if seconds else 0.0,
        p90_seconds=seconds[min(len(seconds) - 1, round(0.9 * (len(seconds) - 1)))]
        if seconds
        else 0.0,
        max_seconds=seconds[-1] if seconds else 0.0,
        mean_seconds_writing=_mean([r.seconds_writing for r in checked]),
        mean_reviews=_mean([float(r.reviews) for r in checked]),
        mean_review_calls=_mean([float(r.review_calls) for r in checked]),
        cases=len(reports),
        accepted=status["accepted"],
        rejected=status["rejected"],
        failed=status["failed"],
        acceptance_rate=round(len(accepted) / len(reports), 3) if reports else 0.0,
        reasons=dict(Counter(reason(r) for r in reports if r.status != "accepted").most_common()),
        mean_seconds=_mean([r.seconds for r in reports]),
        mean_seconds_accepted=_mean([r.seconds for r in accepted]),
        mean_llm_calls=_mean([float(r.llm_calls) for r in reports]),
        mean_llm_retries=_mean([float(r.llm_retries) for r in reports]),
        mean_repairs=_mean([float(len(r.repairs)) for r in reports]),
        generator_model=reports[0].generator_model if reports else "",
        checker_model=reports[0].checker_model if reports else "",
        mean_model_loads=_mean([float(sum(m.loads for m in r.models.values())) for r in reports]),
        mean_load_seconds=_mean([sum(m.load_seconds for m in r.models.values()) for r in reports]),
        tokens_per_second=_speeds(reports),
    )
