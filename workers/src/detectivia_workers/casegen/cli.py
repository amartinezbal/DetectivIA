"""Generate cases and play them with difficulty that adapts to you.

    uv run detectivia-casegen generate            # one case at your current difficulty
    uv run detectivia-casegen generate -n 3 --theme "a 1950s ocean liner"
    uv run detectivia-casegen play                # next unplayed case (generates one if needed)
    uv run detectivia-casegen status              # the learned difficulty knobs
    uv run detectivia-casegen check data/cases/ashcombe_manor.json

Uses the ``case_generator`` and ``case_checker`` LLM profiles (local Ollama by default).
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
import time
from pathlib import Path

from detectivia_core.engine import GameSession
from detectivia_core.engine.cli import TerminalGame, _check_llm, bold, dim, green, red, yellow
from detectivia_core.llm import PROFILE_CASE_CHECKER, close_all, get_llm
from detectivia_core.models import Case

from .checker import LLMChecker, lint
from .difficulty import KNOB_NAMES, DifficultyLearner, Knobs, PlayOutcome, resolve
from .draft import CaseSpec
from .pipeline import CaseGenerator, GenerationResult, Paths, save
from .playtest import playtest
from .stages import Stats


def _knob_overrides(pairs: list[str], base: Knobs) -> Knobs:
    values = base.model_dump()
    for pair in pairs:
        name, _, value = pair.partition("=")
        if name not in KNOB_NAMES:
            raise SystemExit(f"unknown knob {name!r}; choose from {', '.join(KNOB_NAMES)}")
        values[name] = float(value)
    return Knobs.model_validate(values)


def _print_knobs(knobs: Knobs) -> None:
    params = resolve(knobs)
    for name in KNOB_NAMES:
        value = getattr(knobs, name)
        print(f"  {name:<16} {value:.2f}  {'#' * round(value * 20)}")
    print(
        dim(
            f"  -> level {params.level}: {params.suspects} suspects, {params.witnesses} witnesses, "
            f"{params.red_herrings} red herrings, {params.testimonial_required}/3 key clues from "
            f"testimony, thresholds ~{params.gate}, chain depth {params.chain_depth}, "
            f"evidence '{params.evidence_mode}'"
        )
    )


def _print_result(result: GenerationResult, path: Path | None) -> None:
    r = result.report
    colour = green if result.accepted else red
    title = result.case.title if result.case else "(no case)"
    print(
        colour(f"{r.status.upper()}: {title}") + dim(f"  [{r.seconds:.0f}s, {r.llm_calls} calls]")
    )
    if path:
        print(f"  saved to {path}")
    if result.case:
        print(dim(f"  level {r.params.level}, par {r.par_turns} turns, repairs: {len(r.repairs)}"))
    for e in r.errors:
        print(red(f"  error: {e}"))
    for f in r.findings:
        print(yellow(f"  {f.severity} [{f.target}] {f.problem}"))


async def _generate_one(
    generator: CaseGenerator, paths: Paths, knobs: Knobs, args: argparse.Namespace, seed: int
) -> GenerationResult:
    """Up to ``args.tries`` attempts (new seed each time) to get an accepted case."""
    result: GenerationResult | None = None
    for attempt in range(args.tries):
        spec = CaseSpec(
            knobs=knobs,
            seed=seed + attempt,
            theme=args.theme,
            language=args.language,
            avoid_titles=paths.titles(),
        )
        result = await generator.generate(spec)
        path = save(result, paths)
        print("\r" + " " * 60 + "\r", end="")
        _print_result(result, path)
        if result.accepted:
            break
    assert result
    return result


def _generator(args: argparse.Namespace) -> CaseGenerator:
    def progress(message: str) -> None:
        print("\r" + dim(f"  writing: {message:<50}"), end="", flush=True)

    return CaseGenerator.from_settings(check=not args.no_check, on_progress=progress)


async def _cmd_generate(args: argparse.Namespace) -> int:
    paths = Paths.default()
    learner = DifficultyLearner.load(paths.learner)
    rng = random.Random(args.seed)
    generator = _generator(args)
    accepted = 0
    for _ in range(args.count):
        knobs = _knob_overrides(args.knob, learner.propose(rng))
        print(bold("\nGenerating a case with:"))
        _print_knobs(knobs)
        result = await _generate_one(generator, paths, knobs, args, rng.randrange(10**6))
        accepted += result.accepted
    return 0 if accepted else 2


async def _cmd_play(args: argparse.Namespace) -> int:
    paths = Paths.default()
    learner = DifficultyLearner.load(paths.learner)
    played = {h.case_id for h in learner.state.history}

    path: Path | None = Path(args.case) if args.case else None
    if path is None and not args.new and paths.cases.exists():
        fresh = [p for p in paths.cases.glob("*.json") if p.stem not in played]
        path = max(fresh, key=lambda p: p.stat().st_mtime, default=None)
    if path is None:
        rng = random.Random(args.seed)
        knobs = learner.propose(rng)
        print(bold("No unplayed case; generating one at your level:"))
        _print_knobs(knobs)
        result = await _generate_one(_generator(args), paths, knobs, args, rng.randrange(10**6))
        if not result.accepted or not result.case:
            print(red("Could not generate an acceptable case; try again."))
            return 2
        path = paths.cases / f"{result.case.id}.json"

    case = Case.from_json_file(path)
    if not await _check_llm():
        return 1
    session = GameSession.from_settings(case)
    score = await TerminalGame(session, debug=args.debug).run()
    if score is None:
        print(dim("Left without accusing: nothing learned from this game."))
        return 0

    report = paths.report(case.id)
    if report is None:
        print(dim("Hand-written case: no difficulty knobs to learn from."))
        return 0
    outcome = PlayOutcome(
        case_id=case.id,
        solved=score.solved,
        points=score.points,
        turns=sum(len(turns) for turns in session.history.values()),
        par_turns=report.par_turns,
    )
    performance = outcome.performance()
    knobs = learner.update(case.id, report.spec.knobs, performance)
    learner.save(paths.learner)
    print(
        bold(f"\nPerformance {performance:.2f} (target {learner.target:.2f}).")
        + (
            " Next case will be harder:"
            if performance > learner.target
            else " Next case eases off:"
        )
    )
    _print_knobs(knobs)
    return 0


async def _cmd_status(args: argparse.Namespace) -> int:
    paths = Paths.default()
    learner = DifficultyLearner.load(paths.learner)
    print(bold("Current difficulty:"))
    _print_knobs(learner.state.knobs)
    print(bold("\nWhat seems to trouble you most (estimated effect on your score):"))
    for name, weight in sorted(learner.state.weights.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<16} {weight:.2f}")
    print(bold(f"\nPlays: {len(learner.state.history)}"))
    for h in learner.state.history[-10:]:
        print(f"  {h.case_id:<40} performance {h.performance:.2f}")
    return 0


async def _cmd_check(args: argparse.Namespace) -> int:
    case = Case.from_json_file(args.case)
    errors, warnings = lint(case)
    result = await playtest(case)
    if not result.solved:
        errors.append(f"the playtest bot could not obtain: {result.missing_clues}")
    print(f"playtest: {'ok' if result.solved else 'FAILED'} in {result.turns} turns")
    for e in errors:
        print(red(f"error: {e}"))
    for w in warnings:
        print(yellow(f"warning: {w}"))
    if args.no_check:
        return 1 if errors else 0
    started = time.monotonic()
    review = await LLMChecker(get_llm(PROFILE_CASE_CHECKER)).review(case, Stats())
    for f in review.findings:
        print(yellow(f'{f.severity} [{f.target}] {f.problem}  "{f.quote}"'))
    print(
        dim(
            f"checker LLM: {len(review.findings)} findings, {len(review.major)} major, "
            f"{len(review.failed_checks)} checks failed, {time.monotonic() - started:.0f}s"
        )
    )
    return 1 if errors or review.major else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and play DetectivIA cases.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--no-check", action="store_true", help="skip the checker LLM")
        p.add_argument("--seed", type=int, default=None)

    def generation(p: argparse.ArgumentParser) -> None:
        p.add_argument("--theme", help="setting, e.g. 'a 1950s ocean liner' (default: random)")
        p.add_argument("--language", default="en")
        p.add_argument("--tries", type=int, default=3, help="attempts per accepted case")

    g = sub.add_parser("generate", help="generate cases at the current difficulty")
    g.add_argument("-n", "--count", type=int, default=1)
    g.add_argument(
        "--knob", action="append", default=[], metavar="NAME=VALUE", help="override a knob (0-1)"
    )
    common(g)
    generation(g)
    g.set_defaults(run=_cmd_generate)

    p = sub.add_parser("play", help="play the next case; the result tunes the difficulty")
    p.add_argument("case", nargs="?", help="case file (default: newest unplayed generated case)")
    p.add_argument("--new", action="store_true", help="always generate a fresh case")
    p.add_argument("--debug", action="store_true")
    common(p)
    generation(p)
    p.set_defaults(run=_cmd_play)

    s = sub.add_parser("status", help="show the learned difficulty")
    s.set_defaults(run=_cmd_status)

    c = sub.add_parser("check", help="run the checks on any case file")
    c.add_argument("case", type=Path)
    common(c)
    c.set_defaults(run=_cmd_check)

    args = parser.parse_args()

    async def run() -> int:
        try:
            return int(await args.run(args))
        finally:
            await close_all()

    try:
        sys.exit(asyncio.run(run()))
    except KeyboardInterrupt:
        print()
        sys.exit(130)


if __name__ == "__main__":
    main()
