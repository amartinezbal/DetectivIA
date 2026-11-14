"""Generate cases and play them with difficulty that adapts to you.

    uv run detectivia-casegen generate            # one case at your current difficulty
    uv run detectivia-casegen generate -n 3 --theme "a 1950s ocean liner"
    uv run detectivia-casegen play                # next unplayed case (generates one if needed)
    uv run detectivia-casegen status              # the learned difficulty knobs
    uv run detectivia-casegen check data/cases/ashcombe_manor.json
    uv run detectivia-casegen bench -n 20         # acceptance rate of the generator itself
    uv run detectivia-casegen eval-checker data/cases/generated   # what the checker catches

Uses the ``case_generator`` and ``case_checker`` LLM profiles (local Ollama by default).
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
import time
from datetime import datetime
from pathlib import Path

from detectivia_core.engine import GameSession
from detectivia_core.engine.cli import TerminalGame, _check_llm, bold, dim, green, red, yellow
from detectivia_core.llm import PROFILE_CASE_CHECKER, LLMError, close_all, get_llm
from detectivia_core.models import Case

from . import evalcheck
from .bench import reason, summarise
from .checker import LLMChecker, lint, text_findings
from .difficulty import KNOB_NAMES, DifficultyLearner, Knobs, PlayOutcome, resolve
from .draft import CaseSpec
from .pipeline import CaseGenerator, GenerationReport, GenerationResult, Paths, save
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


async def _generator(args: argparse.Namespace) -> CaseGenerator:
    def progress(message: str) -> None:
        print("\r" + dim(f"  writing: {message:<50}"), end="", flush=True)

    try:
        generator = CaseGenerator.from_settings(check=not args.no_check, on_progress=progress)
        await generator.ensure_ready()
    except LLMError as exc:
        raise SystemExit(red(str(exc))) from exc
    return generator


async def _cmd_generate(args: argparse.Namespace) -> int:
    paths = Paths.default()
    learner = DifficultyLearner.load(paths.learner)
    rng = random.Random(args.seed)
    generator = await _generator(args)
    accepted = 0
    for _ in range(args.count):
        knobs = _knob_overrides(args.knob, learner.propose(rng))
        print(bold("\nGenerating a case with:"))
        _print_knobs(knobs)
        result = await _generate_one(generator, paths, knobs, args, rng.randrange(10**6))
        accepted += result.accepted
    return 0 if accepted else 2


def known_cases(paths: Paths) -> list[Path]:
    """Every case file there is to play, newest first: the generated ones, the ones written
    by hand and the ones accepted in benchmark runs."""
    root = paths.root
    found = [
        *paths.cases.glob("*.json"),
        *(root / "cases").glob("*.json"),
        *(root / "casegen" / "bench").glob("*/cases/generated/*.json"),
    ]
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def _origin(path: Path, paths: Paths) -> str:
    if path.parent == paths.cases:
        return "generated"
    if path.parent == paths.root / "cases":
        return "written by hand"
    return f"benchmark {path.parents[2].name}"


def matching_cases(paths: Paths, word: str) -> list[Path]:
    """The known cases whose file name or title has ``word`` in it (any case, and
    "last orders" finds ``last_orders``)."""
    wanted = word.lower().replace(" ", "_")
    out = []
    for path in known_cases(paths):
        title = Case.from_json_file(path).title.lower().replace(" ", "_")
        if wanted in path.stem.lower() or wanted in title:
            out.append(path)
    return out


def choose_case(paths: Paths, options: list[Path], played: set[str]) -> Path | None:
    """A numbered list to pick from; None if the player leaves it."""
    if not options:
        print(red("No case found."))
        return None
    for n, path in enumerate(options, 1):
        case = Case.from_json_file(path)
        suspects = sum(1 for c in case.characters if c.role.value == "suspect")
        done = dim(" (played)") if case.id in played else ""
        print(
            f"  {n:>2}. {case.title:<28} {suspects} suspects, {len(case.characters)} people  "
            + dim(f"{datetime.fromtimestamp(path.stat().st_mtime):%d %b %H:%M}, ")
            + dim(_origin(path, paths))
            + done
        )
    while True:
        try:
            answer = input(bold("Which one? (number, or Enter to leave) ")).strip()
        except EOFError:
            return None
        if not answer:
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print(red(f"Type a number from 1 to {len(options)}."))


async def _cmd_play(args: argparse.Namespace) -> int:
    paths = Paths.default()
    learner = DifficultyLearner.load(paths.learner)
    played = {h.case_id for h in learner.state.history}

    path: Path | None = None
    if args.pick:
        path = choose_case(paths, known_cases(paths), played)
        if path is None:
            return 0
    elif args.case and Path(args.case).is_file():
        path = Path(args.case)
    elif args.case:
        # Not a file: part of a title or of a file name.
        matches = matching_cases(paths, args.case)
        path = matches[0] if len(matches) == 1 else choose_case(paths, matches, played)
        if path is None:
            return 0 if matches else 2
    if path is None and not args.new and paths.cases.exists():
        fresh = [p for p in paths.cases.glob("*.json") if p.stem not in played]
        path = max(fresh, key=lambda p: p.stat().st_mtime, default=None)
    if path is None:
        rng = random.Random(args.seed)
        knobs = learner.propose(rng)
        print(bold("No unplayed case; generating one at your level:"))
        _print_knobs(knobs)
        result = await _generate_one(
            await _generator(args), paths, knobs, args, rng.randrange(10**6)
        )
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
    # A case with a generation report is the generator's: its clock times are all known.
    generated = Paths.default().report(case.id) is not None or "bench" in args.case.parts
    for f in text_findings(case, generated=generated):
        print(yellow(f"{f.severity} [{f.target}] {f.problem}  (code)"))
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


async def _cmd_bench(args: argparse.Namespace) -> int:
    """Single-attempt generations, stored under data/casegen/bench/<run>/, then a summary."""
    base = Paths.default()
    run = args.name or datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = Paths(base.root / "casegen" / "bench" / run)
    learner = DifficultyLearner.load(base.learner)
    rng = random.Random(args.seed)
    generator = await _generator(args)
    reports: list[GenerationReport] = []
    print(bold(f"Benchmark {run}: {args.count} cases, one attempt each"))
    for n in range(args.count):
        if args.random_knobs:
            proposed = Knobs.from_vector([rng.random() for _ in KNOB_NAMES])
        else:
            proposed = learner.propose(rng)
        spec = CaseSpec(
            knobs=_knob_overrides(args.knob, proposed),
            seed=rng.randrange(10**6),
            theme=args.theme,
            language=args.language,
            avoid_titles=paths.titles(),
        )
        result = await generator.generate(spec)
        save(result, paths)
        reports.append(result.report)
        r = result.report
        colour = green if result.accepted else red
        title = result.case.title if result.case else "(no case)"
        print("\r" + " " * 70 + "\r", end="")
        print(
            f"{n + 1:>3}/{args.count} "
            + colour(f"{r.status:<8}")
            + f" level {r.params.level:<2} {r.seconds:>4.0f}s  {title}"
            + (dim(f"  <- {reason(r)}") if not result.accepted else "")
        )
    summary = summarise(reports)
    (paths.root / "summary.json").write_text(summary.model_dump_json(indent=2), "utf-8")
    print(
        bold(
            f"\nAccepted {summary.accepted}/{summary.cases} ({summary.acceptance_rate:.0%}); "
            f"rejected {summary.rejected}, failed {summary.failed}."
        )
    )
    print(f"  accepted at the first review, nothing sent back: {summary.accepted_first_review}")
    for why, count in summary.reasons.items():
        print(f"  {count:>3} x {why}")
    print(
        dim(
            f"  median {summary.median_seconds:.0f}s, 9 in 10 under {summary.p90_seconds:.0f}s, "
            f"slowest {summary.max_seconds:.0f}s; {summary.mean_seconds_writing:.0f}s writing, "
            f"then {summary.mean_reviews:.1f} reviews of {summary.mean_review_calls:.0f} checks in all"
        )
    )
    print(
        dim(
            f"  {summary.mean_seconds:.0f}s per case ({summary.mean_seconds_accepted:.0f}s when "
            f"accepted), {summary.mean_llm_calls:.0f} calls, {summary.mean_llm_retries:.1f} "
            f"retries, {summary.mean_repairs:.1f} repairs"
        )
    )
    if summary.tokens_per_second:
        speeds = ", ".join(f"{m} {v:.0f} tok/s" for m, v in summary.tokens_per_second.items())
        print(
            dim(
                f"  {summary.mean_model_loads:.1f} model loads per case "
                f"({summary.mean_load_seconds:.0f}s); {speeds}"
            )
        )
    print(dim(f"  cases, reports and summary.json in {paths.root}"))
    return 0


async def _cmd_eval_checker(args: argparse.Namespace) -> int:
    """Plant known errors in good cases and count what the checks catch."""
    files = [
        f for path in args.cases for f in (sorted(path.glob("*.json")) if path.is_dir() else [path])
    ]
    cases = [Case.from_json_file(f) for f in files]
    checker: LLMChecker | None = None
    if not args.no_check:
        llm = get_llm(PROFILE_CASE_CHECKER)
        try:
            await llm.ensure_ready()
        except LLMError as exc:
            raise SystemExit(red(str(exc))) from exc
        checker = LLMChecker(llm, style=args.style)
    kinds = set(args.kind) or None
    results: list[evalcheck.PlantResult] = []
    print(bold(f"Checker evaluation: {len(cases)} cases, style '{args.style}'"))
    for case in cases:
        for plant in evalcheck.plant_all(case, args.seed, kinds):
            r = await evalcheck.evaluate_plant(case, plant, checker)
            results.append(r)
            colour = red if r.caught_by in ("missed", "llm_minor") else green
            llm_part = "" if r.by_llm is None else f" llm:{'yes' if r.by_llm else 'no'}"
            print(
                f"  {case.id[:28]:<28} {r.kind:<30} "
                + colour(f"{r.caught_by:<10}")
                + dim(
                    f" code:{'yes' if r.by_code else 'no'}{llm_part} {r.seconds:>4.0f}s  {r.note[:50]}"
                )
            )
            for o in r.objections:
                print(yellow(f"      objection to an untouched text: {o[:200]}"))
    summary = evalcheck.summarise(results, checker, len(cases))
    if checker and args.clean:
        started = time.monotonic()
        for case in cases:
            review = await checker.review(case, Stats())
            summary.clean_reviews += 1
            for f in review.major:
                summary.clean_objections.append(f"{case.id} [{f.target}] {f.problem}")
                print(yellow(f"  untouched {case.id}: [{f.target}] {f.problem[:200]}"))
        summary.clean_seconds = round(time.monotonic() - started, 1)
    out = Paths.default().root / "casegen" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / f"{name}.json").write_text(summary.model_dump_json(indent=2), "utf-8")
    print(
        bold(
            f"\nCaught {summary.caught}/{summary.planted} planted errors; missed {summary.missed}."
        )
    )
    print(f"  by code: {summary.caught_by_code}/{summary.planted}")
    if checker:
        print(
            f"  by the checker LLM: {summary.caught_by_llm}/{summary.llm_asked} "
            f"({summary.seconds_per_llm_call:.0f}s per check)"
        )
        print(f"  objections to untouched texts in those checks: {summary.objections}")
    for kind, k in summary.kinds.items():
        print(
            dim(
                f"  {kind:<30} code {k.by_code}/{k.planted}  llm {k.by_llm}/{k.llm_asked}  missed {k.missed}"
            )
        )
    if summary.clean_reviews:
        print(
            f"  full review of the {summary.clean_reviews} untouched cases: "
            f"{len(summary.clean_objections)} major findings, {summary.clean_seconds:.0f}s"
        )
    print(dim(f"  details in {out / (name + '.json')}"))
    return 0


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
    p.add_argument(
        "case",
        nargs="?",
        help="case file, or part of a title (default: newest unplayed generated case)",
    )
    p.add_argument("--pick", action="store_true", help="choose from a list of every case")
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

    b = sub.add_parser("bench", help="measure the generator: acceptance rate over many cases")
    b.add_argument("-n", "--count", type=int, default=20)
    b.add_argument("--name", help="name of the run (default: a timestamp)")
    b.add_argument(
        "--random-knobs",
        action="store_true",
        help="sample the whole difficulty range instead of your current difficulty",
    )
    b.add_argument(
        "--knob", action="append", default=[], metavar="NAME=VALUE", help="fix a knob (0-1)"
    )
    b.add_argument("--no-check", action="store_true", help="skip the checker LLM")
    b.add_argument("--seed", type=int, default=0, help="same seed = same knobs and case seeds")
    b.add_argument("--theme", help="setting for every case (default: random)")
    b.add_argument("--language", default="en")
    b.set_defaults(run=_cmd_bench)

    e = sub.add_parser(
        "eval-checker", help="measure the checker: plant known errors and count what is caught"
    )
    e.add_argument("cases", nargs="+", type=Path, help="good case files, or folders of them")
    e.add_argument("--name", help="name of the run (default: a timestamp)")
    e.add_argument("--style", choices=("verdicts", "issues"), default="verdicts")
    e.add_argument("--kind", action="append", default=[], help="only this kind of error")
    e.add_argument("--clean", action="store_true", help="also review the untouched cases in full")
    e.add_argument("--no-check", action="store_true", help="code checks only, no checker LLM")
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(run=_cmd_eval_checker)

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
