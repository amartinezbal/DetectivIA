"""Play a case in the terminal.

    uv run detectivia-play                       # default case
    uv run detectivia-play data/cases/x.json --debug

Uses the LLM profiles from config (.env); see .env.example for the local Ollama setup.
"""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
from pathlib import Path

from ..llm import PROFILE_NPC, LLMError, close_all, get_llm, get_settings
from ..models import Case, Character
from .scoring import Accusation, AccusationScore
from .session import GameError, GameSession, TurnResult

DEFAULT_CASE = Path("data/cases/ashcombe_manor.json")

_TTY = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


def dim(t: str) -> str:
    return _c("2", t)


def bold(t: str) -> str:
    return _c("1", t)


def yellow(t: str) -> str:
    return _c("33", t)


def cyan(t: str) -> str:
    return _c("36", t)


def green(t: str) -> str:
    return _c("32", t)


def red(t: str) -> str:
    return _c("31", t)


HELP = """Commands:
  /cast                     list the people in the house
  /talk <name>              start talking to someone (then just type)
  /locations                list places you can search
  /search <location>        search a place for evidence
  /inv                      list the evidence you hold
  /show <clue_id> [words]   show evidence to the current person, optionally saying something
  /accuse                   name the killer (ends the game)
  /state                    show the current person's trust/fear/suspicion
  /debug                    toggle the engine's internal trace
  /help, /quit"""


class TerminalGame:
    def __init__(self, session: GameSession, debug: bool = False) -> None:
        self.s = session
        self.debug = debug
        self.current: Character | None = None

    async def ask(self, prompt: str) -> str:
        try:
            return (await asyncio.to_thread(input, prompt)).strip()
        except EOFError:
            return "/quit"

    def intro(self) -> None:
        case = self.s.case
        print(bold(f"\n=== {case.title} ===\n"))
        print(case.synopsis)
        print(f"\nVictim: {case.victim.name}. {case.victim.cause_of_death}.")
        self.cast()
        print(f"\nPlaces to search: {', '.join(self.s.locations)}")
        print(dim("\nType /help for commands. Start with /talk <name> or /search <place>."))

    def cast(self) -> None:
        print(bold("\nPeople in the house:"))
        for c in self.s.case.characters:
            print(
                f"  {cyan(c.id):<24} {c.name}, {c.relationship_to_victim}. {dim(c.public_description)}"
            )

    def resolve(self, name: str) -> Character:
        name = name.lower()
        for c in self.s.case.characters:
            if name in (c.id, c.name.lower()) or c.name.lower().split()[0] == name:
                return c
        matches = [c for c in self.s.case.characters if name in c.name.lower() or name in c.id]
        if len(matches) == 1:
            return matches[0]
        raise GameError(f"who is {name!r}? Try /cast")

    async def run(self) -> AccusationScore | None:
        self.intro()
        while not self.s.finished:
            who = self.current.name.split()[0] if self.current else "detective"
            line = await self.ask(f"\n{bold(who)}> ")
            if not line:
                continue
            try:
                if line.startswith("/"):
                    if await self.command(line) is False:
                        return None
                elif self.current is None:
                    print("You're not talking to anyone. Use /talk <name>.")
                else:
                    await self.say(line, [])
            except GameError as exc:
                print(red(str(exc)))
        return self.s.result

    async def command(self, line: str) -> bool | None:
        parts = shlex.split(line)
        cmd, args = parts[0].lower(), parts[1:]
        if cmd in ("/quit", "/exit"):
            return False
        if cmd == "/help":
            print(HELP)
        elif cmd == "/cast":
            self.cast()
        elif cmd == "/talk":
            if not args:
                raise GameError("usage: /talk <name>")
            self.current = self.resolve(" ".join(args))
            print(dim(f"You approach {self.current.name}. {self.current.public_description}"))
        elif cmd in ("/locations", "/where"):
            searched = self.s.searched
            print(
                ", ".join(
                    f"{loc}{' (searched)' if loc in searched else ''}" for loc in self.s.locations
                )
            )
        elif cmd == "/search":
            if not args:
                raise GameError("usage: /search <location>")
            found = self.s.search(args[0])
            if not found:
                print("You find nothing new.")
            for clue in found:
                print(green(f"Found [{clue.id}] {clue.name}: ") + clue.description)
        elif cmd in ("/inv", "/inventory"):
            if not self.s.inventory:
                print("You hold no evidence yet.")
            for clue in self.s.inventory.values():
                print(f"  [{cyan(clue.id)}] {clue.name}: {dim(clue.description)}")
        elif cmd == "/show":
            if not args:
                raise GameError("usage: /show <clue_id> [what you say]")
            if self.current is None:
                raise GameError("talk to someone first: /talk <name>")
            words = " ".join(args[1:]) or "What can you tell me about this?"
            await self.say(words, [args[0]])
        elif cmd == "/state":
            if self.current is None:
                raise GameError("talk to someone first")
            st = self.s.states[self.current.id]
            print(
                f"trust {st.trust:.2f}  fear {st.fear:.2f}  suspicion {st.suspicion:.2f}  "
                f"mood {st.emotion.value}" + ("  (refusing to talk)" if st.shut_down else "")
            )
        elif cmd == "/debug":
            self.debug = not self.debug
            print(f"debug {'on' if self.debug else 'off'}")
        elif cmd == "/accuse":
            await self.accuse()
        else:
            raise GameError(f"unknown command {cmd}; /help")
        return None

    async def say(self, text: str, present: list[str]) -> None:
        assert self.current is not None
        print(dim("..."), end="\r", flush=True)
        result = await self.s.talk(self.current.id, text, present)
        print(
            f"{yellow(self.current.name)} {dim('(' + result.turn.npc_emotion.value + ')')}: {result.reply}"
        )
        for clue in result.new_clues:
            print(green(f"New evidence [{clue.id}] {clue.name}: ") + clue.description)
        for place in result.new_leads:
            print(green(f"New lead: the {place.replace('_', ' ')} is worth searching now."))
        if self.debug:
            self.trace(result)

    def trace(self, r: TurnResult) -> None:
        cls, upd, dec = r.classification, r.update, r.decision
        st = self.s.states[r.turn.character_id]
        tactics = ", ".join(f"{t.tactic.value}:{t.confidence:.1f}" for t in upd.applied) or "none"
        lines = [
            f"tactics  {tactics}{' (fallback)' if cls.used_fallback else ''}",
            f"topics   {', '.join(sorted(cls.topics)) or '-'}  open_question={cls.open_question}",
            f"delta    trust {upd.delta.trust:+.2f} fear {upd.delta.fear:+.2f} suspicion {upd.delta.suspicion:+.2f}"
            f"  ->  {st.trust:.2f}/{st.fear:.2f}/{st.suspicion:.2f}",
        ]
        if upd.bluff_detected:
            lines.append("bluff    DETECTED")
        if upd.shutdown_started:
            lines.append("state    SHUTDOWN")
        lines.append(
            f"action   {dec.action.value}  reveal={[i.id for i in dec.reveal]} "
            f"lie={[i.id for i in dec.lie]} deflect={[i.id for i in dec.deflect]}"
        )
        for check in r.leak_checks:
            problems = []
            if check.leaked:
                problems.append(f"LEAKED {[i.id for i in check.leaked]}")
            if check.missing:
                problems.append(f"MISSING {[i.id for i in check.missing]}")
            if check.invented:
                problems.append(f"INVENTED {check.invented}")
            lines.append(f"check    {' '.join(problems) or 'ok'}")
        if r.style:
            lines.append(
                f"style    {r.style.delivery}"
                + (f" | trait: {r.style.trait}" if r.style.trait else "")
            )
        if r.repetition_retry:
            lines.append("voice    a draft repeated an earlier reply; regenerated")
        if r.language_retry:
            lines.append("voice    a draft was in the wrong language; regenerated")
        if r.used_fallback_line:
            lines.append("voice    rule-built line used")
        print(dim("\n".join("  [" + line + "]" for line in lines)))

    async def accuse(self) -> None:
        self.cast()
        suspect = self.resolve(await self.ask("\nWho is the killer? "))
        motive = await self.ask("Why did they do it? ")
        method = await self.ask("How did they do it? ")
        print(dim(f"Your evidence: {', '.join(self.s.inventory) or 'none'}"))
        ev = await self.ask("Evidence ids that prove it (space-separated): ")
        confirm = await self.ask(f"Accuse {suspect.name}? This ends the game [y/N] ")
        if confirm.lower() not in ("y", "yes"):
            print("You hold your tongue, for now.")
            return
        result = await self.s.accuse(
            Accusation(suspect_id=suspect.id, motive=motive, method=method, evidence_ids=ev.split())
        )
        self.report(result)

    def report(self, r: AccusationScore) -> None:
        truth = self.s.case.truth
        print(bold("\n=== Verdict ==="))
        if not r.correct_killer:
            print(red(f"Wrong. {self.s.case.killer.name} walks free."))
        else:
            print(green(f"Correct: it was {self.s.case.killer.name}."))
            print(
                f"Motive: {r.motive.value}   Method: {r.method.value}   "
                f"Evidence: {len(set(r.evidence_cited) & set(r.evidence_required))}/{len(r.evidence_required)} key clues"
            )
        print(bold(f"Score: {r.points}/100. {r.rank}"))
        print(dim(f"\nWhat really happened: {truth.summary}"))


async def _check_llm() -> bool:
    cfg = get_settings().for_profile(PROFILE_NPC)
    print(dim(f"Loading {cfg.provider}/{cfg.model}..."), flush=True)
    try:
        await get_llm(PROFILE_NPC).generate("Say OK.", max_tokens=5)
        return True
    except LLMError as exc:
        print(red(f"Can't reach the LLM ({cfg.provider}/{cfg.model}): {exc}"))
        if cfg.provider == "ollama":
            print(
                "Start it with: ./infra/ollama/serve.sh   and pull the model: ollama pull "
                + cfg.model
            )
        return False


async def _main(args: argparse.Namespace) -> int:
    case = Case.from_json_file(args.case)
    if not await _check_llm():
        return 1
    session = GameSession.from_settings(case, seed=args.seed)
    try:
        result = await TerminalGame(session, debug=args.debug).run()
    finally:
        await close_all()
    return 0 if result is None or result.solved else 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a DetectivIA case in the terminal.")
    parser.add_argument("case", nargs="?", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--debug", action="store_true", help="show the engine trace each turn")
    parser.add_argument("--seed", type=int, default=None, help="seed for bluff detection")
    args = parser.parse_args()
    try:
        sys.exit(asyncio.run(_main(args)))
    except KeyboardInterrupt:
        print()
        sys.exit(130)


if __name__ == "__main__":
    main()
