# casegen: case generator, checker and adaptive difficulty

Generates new murder cases with self-hosted LLMs (hosted: Qwen3.8-27B on Modal writes and
checks, with thinking; locally on Ollama: mistral-nemo writes, qwen3:14b checks; no paid
API), checks
them, and tunes their difficulty to the player from the results of each playthrough.

```bash
./infra/ollama/serve.sh                          # the local model must be running
uv run detectivia-casegen generate               # one case at your current difficulty
uv run detectivia-casegen generate -n 3 --theme "a 1950s ocean liner" --language es
uv run detectivia-casegen play                   # play the next unplayed case; the result tunes the knobs
uv run detectivia-casegen play --pick            # choose from a numbered list of every case
uv run detectivia-casegen play vespers           # a case by part of its title or file name
uv run detectivia-casegen status                 # the learned knobs and play history
uv run detectivia-casegen check data/cases/ashcombe_manor.json   # run the checks on any case
uv run detectivia-casegen bench -n 20            # measure the generator itself (see below)
uv run detectivia-casegen eval-checker data/cases/generated   # measure the checker (see below)
```

## How a case is made

```
knobs -> blueprint -> premise -> schedule -> cast -> truth -> timeline -> clues
      -> knowledge x character -> assemble (Case validation) -> lint + playtest bot
      -> checker LLM -> repair -> store
```

1. **Blueprint (code, `blueprint.py`).** Code decides the whole structure: how many
   suspects, who the killer is, which clue proves motive / means / opportunity, whether it
   is found by searching or held by a character, every reveal condition, the red herrings.
   The LLM never decides structure. That is why a generated case is always referentially
   valid and solvable, and why a knob means exactly what it says. A small local model cannot be
   trusted to write a correct 500-line case JSON; it can write a good paragraph for a slot.
2. **Schedule (code, `schedule.py`).** Once the premise has named the places, code decides
   where everyone is and when: a few fixed moments (a gathering, the scenes the witnesses
   saw, the murder, where each false lead really was, where the others were) with a time,
   a place and the people present. A witness is someone the schedule put there; an alibi
   is a cell of that grid; the murder happens where the body is found. It also decides the
   room where each searchable clue is found. The LLM never picks a time, a place or who is
   present.
3. **Stages (generator LLM, `stages.py`).** Six kinds of small structured calls write the
   fiction: the story behind the schedule, one sentence per moment, the evidence, and what
   each character says (each gets their own row of the schedule). Each output is checked in
   code at once: slots, lengths, that every clock time in it is one of the schedule's, and
   that a sentence naming people, a time and a room has them in the room the schedule
   says. Problems are sent back and the model retries (up to 3 attempts per stage). A
   clock time it still gets wrong on the last attempt is corrected by code (the nearest
   time of the schedule; for a testimony, the time of the moment it is about) instead of
   losing the case. A sentence that still has people in the wrong room at that point is left out of a
   statement or a searchable clue, or only loses its clock time when too little would
   remain; other room problems go on to the checker.
4. **Assemble (`draft.py`).** Ids are derived from the invented names, slot references are
   substituted, and the strict `Case` model validates integrity and solvability.
5. **Lint + logic + playtest (code).** `checker.lint` applies generator rules (suspect cap,
   evidence the player can name...) and the Z3 checks of `logic.py`: the timeline must be
   possible (nobody in two places at once, the killer at the murder, truthful alibis with
   their corroborators), and from the clues a player can obtain exactly one suspect may be
   the culprit (a case only a confession settles gets a warning). `checker.text_findings` reads the finished texts for clock
   times and rooms that disagree with the timeline. `playtest.py` plays the case through
   the real engine with a scripted detective: it must obtain every reachable clue. Its
   turn count is the case's *par*.
6. **Checker LLM (`checker.py`).** What code cannot read, one verdict per text: does
   anything public give the killer away, does each key clue prove what it must, does the
   timeline agree with the story, do each character's statements agree with both. A
   contradiction only counts if the quoted words are really in the text (checked in code).
   A check the model could not answer (after one retry) is not a pass: the case is
   rejected.
7. **Repair (`pipeline.py`).** Each major finding goes back to the stage that wrote that
   text, then the case is re-assembled and reviewed again: only the texts that changed,
   unless the story itself changed (2 rounds by default). No repair round starts once the
   case has taken 10 minutes (`max_seconds`). A case with major findings left is rejected.

Output:

| What | Where |
|---|---|
| Accepted cases (playable) | `data/cases/generated/<id>.json` |
| Report per case (knobs, par, findings, repairs, timings) | `data/casegen/reports/<id>.json` |
| Rejected cases, for inspection | `data/casegen/rejected/<id>.json` |
| Learned difficulty (local, git-ignored) | `data/casegen/difficulty_state.json` |
| Benchmark runs (git-ignored) | `data/casegen/bench/<run>/` |

`DETECTIVIA_DATA_DIR` moves the `data` root.

## Measuring the generator

```bash
uv run detectivia-casegen bench -n 20 --random-knobs --seed 1 --name after-my-change
```

Generates `n` cases with one attempt each, keeps them apart from the playable ones, and
prints the acceptance rate and what the others were lost to (which stage failed, or which
check rejected them). The same `--seed` gives the same knobs and case seeds, so run it
before and after a change to a prompt or a stage and compare. Without `--random-knobs` it
uses your current learned difficulty. It also reports how many cases passed the checker
with nothing sent back, the median and slowest times, and the time spent writing against
reviewing.

## Measuring the checker

```bash
G=data/cases/generated
uv run detectivia-casegen eval-checker $G --clean --name my-checker
uv run detectivia-casegen eval-checker $G --style issues      # the other answer format
uv run detectivia-casegen eval-checker $G --no-check          # code checks only, instant
```

Takes cases believed to be good and makes copies with one planted error each
(`evalcheck.py`): a clock time that is not in the timeline, the time of another moment, a
wrong room, an innocent named in place of the killer, the killer named in the briefing,
the motive told freely by someone innocent, an innocent confessing, a person who is not
in the case, a required clue removed. Each copy goes through the code checks and through
the one LLM check that covers the altered text. The result says, per kind of error, who
caught it (validation, code, the checker LLM) or that nobody did, how long a check takes,
and how many times the checker objected to a text nobody touched. `--clean` also reviews
the untouched cases in full. To compare checker models or settings, run it with a
different `case_checker` profile in `DETECTIVIA_LLM_PROFILES`. Results go to
`data/casegen/eval/<name>.json`.

## Difficulty: what is fixed and what is learned

The only hard limit is **at most 5 suspects** (`MAX_SUSPECTS` in `difficulty.py`; a case
has 2 to 5 suspects plus 1 or 2 witnesses). Everything else is a knob in [0, 1], higher =
harder, and is learned from play:

| Knob | What it changes |
|---|---|
| `suspects` | 2 to 5 suspects |
| `red_herrings` | 0 to 3 innocent suspects with a guilty-looking secret and a false alibi |
| `testimony` | how many of the 3 key clues must be coaxed out of a character instead of found by searching |
| `gates` | how high the trust / fear thresholds in reveal conditions are (0.45 to 0.85) |
| `chains` | 0: none. 1: a witness must first admit a smaller thing. 2: also, the object that gets a witness talking is itself held by another character |
| `evidence_gating` | evidence is an alternative to rapport (`either`), mostly needed (`mixed`), or needed on top of it (`both`) |
| `guardedness` | how wary characters start and how little each tactic moves them |
| `leads` | 0 to 3 of the clues found by searching stay hidden until a character tells the detective where to look |

**Learning (`DifficultyLearner`).** After each playthrough of a generated case:

- *Performance* in [0, 1] = 75% accusation score + 25% pace (full marks up to twice the
  bot's par turns). A wrong accusation is 0. Quitting without accusing teaches nothing.
- A small linear model of the player is updated: `performance ~ bias - weights . knobs`.
  Each case is generated with a little noise on the knobs, which is what lets the model
  tell which knobs actually trouble this player.
- The knobs move toward a target performance of 0.7: up after an easy win, down after a
  loss, and most along the knobs with the largest weights.

It adapts in a handful of plays and its whole state is one small JSON file. This is the
case-structure half of difficulty; per-NPC `StrategyPatch`es (the RL lever in the engine)
are separate and not emitted here yet.

## Configuration

Hosted (Modal), both profiles are Qwen3.8-27B with thinking on (`infra/modal/deploy.py`);
run casegen there with `uvx modal run infra/modal/deploy.py::casegen --args "..."`.
Locally, the generator uses the `case_generator` LLM profile (mistral-nemo) and the checker
`case_checker` (qwen3:14b, thinking off: measured three times faster for 2 of 42 fewer planted errors caught). A different checker model is preferred (the generator
logs a warning when both are the same), and it stops with the `ollama pull` command if one is missing. Only one
fits on the 12 GB GPU at a time, so the pipeline unloads one before using the other (about
3 swaps and 12 s per case). The writer's temperature is the profile's plus a fixed offset
per stage; token limits are set in code. A case takes about 8 minutes on the RTX 3060
(5 to 28 measured), most of it the checker; see `data/tecnical/comparisson.md`.

## Using it from code

```python
from detectivia_workers.casegen import CaseGenerator, CaseSpec, DifficultyLearner, Paths, save

paths = Paths.default()
learner = DifficultyLearner.load(paths.learner)
result = await CaseGenerator.from_settings().generate(CaseSpec(knobs=learner.propose(rng), seed=7))
save(result, paths)

# after the player's accusation:
learner.update(case_id, report.spec.knobs, PlayOutcome(...).performance())
learner.save(paths.learner)
```

The arq job `generate_case` in `detectivia_workers.main` wraps the same call for the backend.

## Limits

- Code checks clock times written in digits and who is placed with whom at those times.
  Times in words ("half past ten") and everything else are left to the checker LLM, a 14B
  model: it catches plain contradictions (wrong person, time or place, spoilers) but not
  subtle plot holes. Read a case before shipping it to others.
- Every case has the same skeleton of an evening (gathering, up to three witnessed scenes,
  the murder, the discovery), with times in a few fixed steps. It is consistent, not varied.
- `Clue.related_event_ids` is left empty in generated cases.
- Voices and portraits are placeholders (`placeholder-<id>`, `/portraits/<id>/neutral.png`).
- Tests (`workers/tests`) run the whole pipeline with a scripted LLM. Prompt changes must
  also be tried against the real model.
