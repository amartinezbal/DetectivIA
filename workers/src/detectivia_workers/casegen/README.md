# casegen: case generator, checker and adaptive difficulty

Generates new murder cases with the local LLM (qwen3:8b on Ollama; no paid API), checks
them, and tunes their difficulty to the player from the results of each playthrough.

```bash
./infra/ollama/serve.sh                          # the local model must be running
uv run detectivia-casegen generate               # one case at your current difficulty
uv run detectivia-casegen generate -n 3 --theme "a 1950s ocean liner" --language es
uv run detectivia-casegen play                   # play the next unplayed case; the result tunes the knobs
uv run detectivia-casegen status                 # the learned knobs and play history
uv run detectivia-casegen check data/cases/ashcombe_manor.json   # run the checks on any case
```

## How a case is made

```
knobs -> blueprint -> premise -> cast -> truth -> timeline -> clues -> knowledge x character
      -> assemble (Case validation) -> lint + playtest bot -> checker LLM -> repair -> store
```

1. **Blueprint (code, `blueprint.py`).** Code decides the whole structure: how many
   suspects, who the killer is, which clue proves motive / means / opportunity, whether it
   is found by searching or held by a character, every reveal condition, the red herrings.
   The LLM never decides structure. That is why a generated case is always referentially
   valid and solvable, and why a knob means exactly what it says. An 8B model cannot be
   trusted to write a correct 500-line case JSON; it can write a good paragraph for a slot.
2. **Stages (generator LLM, `stages.py`).** Six kinds of small structured calls write the
   fiction for the slots. Each output is checked in code at once; problems are sent back and
   the model retries (up to 3 attempts per stage).
3. **Assemble (`draft.py`).** Ids are derived from the invented names, slot references are
   substituted, and the strict `Case` model validates integrity and solvability.
4. **Lint + playtest (code).** `checker.lint` applies generator rules (suspect cap, evidence
   the player can name...). `playtest.py` plays the case through the real engine with a
   scripted detective: it must obtain every reachable clue. Its turn count is the case's
   *par*.
5. **Checker LLM (`checker.py`).** Narrative review, one verdict per text: does anything
   public give the killer away, does each key clue prove what it must, does the timeline
   agree with the story, do each character's statements agree with both. A contradiction
   only counts if the quoted words are really in the text (checked in code).
6. **Repair (`pipeline.py`).** Each major finding goes back to the stage that wrote that
   text, then the case is re-assembled and re-reviewed (2 rounds by default). A case with
   major findings left is rejected.

Output:

| What | Where |
|---|---|
| Accepted cases (playable) | `data/cases/generated/<id>.json` |
| Report per case (knobs, par, findings, repairs, timings) | `data/casegen/reports/<id>.json` |
| Rejected cases, for inspection | `data/casegen/rejected/<id>.json` |
| Learned difficulty (local, git-ignored) | `data/casegen/difficulty_state.json` |

`DETECTIVIA_DATA_DIR` moves the `data` root.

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

The generator uses the `case_generator` LLM profile and the checker `case_checker`; both
fall back to the default profile (qwen3:8b on Ollama). Stage temperatures and token limits
are set in code per stage, so no profile entry is needed. A full case takes roughly 3 to 6
minutes on the RTX 3060.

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

- The checker is an 8B model: it catches plain contradictions (wrong person, time or place,
  spoilers) but not subtle plot holes. Read a case before shipping it to others.
- `Clue.related_event_ids` is left empty in generated cases.
- Voices and portraits are placeholders (`placeholder-<id>`, `/portraits/<id>/neutral.png`).
- Tests (`workers/tests`) run the whole pipeline with a scripted LLM. Prompt changes must
  also be tried against the real model.
