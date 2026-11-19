# DetectivIA: technical report

**State as of 2026-11-13.** A memory refresh: what exists, how it works, and why each
decision was taken. Read sections 1–2 for the big picture, 11 for the decision log, 13 for
what to do next. The case generator is section 7b.

---

## 1. What the project is

A murder-mystery game played by voice or keyboard. The player interrogates LLM-driven
characters (NPCs). How you talk to them (kindly, aggressively, with evidence...) decides what
they reveal. Clearing a case moves you to the next level, and an RL policy will later make
NPCs harder to crack based on how *you* play.

Each case is a JSON file: victim, killer, motive, means, opportunity, timeline, clues, red
herrings, and characters with personality, knowledge, secrets and the conditions for
revealing each piece. Cases are hand-written (the reference case) or generated: code lays out
the structure, one LLM writes the fiction and another reviews it (§7b).

Long-term plan: start on API or local models, then train and serve our own models (vLLM).

## 2. Status snapshot

| Area | State |
|---|---|
| Repo, tooling, Docker | Done. uv workspace + pnpm frontend + Compose. One commit (`20d9aa7`, 19:47); later work is uncommitted. |
| Domain models | Done: case, character, reveal conditions, NPC state, tactics, validation + solvability check. |
| LLM provider layer | Done: `anthropic`, `openai`(-compatible), `vllm`, `ollama`, `fake`; per-role profiles. |
| Core game loop | Done and playable in the terminal (`uv run detectivia-play`). |
| Local models | On Ollama, RTX 3060 (see §3): mistral-nemo for characters, classifier, judge and case writer; qwen3:14b (thinking off) for the case checker. One loaded at a time. |
| Tests | 187 passing (fake LLMs, ~6 s): 118 core, 4 backend, 65 case generator. Ruff + strict mypy clean. |
| Backend API | Done for one local player: menu of cases, writing a new case, and a whole game over HTTP (§7c). Games live in memory; no accounts. |
| Workers | `check_case` and `generate_case` jobs (arq/Redis); the case generator lives here. |
| Frontend | Playable: a menu (pick a case or have one written) and the game screen (§7c). Typed only; no voice yet. |
| Training / RL | Case-structure difficulty is learned from play (§7b). NPC `StrategyPatch` RL and fine-tuning not started. |
| Voice (STT/TTS) | Not started. `VoiceProfile` exists on characters. |
| Case generation by LLM | Done: `detectivia-casegen` (generator + checker + adaptive difficulty), on the local models. See §7b and `comparisson.md`. |

## 3. Environment and tooling

- **Python 3.11** (`.python-version`), managed by **uv** as a workspace. Root
  `pyproject.toml` holds shared dev tools (pytest, ruff, mypy) and config.
- **Node 20 + pnpm 9.15** (enabled via corepack into `~/.local/bin`). Frontend in `frontend/`.
- **Docker / Compose**: `docker-compose.yml` at the root. One parametrised
  `infra/docker/python.Dockerfile` builds every Python service (`--build-arg PACKAGE=...`).
  Services: backend, worker, frontend, redis, postgres, and `vllm` behind `--profile gpu`.
- **Ruff** with `E501` ignored (the formatter enforces line length, prompt strings stay
  intact). **mypy strict** with the pydantic plugin.

### Local LLMs: Ollama, mistral-nemo + qwen3:14b

| Fact | Detail |
|---|---|
| Install | `~/.local/ollama` (no sudo; the official `.tar.zst` was extracted with Python's `zstandard` because there's no `zstd` binary). Binary linked at `~/.local/bin/ollama`. |
| Models | `~/.ollama/models`; mistral-nemo 7.1 GB and qwen3:14b 9.3 GB on disk. qwen3:8b, used until 2026-11-13, was deleted. |
| Start | `./infra/ollama/serve.sh`. It isn't a system service, so start it each session. |
| Server settings | Flash attention, q8 KV cache, keep-alive 30 min, 2 parallel slots, `OLLAMA_MAX_LOADED_MODELS=1`. Context is set per request (`num_ctx` 8192); the provider warns when a prompt would be cut, because Ollama truncates silently. |
| GPU | RTX 3060 12 GB. mistral-nemo uses 8.2 GB, qwen3:14b 10.4 GB, so they cannot be loaded together: with both loaded one falls to the CPU (3 tokens/s). The pipeline unloads one before using the other; a swap takes 5–10 s. Every role on the same model must use the same `num_ctx`, or Ollama reloads it. |
| Driver issue | NVIDIA driver **535**. This Ollama's CUDA backend needs **550+**, so it runs on **Vulkan**: still the GPU, somewhat slower. Upgrading the driver (sudo + reboot) would enable CUDA. |
| Throughput | mistral-nemo ~39 tokens/s, qwen3:14b ~30 tokens/s (most of them thoughts). Game turns on mistral-nemo are not measured yet. |
| Why not Docker | Containers can't reach the GPU without the NVIDIA Container Toolkit (needs sudo). |
| Disk | ~12 GB free. `~/.local/ollama/lib/ollama/cuda_v13` (1.1 GB) is unusable with driver 535 and can be deleted. |

## 4. Repository layout

```
DetectivIA/
├── packages/core/            detectivia_core: shared by every Python service
│   └── src/detectivia_core/
│       ├── models/           domain models (§5)
│       ├── llm/              provider abstraction (§6)
│       ├── engine/           game loop, CLI (§7)
│       └── schemas.py        JSON Schema export
├── backend/                  FastAPI (skeleton)
├── workers/                  arq jobs + casegen/ (case generator, checker, difficulty learner; §7b)
├── training/                 RL / fine-tuning (placeholder; ML deps behind --extra ml)
├── frontend/                 Vite + React + TS (skeleton)
├── infra/                    Dockerfiles, ollama/serve.sh
├── data/cases/               case JSON (ashcombe_manor.json = reference case; generated/ = LLM-made)
├── data/casegen/             generation reports, rejected drafts, learned difficulty
├── data/tecnical/            this report
├── instructions.md           player guide
├── AGENTS.md / CLAUDE.md     project brief + conventions for coding agents
└── .env / .env.example       configuration (.env is git-ignored)
```

**Why a separate `packages/core`:** the backend, workers and training all need the same
models and LLM layer. A shared package avoids services importing each other.

## 5. Domain models (`detectivia_core.models`)

All Pydantic, all on a `DomainModel` base with `extra="forbid"`: an LLM-generated case that
invents a field **fails loudly** instead of being silently trimmed. IDs are constrained
slugs (`^[a-z0-9][a-z0-9_\-]*$`) to catch hallucinated references.

### 5.1 Case (`case.py`)
`Case` = `setting` (with searchable `locations`), `victim`, `truth` (killer, accomplices,
motive, means, opportunity, full narrative), `timeline` (auto-sorted), `clues`,
`red_herrings`, `characters`, `solution` (required clue ids + aspects to prove, by default
motive/means/opportunity).

- `Clue`: kind, optional `location` (searchable) or obtainable only from a character,
  optional `unlocked_by` (knowledge item ids: a *lead*; the clue is found by searching its
  location only after a character has revealed one of them, so some searching depends on
  what people tell the detective), `implicates`/`exonerates`, `establishes` (motive, means, opportunity, identity,
  alibi_break), `is_critical`.
- `RedHerring`: must list `debunked_by` clues, so every false lead is resolvable.

### 5.2 Character (`character.py`)
- `Personality`: summary, traits, speech style, **Big Five** (also used to derive mood,
  §8), baseline trust/fear/suspicion, `tactic_susceptibility` (per-tactic multiplier 0–3).
- `KnowledgeItem`: content (first person, written so it can be spoken verbatim as a fallback),
  topics (keywords), `disclosure` (volunteered / guarded / secret), `reveal_condition`,
  optional `clue_id` (revealing it hands the player that clue).
- `Secret(KnowledgeItem)`: adds `why_hidden`, `cover_story` (the lie told until revealed),
  optional `red_herring_id`.
- `Alibi` (a false alibi must state `actual`), `VoiceProfile` (voice id, language,
  rate), `Portrait` (per-emotion images).

### 5.3 Reveal conditions (`conditions.py`)
A small JSON rule language, a discriminated union on `type`:
`threshold` (trust/fear/suspicion gt/gte/lt/lte), `evidence_presented`, `tactic_used`
(min count), `knowledge_revealed` (chains), `all_of`, `any_of`, `not`, `always`, `never`.

Example: "reveals the argument if trust > 0.6 or confronted with the torn letter" is
`any_of[threshold trust gt 0.6, evidence_presented torn_letter]`.

Each condition implements:
- `is_met(state)`: evaluated by the engine at runtime.
- `can_be_satisfied(available_clues, revealed)`: an optimistic static check for
  solvability analysis.
- `references()`: used for integrity checks.

**Key decision:** reveals are decided by deterministic code, never by the LLM. This keeps
cases solvable, makes the rules testable, and gives RL a clean target.

### 5.4 NPC runtime state (`npc_state.py`)
`NPCState` (per playthrough, per character): trust/fear/suspicion, emotion, turn count,
reveal log, `revealed_item_ids`, `revealed_clue_ids`, `evidence_seen`, `tactic_counts`,
`lied_item_ids`, contradictions caught, bluffs detected, `shutdown_turns_left` (always
temporary), `patched_strategies`.

`StrategyPatch` is **the RL lever** for difficulty. It can:
- reduce a tactic's effect (`tactic_resistance`);
- shift reveal thresholds (`threshold_shift`: raises "high" thresholds, lowers "low" ones);
- raise bluff detection;
- add a `prompt_directive` to the NPC's prompt.

Patches never remove evidence paths (tested).

### 5.5 Interrogation taxonomy (`interrogation.py`)
8 tactics with a description (used in the classifier prompt) and a base effect (Δ trust /
fear / suspicion):

| Tactic | Base effect (T / F / S) |
|---|---|
| empathy | +0.10 / −0.05 / −0.03 |
| pressure | −0.05 / +0.10 / +0.05 |
| accusation | −0.15 / +0.10 / +0.15 |
| evidence | 0 / +0.15 / +0.05 |
| bluff | 0 / +0.10 / +0.10 (if detected, an extra −0.20 / −0.10 / +0.20) |
| flattery | +0.05 / 0 / +0.03 |
| threat | −0.20 / +0.20 / +0.10 |
| contradiction | −0.05 / +0.15 / +0.10 |

Also `NPCAction` (answer, reveal, deflect, lie, refuse, suspicious) and `InterrogationTurn`
(the full record of a turn: tactics, delta, action, reply, reveals, lies, leak results). It
is meant to be persisted as **RL / fine-tuning data**.

### 5.6 Validation and solvability (`validation.py`)
Runs automatically when a `Case` loads; errors abort loading, warnings are available via
`case.lint()`.
- **Integrity checks:** duplicate ids, dangling references, the killer must be a suspect,
  no clue may exonerate the killer, clue locations must exist.
- **Solution checks:** the required clues must establish every aspect in `must_establish`,
  and at least one must implicate the killer.
- **Solvability (`reachable_clues`):** a fixpoint computation. Start from searchable clues,
  then repeatedly reveal any item whose condition is satisfiable with what's available.
  Every required clue must be reachable, and every red herring debunkable. This catches
  cycles such as "a clue unlocked only by showing that same clue".

Logic checks with Z3 (`workers/.../casegen/logic.py`, run by `checker.lint`, so by the
pipeline and `detectivia-casegen check`): (1) **timeline**: one location variable per
character and moment; every event puts its participants and witnesses at its place, the
killer is at the murder (the killer's last event with the victim before the body is
found), the victim is in no event after being found, and a truthful alibi puts a
character with each corroborator. Unsat: the core names the clashing events and alibis.
(2) **unique killer**: from the obtainable clues only, a suspect can be guilty if no clue
exonerates them and every aspect in `must_establish` is pinned on them by a clue that is
not the misleading clue of a red herring the player can debunk; exactly one suspect is
guilty. A model with someone else guilty is an error; one that needs the confession
(`identity` clues) to exclude the others is a warning. Errors reject a generated case:
text repair cannot fix structure. All seven cases in `data/cases` pass.

### 5.7 Reference case: `data/cases/ashcombe_manor.json`
1920s manor, Lord Edmund poisoned. Four characters: the wife (secret: wanted a separation),
the family doctor (the killer: embezzlement, then a confession), the nephew (red herring:
debts, a false alibi, actually at the pub), the maid (witness, opens up to empathy or to the
torn letter). 8 clues, 1 red herring. Used by every test.

## 6. LLM layer (`detectivia_core.llm`)

Code only ever calls `get_llm(profile).generate(...)`, `.stream(...)` or
`.generate_structured(prompt, PydanticModel)`. Never a vendor SDK directly.

- **Providers:**
  - `anthropic`: official SDK.
  - `openai`: any OpenAI-compatible API (OpenAI, OpenRouter, Groq...).
  - `vllm`: own server; switching to it later is a config change.
  - `ollama`: Ollama's native API (`/api/chat`, default `localhost:11434`), because the
    OpenAI-compatible endpoint cannot set the context, thinking or keep-alive and reports
    no load time or speed. Adds `ensure_ready()` (missing model: error with the
    `ollama pull` command), `load()`, `unload()` and timings on every response.
  - `fake`: tests and offline play.
- **Config** (`config.py`, pydantic-settings, env prefix `DETECTIVIA_`, nested `__`):
  - `DETECTIVIA_LLM__*` sets the default config.
  - `DETECTIVIA_LLM_PROFILES` (JSON) holds partial per-role overrides merged on the default.
    Roles: `npc`, `classifier`, `judge`, `case_generator`, `case_checker`.
- **Current `.env`:** provider `ollama`, model `mistral-nemo`, `num_ctx` 8192, timeout 180 s.
  - **case_generator:** temperature 0.75 (each stage adds its own offset), timeout 240 s.
  - **case_checker:** model `qwen3:14b`, thinking off (set to false: qwen3 thinks when
    it is left unset), temperature 0.2, timeout 600 s.
  - **npc:** temperature 0.8, top_p 0.9.
  - **classifier, judge:** temperature 0.
- **Thinking:** set per profile (`thinking`, `thinking_tokens`); sent as `think` to Ollama
  and as `chat_template_kwargs.enable_thinking` to vLLM. Off everywhere since 2026-11-14:
  per turn it is too slow (9 s per call against 0.3 s on qwen3:8b), and for the checker it
  cost three times the time for 2 of 42 more planted errors caught (§7b.4). Leftover `<think>` blocks are stripped.
- **No presence_penalty.** On qwen3 it pushed Rosa into Spanish; not retried on
  mistral-nemo. The setting is still supported in config.
- **Structured output:** sent as `format` (Ollama), `response_format` json_schema (OpenAI-compatible) or
  `output_config.format` (Anthropic, via `anthropic.transform_schema`). The result is
  always re-validated with Pydantic, after stripping code fences.
- **Anthropic specifics:**
  - Default model `claude-opus-5-5`.
  - Server-side refusal `fallbacks: "default"` (beta), turned on automatically for models
    that support it.
  - Sampling parameters are ignored (current Claude models reject them); `effort` is
    configurable.
- **Errors** are mapped to `LLMRateLimitError`, `LLMConnectionError`, `LLMProviderError`,
  `LLMRefusalError` and `LLMOutputError`. Retries are left to the SDKs.

## 7. The game engine (`detectivia_core.engine`)

`GameSession` holds a playthrough: inventory, searched locations, one `NPCState` and turn
history per character, a seeded RNG, and the accusation result.
- `search(location)` adds the clues found there.
- `talk(character, text, present=[clue ids])` runs one turn.
- `accuse(Accusation)` ends the game.

### 7.1 Turn pipeline (`GameSession.talk`)

```
1 classify (LLM) → 2 update state (rules) → 3 policy decides (rules) →
4 voice (LLM) → 5 checks (code + LLM judge) → commit
```

**1. Classifier** (`classifier.py`)
- The LLM returns tactics with confidence, topics, referenced clues and an open-question
  flag. It is offered a `neutral` label, which the engine drops.
- Post-processing:
  - tactics below confidence 0.6 are dropped;
  - `evidence` from the LLM is ignored (the engine decides it);
  - topics are restricted to the character's topic vocabulary, plus keyword matches;
  - a referenced clue counts only if the LLM says so **and** the player's text names it
    (`mentions_clue`);
  - an open-question regex supplements the flag.
- If the LLM fails, a keyword-only classification is used.

**2. Dynamics** (`dynamics.py`)
- Effect per tactic = base × personality susceptibility × patch resistance × confidence ÷
  (1 + 0.25 × previous uses of that tactic).
- Talking about evidence without having or showing any becomes a *bluff*.
- Bluff detection: a seeded roll against the bluff-detection chance (0.25 by default,
  patches can raise it).
- A contradiction only lands fully if the NPC has already lied or evidence is shown;
  otherwise it counts at ×0.3.
- Shutdown: suspicion ≥ 0.9 plus a hostile tactic means the NPC refuses for 2 turns, then
  suspicion is capped at 0.6. Shutdowns always end.

**3. Policy** (`policy.py`, `RulePolicy`)

The guarantees:
1. Nothing is revealed before its condition is met.
2. A met item is revealed as soon as the player asks about one of its topics, shows
   evidence its condition depends on, or asks an open question.
3. A shutdown blocks everything, but temporarily.
4. Everything not shareable is listed as `withheld`.

Other rules:
- At most 2 reveals per turn. Evidence-triggered reveals come first, then secret, then
  guarded, then volunteered.
- An unrevealed secret that is asked about gets its cover story (LIE), unless it shares a
  topic with a guarded or secret reveal in the same turn; then it is DEFLECTED (avoids
  "I heard nothing" alongside "I heard them argue").
- Action priority: REVEAL > LIE > DEFLECT (SUSPICIOUS if suspicion ≥ 0.6) > SUSPICIOUS
  (hostile approach and suspicion ≥ 0.75) > ANSWER.
- The NPC's mood is chosen here (see §8).

**4. Voice** (`voice.py`)
- **The system prompt** holds the stable parts:
  - persona, setting and synopsis;
  - personality and speech style;
  - the reply language;
  - public events and the list of people in the house ("never mention other names");
  - the claimed alibi;
  - facts the NPC may talk about, marked "already told" where relevant;
  - patch directives, mood and levels, and rules (spoken dialogue only, 1–4 sentences, no
    invented facts, no repeating).
- **The turn note** holds this turn's orders and is appended to the *latest user
  message* as a "[Director's note...]". Small models follow the most recent text best;
  in the system prompt, Hale's earlier denials outweighed an order to confess. It contains:
  - the action;
  - what must be revealed;
  - the cover story (facts to keep, words to vary);
  - topics to avoid;
  - the language;
  - the mood shift;
  - the delivery style and a trait to show;
  - recent replies not to echo;
  - retry hints.
- **Withheld facts are never put in the prompt**: the model can't leak what it doesn't
  know.
- The history sent is the last 10 exchanges with this NPC.

**5. Checks** (`variety.py` and `leak_check.py`), in order:
1. *Language guard* (code): a function-word vote catches a reply in the wrong language.
2. *Repetition guard* (code): too close to one of the last 3 replies (similarity ≥ 0.6, or
   the same first 5 words).
   - Up to 2 cheap regenerations, shared between these two guards.
   - If a reply is still repeating, the least repetitive draft is kept.
   - If it is still in the wrong language, a fallback line is used.
3. *LLM judge*, one call, which returns:
   - `leaked`: withheld facts the reply states or implies;
   - `conveyed`: decided reveals actually said (anything not listed counts as missing);
   - `invented`: made-up claims.

   Every judge claim must carry a **quote**, verified to be in the reply (normalized, at
   least 8 characters). Invented claims also only count if *specific*: a name unknown to
   the case, or a time. The judge gets what the NPC can legitimately know (public events,
   its alibi, the cast, evidence just shown, the detective's words).
   - One retry with targeted hints.
   - If a leak or invention persists, a varied rule-built fallback line is used.
   - If a reveal is still missing, its first-person content is appended to the reply.
   - If the judge fails, the reply is allowed through (fail open).

**Commit:** record reveals (the clue goes into the inventory), record lies, set the emotion,
and append the `InterrogationTurn`.

### 7.2 Accusation scoring (`scoring.py`)
- Wrong suspect: **0** and the case is failed.
- Right suspect: 50 points, plus:
  - motive: 20 (10 if partial);
  - method: 20 (10 if partial);
  - evidence: up to 10, by the share of required clues cited *and held*.
- Motive and method are graded by the judge LLM; without one, a word-overlap heuristic.
- Ranks: ≥ 90 Master detective, ≥ 70 Inspector, otherwise Constable.

### 7.3 Terminal CLI (`cli.py`)
`uv run detectivia-play [case.json] [--debug] [--seed N]`.
- Commands: `/cast /talk /locations /search /inv /show /state /debug /accuse /help /quit`.
- At startup it checks the LLM with a tiny call and prints a hint if Ollama isn't running.
- `--debug` prints each turn's tactics, topics, delta, action, style, retries and checks.

## 7b. Case generator (`detectivia_workers.casegen`)

Lives in `workers/src/detectivia_workers/casegen/` (its own README has the commands). It
generates cases with the local model, checks them, and tunes their difficulty from play.
CLI: `uv run detectivia-casegen generate | play | status | check | bench | eval-checker`. arq job: `generate_case`.

### 7b.1 Pipeline

```
knobs -> blueprint -> premise -> schedule -> cast -> truth -> timeline -> clues
      -> knowledge x character (all at once) -> assemble (Case validation) -> lint + playtest bot
      -> code checks on the texts -> checker LLM -> repair -> store
```

| Step | Who | What |
|---|---|---|
| Blueprint (`blueprint.py`) | code | The whole structure: number of suspects and witnesses, the killer, one required clue each for motive / means / opportunity (searchable, or held by a character), every reveal condition, red herrings (misleading clue + debunking clue + the target's secret), the killer's motive secret and confession. Uses slot ids. |
| Schedule (`schedule.py`) | code | Built once the premise has named the places. A few fixed moments, each with a time, a place and the people present: a public gathering; the scene each testimony describes (killer and victim overheard for the motive, the killer preparing the means, the killer going in to the victim), witnessed by the character who holds that testimony; the murder, in the place where the body is found; where each red-herring suspect really was, alone; where everyone else was. From it: every timeline event, every alibi (and who corroborates it), the place of each false alibi, and the room where each searchable clue is found (`clue_places`: the means and opportunity clues at the scene, the clue that clears a suspect where that suspect really was, a misleading clue anywhere but there, the rest spread over other rooms and never where the killer claims to have been). Times are counted back from the discovery in fixed steps. |
| Stages (`stages.py`) | generator LLM | The fiction, in small structured calls: the story behind the schedule, one sentence per moment, the evidence, and each character's statements (given their own row of the schedule; one call per character, all sent at once, since none reads another's: vLLM batches them for little more than the time of one). Each output is validated in code; problems are fed back and the model retries (3 attempts). The model does not choose a clue's room. What code can put right it does, instead of spending an attempt: a clock time outside the schedule is moved to the nearest schedule time, a testimony gets the time of the moment it describes, an over-long clue name is cut. If, on the last attempt, a statement or a searchable clue still has a sentence that puts people in a room at a time when they were elsewhere, code leaves that sentence out, or only takes its clock time out when too little would remain. What it cannot put right is retried and, being a heuristic, accepted on the last attempt (`Soft`): a room named for a moment when the people in the sentence were in another room, someone placed beside the speaker when the schedule has them elsewhere, an event that says its own witness saw nothing. |
| Assemble (`draft.py`) | code | Ids from the invented names, slot references substituted, topics normalised, personality baselines and tactic susceptibility derived from the blueprint. Then strict `Case` validation. |
| Lint + playtest (`checker.py`, `playtest.py`) | code | Generator rules (suspect cap, killer's alibi false, evidence nameable by the player, nobody in two places at once). A scripted detective plays the case through the real `GameSession` and must obtain every reachable clue; its turn count is the case's *par*. |
| Code checks on the texts (`checker.text_findings`) | code | On the assembled case: a clock time that is not a moment of the timeline (major in a generated case), a briefing that names the killer and not the other suspects (major), and rooms or companions that disagree with the timeline (minor: heuristics, reported but never the reason a case is lost). `check` runs them on any case file. |
| Checker (`checker.py`) | checker LLM | One verdict per text in four checks: spoilers in public text, each key clue proves its aspect, timeline agrees with the story, each character's statements agree with both. The checks only read the case, so they are all asked at once (`stages.together`). A spoiler finding blocks the case only if the quoted words name the killer or the text is the killer's own description. A check the model cannot answer is a failure, not a pass. After a repair only the texts that changed are read again; findings on unchanged texts are carried over. |
| Repair (`pipeline.py`) | both | Each major finding goes back to the stage that wrote that text (timeline and clues first, then every character to rewrite at once); re-assemble and re-review, 2 rounds. No round starts after 10 minutes (`max_seconds`): the case is abandoned with "time limit". Major findings left = rejected. |

Storage: accepted cases in `data/cases/generated/`, a report per case in
`data/casegen/reports/`, rejected drafts in `data/casegen/rejected/` (git-ignored).

**Benchmark (`bench.py`, `detectivia-casegen bench -n N --seed S`).** N single-attempt
generations stored under `data/casegen/bench/<run>/` with a `summary.json`: acceptance
rate and what the other cases were lost to (the stage that failed, or the check that
rejected them). The same seed gives the same knobs and case seeds, so it compares two
versions of the generator. Use it before and after any prompt or stage change.

**Checker evaluation (`evalcheck.py`, `detectivia-casegen eval-checker <good cases>`).**
Takes cases known to be good, plants one error at a time in a copy (nine kinds: a time
off the timeline, the time of another moment, a wrong room, a wrong person, the killer
named in the briefing, a secret told freely, an innocent confessing, an invented person, a
missing clue) and records who catches it: validation, the code checks, or the checker
model (asked only the check that covers that text). `--clean` also reviews the untouched
cases and counts objections, which are false alarms. Results in `data/casegen/eval/`.
Use it before and after any change to the checker's prompts or model settings.

### 7b.2 Difficulty knobs and learning (`difficulty.py`)

Hard limit: **at most 5 suspects** (`MAX_SUSPECTS`). Eight knobs in [0, 1], higher = harder:
`suspects` (2–5), `red_herrings` (0–3), `testimony` (how many of the 3 key clues come from a
character rather than a search), `gates` (thresholds 0.45–0.85), `chains` (0–2 levels of
prerequisite reveals), `evidence_gating` (evidence instead of rapport / on top of it),
`guardedness` (starting wariness, tactic susceptibility), `leads` (0–3 searchable clues that
stay hidden until a character says where to look). `Case.difficulty` is their mean
mapped to 1–10.

`DifficultyLearner` updates the knobs after each playthrough of a generated case:
- **Performance** in [0, 1] = 75% accusation score + 25% pace (full marks up to twice the
  bot's par). Wrong accusation = 0. Quitting teaches nothing.
- **Player model:** `performance ~ bias - weights . knobs`, updated by a normalised
  least-mean-squares step. Cases are generated with Gaussian noise (σ 0.1) on the knobs so
  the weights can separate the knobs that trouble this player from those that don't.
- **Update:** knobs move by `0.4 x (performance - 0.7)` on average, split in proportion to
  the weights.
- State is one JSON file (`data/casegen/difficulty_state.json`, git-ignored): one per player
  later. In simulation it settles on the target within about 20 plays.

This is the case-structure half of difficulty. Per-NPC `StrategyPatch`es (§5.4) are a
separate lever and nothing emits them yet.

### 7b.3 What was learned running it on qwen3:8b

| Symptom | Cause | Fix |
|---|---|---|
| Reviewer returned "no problems" for a case with four planted errors (found 1) | Asked to "list problems", an 8B model returns an empty list | One verdict per text (`ok: true/false`) for every text under review: 4 of 4 found |
| Reviewer flagged "a quarter past eleven" against 23:15 as a contradiction | 12-hour speech vs 24-hour timeline | Timeline shown in both forms, plus an explicit note in the prompt |
| Timeline stage failed 3 times | The model listed the victim (who has no id) and full names as participants | First resolved in code; since the schedule, participants are set by code |
| Stage failed on `alibi_actual` three times | Fields with a default are optional in the JSON schema, and the model skips optional fields | Every field the stage needs is required (may be empty) |
| Big Five values of 7 or 70 | Scale drift | Normalised to [0, 1] in code |
| Event times like "22:45", or dated after a post-midnight discovery | Model ignores the ISO format / the date change | First read leniently in code; since the schedule, event times are computed by code |
| A 1970s-kitchen case dated 1926 | The prompt's example date was copied | The prompt gives the format, not an example |
| Clue says 22:45, timeline says 22:15 | Truth summary had no clock times, so each stage invented its own | Truth must contain clock times; later stages are told to copy them; a finding on a testimony also regenerates its clue |
| A witness's alibi puts her in the dining car while her testimony has her watching the observation car; a monk recalls a talk with someone the timeline has elsewhere. Two repair rounds reproduced both | Times, places and who was present were the model's to invent, separately in each call | They are now code's (`schedule.py`); the model writes what happens, and code checks the clock times it mentions |

### 7b.4 Measured (RTX 3060)

Three versions, 12 single-attempt cases each on the same orders
(`bench -n 12 --random-knobs --seed 1`). Full analysis in `comparisson.md`.

| | Original | Schedule | New models |
|---|---|---|---|
| Writer / checker | qwen3:8b / qwen3:8b | qwen3:8b / qwen3:8b | mistral-nemo / qwen3:14b thinking |
| Accepted | 7 (58%) | 10 (83%) | 6 (50%) |
| Rejected / failed | 5 / 0 | 1 / 1 | 3 / 3 |
| Seconds per case | 285 | 195 | 670 |

- The schedule is a clear gain. The new models are not, so far, and are 3.4× slower;
  66% of the time is the checker generating, under 2% is swapping models.
- mistral-nemo failed the clues stage 3 times (clock times and a room outside the plan);
  2 of its 3 rejections were real room mix-ups that code could check.
- qwen3:14b, given the 10 cases the schedule version accepted, reports a serious problem
  in 4: two debatable, two false alarms. It is stricter and also pickier; its error and
  false-alarm rates are not measured yet.
- After code took over clue rooms, time corrections and room checks, and the checker
  re-reads only changed texts (2026-11-14): the first 6 of the same orders gave 6 of 6
  accepted at the first review, 259 s per case (163 s writing, about 95 s reviewing),
  with the checker's thinking off for that run. On those orders the earlier versions gave
  3, 5 and 2 of 6. Two of the 6 still carry a small real flaw that only the room check in
  code noticed.
- Checker measured with 42 planted errors in 5 good cases (`eval-checker`): code alone
  catches 22; code plus qwen3:14b catches 38 with thinking off (12 s per check, 67 s per
  clean case) and 40 with thinking on (30 s per check, 3 to 7 minutes per case). No
  serious false alarm on the 5 clean cases with either. Weakest kind: an invented person
  (2 to 4 of 5). Two runs of the same setting differ by 1 or 2.
- On the reference case qwen3:14b gave 0 findings, and found 4 of 4 errors planted in a
  copy (about 220 s per check; qwen3:8b took about 30 s with the same result).


### 7b.5 Leads: clues that need a conversation (2026-11-14)

Before, every searchable clue was found by searching each room once at the start, so the
search and the interrogations were two separate games. Now some clues need a lead.

- **Rule (core).** `Clue.unlocked_by` lists knowledge items. `GameSession.search` finds
  such a clue only once one of those items has been revealed by its character;
  `GameSession.leads()` lists the places where something pointed out is still unfound, and
  `TurnResult.new_leads` the places a turn has just opened. `reachable_clues` follows the
  same rule, so a lead that needs the clue it points to is reported as unsolvable.
- **A lead must be a guarded or secret item** (`lead_is_volunteered` otherwise). The engine
  records only what a character decides to reveal; what is said freely is never recorded,
  so it could never unlock anything while the static check would call the case solvable.
- **Generator.** The `leads` knob hides up to 3 of the searchable required, misleading and
  debunking clues. For each, the blueprint gives a non-killer (never the person the clue
  is about) a guarded `LEAD` item with a plain trust or fear threshold, chosen after
  everything else so the rest of the structure is unchanged. The writer is told which room
  the lead points to; code checks the room is named and, if not, adds it and makes it a
  topic. The scripted detective searches again whenever a lead opens.
- **Shown to the player** as "New lead: the cellar is worth searching" in the terminal and
  in the browser, where the place is also marked until it is searched.
- Not yet measured on the real models (`bench`), and the hand-written reference case has
  no hidden clue.

## 7c. Playing in the browser (`backend`, `frontend`)

Start with `./infra/web.sh` (API on 8000, page on http://localhost:5173) with Ollama
running. The browser never calls a model: it talks to the API, which drives the same
`GameSession` as the terminal game.

**API (`backend/src/detectivia_backend`).**

| Route | What it does |
|---|---|
| `GET /cases` | The menu: generated and hand-written cases, with suspects, origin and whether it was played |
| `POST /generation`, `GET /generation` | Start writing a case in the background and ask how it is going (stage, attempt, seconds). One at a time; 3 attempts; the knobs come from the difficulty learner |
| `POST /games` | Start a game on a case |
| `GET /games/{id}` | The whole state of the game as the player may see it |
| `POST /games/{id}/search` | Search a place |
| `POST /games/{id}/talk` | Say something to a person, optionally showing evidence |
| `POST /games/{id}/accuse` | End the game; the answer carries the score and, only now, the solution |
| `POST /games/{id}/flag` | Mark a reply as making no sense |

- `views.py` holds everything the browser may be sent, with `extra="forbid"`. No view
  carries the truth, secrets or reveal conditions; `Solution` is filled only after the
  accusation. `backend/tests/test_api.py` plays a whole game and checks that.
- `games.py` keeps games in memory (lost when the server restarts) and writes each one to
  `data/play/<time>_<id>.json` after every move: the conversations with what the engine
  decided each turn (tactics, action, reveals, leak check), the evidence, the flags and
  the result. This is the record to read when a game goes wrong, such as an unexpected
  confession.
- Finishing a generated case updates the difficulty learner, as the terminal game does.
- `generation.py` runs the case generator as a task inside the API process, not through
  arq/Redis, so the game runs with nothing but Ollama. The GPU holds one model: while a
  case is written, characters answer slowly.

**Page (`frontend/src`).** React, no other library. `Menu.tsx`: the list of cases and
"Write a new case" with live progress. `Game.tsx`: people and places on the left, the
conversation in the middle (trust, fear and suspicion shown as bars), the evidence on the
right; evidence is shown to a person by pressing "Show" on it; the accusation and the
verdict. On a phone the three columns become tabs. `api.ts` has the types, written by hand
to match `views.py`. A reload returns to the game in progress (the id is kept in the
browser, or in a link ending in `#game=<id>`).

**Language (English and Spanish).** A switch on the menu and in the game sets the language
of the page (`frontend/src/i18n.tsx`, every string in both languages; the choice is kept in
the browser and starts from the browser's language). It is also the language a new case is
written in (`POST /generation` takes `language`, passed to `CaseSpec.language`). A case
keeps the language it was written in: its characters speak it (`voice.language`), the menu
shows it on each card, and an English case can be played with the page in Spanish.
The server sends data, not sentences, wherever the page has to word something (where a
clue came from, harder or easier next case). The few texts code writes itself are in both
languages: the confession clue, the discovery event and the fallback of a lead in the
generator (`draft.say`), and the lines a character falls back on in the engine
(`variety.fallback_choice`). **Not yet measured:** no Spanish case has been generated or
played on the real models; the prompts and the checker's notes are in English and were
tuned on English text.

Not done: voice, portraits, per-player state (on Modal, friends share one GPU, §7d),
accounts, and a debug view of the engine trace (it is in the saved record).

## 8. NPC variety and coherence

Goal: NPCs shouldn't repeat themselves, but should stay true to their personality and state.

**Finding:** sampling alone (temperature 0.8 plus a presence penalty) only swapped synonyms
("terrible" → "dreadful"). Variety therefore comes from the character:

- **Delivery per turn:** chosen from a pool keyed by the NPC's mood (for example nervous:
  "stumble over the first words", "over-explain a harmless detail"...). It is never the
  same twice in a row, uses the seeded RNG, and controls how things are said, never what.
- **Trait per turn:** one of the character's traits to let show.
- **Mood from state and personality:**
  - *timidity* = agreeableness + neuroticism − extraversion; at 1.0 or above, hostility
    frightens, below it angers. Rosa scores 1.3 (cowers); Margaret 0.4 and Hale 0.5
    (bristle).
  - fear ≥ 0.5 shows as nervous; suspicion ≥ 0.5 as defensive; trust ≥ 0.6 as calm.
- **Mood continuity:** the turn note says "your mood shifted from X to Y".
- **Memory:** the last 3 replies are listed as "don't reuse this wording or opening", and
  facts already given are marked as told.
- Measured on qwen3 (Thomas asked the same question 4×): maximum pairwise word similarity
  dropped from **0.65** to about **0.5–0.6**, with every reply keeping the same alibi facts
  in his own slang.

## 7d. Hosting for friends: Modal + Cloudflare Pages (2026-11-18)

`infra/modal/deploy.py` runs the API and vLLM in one Modal container on an L40S (48 GB):
`max_containers=1`, `scaledown_window=300`, `@modal.concurrent(max_inputs=32)`, so every
player shares one GPU and vLLM batches their requests (`--max-num-seqs 16`).

- **One model for every role:** Qwen3.8-27B, the official FP8 build
  (`Qwen/Qwen3.8-27B-FP8`; FP8 runs natively on Ada). Thinking is off for every role
  (`DETECTIVIA_LLM_PROFILES`; temperature 0.7 / top_p 0.8 for the voice and the case
  writer, 0 for the classifier, judge and case checker), so a case takes about 5 minutes
  (§7d.1). The vLLM provider sends
  `chat_template_kwargs.enable_thinking=false` when thinking is off; with
  `--reasoning-parser qwen3` the thoughts never reach the reply text.
- **vLLM next to the API, not behind its own endpoint:** Modal answers a web request
  longer than 150 s with a redirect, and a case-generation call can be longer.
  vLLM listens on 127.0.0.1:8001 inside the container; it has its own virtualenv
  (`/opt/vllm`, pinned version) so its dependencies do not decide the app's. Flags:
  `--language-model-only` (no vision tower: more KV cache), `--max-model-len 32768`,
  `--kv-cache-dtype fp8`, `--enable-prefix-caching` (a character's persona is the same
  prefix every turn), and MTP speculative decoding by default
  (`--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`: the model's
  own multi-token-prediction head drafts 3 tokens, ~2.5 are accepted per step, one
  request goes from 25 to 75-85 tokens/s). `DETECTIVIA_VLLM_ARGS`, read when you deploy
  and baked into the image, replaces these extra flags (`""` turns MTP off). `casegen`
  takes `--vllm-args` and `--profiles` (JSON merged over the deployed roles) to measure a
  setting for one run before deploying it.
- **Weights and start:** `download_model` (CPU) fills the `detectivia-hf` Volume once;
  the server then starts offline from it. `@modal.enter` waits for vLLM's `/health`.
  Compiled kernels are kept in `detectivia-vllm-cache`, so only the first start compiles.
- **Casegen on the real model:** the local GPU (12 GB) cannot hold this model, so
  `modal run infra/modal/deploy.py::casegen --args "bench -n 4"` (or `eval-checker ...`,
  `generate ...`) runs `detectivia-casegen` in its own L40S container next to vLLM, with
  results in the data Volume (`modal volume get detectivia-data casegen/bench`).
- **Data:** `DETECTIVIA_DATA_DIR=/data`, the `detectivia-data` Volume: generated cases, the
  `play/` records and the difficulty learner survive scale-down. The cases in `data/cases`
  are copied into it at start when missing. Games themselves are in memory and end when
  the container scales down (5 idle minutes); the page then gets a 404 and returns to the
  menu.
- **Page:** built separately (`VITE_API_URL` = the Modal URL) and served as static files.
  The API allows it with CORS from `DETECTIVIA_CORS_ORIGINS` (comma-separated; unset
  locally, where the Vite proxy keeps the page on the API's origin).
- **Outage:** `api.ts` reports an unreachable server (fetch fails; Modal's own error
  pages carry no CORS headers, so they fail too) or a 5xx to `App.tsx`, which covers the
  page with "the game is paused, free credits are used up" and a retry against `/health`.
  4xx answers are game errors and are left to the screens. Locally the same notice shows
  when the API or Ollama is down, with the server's message under it.
- **If the characters are too slow for voice:** swap the `npc` profile to a mixture-of-
  experts model (Qwen3.6-35B-A3B or Gemma 4 26B-A4B, ~3–4B active parameters). It does
  not fit on the same L40S next to the 27B, so it would need a second vLLM server.

### 7d.1 Generation time on Modal (2026-11-19)

With thinking on for the writer and the checker (8192 thinking tokens), Qwen3.8-27B on the
L40S generated at ~25 tokens/s on one request and a single stage call took up to 6
minutes: a case took over half an hour. Changes, measured with `bench -n 3 --seed 1` on
Modal (runs stopped early, so few cases):

- **Independent calls at once** (`stages.together`): every character's knowledge, every
  check of a review, and every character rewrite in a repair. vLLM batches them, so a
  round costs about one call.
- **Writer without thinking** (parallel, checker with 2048 thinking tokens, no MTP): 3
  cases, ~400 s each, of which ~130 s writing and ~280 s review; 1 accepted, 2 rejected
  because a checker reply was cut off (`thinking_tokens` is room added to `max_tokens`, not
  a cap: the thoughts used it all). The same cut-off failed a 2048-token writer at `cast`.
- **Plus MTP:** the first case took 259 s, rejected by the same checker cut-off.
- **Deployed:** thinking off for the checker too, MTP on. Not benched: the owner chose
  the 5-minute target and reviews generated cases by hand; whether the checker without
  thinking misses more on this model can be measured with `eval-checker`.

## 9. Tests (`packages/core/tests`, 118; `backend/tests`, 4; `workers/tests`, 65)

| File | Covers |
|---|---|
| `test_models.py` | Case loading, integrity errors, unsolvable cycles, undebunkable herrings, conditions, patches, JSON round trips, schema export |
| `test_llm.py` | Provider selection by config, profile merging, request shapes (Anthropic fallbacks, OpenAI and vLLM params), structured output |
| `test_reveal_rules.py` | Each reveal rule, threshold edges, chains, the per-turn cap, evidence priority, lie vs deflect, shutdown and recovery, patches, dynamics. Also **fuzzed invariants** over 1,000 random states. |
| `test_session.py` | Full pipeline with fakes, evidence presentation, leak, missing-reveal and quote logic, accusation scoring. Also a **solvability bot** that plays the case through the real engine and must obtain every clue the validator says is reachable. |
| `test_variety.py` | Repetition detector, delivery choice, mood mapping, cast list, invented-fact filter, language guard, sampling params |
| `workers/tests/test_casegen.py` | Whole generator pipeline with a scripted LLM: every difficulty level and 40 random knob settings give a valid case the bot can solve; suspect cap; stage retry with fed-back problems; checker quote verification, targeted repair, rejection, fail-open; storage |
| `workers/tests/test_schedule.py` | Schedule invariants over 200 random knob settings (witnesses are where their scene is, only the killer at the scene, false leads alone, everyone accounted for at the murder); clock-time reading; the misplaced-person check; a time off the schedule is sent back; generated cases follow the schedule; benchmark summary |
| `workers/tests/test_checks.py` | What code decides and corrects in the texts (clue rooms, clock times put right, rooms and denied witnesses sent back), the code checks on a finished case, re-reviewing only changed texts, the time limit, and the planted-error harness |
| `workers/tests/test_difficulty.py` | Performance signal, update direction, bounds, convergence to the target and learning which knobs matter for simulated players |

Test helpers: `FakeProvider` (queued replies or a default), and `FairJudge` (a fake judge
that confirms every required reveal by quoting the reply).

**Rule:** changes to the policy or dynamics must keep `test_reveal_rules.py` and the
solvability bot green. Prompt changes must also be tried against the real model, because
every bug in §10 passed the fake-LLM tests.

## 10. Bugs found by playing against the real model (all fixed and regression-tested)

| Symptom | Cause | Fix |
|---|---|---|
| Rosa revealed a secret in reply to a greeting; Hale confessed to "You did it!" | The classifier listed every held clue as "referenced" on every turn | A clue counts only if the player's text names it; the LLM can't emit `evidence` |
| Every neutral question was labeled `pressure 1.0` | The model always picked some tactic | An explicit `neutral` option plus few-shot examples |
| One reply told to both reveal and deny the argument | The policy combined a reveal and a cover story on the same topic | The conflicting cover story is deflected instead |
| A regeneration suppressed the reveal | The avoid-list included the topic being revealed | Allowed topics are subtracted from the avoid-list |
| The judge flagged greetings; it passed a denial as a confession | 8B judge noise | Exact quotes, verified in code |
| Hale ignored the order to confess | Earlier denials in the history outweighed the system prompt | The turn's orders moved to the end of the latest message |
| NPCs repeated the same sentence | No variety in the prompt; sampling only swapped words | §8 variety system plus the repetition guard |
| Rosa replied entirely in Spanish, with wrong facts | Speech style mentions Spanish; the presence penalty made it worse | Language rule, code guard, presence penalty removed |
| Rosa invented "Lady Beatrice" | Nothing checked for fabrication | Cast list in the prompt; the judge's `invented` check, kept to specific claims only |

## 11. Decision log

| Decision | Why | Alternatives rejected |
|---|---|---|
| uv workspace + shared `packages/core` | One source of models and the LLM layer for every service | Services importing each other |
| Pydantic with `extra="forbid"` | LLM-generated cases must fail loudly | Lenient parsing |
| Reveal conditions as a JSON rule language, evaluated in code | Solvability guaranteed; testable; RL target | Letting the LLM decide what to reveal |
| Static solvability fixpoint at load time | Catches unsolvable generated cases before play | Relying only on a checker LLM |
| Temporary shutdowns | A permanent refusal could make a case unsolvable | Permanent "lawyer up" |
| Provider abstraction from day one | Moving to our own vLLM model is a config change | Direct SDK calls |
| mistral-nemo for play and case writing, qwen3:14b for checking, one loaded at a time | A checker from another family catches what the writer's own model approves; both free and local | One model for both roles (qwen3:8b until 2026-11-13); any fallback to a single model |
| Native Ollama, not Docker | No GPU in Docker without sudo-installed toolkit | Ollama container |
| No thinking, not even for the case checker (2026-11-14) | Measured with planted errors: 38 of 42 caught without it, 40 with it, at a third of the time; a second read of 6 accepted cases with thinking found nothing new | Thinking on for the checker (used on 2026-11-13); thinking on for the judge |
| Withheld facts never in the voice prompt | Can't leak what it doesn't know | Telling it secrets and asking it not to say them |
| Judge claims need verified quotes | Small judges hallucinate verdicts | Trusting the judge's ids |
| Fail open if the judge errors | A broken judge shouldn't block every reply | Fail closed |
| Turn orders in the latest message | Small models follow recent text best | All instructions in the system prompt |
| Variety from mood and personality, not noise | Coherent variety; sampling alone didn't work | Higher temperature or penalties |
| Code guards (language, repetition) before the judge | Cheap and deterministic | More LLM checks |
| Classifier and judge at temperature 0 | Consistent judgments | Model default 0.6 |
| Case structure built by code, fiction by the LLM | An 8B model can't write a valid 500-line case; code makes every case solvable and makes difficulty exact | One LLM call writing the whole case JSON |
| Case generator on local models | No paid APIs for now | A stronger API model as generator |
| Times, places and presence fixed by a code-built schedule; the LLM writes what happens | Both rejected cases in the first sample were whereabouts contradictions the model re-created on every repair | Asking the model to keep its own timeline consistent; more repair rounds |
| Checker gives a verdict per text, with verified quotes | Small reviewers default to "no problems" and hallucinate findings | An open "list the problems" review |
| Difficulty as 8 learned knobs, only the suspect cap (5) fixed | Difficulty should follow the player, not be hand-set | Fixed difficulty tiers |
| One model, Qwen3.8-27B FP8 on a Modal L40S, for every role; thinking on only for the case writer and checker (2026-11-18) | The owner's choice: a much stronger model than the local ones, one model on one GPU. Replaces the local pair for hosted play; reverses "a checker from another family" and "no thinking for the checker", which were measured on qwen3:14b and must be re-measured here (`eval-checker`) | Keeping mistral-nemo + qwen3:14b hosted on a T4 |
| No thinking for the case writer and checker on Modal, MTP on (2026-11-19) | With thinking a case took over half an hour on the L40S and the checker's reply was often cut off by its thoughts, losing the case; without it, about 5 minutes (§7d.1). The owner judges case quality by hand | A bigger thinking budget for the checker (~+25 s per review round with MTP); an H100; a mixture-of-experts model |
| Z3 for the logic of a case (2026-11-18) | Timeline possibility and a single convictable suspect are logic, not language: a solver gives a proof or a named contradiction (unsat core); no LLM noise | Asking the checker LLM; hand-written graph checks |
| Tiny online learner (linear player model) for the knobs | A handful of plays per player; must adapt fast and be inspectable | Deep RL (far too little data) |

## 12. Known issues and limitations

- **Play is untested on mistral-nemo:** the character, classifier and judge prompts and
  the figures in this section were tuned and measured on qwen3:8b. Re-check them in play.
- **Latency:** ~4–10 s per turn on qwen3:8b (classifier, voice, judge in sequence, plus retries). CUDA
  (driver ≥ 550) would help, as would trimming prompts or a smaller classifier model.
- **Judge is a small model:** it still misses some subtle cases. For example, Hale's "I never
  meant to kill him" one turn before he confesses, and small invented details such as
  Thomas "told Rosa I was going to sleep". Only specific names and times are enforced.
- **Classifier:** occasionally misses a tactic (one flattery line in eight), and topics can
  be over-generated.
- **Embellishment:** characters add small details ("in the hall" instead of the study).
- **Reveal pacing:** a met item needs a matching topic, evidence or an open question. Mostly
  fine, but it depends on the topic keywords written in the case.
- **Docker services can't reach Ollama yet:** `extra_hosts` is set, but Ollama binds to
  127.0.0.1 and this is untested (see `.env.example`).
- The backend doesn't expose the game; the frontend only lists cases (and `/cases` does not
  list `data/cases/generated/` yet).
- **Case generator yield and time:** 6 of 6 accepted at about 4 minutes per case with the
  checker's thinking off, the configured setting, on a small sample (§7b.4,
  `comparisson.md`). The CLI retries with a new
  seed (`--tries`, default 3). About a third of accepted cases still carry a small
  inconsistency of place.
- **What the checker misses:** measured in §7b.4. It is weak on invented people, and it
  did not notice a character telling what they could not have seen, with or without
  thinking. Code removes such sentences from statements and clues only when it can tell
  from a clock time and a room; the rest depends on the writer's instructions. These
  last changes are not yet tried on the real models.
- **Generated cases are consistent, not clever:** the checker catches plain contradictions
  (wrong person, time, place, spoilers), not plot holes such as a body found in a different
  room from the murder with nobody moving it. Read a case before giving it to other players.
- **Hosted (Modal) on Qwen3.8-27B is barely measured:** generation time is (§7d.1), but
  not the quality of cases written and checked without thinking (the owner reviews them by
  hand), turn latency, cold start, and every prompt (they were tuned on mistral-nemo and
  qwen3:14b) still have to be checked on the new model with `bench`, `eval-checker` and
  play. Writer and checker are now the same model, so the checker reviews its own text
  (§11). All players share one
  difficulty learner and see each other's generated cases; games end after 5 idle
  minutes; a request longer than 150 s (a cold start that has to pull models) gets
  Modal's redirect and shows as the paused notice.
- **The difficulty learner is tested only in simulation**; its step sizes (§7b.2) have not
  been tuned on real play yet.

## 13. Suggested next steps

1. **Commit** the work since `20d9aa7` (variety and language guards, case generator).
2. **Play generated cases** (`uv run detectivia-casegen play`) and tune the learner's step
   sizes and the performance formula on real results.
3. **Expose the engine over HTTP/WebSocket** in the backend (session store in Redis or
   Postgres), list generated cases, call `generate_case` and the learner per player, and
   build the character-selection UI in the frontend.
4. **Persist `InterrogationTurn`s**: this is the RL and fine-tuning dataset. Generated cases
   now give it the variety of casts and settings it needs.
5. **Voice:** STT (e.g. Whisper) in, TTS out using `VoiceProfile`. The judge-before-speak
   design means replies can't be streamed to TTS until they've been checked.
6. **Raise generator yield and depth:** a second checker pass over the whole plot (body
   location, who could know what), `related_event_ids`, more themes.
7. **RL on NPCs:** a policy that emits `StrategyPatch`es between levels from the logged
   turns, alongside the case-structure knobs.
8. **Performance:** upgrade the NVIDIA driver (CUDA); consider running the classifier and a
   prefetch in parallel.
9. **Fine-tune** the classifier and judge first (measurable labels), then an NPC model on
   good turns, and serve via vLLM. It's a config switch (`DETECTIVIA_LLM_PROFILES`).

## 14. Quick reference

```bash
./infra/ollama/serve.sh                       # start the local LLM (keep running)
./infra/web.sh                                # play in the browser: http://localhost:5173
uvx modal run infra/modal/deploy.py::pull_models   # hosting: models into the Volume, once
DETECTIVIA_CORS_ORIGINS=https://<site>.pages.dev uvx modal deploy infra/modal/deploy.py
uv run detectivia-play --debug                # play with the engine trace
uv run detectivia-casegen generate            # write a new case at the learned difficulty (4-10 min)
uv run detectivia-casegen bench -n 12 --random-knobs --seed 1 --name X   # acceptance rate
uv run detectivia-casegen eval-checker DIR --clean --name X   # what the checker catches and its false alarms
uv run detectivia-casegen play                # play the next generated case; tunes the difficulty
uv run detectivia-casegen play --pick         # choose a case from a list (or: play <part of the title>)
uv run detectivia-casegen status              # learned knobs and play history
uv run pytest                                 # 187 tests, ~4 s, no LLM needed
uv run ruff check . && uv run mypy packages/core/src backend/src workers/src
uv run python -m detectivia_core.schemas frontend/src/generated/schemas   # export schemas
docker compose up --build                     # full stack (backend/worker/frontend/redis/postgres)
ollama ps                                     # confirm the model is on the GPU
```

**Where to tune:**

| What | Where |
|---|---|
| Tactic effects | `models/interrogation.py` (`TACTICS`) |
| Repeat decay, shutdown | `engine/dynamics.py` |
| Reveal cap, suspicion thresholds, mood | `engine/policy.py` |
| Delivery styles, repetition and language thresholds | `engine/variety.py` |
| Prompt wording | `engine/voice.py`, `engine/classifier.py`, `engine/leak_check.py` |
| Retry budget | `engine/session.py` (`MAX_STYLE_RETRIES`) |
| Scoring | `engine/scoring.py` |
| Models and sampling per role | `.env` |
| Difficulty knobs, suspect cap, learner step sizes | `workers/.../casegen/difficulty.py` |
| Case structure per knob | `workers/.../casegen/blueprint.py` |
| Who is where and when; clock-time checks | `workers/.../casegen/schedule.py` |
| Generator and checker prompts | `workers/.../casegen/stages.py`, `checker.py` |
