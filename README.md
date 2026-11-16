# DetectivIA

A voice-driven murder-mystery game. You interrogate LLM-powered characters. Each case is
defined by a JSON file, and an RL policy makes NPCs harder to crack as you clear levels.

## Layout

| Path | What |
|---|---|
| `packages/core` | `detectivia_core`: shared domain models and the LLM provider layer. Every Python service depends on it. |
| `backend` | FastAPI game API |
| `workers` | Background jobs (arq/Redis) and the case generator: `uv run detectivia-casegen generate / play / status` (see `workers/src/detectivia_workers/casegen/README.md`) |
| `training` | RL difficulty policy, NPC model fine-tuning (ML deps are opt-in) |
| `frontend` | React + Vite + TypeScript (pnpm) |
| `infra` | Dockerfiles; `docker-compose.yml` is at the repo root |
| `data/cases` | Case JSON files (`ashcombe_manor.json` is the reference example) |

## Domain models (`detectivia_core.models`)

- **Case**: truth (killer, motive, means, opportunity), timeline, clues, red herrings,
  characters and solution criteria. Loading a case runs deterministic checks: every
  reference must resolve, the required clues must establish motive, means and opportunity,
  and every required clue must be **reachable**. Reachability is computed as a fixpoint over
  the reveal conditions, so a clue that can only be unlocked by itself is rejected.
- **Character**: personality (Big Five, baselines, per-tactic susceptibility), alibi,
  knowledge, secrets (why hidden, cover story), voice and portrait.
- **Reveal conditions**: a JSON rule language (`threshold`, `evidence_presented`,
  `tactic_used`, `knowledge_revealed`, `all_of`, `any_of`, `not`, `always`, `never`).
  The engine evaluates these rules, not the LLM, so cases stay solvable.
- **NPCState**: trust, fear, suspicion, revealed items and clues, evidence seen, tactic
  counts, and `StrategyPatch`es, which are the RL policy's lever for raising difficulty.
- **Tactics**: empathy, pressure, accusation, evidence, bluff, flattery, threat and
  contradiction, each with a description and a tunable base effect.

## Play in the terminal

```bash
./infra/ollama/serve.sh &          # local LLM on the GPU (see below)
uv run detectivia-play             # or: uv run detectivia-play data/cases/x.json --debug
```

Full player guide: [instructions.md](instructions.md). How everything works and why:
[data/tecnical/technical_report.md](data/tecnical/technical_report.md). In short: `/talk rosa`, then just type. Use `/search study`, `/show torn_letter Explain this.` and
`/accuse`. `--debug` (or `/debug`) prints the engine trace for each turn.

### The turn pipeline (`detectivia_core.engine`)

| Step | Module | How |
|---|---|---|
| 1. Classify the approach | `classifier.py` | LLM labels tactics/topics. Output is filtered to closed vocabularies, and a clue only counts as referenced if the text names it. Keyword fallback. |
| 2. Update NPC state | `dynamics.py` | Rules: tactic effect × personality × patches, repeat decay, bluff detection, temporary shutdowns |
| 3. Decide | `policy.py` | Rules: reveal / answer / lie / deflect / suspicious / refuse. Reveals only when the condition is met **and** the player asks, shows evidence, or asks openly. |
| 4. Voice | `voice.py`, `variety.py` | LLM speaks in character. Withheld facts are never in its prompt. Each turn picks a delivery from the NPC's mood and a personality trait to show; recent replies are listed so it doesn't echo them. |
| 5. Verify | `variety.py`, `leak_check.py` | In code: wrong language or repeating itself means regenerate (up to 2 times). LLM judge: nothing withheld leaked, every decided reveal said, no invented names or times. Judge claims need exact quotes, verified in code. One judge retry, then a rule-built line. |

Accusation scoring (`scoring.py`): correct killer 50, motive 20, method 20 (LLM-graded;
partial gets half), key evidence cited 10.

### Local LLM (Ollama: mistral-nemo + qwen3:14b)

`infra/ollama/serve.sh` runs Ollama natively on the host GPU with a 16k context, flash
attention, a q8 KV cache and one model loaded at a time. One-time setup:

```bash
ollama pull mistral-nemo   # characters, classifier, judge, case writer (7.1 GB)
ollama pull qwen3:14b      # case checker, thinking off (9.3 GB)
```

The two models do not fit on a 12 GB GPU together, so the case generator unloads one before
using the other (5-10 s per swap). If a configured model is missing, the commands stop with
the `ollama pull` line to run. With NVIDIA driver < 550, Ollama uses its Vulkan backend (still the
GPU, somewhat slower); driver 550+ enables CUDA.

## LLM providers

```python
from detectivia_core.llm import get_llm

llm = get_llm("npc")  # role: npc | classifier | case_generator | case_checker
reply = await llm.generate("Where were you at ten?", system=npc_prompt)
case = await get_llm("case_generator").generate_structured(brief, Case)
```

Config alone decides the backend: `ollama` (default, local), `anthropic`, `openai` (any
OpenAI-compatible API, such as OpenRouter or Groq), `vllm` (your own server), or `fake`
(offline). Roles (`npc`, `classifier`, `judge`, ...) can each use a different backend. See
`.env.example`.

## Development

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), Node.js 20+ with pnpm
(`corepack enable`), Docker and Docker Compose.

```bash
cp .env.example .env              # set DETECTIVIA_LLM__PROVIDER=fake to run without keys
uv sync --all-packages            # Python workspace
uv run pytest                     # tests
uv run ruff check . && uv run mypy packages/core/src backend/src workers/src
./infra/web.sh                    # the game in the browser (needs ./infra/ollama/serve.sh)

docker compose up --build                 # full stack
docker compose --profile gpu up --build   # plus a vLLM server
```

Export JSON Schemas (used for frontend types and as the case-generator contract):

```bash
uv run python -m detectivia_core.schemas frontend/src/generated/schemas
```
