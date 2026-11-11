# training

RL difficulty policy and NPC model fine-tuning. Heavy ML dependencies are opt-in:

```bash
uv sync --package detectivia-training --extra ml
```

Training data comes from persisted `InterrogationTurn` records; the policy's action space is
`StrategyPatch` (see `packages/core/src/detectivia_core/models/npc_state.py`). A fine-tuned NPC
model is served by the `vllm` compose service and selected purely through config:

```bash
DETECTIVIA_LLM_PROFILES='{"npc": {"provider": "vllm", "model": "detectivia-npc"}}'
```
