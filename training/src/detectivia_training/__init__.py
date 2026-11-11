"""DetectivIA training.

Planned:
- ``difficulty``: RL policy that observes per-level play (InterrogationTurn logs, NPCState)
  and emits StrategyPatch objects to make the next level harder for this player.
- ``npc_finetune``: SFT/DPO of an open model on in-character dialogue, served with vLLM
  and selected via DETECTIVIA_LLM_PROFILES (provider "vllm").
"""
