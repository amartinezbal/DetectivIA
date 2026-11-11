"""Export JSON Schemas for the domain models.

    uv run python -m detectivia_core.schemas frontend/src/generated/schemas

The frontend generates TypeScript types from these, and the case-generator LLM receives
``case.schema.json`` as its output contract.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import BaseModel

from .models import Case, Character, InterrogationTurn, NPCState, StrategyPatch

EXPORTED: dict[str, type[BaseModel]] = {
    "case": Case,
    "character": Character,
    "npc_state": NPCState,
    "strategy_patch": StrategyPatch,
    "interrogation_turn": InterrogationTurn,
}


def export(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, model in EXPORTED.items():
        path = out_dir / f"{name}.schema.json"
        path.write_text(json.dumps(model.model_json_schema(), indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "schemas")
    for p in export(target):
        print(p)
