"""A scripted generator LLM: answers every casegen stage by reading the slots out of the
prompt, so the whole pipeline runs offline and deterministically."""

from __future__ import annotations

import json
import re
from typing import Any

from detectivia_core.llm import LLMConfig, LLMResponse, StopReason
from detectivia_core.llm.base import to_messages
from detectivia_core.llm.providers.fake import FakeProvider

NAMES = ["Alma Reyes", "Bruno Keller", "Clara Whit", "Dario Stone", "Edith Marsh", "Felix Ohara", "Greta Lindqvist"]  # fmt: skip
LOCATIONS = ["study", "kitchen", "garden", "cellar", "hall"]


class ScriptedLLM(FakeProvider):
    def __init__(self) -> None:
        super().__init__(LLMConfig(provider="fake", model="scripted"))
        self.stages: list[str] = []
        # Queues of raw replies that take priority over the scripted answer, keyed by the
        # stage's schema name or by a phrase from its prompt.
        self.overrides: dict[str, list[str]] = {}

    async def generate(self, prompt: Any, **kwargs: Any) -> LLMResponse:
        text = to_messages(prompt)[-1].content
        stage = (kwargs.get("json_schema") or {}).get("title", "")
        self.stages.append(stage)
        self.calls.append({"messages": to_messages(prompt), **kwargs})
        queued = next(
            (q for key, q in self.overrides.items() if q and (key == stage or key in text)), None
        )
        body = queued.pop(0) if queued else json.dumps(getattr(self, f"_{stage.strip('_')}")(text))
        return LLMResponse(text=body, provider="fake", model="scripted", stop_reason=StopReason.END)

    def _PremiseOut(self, _: str) -> dict[str, Any]:
        return {
            "title": "The Quiet Cellar",
            "synopsis": "Victor Hale was found dead in the cellar late at night. Several people were in the house.",
            "place": "Hale House",
            "era": "present day",
            "setting_description": "A large old house at the end of a lane.",
            "locations": LOCATIONS,
            "victim_name": "Victor Hale",
            "victim_age": 60,
            "victim_occupation": "Wine merchant",
            "victim_description": "Sharp with money and short with people.",
            "cause_of_death": "A blow to the head with a heavy bottle",
            "found_at": "cellar",
            "found_time": "2024-05-04T23:00:00",
        }

    def _CastOut(self, text: str) -> dict[str, Any]:
        slots = re.findall(r"^- ([sw]\d+): ", text, re.M)
        return {
            "characters": [
                {
                    "slot": slot,
                    "name": NAMES[n],
                    "age": 30 + n,
                    "occupation": "Guest",
                    "relationship_to_victim": "Acquaintance",
                    "public_description": "Quiet and watchful.",
                    "personality_summary": "Careful with words. Dislikes being questioned.",
                    "traits": ["careful", "dry", "tired"],
                    "speech_style": "Short sentences.",
                    "openness": 0.5,
                    "conscientiousness": 0.5,
                    "extraversion": 0.5,
                    "agreeableness": 0.5,
                    "neuroticism": 7,
                }
                for n, slot in enumerate(slots)
            ]
        }

    def _TruthOut(self, text: str) -> dict[str, Any]:
        killer = re.search(r"The killer is (.+?), acting alone", text).group(1)  # type: ignore[union-attr]
        return {
            "motive": f"{killer} owed the victim money and was about to be exposed.",
            "means": f"{killer} struck the victim with a heavy bottle in the cellar.",
            "opportunity": f"{killer} was alone with the victim in the cellar at 22:30.",
            "summary": f"At 21:00 they argued. At 22:30 {killer} followed the victim to the cellar and struck him.",
            "red_herrings": [
                {
                    "slot": slot,
                    "description": "They argued with the victim that afternoon.",
                    "explanation": "They were in the garden on the phone from 22:00 to 23:00.",
                }
                for slot in re.findall(r"^- (h\d+): ", text, re.M)
            ],
        }

    def _TimelineOut(self, text: str) -> dict[str, Any]:
        ids = re.search(r"Use only these ids: (.+?)\. The victim", text).group(1).split(", ")  # type: ignore[union-attr]
        killer = re.search(r"the murder itself, with (\S+) as participant", text).group(1)  # type: ignore[union-attr]
        others = [i for i in ids if i != killer]
        return {
            "events": [
                {"time": "2024-05-04T19:00:00", "location": "hall", "description": "Everyone has dinner.", "participants": ids, "involves_victim": True, "is_public": True},
                {"time": "2024-05-04T21:00:00", "location": "study", "description": "The victim argues about money.", "participants": [killer], "witnesses": others, "involves_victim": True},
                {"time": "2024-05-04T22:00:00", "location": "garden", "description": "Some step outside.", "participants": others},
                {"time": "2024-05-04T22:30:00", "location": "cellar", "description": "The victim is struck in the cellar.", "participants": [killer], "witnesses": others[:1], "involves_victim": True},
            ]
        }  # fmt: skip

    def _CluesOut(self, text: str) -> dict[str, Any]:
        section = text.split("Write the evidence.")[1]
        slots = list(dict.fromkeys(re.findall(r"^- ([a-z]\w*): ", section, re.M)))
        return {
            "clues": [
                {
                    "slot": slot,
                    "name": f"Marked {slot.replace('_', ' ')} token",
                    "description": f"An item for {slot} that shows what happened at 22:30 in the cellar.",
                    "kind": "physical",
                    "location": LOCATIONS[n % len(LOCATIONS)],
                }
                for n, slot in enumerate(slots)
            ]
        }

    def _KnowledgeOut(self, text: str) -> dict[str, Any]:
        section = text.split("items: one entry per slot")[1]
        slots = re.findall(r"^- ([sw]\d+_\w+) \(", section, re.M)
        return {
            "alibi_claimed": "I was in my room reading all evening.",
            "alibi_actual": "I was somewhere else entirely, in the cellar or the garden.",
            "items": [
                {
                    "slot": slot,
                    "content": f"I can tell you about the {slot.split('_')[-1]} business that evening.",
                    "topics": ["evening", slot.split("_")[-1], "cellar"],
                    "why_hidden": "It looks bad.",
                    "cover_story": "Nothing happened, I assure you.",
                }
                for slot in slots
            ],
        }

    def _TextOut(self, _: str) -> dict[str, Any]:
        return {"text": "A rewritten, neutral description of the scene."}

    def _Verdicts(self, _: str) -> dict[str, Any]:
        return {"verdicts": []}
