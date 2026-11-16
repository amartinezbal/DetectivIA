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
# In the prompt of a stage that is run again after the checker objected.
REVIEWED = "A reviewer found these problems"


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
        murder = re.search(r"\[murder\] (\d\d:\d\d)", text).group(1)  # type: ignore[union-attr]
        return {
            "motive": f"{killer} owed the victim money and was about to be exposed.",
            "means": f"{killer} struck the victim with a heavy bottle in the cellar.",
            "opportunity": f"{killer} was alone with the victim in the cellar at {murder}.",
            "summary": f"They argued over dinner. At {murder} {killer} followed the victim to the cellar and struck him.",
            "red_herrings": [
                {
                    "slot": slot,
                    "description": "They argued with the victim that afternoon.",
                    "explanation": f"They were alone on the phone at {murder}.",
                }
                for slot in re.findall(r"^- (h\d+): ", text, re.M)
            ],
        }

    def _BeatsOut(self, text: str) -> dict[str, Any]:
        keys = re.findall(r"^- \[(\w+)\] ", text, re.M)
        return {
            "events": [
                {"key": key, "description": f"What happens in the {key} moment of the evening."}
                for key in dict.fromkeys(keys)
            ]
        }

    def _CluesOut(self, text: str) -> dict[str, Any]:
        section = text.split("Write the evidence.")[1]
        slots = list(dict.fromkeys(re.findall(r"^- ([a-z]\w*): ", section, re.M)))
        # A testimony is about one moment of the plan, whose time and place it repeats.
        again = " Told again." if REVIEWED in text else ""
        seen = dict(re.findall(r"^- (\w+): TESTIMONY\. .+? at (\d\d:\d\d in \w+)", section, re.M))
        return {
            "clues": [
                {
                    "slot": slot,
                    "name": f"Marked {slot.replace('_', ' ')} token",
                    "description": f"An account of what was seen at {seen[slot]} that evening.{again}"
                    if slot in seen
                    else f"An item for {slot} that shows what happened that evening.{again}",
                    "kind": "physical",
                }
                for slot in slots
            ]
        }

    def _KnowledgeOut(self, text: str) -> dict[str, Any]:
        section = text.split("items: one entry per slot")[1]
        slots = re.findall(r"^- ([sw]\d+_\w+) \(", section, re.M)
        again = " As I said." if REVIEWED in text else ""
        # A lead names the place it sends the detective to.
        leads = dict(
            re.findall(
                r"^- (\w+) \(held back at first\): A LEAD\. .+? that (\w+) is worth", section, re.M
            )
        )
        return {
            "alibi_claimed": "I was in my room reading all evening.",
            "alibi_actual": "I was somewhere else entirely, not where I said.",
            "items": [
                {
                    "slot": slot,
                    "content": f"I noticed something odd in the {leads[slot]} that morning.{again}"
                    if slot in leads
                    else f"I can tell you about the {slot.split('_')[-1]} business that evening.{again}",
                    "topics": ["evening", slot.split("_")[-1], leads.get(slot, "cellar")],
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
