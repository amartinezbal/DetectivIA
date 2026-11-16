"""What the LLM writes for each blueprint slot, and how it is assembled into a ``Case``.

The ``*Out`` models are LLM output schemas: small, flat and lenient (``extra="ignore"``).
``assemble`` turns a complete draft into the strict domain model, which re-validates
integrity and solvability.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from detectivia_core.models import Case, CharacterRole, Metric

from .blueprint import Blueprint, CharSlot, ClueRole, Condition
from .difficulty import MAX_SUSPECTS, Knobs
from .schedule import Schedule


class CaseSpec(BaseModel):
    """Input to the generator."""

    model_config = ConfigDict(extra="forbid")

    knobs: Knobs = Field(default_factory=Knobs)
    seed: int = 0
    theme: str | None = Field(default=None, description="e.g. 'a 1950s ocean liner'.")
    language: str = "en"
    max_suspects: int = Field(default=MAX_SUSPECTS, ge=2, le=MAX_SUSPECTS)
    avoid_titles: list[str] = Field(default_factory=list)


class _Out(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class PremiseOut(_Out):
    title: str
    synopsis: str
    place: str
    era: str
    setting_description: str
    locations: list[str]
    victim_name: str
    victim_age: int = Field(ge=16, le=110)
    victim_occupation: str
    victim_description: str
    cause_of_death: str
    found_at: str
    found_time: str


class CastMember(_Out):
    slot: str
    name: str
    age: int = Field(ge=14, le=100)
    occupation: str
    relationship_to_victim: str
    public_description: str
    personality_summary: str
    traits: list[str]
    speech_style: str
    openness: float
    conscientiousness: float
    extraversion: float
    agreeableness: float
    neuroticism: float

    @field_validator(
        "openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"
    )
    @classmethod
    def _unit(cls, value: float) -> float:
        """Small models drift to 0-10 or 0-100 scales; bring them back to [0, 1]."""
        if value > 10:
            value /= 100
        elif value > 1:
            value /= 10
        return max(0.0, min(1.0, value))


class CastOut(_Out):
    characters: list[CastMember]


class HerringOut(_Out):
    slot: str
    description: str
    explanation: str


class TruthOut(_Out):
    motive: str
    means: str
    opportunity: str
    summary: str
    red_herrings: list[HerringOut] = Field(default_factory=list)


class EventOut(_Out):
    time: str
    location: str
    description: str
    participants: list[str] = Field(default_factory=list)
    witnesses: list[str] = Field(default_factory=list)
    involves_victim: bool = False
    is_public: bool = False


class BeatOut(_Out):
    key: str
    description: str


class BeatsOut(_Out):
    """What happens in each moment of the schedule. Times, places and people are code's."""

    events: list[BeatOut]


class ClueOut(_Out):
    slot: str
    name: str
    description: str
    kind: str = "physical"
    location: str | None = None


class CluesOut(_Out):
    clues: list[ClueOut]


class ItemOut(_Out):
    slot: str
    content: str
    topics: list[str]
    # Required in the schema (may be empty): an optional field is one a small model skips.
    why_hidden: str
    cover_story: str


class KnowledgeOut(_Out):
    alibi_claimed: str
    alibi_actual: str
    items: list[ItemOut]


class TextOut(_Out):
    text: str


@dataclass
class Draft:
    spec: CaseSpec
    blueprint: Blueprint
    premise: PremiseOut | None = None
    schedule: Schedule | None = None
    cast: dict[str, CastMember] = field(default_factory=dict)
    truth: TruthOut | None = None
    timeline: list[EventOut] = field(default_factory=list)
    clues: dict[str, ClueOut] = field(default_factory=dict)
    knowledge: dict[str, KnowledgeOut] = field(default_factory=dict)

    # --- ids derived from the invented names ---

    @property
    def char_ids(self) -> dict[str, str]:
        return unique_ids({s: person_slug(m.name) for s, m in self.cast.items()})

    @property
    def clue_ids(self) -> dict[str, str]:
        return unique_ids({s: slug(c.name, max_words=4) for s, c in self.clues.items()})

    @property
    def locations(self) -> list[str]:
        assert self.premise
        return list(dict.fromkeys(slug(loc) for loc in self.premise.locations if slug(loc)))

    def name(self, slot: str) -> str:
        return self.cast[slot].name

    @property
    def found_time(self) -> datetime:
        assert self.premise
        return parse_time(self.premise.found_time)


# --- text helpers ---------------------------------------------------------------------------

_HONORIFICS = {
    "dr", "mr", "mrs", "ms", "miss", "lady", "lord", "sir", "dame", "professor", "prof",
    "captain", "capt", "colonel", "major", "father", "sister", "brother", "madame", "don",
    "dona", "senor", "senora", "inspector", "chef", "the",
}  # fmt: skip
_ARTICLES = {"a", "an", "the", "of", "el", "la", "los", "las", "un", "una", "de", "del"}
_STOPWORDS = _ARTICLES | {
    "about", "after", "again", "could", "would", "should", "there", "their", "these", "those",
    "where", "which", "while", "because", "before", "being", "never", "always", "night",
    "evening", "really", "something", "anything", "everything", "nothing", "himself", "herself",
    "myself", "through", "without", "thought", "wanted", "though", "still", "other", "around",
    "that", "this", "with", "from", "have", "were", "what", "when", "they", "them", "then",
    "been", "into", "only", "just", "very", "even", "ever", "said", "told", "knew", "know",
    "didn", "wasn", "couldn", "sound", "heard", "seen",
}  # fmt: skip


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _ascii(text).replace("'s", ""))


def slug(text: str, max_words: int = 6) -> str:
    kept = [w for w in words(text) if w not in _ARTICLES][:max_words]
    return "_".join(kept)[:60].strip("_")


def person_slug(name: str) -> str:
    kept = [w for w in words(name) if w not in _HONORIFICS] or words(name)
    return "_".join(kept[:3])[:60]


def unique_ids(raw: dict[str, str]) -> dict[str, str]:
    """Slot -> id, with empty slugs replaced by the slot and collisions numbered."""
    out: dict[str, str] = {}
    used: set[str] = set()
    for key, value in raw.items():
        base = value or key
        candidate, n = base, 2
        while candidate in used:
            candidate, n = f"{base}_{n}", n + 1
        used.add(candidate)
        out[key] = candidate
    return out


def parse_time(text: str) -> datetime:
    return datetime.fromisoformat(text.strip().replace("Z", "")).replace(tzinfo=None)


def clean_topics(raw: list[str], content: str, extra: list[str], limit: int = 8) -> list[str]:
    """Single lowercase keywords a detective would use. The LLM's topics come first, then
    names mentioned in the content, then its most specific words: reveal pacing depends on
    these, so they are never left thin."""
    out: list[str] = []

    def add(word: str) -> None:
        if len(word) >= 3 and word not in _STOPWORDS and word not in out:
            out.append(word)

    for topic in raw:
        for w in words(topic):
            add(w)
    mentioned = set(words(content))
    for w in extra:
        if w in mentioned:
            add(w)
    for w in sorted(mentioned, key=lambda w: (-len(w), w)):
        if len(out) >= 5:
            break
        if len(w) >= 5:
            add(w)
    return out[:limit]


# --- assembly ---------------------------------------------------------------------------------

_KINDS = {"physical", "documentary", "forensic", "testimonial", "digital"}


def _remap(condition: Condition, clue_ids: dict[str, str], item_ids: dict[str, str]) -> Condition:
    out: Condition = dict(condition)
    if "clue_id" in out:
        out["clue_id"] = clue_ids[out["clue_id"]]
    if "knowledge_id" in out:
        out["knowledge_id"] = item_ids[out["knowledge_id"]]
    if "conditions" in out:
        out["conditions"] = [_remap(c, clue_ids, item_ids) for c in out["conditions"]]
    return out


def _personality(member: CastMember, slot: CharSlot, guardedness: float) -> dict[str, Any]:
    """Baselines and tactic leanings follow the blueprint's lever, so that the way a
    character must be approached (rapport or pressure) matches their reveal conditions."""
    g = guardedness
    if slot.lever is Metric.TRUST:
        susceptibility = {
            "empathy": round(1.6 - 0.5 * g, 2),
            "flattery": round(1.3 - 0.3 * g, 2),
            "threat": 0.4,
            "pressure": 0.6,
        }
    else:
        susceptibility = {
            "evidence": round(1.5 - 0.4 * g, 2),
            "pressure": round(1.4 - 0.4 * g, 2),
            "contradiction": round(1.4 - 0.3 * g, 2),
            "empathy": 0.6,
            "bluff": 0.7,
        }
    trust = 0.45 if slot.is_killer else 0.4 - 0.25 * g
    fear = 0.25 if slot.is_killer else 0.2 + 0.2 * member.neuroticism
    return {
        "summary": member.personality_summary,
        "traits": [t.lower() for t in member.traits[:4]],
        "speech_style": member.speech_style,
        "openness": member.openness,
        "conscientiousness": member.conscientiousness,
        "extraversion": member.extraversion,
        "agreeableness": member.agreeableness,
        "neuroticism": member.neuroticism,
        "baseline_trust": round(trust, 2),
        "baseline_fear": round(fear, 2),
        "baseline_suspicion": round(0.15 + 0.3 * g, 2),
        "tactic_susceptibility": susceptibility,
    }


def item_ids(draft: Draft) -> dict[str, str]:
    chars = draft.char_ids
    return {
        i.slot: f"{chars[i.owner]}_{i.slot.split('_', 1)[1]}"[:64] for i in draft.blueprint.items
    }


# The few sentences code writes itself, in the language of the case (English otherwise).
_TEXTS = {
    "en": {
        "confession": "{killer}'s confession",
        "confesses": "{killer} admits to killing {victim}.",
        "found_dead": "{victim} is found dead: {cause}.",
        "look_in": "You should take a look in the {room}.",
    },
    "es": {
        "confession": "Confesión de {killer}",
        "confesses": "{killer} admite haber matado a {victim}.",
        "found_dead": "{victim} aparece sin vida: {cause}.",
        "look_in": "Debería echar un vistazo en: {room}.",
    },
}


def _say(draft: Draft, key: str, **values: str) -> str:
    return say(draft.spec.language, key, **values)


def say(language: str, key: str, **values: str) -> str:
    texts = _TEXTS.get(language.split("-")[0].lower(), _TEXTS["en"])
    return texts[key].format(**values)


def confession_clue(draft: Draft) -> ClueOut:
    assert draft.truth and draft.premise
    killer = draft.name(draft.blueprint.killer.slot)
    return ClueOut(
        slot="c_confession",
        name=_say(draft, "confession", killer=killer),
        description=_say(draft, "confesses", killer=killer, victim=draft.premise.victim_name)
        + f" {draft.truth.means}",
        kind="testimonial",
    )


def assemble(draft: Draft) -> Case:
    bp, premise, truth, schedule = draft.blueprint, draft.premise, draft.truth, draft.schedule
    assert premise and truth and schedule
    chars, clue_id, items = draft.char_ids, draft.clue_ids, item_ids(draft)
    locations = draft.locations
    name_words = [w for m in draft.cast.values() for w in words(m.name) if w not in _HONORIFICS]

    def char_refs(refs: list[str]) -> list[str]:
        known = set(chars.values())
        return list(dict.fromkeys(r for r in refs if r in known))

    timeline = [
        {
            "id": f"ev_{n:02d}",
            "time": parse_time(e.time).isoformat(),
            "location": slug(e.location),
            "description": e.description,
            "participant_ids": char_refs(e.participants),
            "witness_ids": [w for w in char_refs(e.witnesses) if w not in e.participants],
            "involves_victim": e.involves_victim,
            "is_public_knowledge": e.is_public,
        }
        for n, e in enumerate(draft.timeline, 1)
    ]
    timeline.append(
        {
            "id": "body_found",
            "time": draft.found_time.isoformat(),
            "location": slug(premise.found_at),
            "description": _say(
                draft, "found_dead", victim=premise.victim_name, cause=premise.cause_of_death
            ),
            "involves_victim": True,
            "is_public_knowledge": True,
        }
    )

    clues = []
    for c in bp.clues:
        out = draft.clues[c.slot]
        kind = out.kind.lower() if out.kind.lower() in _KINDS else "physical"
        if not c.searchable and c.role is not ClueRole.PROMPT:
            kind = "testimonial"
        clues.append(
            {
                "id": clue_id[c.slot],
                "name": out.name,
                "description": out.description,
                "kind": kind,
                "location": slug(out.location or "") if c.searchable else None,
                "unlocked_by": [items[i.slot] for i in bp.items if i.unlocks == c.slot],
                "implicates": [chars[s] for s in c.implicates],
                "exonerates": [chars[s] for s in c.exonerates],
                "establishes": [a.value for a in c.establishes],
                "is_critical": c.required,
            }
        )

    herring_text = {h.slot: h for h in truth.red_herrings}
    herrings = [
        {
            "id": f"herring_{chars[h.target]}",
            "description": herring_text[h.slot].description,
            "implicates": [chars[h.target]],
            "misleading_clue_ids": [clue_id[h.misleading]],
            "debunked_by": [clue_id[h.debunk]],
            "explanation": herring_text[h.slot].explanation,
        }
        for h in bp.herrings
    ]
    herring_ids = {h.slot: f"herring_{chars[h.target]}" for h in bp.herrings}

    characters = []
    for slot in bp.characters:
        member, know = draft.cast[slot.slot], draft.knowledge[slot.slot]
        written = {i.slot: i for i in know.items}
        knowledge, secrets = [], []
        for item in bp.items_of(slot.slot):
            text = written[item.slot]
            data: dict[str, Any] = {
                "id": items[item.slot],
                "content": text.content,
                "topics": clean_topics(text.topics, text.content, name_words),
                "disclosure": item.disclosure.value,
                "reveal_condition": _remap(item.condition, clue_id, items),
                "clue_id": clue_id[item.clue] if item.clue else None,
            }
            if item.is_secret:
                data["why_hidden"] = text.why_hidden or "It would make them look guilty."
                data["cover_story"] = text.cover_story or None
                data["red_herring_id"] = herring_ids.get(item.herring or "")
                secrets.append(data)
            else:
                knowledge.append(data)
        cid = chars[slot.slot]
        characters.append(
            {
                "id": cid,
                "name": member.name,
                "age": member.age,
                "occupation": member.occupation,
                "role": slot.role.value,
                "relationship_to_victim": member.relationship_to_victim,
                "public_description": member.public_description,
                "personality": _personality(member, slot, bp.params.guardedness),
                "alibi": {
                    "claimed": know.alibi_claimed,
                    "is_truthful": slot.alibi_truthful,
                    # Whoever the schedule put in the same place can vouch for them.
                    "corroborated_by": [chars[s] for s in schedule.companions(slot.slot)]
                    if slot.alibi_truthful
                    else [],
                    "actual": None
                    if slot.alibi_truthful
                    else (know.alibi_actual or "Not where they claim to have been."),
                },
                "knowledge": knowledge,
                "secrets": secrets,
                "voice": {
                    "voice_id": f"placeholder-{cid}",
                    "language": draft.spec.language,
                    "style_notes": member.speech_style,
                },
                "portrait": {
                    "default": f"/portraits/{cid}/neutral.png",
                    "alt_text": member.public_description,
                },
            }
        )

    case_id = f"{slug(premise.title, max_words=5) or 'case'}_{draft.spec.seed}"
    return Case.model_validate(
        {
            "id": case_id[:64],
            "title": premise.title,
            "synopsis": premise.synopsis,
            "difficulty": bp.params.level,
            "setting": {
                "place": premise.place,
                "era": premise.era,
                "description": premise.setting_description,
                "locations": locations,
            },
            "victim": {
                "name": premise.victim_name,
                "age": premise.victim_age,
                "occupation": premise.victim_occupation,
                "description": premise.victim_description,
                "cause_of_death": premise.cause_of_death,
                "found_at": slug(premise.found_at),
                "found_time": draft.found_time.isoformat(),
            },
            "truth": {
                "killer_id": chars[bp.killer.slot],
                "motive": truth.motive,
                "means": truth.means,
                "opportunity": truth.opportunity,
                "summary": truth.summary,
            },
            "timeline": timeline,
            "clues": clues,
            "red_herrings": herrings,
            "characters": characters,
            "solution": {"required_clue_ids": [clue_id[c.slot] for c in bp.clues if c.required]},
        }
    )


def suspects_of(case: Case) -> int:
    return sum(1 for c in case.characters if c.role is CharacterRole.SUSPECT)
