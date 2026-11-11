"""Variety without incoherence.

Sampling noise alone only swaps synonyms ("terrible" -> "dreadful"), so variety is driven
from the character instead:

* each turn picks a *delivery* (how to say it) from a pool keyed by the NPC's current
  mood, never the same one twice in a row, and one personality trait to let show;
* a repetition detector rejects replies too close to what the NPC already said.

What the NPC says (facts, reveals, cover stories) is still decided by the policy. Only the
how changes.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from ..models import Character, Emotion, NPCAction

# How to say it, by mood. Each line is a behaviour, never a new fact.
DELIVERIES: dict[Emotion, tuple[str, ...]] = {
    Emotion.NEUTRAL: (
        "answer plainly and briefly",
        "pause to think before answering, as if recalling it",
        "answer, then add a short remark about how you feel tonight",
        "answer politely but keep some distance",
    ),
    Emotion.CALM: (
        "speak warmly and unhurriedly",
        "answer, then ask the detective a polite question back",
        "answer with quiet confidence",
        "answer thoughtfully, choosing your words with care",
    ),
    Emotion.NERVOUS: (
        "stumble over the first words, then restart the sentence",
        "answer too quickly, then trail off",
        "over-explain a harmless detail",
        "hedge everything ('I think', 'I suppose', 'as far as I recall')",
        "try to steer the conversation elsewhere",
    ),
    Emotion.DEFENSIVE: (
        "answer curtly, giving as little as possible",
        "turn the question back on the detective",
        "complain that the questioning is unfair, then answer",
        "make it clear you resent being asked",
    ),
    Emotion.ANGRY: (
        "snap back in short, sharp sentences",
        "reject the premise of the question before answering",
        "raise your voice: exclamations, indignation",
        "say you've a good mind to complain about this treatment",
    ),
    Emotion.AFRAID: (
        "speak in a hushed, shaky voice, in fragments",
        "plead with the detective to understand",
        "say what you're afraid will happen to you",
        "keep asking whether you're in trouble",
    ),
    Emotion.SAD: (
        "speak slowly, with pauses",
        "let a memory of the victim slip in",
        "sound worn out and resigned",
    ),
    Emotion.RELIEVED: (
        "speak as if a weight has been lifted",
        "apologise for not saying it sooner",
        "ask what will happen now that it's out",
    ),
    Emotion.SMUG: (
        "sound self-satisfied",
        "be faintly patronising toward the detective",
        "answer with a thin smile in your voice",
    ),
}

RECENT_REPLIES = 3
SIMILARITY_THRESHOLD = 0.6
OPENING_WORDS = 5

_FALLBACKS: dict[NPCAction, tuple[str, ...]] = {
    NPCAction.REFUSE: (
        "I have nothing more to say to you.",
        "No. I'm done answering questions tonight.",
        "I won't say another word without a solicitor present.",
        "Leave me alone. Please.",
    ),
    NPCAction.SUSPICIOUS: (
        "Why exactly do you want to know that?",
        "What are you suggesting, detective?",
        "I don't see what that has to do with anything.",
        "Who told you to ask me that?",
    ),
    NPCAction.DEFLECT: (
        "I'd really rather not talk about that.",
        "I don't remember. It was a long night.",
        "Can we talk about something else?",
        "That's not something I can help you with.",
    ),
    NPCAction.ANSWER: (
        "I don't know what else I can tell you.",
        "I've told you all I can think of.",
        "I'm not sure I understand what you're asking.",
    ),
}


@dataclass
class TurnStyle:
    """Per-turn variety: how to say it, never what to say."""

    delivery: str
    trait: str | None = None
    previous_emotion: Emotion | None = None
    recent_replies: list[str] = field(default_factory=list)


def choose_style(
    rng: random.Random,
    character: Character,
    emotion: Emotion,
    previous_emotion: Emotion | None,
    last_delivery: str | None,
    recent_replies: Sequence[str],
) -> TurnStyle:
    pool = [d for d in DELIVERIES.get(emotion, DELIVERIES[Emotion.NEUTRAL]) if d != last_delivery]
    traits = character.personality.traits
    return TurnStyle(
        delivery=rng.choice(pool),
        trait=rng.choice(traits) if traits else None,
        previous_emotion=previous_emotion,
        recent_replies=list(recent_replies[-RECENT_REPLIES:]),
    )


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def repeated_reply(reply: str, recent: Sequence[str]) -> str | None:
    """Return the earlier reply this one is too close to, if any.

    Too close = word-sequence similarity above the threshold, or the same opening words
    (small models love starting every answer identically).
    """
    words = _words(reply)
    for earlier in recent:
        other = _words(earlier)
        if not words or not other:
            continue
        if SequenceMatcher(None, words, other).ratio() >= SIMILARITY_THRESHOLD:
            return earlier
        if len(words) >= OPENING_WORDS and words[:OPENING_WORDS] == other[:OPENING_WORDS]:
            return earlier
    return None


def fallback_choice(action: NPCAction, rng: random.Random, avoid: Sequence[str] = ()) -> str:
    pool = _FALLBACKS.get(action, _FALLBACKS[NPCAction.ANSWER])
    fresh = [line for line in pool if line not in avoid] or list(pool)
    return rng.choice(fresh)
