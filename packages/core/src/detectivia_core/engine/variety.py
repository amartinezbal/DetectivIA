"""Variety without incoherence.

Sampling noise alone only swaps synonyms ("terrible" -> "dreadful"), so variety is driven
from the character instead:

* each turn picks a *delivery* (how to say it) from a pool keyed by the NPC's current
  mood, never the same one twice in a row, and one personality trait to let show;
* a repetition detector rejects replies too close to what the NPC already said;
* a language guard rejects replies in the wrong language (qwen3 drifts into a character's
  native language, e.g. Spanish for Rosa, and garbles facts while doing so).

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
    language: str = "en"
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
        language=character.voice.language,
        previous_emotion=previous_emotion,
        recent_replies=list(recent_replies[-RECENT_REPLIES:]),
    )


def _words(text: str) -> list[str]:
    # Unicode letters (keeps "está", "señor" whole), with inner apostrophes ("didn't").
    return re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*", text.lower().replace("\u2019", "'"))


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


_FALLBACKS_ES: dict[NPCAction, tuple[str, ...]] = {
    NPCAction.REFUSE: (
        "No tengo nada más que decirle.",
        "No. Esta noche no respondo a más preguntas.",
        "No diré una palabra más sin un abogado delante.",
        "Déjeme en paz. Por favor.",
    ),
    NPCAction.SUSPICIOUS: (
        "¿Por qué quiere saber eso exactamente?",
        "¿Qué está insinuando, detective?",
        "No veo qué tiene que ver eso con nada.",
        "¿Quién le ha dicho que me pregunte eso?",
    ),
    NPCAction.DEFLECT: (
        "Preferiría no hablar de eso.",
        "No lo recuerdo. Ha sido una noche muy larga.",
        "¿Podemos hablar de otra cosa?",
        "En eso no puedo ayudarle.",
    ),
    NPCAction.ANSWER: (
        "No sé qué más puedo contarle.",
        "Le he dicho todo lo que se me ocurre.",
        "No estoy seguro de entender lo que me pregunta.",
    ),
}
# The lines a character falls back on, per language of the case; English otherwise.
_FALLBACKS_BY_LANGUAGE = {"en": _FALLBACKS, "es": _FALLBACKS_ES}


def fallback_choice(
    action: NPCAction, rng: random.Random, avoid: Sequence[str] = (), language: str = "en"
) -> str:
    lines = _FALLBACKS_BY_LANGUAGE.get(language.split("-")[0].lower(), _FALLBACKS)
    pool = lines.get(action, lines[NPCAction.ANSWER])
    fresh = [line for line in pool if line not in avoid] or list(pool)
    return rng.choice(fresh)


def least_repetitive(drafts: Sequence[str], recent: Sequence[str]) -> str:
    """Of several drafts that all repeat something, keep the one least like the past."""

    def worst_overlap(draft: str) -> float:
        words = _words(draft)
        return max((SequenceMatcher(None, words, _words(r)).ratio() for r in recent), default=0.0)

    return min(drafts, key=worst_overlap)


# Frequent function words per language. Majority vote over a reply; short words shared
# between languages ("a", "no", "me") are left out.
_STOPWORD_TEXT = {
    "en": "the and was were you that with have this what his her she they i'm it's don't didn't not but would",
    "es": "el la los las que y en lo se estaba una pero por con del para está fue esto nada qué cómo también muy",
    "fr": "le les des est une pas que je vous était avec mais pour sur dans très rien",
    "de": "der die das und ist nicht ich sie war mit aber auch ein eine sehr nichts",
    "it": "il che non era una della sono anche ma per con gli molto niente",
    "pt": "o os que não uma mas por com estava para ele ela muito nada também",
}
_STOPWORDS = {lang: frozenset(words.split(" ")) for lang, words in _STOPWORD_TEXT.items()}
_MIN_LANGUAGE_HITS = 3


def detect_language(text: str) -> str | None:
    """Best-guess language code, or None if the text is too short to tell.

    Three marker words decide it; for short replies two are enough when no other language
    has any ("Señor, no escuché nada. Estaba ocupada..." has only two Spanish markers).
    """
    words = _words(text)
    scores = {lang: sum(w in stop for w in words) for lang, stop in _STOPWORDS.items()}
    ranked = sorted(scores, key=lambda lang: scores[lang], reverse=True)
    best, runner_up = scores[ranked[0]], scores[ranked[1]]
    if best >= _MIN_LANGUAGE_HITS or (best >= 2 and runner_up == 0):
        return ranked[0]
    return None


def wrong_language(reply: str, expected: str) -> bool:
    expected = expected.split("-")[0].lower()
    if expected not in _STOPWORDS:
        return False
    detected = detect_language(reply)
    return detected is not None and detected != expected
