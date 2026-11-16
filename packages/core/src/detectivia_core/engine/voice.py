"""Step 4: have the LLM voice the policy's decision in character.

The prompt contains only what the NPC may say this turn: shareable facts and cover stories.
Withheld facts are never sent, so the model can't leak what it doesn't know. The leak check
covers the rest (made-up confessions, guessed truths).
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from ..llm import LLMProvider, Message
from ..models import Case, Character, Clue, InterrogationTurn, NPCAction, NPCState
from .policy import NPCDecision
from .variety import TurnStyle, fallback_choice

HISTORY_TURNS = 10

# First line of each turn note.
_ACTION_INSTRUCTIONS = {
    NPCAction.ANSWER: (
        "Answer naturally, using only what you are allowed to talk about. If you don't know "
        "something, say so in character."
    ),
    NPCAction.REVEAL: (
        "This turn you finally tell the detective what is listed below, in your own words "
        "and in keeping with your personality (reluctant, relieved, ashamed...)."
    ),
    NPCAction.LIE: "Stick firmly to your story below. Do not hint that it is untrue.",
    NPCAction.DEFLECT: (
        "Avoid the detective's question: be vague, change the subject, or say you don't "
        "remember. Do not invent new facts."
    ),
    NPCAction.SUSPICIOUS: (
        "You are getting suspicious of the detective. Answer the question with a question: "
        "why do they want to know, what are they implying? Give nothing away."
    ),
    NPCAction.REFUSE: (
        "You refuse to continue: you've had enough of this interrogation. Say so in one or "
        "two sentences (ask for a lawyer, walk away, go silent...). Reveal nothing."
    ),
}


_LANGUAGES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
}


def language_name(code: str) -> str:
    return _LANGUAGES.get(code.split("-")[0].lower(), code)


def describe_level(value: float) -> str:
    return (
        "very low"
        if value < 0.2
        else "low"
        if value < 0.4
        else "moderate"
        if value < 0.6
        else "high"
        if value < 0.8
        else "very high"
    )


class NPCVoice:
    def __init__(self, llm: LLMProvider, case: Case, max_tokens: int = 300) -> None:
        self.llm = llm
        self.case = case
        self.max_tokens = max_tokens

    def system_prompt(
        self,
        character: Character,
        state: NPCState,
        decision: NPCDecision,
    ) -> str:
        case, p = self.case, character.personality
        public_events = "\n".join(
            f"- {e.time:%H:%M} {e.description}" for e in case.timeline if e.is_public_knowledge
        )
        reveal_ids = {i.id for i in decision.reveal}
        shareable = (
            "\n".join(
                f"- {i.content}"
                + (
                    " (you already told the detective this)"
                    if i.id in state.revealed_item_ids
                    else ""
                )
                for i in decision.shareable
                if i.id not in reveal_ids
            )
            or "- (nothing beyond the public facts)"
        )
        sections = [
            f"You are {character.name}"
            + (f", {character.age}" if character.age else "")
            + (f", {character.occupation}" if character.occupation else "")
            + f". Setting: {case.setting.place}, {case.setting.era}. {case.setting.description}",
            f"The situation: {case.synopsis} "
            f"Your relationship to {case.victim.name}: {character.relationship_to_victim}.",
            f"PERSONALITY: {p.summary} Traits: {', '.join(p.traits)}.",
            f"HOW YOU SPEAK: {p.speech_style}",
            f"LANGUAGE: always reply in {language_name(character.voice.language)}. At most an "
            "occasional single word from another language, never a whole sentence.",
            f"PUBLICLY KNOWN EVENTS:\n{public_events}",
            "PEOPLE IN THE HOUSE TONIGHT (there is nobody else; never mention other names):\n"
            + "\n".join(
                f"- {c.name}: {c.relationship_to_victim}"
                for c in case.characters
                if c.id != character.id
            ),
        ]
        if character.alibi:
            sections.append(f"WHAT YOU SAY YOU WERE DOING: {character.alibi.claimed}")
        sections.append(f"FACTS YOU MAY TALK ABOUT:\n{shareable}")
        directives = state.prompt_directives()
        if directives:
            sections.append("BEHAVIOUR:\n" + "\n".join(f"- {d}" for d in directives))
        sections.append(
            f"YOUR MOOD: {decision.emotion.value}. Trust in the detective: "
            f"{describe_level(state.trust)}; fear: {describe_level(state.fear)}; "
            f"suspicion: {describe_level(state.suspicion)}."
        )
        sections.append(
            "RULES: Stay in character. Reply with spoken dialogue only: no narration, stage "
            "directions or asterisks, because your words are read aloud. 1 to 4 sentences. "
            "Never invent facts about the crime beyond what is written here. Never confess "
            "to anything not listed here. Bring up a fact only when it's relevant, and don't "
            "re-tell what you already told the detective unless they ask again. Never repeat "
            "your earlier answers: same facts, fresh words. Never mention being an AI or a game."
        )
        return "\n\n".join(sections)

    @staticmethod
    def turn_note(
        decision: NPCDecision,
        style: TurnStyle | None = None,
        avoid_topics: Sequence[str] = (),
        insist_on: Sequence[str] = (),
        repeated: str | None = None,
        retract: Sequence[str] = (),
        wrong_language: bool = False,
    ) -> str:
        """This turn's orders. Appended to the latest message rather than the system prompt:
        small models follow the most recent text best, and earlier denials in the history
        otherwise outweigh an instruction to reveal."""
        turn = [_ACTION_INSTRUCTIONS[decision.action]]
        if decision.reveal:
            turn.append(
                "You MUST tell the detective this now, in your own words:\n"
                + "\n".join(f"- {i.content}" for i in decision.reveal)
            )
        if decision.lie:
            turn.append(
                "Your story, if asked about it. Keep these facts exactly, but tell it in fresh "
                "words, never recited the same way twice:\n"
                + "\n".join(f"- {s.cover_story}" for s in decision.lie)
            )
        if decision.deflect:
            topics = sorted({t for i in decision.deflect for t in i.topics})
            turn.append(f"Give nothing away about: {', '.join(topics)}.")
        if style:
            language = language_name(style.language)
            if wrong_language:
                turn.append(
                    f"Your previous attempt was not in {language}. Reply in {language} only."
                )
            else:
                turn.append(f"Reply in {language}.")
            if style.previous_emotion and style.previous_emotion is not decision.emotion:
                turn.append(
                    f"Your mood has shifted from {style.previous_emotion.value} to "
                    f"{decision.emotion.value}: let that change be heard."
                )
            turn.append(f"How to say it this time: {style.delivery}.")
            if style.trait:
                turn.append(f"Let this side of you show: {style.trait}.")
            if style.recent_replies:
                turn.append(
                    "You already said these. Don't reuse their wording or start the same way:\n"
                    + "\n".join(f'- "{_clip(r)}"' for r in style.recent_replies)
                )
        if repeated:
            turn.append(
                f'Your last attempt was nearly the same as "{_clip(repeated)}". '
                "Say it in a clearly different way."
            )
        if retract:
            turn.append(
                "Your previous attempt made things up that you don't actually know. Do not "
                "claim these again:\n" + "\n".join(f'- "{_clip(q)}"' for q in retract)
            )
        if insist_on:
            turn.append(
                "Your previous attempt left this out. Say it plainly this time:\n"
                + "\n".join(f"- {c}" for c in insist_on)
            )
        if avoid_topics:
            turn.append(f"Do NOT say anything about: {', '.join(avoid_topics)}.")
        return "[Director's note, not heard by the detective. " + "\n".join(turn) + "]"

    async def speak(
        self,
        character: Character,
        state: NPCState,
        decision: NPCDecision,
        history: Sequence[InterrogationTurn],
        player_text: str,
        shown: Sequence[Clue] = (),
        *,
        style: TurnStyle | None = None,
        avoid_topics: Sequence[str] = (),
        insist_on: Sequence[str] = (),
        repeated: str | None = None,
        retract: Sequence[str] = (),
        wrong_language: bool = False,
    ) -> str:
        messages: list[Message] = []
        for turn in history[-HISTORY_TURNS:]:
            messages.append(Message.user(turn.player.text))
            messages.append(Message.assistant(turn.npc_reply))
        content = player_text
        if shown:
            shown_text = "; ".join(f"{c.name}: {c.description}" for c in shown)
            content += f"\n\n[The detective shows you: {shown_text}]"
        content += "\n\n" + self.turn_note(
            decision, style, avoid_topics, insist_on, repeated, retract, wrong_language
        )
        messages.append(Message.user(content))

        response = await self.llm.generate(
            messages,
            system=self.system_prompt(character, state, decision),
            max_tokens=self.max_tokens,
        )
        return clean_reply(response.text)


def _clip(text: str, limit: int = 160) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def clean_reply(text: str) -> str:
    """Strip wrapping quotes the model sometimes adds."""
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def fallback_line(
    decision: NPCDecision,
    rng: random.Random | None = None,
    avoid: Sequence[str] = (),
    language: str = "en",
) -> str:
    """Safe, rule-built reply used when the LLM keeps leaking or is unavailable. Varied, and
    avoids lines in ``avoid`` (the NPC's recent replies)."""
    parts = [i.content for i in decision.reveal]
    parts += [s.cover_story for s in decision.lie if s.cover_story]
    if parts:
        return " ".join(parts)
    return fallback_choice(decision.action, rng or random.Random(), avoid, language)
