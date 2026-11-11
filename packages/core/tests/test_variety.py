"""NPC replies vary in *how*, never in *what*: delivery styles, mood continuity, the
repetition detector, and varied fallbacks."""

import random

import pytest

from detectivia_core.engine import GameSession
from detectivia_core.engine.policy import NPCDecision, RulePolicy
from detectivia_core.engine.variety import (
    DELIVERIES,
    TurnStyle,
    choose_style,
    repeated_reply,
)
from detectivia_core.engine.voice import NPCVoice, fallback_line
from detectivia_core.llm import LLMConfig
from detectivia_core.llm.providers.openai_compat import OpenAICompatibleProvider
from detectivia_core.models import Case, Emotion, NPCAction, NPCState

from .test_reveal_rules import ask
from .test_session import cls_json, fair_judge, fake, last_prompt

# --- repetition detector ---------------------------------------------------------------


def test_synonym_swap_counts_as_repetition() -> None:
    """What qwen3 actually produced at temperature 0.8: same sentence, one word swapped."""
    a = "I was in bed, suffering from a terrible headache all evening. Nothing more, I assure you."
    b = "I was in bed, suffering from a dreadful headache all evening. Nothing more, I assure you."
    assert repeated_reply(b, [a]) == a


def test_same_opening_counts_as_repetition() -> None:
    a = "I... I didn't hear anything, señor. The storm was very loud."
    b = "I... I didn't hear anything, señor, I promise you, I was in the kitchen all night."
    assert repeated_reply(b, [a]) == a


def test_same_facts_in_fresh_words_is_fine() -> None:
    a = "I was in bed with a headache all evening."
    b = "Headache. Splitting one. I went up straight after dinner and didn't stir till morning."
    assert repeated_reply(b, [a]) is None
    assert repeated_reply(a, []) is None


# --- delivery choice -------------------------------------------------------------------


def test_every_emotion_has_deliveries() -> None:
    assert set(DELIVERIES) == set(Emotion)
    assert all(len(pool) >= 3 for pool in DELIVERIES.values())


def test_style_follows_mood_and_personality(case: Case) -> None:
    thomas = case.character("thomas")
    style = choose_style(random.Random(0), thomas, Emotion.NERVOUS, None, None, [])
    assert style.delivery in DELIVERIES[Emotion.NERVOUS]
    assert style.trait in thomas.personality.traits


def test_delivery_never_repeats_back_to_back(case: Case) -> None:
    rng = random.Random(42)
    rosa = case.character("rosa")
    last = None
    for _ in range(200):
        style = choose_style(rng, rosa, Emotion.AFRAID, None, last, [])
        assert style.delivery != last
        last = style.delivery


def test_style_is_reproducible_with_a_seed(case: Case) -> None:
    rosa = case.character("rosa")
    picks = [
        [choose_style(rng, rosa, Emotion.CALM, None, None, []).delivery for _ in range(5)]
        for rng in (random.Random(7), random.Random(7))
    ]
    assert picks[0] == picks[1]


def test_only_recent_replies_are_kept(case: Case) -> None:
    style = choose_style(
        random.Random(0), case.character("rosa"), Emotion.CALM, None, None, list("abcde")
    )
    assert style.recent_replies == ["c", "d", "e"]


# --- prompt ----------------------------------------------------------------------------


def lie_decision(case: Case) -> tuple[NPCDecision, NPCState]:
    thomas = case.character("thomas")
    state = NPCState.initial(case.id, thomas)
    return RulePolicy().decide(thomas, state, ask("alibi"), []), state


def test_turn_note_carries_style_mood_shift_and_recent_replies(case: Case) -> None:
    decision, _ = lie_decision(case)
    style = TurnStyle(
        delivery="answer too quickly, then trail off",
        trait="impulsive",
        previous_emotion=Emotion.CALM,
        recent_replies=["I was in bed with a headache all evening."],
    )
    note = NPCVoice.turn_note(decision, style)
    assert "How to say it this time: answer too quickly, then trail off." in note
    assert "Let this side of you show: impulsive." in note
    assert f"shifted from calm to {decision.emotion.value}" in note
    assert '- "I was in bed with a headache all evening."' in note
    assert "fresh words" in note  # cover story is facts, not a script


def test_no_mood_shift_line_when_mood_is_unchanged(case: Case) -> None:
    decision, _ = lie_decision(case)
    style = TurnStyle(delivery="x", previous_emotion=decision.emotion)
    assert "shifted" not in NPCVoice.turn_note(decision, style)


def test_already_told_facts_are_marked(case: Case) -> None:
    rosa = case.character("rosa")
    state = NPCState.initial(case.id, rosa)
    state.record_reveal(rosa.get_item("found_body"), "test")
    decision = RulePolicy().decide(rosa, state, ask(), [])
    system = NPCVoice(fake(), case).system_prompt(rosa, state, decision)
    line = next(ln for ln in system.splitlines() if "quarter past eleven" in ln)
    assert line.endswith("(you already told the detective this)")


# --- session ---------------------------------------------------------------------------


@pytest.fixture
def session(case: Case):
    npc = fake()
    s = GameSession(
        case, classifier_llm=fake(cls_json(topics=["alibi"])), npc_llm=npc, judge_llm=fair_judge()
    )
    return s, npc


async def test_repeated_reply_is_regenerated(session) -> None:
    s, npc = session
    first = "I was in bed with a headache all evening, constable."
    fresh = "Look, my head was splitting. I went up after dinner and that's that."
    npc.queue(first, "I was in bed with a headache all evening, constable!", fresh)
    await s.talk("thomas", "Where were you last night?")
    result = await s.talk("thomas", "I'll ask again: where were you?")
    assert result.repetition_retry
    assert result.reply == fresh
    assert "nearly the same" in last_prompt(npc)


async def test_only_one_retry_for_repetition(session) -> None:
    s, npc = session
    line = "I was in bed with a headache all evening, constable."
    npc.queue(line, line, line)
    await s.talk("thomas", "Where were you?")
    result = await s.talk("thomas", "Where were you?")
    assert result.repetition_retry
    assert result.reply == line  # accepted rather than looping or going silent
    assert len(npc.calls) == 3


async def test_mood_shift_reaches_the_prompt(session) -> None:
    s, npc = session
    await s.talk("thomas", "Where were you?")
    s.states["thomas"].emotion = Emotion.CALM
    await s.talk("thomas", "Where were you?")
    assert "Your mood has shifted from calm to" in last_prompt(npc)


def test_fallback_lines_vary_and_avoid_recent(case: Case) -> None:
    decision = NPCDecision(action=NPCAction.DEFLECT)
    rng = random.Random(0)
    lines = {fallback_line(decision, rng) for _ in range(50)}
    assert len(lines) > 1
    first = fallback_line(decision, random.Random(1))
    assert all(fallback_line(decision, random.Random(i), avoid=[first]) != first for i in range(20))


# --- sampling settings -----------------------------------------------------------------


def test_sampling_settings_are_sent() -> None:
    p = OpenAICompatibleProvider(
        LLMConfig(
            provider="ollama", model="qwen3:8b", temperature=0.8, top_p=0.9, presence_penalty=1.0
        )
    )
    params = p._params("hi", None, None, None, None)
    assert (params["temperature"], params["top_p"], params["presence_penalty"]) == (0.8, 0.9, 1.0)
    bare = OpenAICompatibleProvider(LLMConfig(provider="ollama", model="qwen3:8b"))
    assert (
        not {"temperature", "top_p", "presence_penalty"}
        & bare._params("hi", None, None, None, None).keys()
    )
