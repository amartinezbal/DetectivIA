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
    detect_language,
    least_repetitive,
    repeated_reply,
    wrong_language,
)
from detectivia_core.engine.voice import NPCVoice, fallback_line
from detectivia_core.llm import LLMConfig
from detectivia_core.llm.providers.ollama import OllamaProvider
from detectivia_core.models import Case, Emotion, NPCAction, NPCState, Tactic

from .test_reveal_rules import ask
from .test_session import NO_LEAKS, cls_json, fair_judge, fake, last_prompt, verdict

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


async def test_repetition_retries_are_bounded_and_keep_the_least_repetitive(session) -> None:
    s, npc = session
    first = "I was in bed with a headache all evening, constable."
    npc.queue(
        first,
        "I was in bed with a headache all evening, constable!",  # near-identical
        "I was in bed with a headache all evening, I swear it.",  # still close
        "I was in bed with a headache all evening, I swear it to you.",  # still close
    )
    await s.talk("thomas", "Where were you?")
    result = await s.talk("thomas", "Where were you?")
    assert result.repetition_retry
    assert len(npc.calls) == 4  # first turn + draft + two retries, then it stops
    assert result.reply == "I was in bed with a headache all evening, I swear it to you."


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
    p = OllamaProvider(
        LLMConfig(
            provider="ollama", model="qwen3:8b", temperature=0.8, top_p=0.9, presence_penalty=1.0
        )
    )
    options = p._payload("hi", None, None, None, None)["options"]
    assert (options["temperature"], options["top_p"], options["presence_penalty"]) == (
        0.8,
        0.9,
        1.0,
    )
    bare = OllamaProvider(LLMConfig(provider="ollama", model="qwen3:8b"))
    assert (
        not {"temperature", "top_p", "presence_penalty"}
        & bare._payload("hi", None, None, None, None)["options"].keys()
    )


# --- mood follows personality and state -------------------------------------------------


@pytest.mark.parametrize(
    ("cid", "expected"),
    [("rosa", Emotion.AFRAID), ("lady_margaret", Emotion.ANGRY), ("dr_hale", Emotion.ANGRY)],
)
def test_threats_frighten_the_timid_and_anger_the_proud(case: Case, cid, expected) -> None:
    character = case.character(cid)
    state = NPCState.initial(case.id, character)
    state.fear = 0.3
    d = RulePolicy().decide(character, state, ask(tactics={Tactic.THREAT: 1.0}), [])
    assert d.emotion is expected


def test_moderate_fear_and_suspicion_show(case: Case) -> None:
    margaret = case.character("lady_margaret")
    state = NPCState.initial(case.id, margaret)
    state.fear, state.suspicion = 0.55, 0.1
    assert RulePolicy().decide(margaret, state, ask(), []).emotion is Emotion.NERVOUS
    state.fear, state.suspicion = 0.1, 0.55
    assert RulePolicy().decide(margaret, state, ask(), []).emotion is Emotion.DEFENSIVE


def test_timid_character_refuses_in_fear_not_anger(case: Case) -> None:
    rosa = case.character("rosa")
    state = NPCState.initial(case.id, rosa)
    state.suspicion, state.fear, state.shutdown_turns_left = 0.95, 0.2, 1
    assert RulePolicy().decide(rosa, state, ask(), []).emotion is Emotion.AFRAID


# --- no made-up people or facts ---------------------------------------------------------


def test_prompt_lists_everyone_in_the_house(case: Case) -> None:
    rosa = case.character("rosa")
    state = NPCState.initial(case.id, rosa)
    system = NPCVoice(fake(), case).system_prompt(
        rosa, state, RulePolicy().decide(rosa, state, ask(), [])
    )
    for other in case.characters:
        if other.id != "rosa":
            assert f"- {other.name}:" in system
    assert "never mention other names" in system


async def test_invented_claim_is_regenerated(session) -> None:
    s, npc = session
    judge = s.leak_checker.llm
    npc.queue("I saw Lady Beatrice leave the study before ten.", "It was a long night, sir.")
    judge.queue(verdict(invented=["I saw Lady Beatrice leave the study"]), NO_LEAKS)
    result = await s.talk("rosa", "Anything troubling you?")
    assert result.reply == "It was a long night, sir."
    assert result.leak_checks[0].invented == ["I saw Lady Beatrice leave the study"]
    assert "made things up" in last_prompt(npc)


async def test_persistent_invention_falls_back_to_safe_line(session) -> None:
    s, npc = session
    judge = s.leak_checker.llm
    npc.queue("Lady Beatrice did it, I saw her!", "Lady Beatrice, I tell you!")
    judge.queue(
        verdict(invented=["Lady Beatrice did it"]), verdict(invented=["Lady Beatrice, I tell you"])
    )
    result = await s.talk("rosa", "Who did it?")
    assert result.used_fallback_line
    assert "Beatrice" not in result.reply


async def test_invented_claims_need_a_real_quote(session) -> None:
    s, npc = session
    npc.queue("The storm was dreadful tonight, sir.")
    s.leak_checker.llm.queue(verdict(invented=["I saw the doctor in the garden"]))
    result = await s.talk("rosa", "How are you?")
    assert result.leak_checks[0].ok
    assert result.reply == "The storm was dreadful tonight, sir."


async def test_judge_knows_what_the_npc_was_just_shown(session) -> None:
    s, _ = session
    s.search("study")
    await s.talk("rosa", "Look at this letter.", present=["torn_letter"])
    prompt = s.leak_checker.llm.calls[-1]["messages"][-1].content
    assert "Evidence just shown: Half-burnt letter" in prompt
    assert 'The detective just said: "Look at this letter."' in prompt


def test_prompt_pins_the_reply_language(case: Case) -> None:
    rosa = case.character("rosa")
    state = NPCState.initial(case.id, rosa)
    system = NPCVoice(fake(), case).system_prompt(
        rosa, state, RulePolicy().decide(rosa, state, ask(), [])
    )
    assert "always reply in English" in system


# --- language guard ---------------------------------------------------------------------


def test_detects_the_drift_qwen3_actually_produced() -> None:
    spanish = "Señor, no escuché nada. Estaba ocupada en la cocina, pero no sé qué pasó."
    english = (
        "I didn't hear anything, señor. I was busy in the kitchen, but I don't know what happened."
    )
    assert detect_language(spanish) == "es"
    assert wrong_language(spanish, "en")
    assert not wrong_language(english, "en")  # a word of Spanish is in character
    assert not wrong_language("Sí.", "en")  # too short to judge
    assert not wrong_language(spanish, "xx")  # unknown target language: never block


async def test_wrong_language_is_regenerated(session) -> None:
    s, npc = session
    npc.queue(
        "Señor, no escuché nada. Estaba en la cocina, pero no sé qué pasó.",
        "I heard nothing, señor. I was in the kitchen the whole time.",
    )
    result = await s.talk("rosa", "Did you hear anything?")
    assert result.language_retry
    assert result.reply == "I heard nothing, señor. I was in the kitchen the whole time."
    assert "was not in English" in last_prompt(npc)


async def test_persistent_wrong_language_falls_back(session) -> None:
    s, npc = session
    spanish = "Señor, no escuché nada. Estaba en la cocina, pero no sé qué pasó."
    npc.queue(spanish, spanish, spanish)
    result = await s.talk("rosa", "Did you hear anything?")
    assert result.used_fallback_line
    assert not wrong_language(result.reply, "en")
    assert len(npc.calls) == 3


def test_least_repetitive_draft_is_chosen() -> None:
    recent = ["I was in bed with a headache all evening."]
    drafts = ["I was in bed with a headache all evening!", "In bed. Headache. That's all there is."]
    assert least_repetitive(drafts, recent) == drafts[1]


def test_short_spanish_reply_is_caught() -> None:
    """Regression: only two Spanish markers, missed by the first version of the guard."""
    assert wrong_language("Señor, no escuché nada. Estaba ocupada en la cocina...", "en")


def test_only_specific_inventions_count() -> None:
    from detectivia_core.engine.leak_check import is_specific_claim

    names = {"rosa", "vidal", "julian", "hale", "thomas", "margaret", "ashcombe", "edmund"}
    assert is_specific_claim("I saw Lady Beatrice leave the study", names)  # unknown name
    assert is_specific_claim("it was at a quarter to ten", names)  # a time
    assert is_specific_claim("he left at 10:30", names)
    assert not is_specific_claim("I did not know what to do.", names)  # a feeling
    assert not is_specific_claim("I told Rosa I was going to bed.", names)  # known person
    assert not is_specific_claim("Señor, I was bringing the late tray.", names)


async def test_judge_flagging_a_feeling_does_not_cost_a_retry(session) -> None:
    s, npc = session
    npc.queue("I did not know what to do, sir. It was horrible.")
    s.leak_checker.llm.queue(verdict(invented=["I did not know what to do"]))
    result = await s.talk("rosa", "How did you feel?")
    assert result.leak_checks[0].ok
    assert len(npc.calls) == 1


def test_fallback_lines_follow_the_language_of_the_case() -> None:
    import random

    from detectivia_core.engine.variety import fallback_choice
    from detectivia_core.models import NPCAction

    rng = random.Random(0)
    spanish = fallback_choice(NPCAction.REFUSE, rng, language="es")
    assert (
        detect_language(spanish + " " + fallback_choice(NPCAction.DEFLECT, rng, language="es"))
        == "es"
    )
    # A language with no lines of its own falls back on English.
    assert fallback_choice(NPCAction.REFUSE, rng, language="fr").isascii()
