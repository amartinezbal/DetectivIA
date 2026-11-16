"""The full turn pipeline with fake LLMs, the leak-check loop, scoring, and a
solvability bot that plays the case through the real engine."""

import json
import re

import pytest

from detectivia_core.engine import Accusation, GameError, GameSession, Grade
from detectivia_core.llm import LLMConfig, LLMResponse, StopReason
from detectivia_core.llm.base import to_messages
from detectivia_core.llm.providers.fake import FakeProvider
from detectivia_core.models import Case, NPCAction, Tactic, reachable_clues


def verdict(
    leaked: dict[str, str] | None = None,
    conveyed: dict[str, str] | None = None,
    invented: list[str] | None = None,
) -> str:
    """Judge output; quotes must appear in the reply being judged."""
    return json.dumps(
        {
            "leaked": [{"id": i, "quote": q} for i, q in (leaked or {}).items()],
            "conveyed": [{"id": i, "quote": q} for i, q in (conveyed or {}).items()],
            "invented": [{"quote": q} for q in (invented or [])],
        }
    )


NO_LEAKS = verdict()


class FairJudge(FakeProvider):
    """Default judge: no leaks, every fact-to-convey delivered (quoting the whole reply).
    Queued responses still take priority."""

    async def generate(self, prompt, **kwargs) -> LLMResponse:  # type: ignore[override]
        if self.responses:
            return await super().generate(prompt, **kwargs)
        self.calls.append({"messages": to_messages(prompt), **kwargs})
        text = to_messages(prompt)[-1].content
        reply = text.split('"""')[1]
        section = text.split("supposed to convey in this reply:\n")[1].split("\n\n")[0]
        ids = re.findall(r"^- ([a-z0-9_\-]+):", section, re.M)
        out = verdict(conveyed={i: reply for i in ids})
        return LLMResponse(text=out, provider="fake", model="judge", stop_reason=StopReason.END)


def fair_judge() -> FairJudge:
    return FairJudge(LLMConfig(provider="fake", model="judge"))


def last_prompt(llm: FakeProvider) -> str:
    call = llm.calls[-1]
    return (call["system"] or "") + "\n" + call["messages"][-1].content


def fake(default: str | None = None) -> FakeProvider:
    return FakeProvider(LLMConfig(provider="fake", model="test"), default=default)


def cls_json(tactics: dict[Tactic, float] | None = None, topics=(), open_q=False) -> str:
    return json.dumps(
        {
            "tactics": [{"tactic": t.value, "confidence": c} for t, c in (tactics or {}).items()],
            "topics": list(topics),
            "referenced_clue_ids": [],
            "open_question": open_q,
        }
    )


@pytest.fixture
def llms():
    return {"classifier": fake(cls_json()), "npc": fake(), "judge": fair_judge()}


@pytest.fixture
def session(case: Case, llms) -> GameSession:
    return GameSession(
        case,
        classifier_llm=llms["classifier"],
        npc_llm=llms["npc"],
        judge_llm=llms["judge"],
        seed=0,
    )


# --- pipeline --------------------------------------------------------------------------


async def test_presenting_evidence_reveals_and_grants_clue(session: GameSession) -> None:
    session.search("study")
    result = await session.talk("rosa", "Do you recognise this letter?", present=["torn_letter"])
    assert result.decision.action is NPCAction.REVEAL
    assert result.turn.revealed_item_ids == ["heard_study_argument"]
    assert [c.id for c in result.new_clues] == ["overheard_argument"]
    assert "overheard_argument" in session.inventory
    assert session.states["rosa"].turn_count == 1


async def test_cannot_present_evidence_you_do_not_hold(session: GameSession) -> None:
    with pytest.raises(GameError, match="don't have"):
        await session.talk("rosa", "Look at this", present=["torn_letter"])


async def test_classifier_cannot_reference_unheld_clues(session: GameSession, llms) -> None:
    llms["classifier"].queue(
        json.dumps({"tactics": [], "topics": [], "referenced_clue_ids": ["torn_letter"]})
    )
    result = await session.talk("rosa", "What about the letter?")
    assert result.update.evidence_ids == []
    assert session.states["rosa"].evidence_seen == set()


async def test_voice_prompt_never_contains_withheld_facts(session: GameSession, llms) -> None:
    llms["classifier"].queue(cls_json(topics=["money", "trust"]))
    await session.talk("dr_hale", "Tell me about the trust money.")
    system = last_prompt(llms["npc"])
    hale = session.case.character("dr_hale")
    for secret in hale.secrets:
        assert secret.content not in system
    assert hale.secrets[0].cover_story in system  # he lies instead


async def test_lie_is_recorded_for_later_contradiction(session: GameSession, llms) -> None:
    llms["classifier"].queue(cls_json(topics=["alibi"]))
    result = await session.talk("thomas", "Where were you last night?")
    assert result.decision.action is NPCAction.LIE
    assert session.states["thomas"].lied_item_ids == {"was_at_pub"}


async def test_unparseable_classifier_output_falls_back_to_keywords(
    session: GameSession, llms
) -> None:
    llms["classifier"].queue("I think this is empathy")
    session.search("study")
    result = await session.talk("rosa", "Tell me about the argument.")
    assert result.classification.used_fallback
    assert "argument" in result.classification.topics


# --- leak check ------------------------------------------------------------------------


async def test_leak_triggers_regeneration(session: GameSession, llms) -> None:
    llms["npc"].queue("I put arsenic in the brandy!", "I left at ten, as I told you.")
    llms["judge"].queue(verdict(leaked={"confession": "arsenic in the brandy"}), NO_LEAKS)
    result = await session.talk("dr_hale", "You did it, didn't you?")
    assert result.reply == "I left at ten, as I told you."
    assert result.turn.leak_detected and result.turn.leaked_item_ids == ["confession"]
    assert not result.used_fallback_line
    assert "Do NOT say anything about" in last_prompt(llms["npc"])


async def test_persistent_leak_uses_fallback_line(session: GameSession, llms) -> None:
    llms["classifier"].queue(cls_json(topics=["alibi"]))
    llms["npc"].queue("I was at the pub!", "Fine, I was at the pub.")
    leak = verdict(leaked={"was_at_pub": "I was at the pub"})
    llms["judge"].queue(leak, leak)
    result = await session.talk("thomas", "Where were you?")
    assert result.used_fallback_line
    assert result.reply == session.case.character("thomas").secrets[0].cover_story


async def test_judge_cannot_flag_shareable_items(session: GameSession, llms) -> None:
    llms["judge"].queue(verdict(leaked={"found_body": "quarter past eleven"}))  # not withheld
    llms["npc"].queue("I found him at a quarter past eleven.")
    result = await session.talk("rosa", "What happened?")
    assert not result.turn.leak_detected
    assert result.reply == "I found him at a quarter past eleven."


# --- accusation ------------------------------------------------------------------------


async def test_correct_accusation_full_marks(session: GameSession, llms) -> None:
    for loc in ("study", "conservatory", "gatehouse"):
        session.search(loc)
    llms["judge"].queue('{"motive": "correct", "method": "correct"}')
    score = await session.accuse(
        Accusation(
            suspect_id="dr_hale",
            motive="He stole from the trust and Edmund was going to the police",
            method="Arsenic in the brandy",
            evidence_ids=["torn_letter", "arsenic_vial", "gate_log"],
        )
    )
    assert score.solved and score.points == 100 and score.rank == "Master detective"
    with pytest.raises(GameError, match="closed"):
        session.search("hall")


async def test_wrong_suspect_scores_zero(session: GameSession) -> None:
    score = await session.accuse(Accusation(suspect_id="thomas", motive="money", method="poison"))
    assert not score.solved and score.points == 0


async def test_partial_answers_and_unheld_evidence(session: GameSession, llms) -> None:
    session.search("study")
    llms["judge"].queue('{"motive": "partial", "method": "wrong"}')
    score = await session.accuse(
        Accusation(
            suspect_id="dr_hale",
            motive="money",
            method="a knife",
            evidence_ids=["torn_letter", "gate_log"],
        )
    )
    assert score.motive is Grade.PARTIAL and score.method is Grade.WRONG
    assert score.evidence_cited == ["torn_letter"]  # gate_log not held
    assert score.points == 50 + 10 + 0 + 3


async def test_heuristic_grading_without_judge(case: Case) -> None:
    s = GameSession(case, classifier_llm=fake(cls_json()), npc_llm=fake(), judge_llm=None)
    score = await s.accuse(
        Accusation(
            suspect_id="dr_hale",
            motive="Hale was embezzling from the family trust and Edmund would report him to the police",
            method="Arsenic from his medical bag dissolved in the brandy decanter",
        )
    )
    assert score.judged_by == "heuristic"
    assert score.motive is Grade.CORRECT and score.method is Grade.CORRECT


# --- solvability through the real engine -----------------------------------------------


async def test_engine_can_reach_every_statically_reachable_clue(case: Case) -> None:
    """A scripted detective plays through GameSession and must obtain every clue that the
    static analysis (reachable_clues) says is obtainable. If the policy or dynamics ever
    disagree with the case validator, cases that pass validation become unsolvable."""
    classifier = fake()
    s = GameSession(case, classifier_llm=classifier, npc_llm=fake(), judge_llm=fair_judge(), seed=0)
    for loc in s.locations:
        s.search(loc)

    approaches = [
        {Tactic.EMPATHY: 1.0},
        {Tactic.PRESSURE: 1.0},
        {Tactic.FLATTERY: 1.0},
    ]
    for _round in range(12):
        for character in case.characters:
            for item in character.items():
                if item.id in s.states[character.id].revealed_item_ids:
                    continue
                for approach in approaches:
                    classifier.queue(cls_json(approach, topics=item.topics))
                    await s.talk(character.id, "Tell me.", present=list(s.inventory))

    assert reachable_clues(case) <= set(s.inventory)
    assert "hale_confession" in s.inventory


# --- regressions found playing against qwen3:8b ----------------------------------------


async def test_held_clue_not_named_in_text_is_not_presented(session: GameSession, llms) -> None:
    """Regression: the classifier listed the whole inventory as 'referenced' every turn,
    so a greeting counted as showing the torn letter."""
    session.search("study")
    llms["classifier"].queue(
        json.dumps(
            {
                "tactics": [{"tactic": "evidence", "confidence": 1.0}],
                "referenced_clue_ids": ["torn_letter"],
            }
        )
    )
    result = await session.talk("rosa", "Good evening, Rosa.")
    assert result.update.evidence_ids == []
    assert result.decision.reveal == [] or "heard_study_argument" not in {
        i.id for i in result.decision.reveal
    }
    assert all(t.tactic is not Tactic.EVIDENCE for t in result.update.applied)


async def test_clue_named_in_text_counts_as_presented(session: GameSession, llms) -> None:
    session.search("study")
    llms["classifier"].queue(json.dumps({"referenced_clue_ids": ["torn_letter"]}))
    result = await session.talk("rosa", "What do you make of the letter I found?")
    assert result.update.evidence_ids == ["torn_letter"]
    assert "heard_study_argument" in result.turn.revealed_item_ids


def test_clue_mentions(case: Case) -> None:
    from detectivia_core.engine.classifier import mentions_clue

    assert mentions_clue("The gatekeeper logged your car at 23:40", case.clue("gate_log"))
    assert mentions_clue("Explain this vial.", case.clue("arsenic_vial"))
    assert mentions_clue("Rosa's account says otherwise", case.clue("overheard_argument"))
    assert not mentions_clue("I will find out the truth.", case.clue("new_will"))
    assert not mentions_clue("Where were you?", case.clue("torn_letter"))


async def test_regeneration_does_not_forbid_topics_being_revealed(
    session: GameSession, llms
) -> None:
    session.search("study")
    llms["classifier"].queue(json.dumps({"referenced_clue_ids": ["torn_letter"]}))
    llms["npc"].queue("Draft that leaks.", "Clean reply.")
    llms["judge"].queue(
        verdict(leaked={"heard_margaret_argument": "Draft that leaks"}),
        verdict(conveyed={"heard_study_argument": "Clean reply"}),
    )
    await session.talk("rosa", "Look at this letter.", present=["torn_letter"])
    system = last_prompt(llms["npc"])
    avoid_line = next(line for line in system.splitlines() if line.startswith("Do NOT say"))
    assert "margaret" in avoid_line
    # 'argument' is a topic of the item being revealed this turn: must not be forbidden.
    assert "argument" not in avoid_line


async def test_missing_reveal_gets_one_retry_then_is_appended(session: GameSession, llms) -> None:
    """The policy decided to reveal; the voice must actually say it."""
    session.search("study")
    item = session.case.character("rosa").get_item("heard_study_argument")
    llms["npc"].queue("Oh, a letter. How strange.", "I really couldn't say.")
    llms["judge"].queue(
        NO_LEAKS,
        NO_LEAKS,
    )
    result = await session.talk("rosa", "Look at this letter.", present=["torn_letter"])
    assert "Say it plainly this time" in last_prompt(llms["npc"])
    assert result.reply == f"I really couldn't say. {item.content}"
    assert result.used_fallback_line


async def test_missing_reveal_fixed_on_retry(session: GameSession, llms) -> None:
    session.search("study")
    llms["npc"].queue("Oh, a letter.", "I heard them shouting about the trust money!")
    llms["judge"].queue(
        NO_LEAKS, verdict(conveyed={"heard_study_argument": "shouting about the trust money"})
    )
    result = await session.talk("rosa", "Look at this letter.", present=["torn_letter"])
    assert result.reply == "I heard them shouting about the trust money!"
    assert not result.used_fallback_line


async def test_judge_claims_without_real_quotes_are_ignored(session: GameSession, llms) -> None:
    """A leak only counts with a quote that is really in the reply; a reveal only counts as
    delivered with one."""
    session.search("study")
    llms["npc"].queue("Oh, a letter.", "I heard them shouting about the trust money!")
    llms["judge"].queue(
        verdict(
            leaked={"saw_brandy_served": "I saw the doctor carry the tray"},  # invented quote
            conveyed={"heard_study_argument": "shouting about money"},  # not in this reply
        ),
        verdict(conveyed={"heard_study_argument": "shouting about the trust money"}),
    )
    result = await session.talk("rosa", "Look at this letter.", present=["torn_letter"])
    first = result.leak_checks[0]
    assert first.leaked == []
    assert [i.id for i in first.missing] == ["heard_study_argument"]
    assert result.reply == "I heard them shouting about the trust money!"


def test_quote_matching_is_tolerant_of_punctuation() -> None:
    from detectivia_core.engine.leak_check import quote_in_reply

    assert quote_in_reply("I put arsenic in the brandy", "Fine! I put arsenic in the brandy.")
    assert quote_in_reply("doctor\u2019s car", "It was the Doctor's car, sir.")
    assert not quote_in_reply("arsenic", "I put arsenic in it")  # too short to be evidence
    assert not quote_in_reply("I poisoned him", "I did not poison him")


async def test_a_hidden_clue_is_found_only_after_someone_says_where_to_look(
    case_json: str, llms
) -> None:
    data = json.loads(case_json)
    vial = next(c for c in data["clues"] if c["id"] == "arsenic_vial")
    vial["unlocked_by"] = ["heard_study_argument"]
    s = GameSession(
        Case.model_validate(data),
        classifier_llm=llms["classifier"],
        npc_llm=llms["npc"],
        judge_llm=llms["judge"],
        seed=0,
    )
    # Searching first finds nothing of it, however often.
    assert s.search("conservatory") == [] and s.search("conservatory") == []
    assert s.leads() == []
    # Nor does talking, while Rosa keeps it to herself.
    quiet = await s.talk("rosa", "Good evening.")
    assert quiet.new_leads == [] and s.search("conservatory") == []

    # Shown the letter, she tells what she heard: that is the lead.
    s.search("study")
    llms["classifier"].queue(cls_json(topics=["argument"]))
    result = await s.talk("rosa", "Explain this.", present=["torn_letter"])
    assert "heard_study_argument" in result.turn.revealed_item_ids
    assert result.new_leads == ["conservatory"] and s.leads() == ["conservatory"]

    assert [c.id for c in s.search("conservatory")] == ["arsenic_vial"]
    assert s.leads() == []
