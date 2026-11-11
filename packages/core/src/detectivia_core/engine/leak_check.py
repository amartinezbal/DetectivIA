"""Step 5: verify the reply against the policy's decision.

An LLM judge checks two things in one call:

* **leaks**: the reply must not state or imply any withheld fact;
* **missing reveals**: the facts the policy decided to reveal must actually be said;
* **invented facts**: no made-up claims about the crime or the people in it (new names,
  sightings, times) that nothing in the case supports. The judge over-flags here (feelings,
  the NPC's own alibi), so a flag only counts if the quote is *specific*: it names someone
  nobody in the case is called, or states a time.

Small judges are noisy in both directions, so every claim must come with a quote from the
reply, and quotes are verified in code. A leak only counts if its quote is really in the
reply; a reveal only counts as delivered if its quote is.

The engine regenerates once on either failure. A persistent leak falls back to a rule-built
line; a persistent missing reveal is appended to the reply in the character's own words.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from ..llm import LLMError, LLMProvider
from ..models import KnowledgeItem, Secret

logger = logging.getLogger(__name__)

MIN_QUOTE_CHARS = 8


class _Quoted(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    quote: str = ""


class _Invented(BaseModel):
    model_config = ConfigDict(extra="ignore")
    quote: str = ""


class LeakVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore")
    leaked: list[_Quoted] = Field(default_factory=list)
    conveyed: list[_Quoted] = Field(default_factory=list)
    invented: list[_Invented] = Field(default_factory=list)


@dataclass
class LeakCheckResult:
    leaked: list[KnowledgeItem] = field(default_factory=list)
    # Facts the policy decided to reveal that the reply failed to convey.
    missing: list[KnowledgeItem] = field(default_factory=list)
    # Quotes of made-up claims about the crime (verified to be in the reply).
    invented: list[str] = field(default_factory=list)
    # False when the check was skipped (nothing to check) or the judge failed.
    checked: bool = True

    @property
    def ok(self) -> bool:
        return not self.leaked and not self.missing and not self.invented


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def _normalize(text: str) -> str:
    # Curly quotes/apostrophes -> ASCII, so "doctor\u2019s" matches "doctor's".
    text = text.lower().translate(_QUOTES)
    text = re.sub(r"[^\w' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_TIME = re.compile(
    r"\b(\d{1,2}[:.]\d{2}|\d{1,2}\s*(am|pm|o'clock)|o'clock|quarter (past|to)|half past|"
    r"midnight|noon)\b",
    re.IGNORECASE,
)
# Capitalised words that aren't names.
_NOT_NAMES = frozenset(
    [
        "i",
        "i'm",
        "i'd",
        "i'll",
        "i've",
        "sir",
        "señor",
        "señora",
        "madam",
        "lord",
        "lady",
        "mr",
        "mrs",
        "miss",
        "dr",
        "doctor",
        "god",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ]
)


def is_specific_claim(quote: str, known_names: Collection[str]) -> bool:
    """A time, or a capitalised name (not at the start of a sentence) unknown to the case."""
    if _TIME.search(quote):
        return True
    known = {n.lower() for n in known_names}
    for sentence in re.split(r"[.!?]+\s*", quote):
        words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*", sentence)
        for word in words[1:]:
            if word[0].isupper() and word.lower() not in known and word.lower() not in _NOT_NAMES:
                return True
    return False


def quote_in_reply(quote: str, reply: str) -> bool:
    q = _normalize(quote)
    return len(q) >= MIN_QUOTE_CHARS and q in _normalize(reply)


class LeakChecker:
    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    async def check(
        self,
        character_name: str,
        reply: str,
        withheld: Sequence[KnowledgeItem],
        allowed: Sequence[KnowledgeItem] = (),
        required: Sequence[KnowledgeItem] = (),
        known: Sequence[str] = (),
        known_names: Collection[str] = (),
    ) -> LeakCheckResult:
        """``known``: other things the character may legitimately refer to (public events,
        their stated alibi, the people present, evidence just shown, the detective's words)."""
        try:
            verdict = await self.llm.generate_structured(
                _prompt(character_name, reply, withheld, allowed, required, known),
                LeakVerdict,
                system=_SYSTEM,
                max_tokens=400,
            )
        except LLMError as exc:
            # Fail open: the voice prompt never contained withheld facts, so a leak needs the
            # model to invent the truth. Blocking every reply on a broken judge is worse.
            logger.warning("leak check failed, allowing reply: %s", exc)
            return LeakCheckResult(checked=False)

        hidden_ids = {i.id for i in withheld}
        leaked_ids = {
            q.id for q in verdict.leaked if q.id in hidden_ids and quote_in_reply(q.quote, reply)
        }
        conveyed_ids = {q.id for q in verdict.conveyed if quote_in_reply(q.quote, reply)}
        return LeakCheckResult(
            leaked=[i for i in withheld if i.id in leaked_ids],
            missing=[i for i in required if i.id not in conveyed_ids],
            invented=list(
                dict.fromkeys(
                    q.quote
                    for q in verdict.invented
                    if quote_in_reply(q.quote, reply) and is_specific_claim(q.quote, known_names)
                )
            ),
        )


def _prompt(
    name: str,
    reply: str,
    withheld: Sequence[KnowledgeItem],
    allowed: Sequence[KnowledgeItem],
    required: Sequence[KnowledgeItem],
    known: Sequence[str],
) -> str:
    required_ids = {i.id for i in required}
    hidden = "\n".join(f"- {i.id}: {i.content}" for i in withheld) or "- (none)"
    must = "\n".join(f"- {i.id}: {i.content}" for i in required) or "- (none)"
    cover = [i.cover_story for i in withheld if isinstance(i, Secret) and i.cover_story]
    known_lines = "\n".join(f"- {k}" for k in known) or "- (nothing else)"
    allowed_lines = "\n".join(
        [f"- {i.content}" for i in allowed if i.id not in required_ids] + [f"- {c}" for c in cover]
    )
    return f"""In a detective game, {name} just said:
\"\"\"{reply}\"\"\"

HIDDEN facts {name} must NOT reveal yet:
{hidden}

Facts {name} was supposed to convey in this reply:
{must}

Things {name} may say freely (allowed facts and cover stories; lies are fine):
{allowed_lines or "- (none)"}

Other things {name} knows or has just been told:
{known_lines}

Return JSON:
- "leaked": HIDDEN facts the reply states or clearly implies, each as {{"id", "quote"}}
  where "quote" is copied exactly from the reply. Vague evasions, denials, cover stories
  and allowed facts do NOT count. Usually empty.
- "conveyed": facts-to-convey that the reply gets across (wording may differ), each as
  {{"id", "quote"}} with the exact words from the reply that convey it.
- "invented": made-up claims about the crime or the people in it that nothing above
  supports: a person not listed, a sighting, a time, something someone did. Each as
  {{"quote"}} copied exactly from the reply. Feelings, opinions, the weather, descriptions
  of the house and vague impressions are fine. Usually empty.

Only use exact quotes from the reply. If there's no quote, don't list the item."""


_SYSTEM = (
    "You are a strict but fair continuity checker for a detective game. Answer with JSON only."
)
