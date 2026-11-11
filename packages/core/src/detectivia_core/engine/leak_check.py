"""Step 5: verify the reply against the policy's decision.

An LLM judge checks two things in one call:

* **leaks**: the reply must not state or imply any withheld fact;
* **missing reveals**: the facts the policy decided to reveal must actually be said.

Small judges are noisy in both directions, so every claim must come with a quote from the
reply, and quotes are verified in code. A leak only counts if its quote is really in the
reply; a reveal only counts as delivered if its quote is.

The engine regenerates once on either failure. A persistent leak falls back to a rule-built
line; a persistent missing reveal is appended to the reply in the character's own words.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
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


class LeakVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore")
    leaked: list[_Quoted] = Field(default_factory=list)
    conveyed: list[_Quoted] = Field(default_factory=list)


@dataclass
class LeakCheckResult:
    leaked: list[KnowledgeItem] = field(default_factory=list)
    # Facts the policy decided to reveal that the reply failed to convey.
    missing: list[KnowledgeItem] = field(default_factory=list)
    # False when the check was skipped (nothing to check) or the judge failed.
    checked: bool = True

    @property
    def ok(self) -> bool:
        return not self.leaked and not self.missing


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def _normalize(text: str) -> str:
    # Curly quotes/apostrophes -> ASCII, so "doctor\u2019s" matches "doctor's".
    text = text.lower().translate(_QUOTES)
    text = re.sub(r"[^\w' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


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
    ) -> LeakCheckResult:
        if not withheld and not required:
            return LeakCheckResult(checked=False)
        try:
            verdict = await self.llm.generate_structured(
                _prompt(character_name, reply, withheld, allowed, required),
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
        )


def _prompt(
    name: str,
    reply: str,
    withheld: Sequence[KnowledgeItem],
    allowed: Sequence[KnowledgeItem],
    required: Sequence[KnowledgeItem],
) -> str:
    required_ids = {i.id for i in required}
    hidden = "\n".join(f"- {i.id}: {i.content}" for i in withheld) or "- (none)"
    must = "\n".join(f"- {i.id}: {i.content}" for i in required) or "- (none)"
    cover = [i.cover_story for i in withheld if isinstance(i, Secret) and i.cover_story]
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

Return JSON:
- "leaked": HIDDEN facts the reply states or clearly implies, each as {{"id", "quote"}}
  where "quote" is copied exactly from the reply. Vague evasions, denials, cover stories
  and allowed facts do NOT count. Usually empty.
- "conveyed": facts-to-convey that the reply gets across (wording may differ), each as
  {{"id", "quote"}} with the exact words from the reply that convey it.

Only use exact quotes from the reply. If there's no quote, don't list the item."""


_SYSTEM = (
    "You are a strict but fair continuity checker for a detective game. Answer with JSON only."
)
