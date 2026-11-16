"""The structural skeleton of a case, built by code from the difficulty parameters.

The LLM never decides *structure*: who the killer is, which clue proves what, who holds
which testimony and under which condition they give it up. Code does, so that every
generated case is referentially valid and solvable by construction, and so that the
difficulty knobs mean exactly what they say. The LLM then writes the fiction for each
slot (see ``stages.py``).

Everything here uses slot ids ("s0", "c_motive", "s0_confession"). Real ids are derived
from the names the LLM invents and substituted at assembly time.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from detectivia_core.models import CharacterRole, Disclosure, Metric, TruthAspect

from .difficulty import DifficultyParams, EvidenceMode

ASPECTS = (TruthAspect.MOTIVE, TruthAspect.MEANS, TruthAspect.OPPORTUNITY)

Condition = dict[str, Any]


class ClueRole(StrEnum):
    REQUIRED = "required"  # proves motive, means or opportunity against the killer
    PROMPT = "prompt"  # object that gets a witness talking when shown
    MISLEADING = "misleading"  # makes an innocent suspect look guilty
    DEBUNK = "debunk"  # clears that suspect
    CONFESSION = "confession"


class ItemRole(StrEnum):
    SMALLTALK = "smalltalk"
    OBSERVATION = "observation"  # guarded colour, no clue
    WARMUP = "warmup"  # must come out before the same person's testimony
    TESTIMONY = "testimony"  # hands over a required clue
    HANDOVER = "handover"  # hands over a prompt clue
    MOTIVE_SECRET = "motive_secret"
    CONFESSION = "confession"
    HERRING_SECRET = "herring_secret"
    PRIVATE_SECRET = "private_secret"
    LEAD = "lead"  # tells the detective where to search for a hidden clue


@dataclass
class CharSlot:
    slot: str
    role: CharacterRole
    lever: Metric  # what makes them open up: trust (rapport) or fear (pressure, evidence)
    is_killer: bool = False
    herring: str | None = None
    alibi_truthful: bool = True


@dataclass
class ClueSlot:
    slot: str
    role: ClueRole
    searchable: bool
    aspect: TruthAspect | None = None
    holder: str | None = None  # character whose item hands it over (when not searchable)
    about: str | None = None  # prompt: the required clue it unlocks; herring clues: the herring
    implicates: list[str] = field(default_factory=list)
    exonerates: list[str] = field(default_factory=list)
    establishes: list[TruthAspect] = field(default_factory=list)

    @property
    def required(self) -> bool:
        return self.role is ClueRole.REQUIRED


@dataclass
class ItemSlot:
    slot: str
    owner: str
    role: ItemRole
    disclosure: Disclosure
    condition: Condition
    clue: str | None = None
    herring: str | None = None
    unlocks: str | None = None  # a lead: the hidden clue it points the detective to

    @property
    def is_secret(self) -> bool:
        return self.disclosure is Disclosure.SECRET


@dataclass
class HerringSlot:
    slot: str
    target: str
    misleading: str
    debunk: str


@dataclass
class Blueprint:
    params: DifficultyParams
    characters: list[CharSlot]
    clues: list[ClueSlot]
    items: list[ItemSlot]
    herrings: list[HerringSlot]

    @property
    def killer(self) -> CharSlot:
        return next(c for c in self.characters if c.is_killer)

    def character(self, slot: str) -> CharSlot:
        return next(c for c in self.characters if c.slot == slot)

    def clue(self, slot: str) -> ClueSlot:
        return next(c for c in self.clues if c.slot == slot)

    def items_of(self, owner: str) -> list[ItemSlot]:
        return [i for i in self.items if i.owner == owner]

    def lead_to(self, clue: str) -> ItemSlot | None:
        """The item that tells the detective where to look for this clue, if it is hidden."""
        return next((i for i in self.items if i.unlocks == clue), None)

    def required_clue(self, aspect: TruthAspect) -> ClueSlot:
        return next(c for c in self.clues if c.required and c.aspect is aspect)


# --- condition helpers (plain JSON, slot ids) -------------------------------------------


def threshold(metric: Metric, value: float) -> Condition:
    value = round(max(0.3, min(0.9, value)), 2)
    return {"type": "threshold", "metric": metric.value, "op": "gte", "value": value}


def evidence(clue_slot: str) -> Condition:
    return {"type": "evidence_presented", "clue_id": clue_slot}


def revealed(item_slot: str) -> Condition:
    return {"type": "knowledge_revealed", "knowledge_id": item_slot}


def all_of(*conditions: Condition) -> Condition:
    return (
        conditions[0] if len(conditions) == 1 else {"type": "all_of", "conditions": [*conditions]}
    )


def any_of(*conditions: Condition) -> Condition:
    return (
        conditions[0] if len(conditions) == 1 else {"type": "any_of", "conditions": [*conditions]}
    )


def gated(lever: Metric, gate: float, prompt_clue: str, mode: EvidenceMode) -> Condition:
    """Condition for a guarded testimony, given the object that jogs the witness."""
    if mode == "either":  # rapport OR the evidence
        return any_of(threshold(lever, gate), evidence(prompt_clue))
    if mode == "mixed":  # a lot of rapport, OR the evidence plus a little
        return any_of(
            threshold(lever, gate + 0.15),
            all_of(evidence(prompt_clue), threshold(lever, gate - 0.15)),
        )
    return all_of(evidence(prompt_clue), threshold(lever, gate))  # both


# --- construction -----------------------------------------------------------------------


def build_blueprint(params: DifficultyParams, rng: random.Random) -> Blueprint:
    p = params
    chars: list[CharSlot] = []
    clues: list[ClueSlot] = []
    items: list[ItemSlot] = []
    herrings: list[HerringSlot] = []

    suspects = [f"s{i}" for i in range(p.suspects)]
    witnesses = [f"w{i}" for i in range(p.witnesses)]
    killer = rng.choice(suspects)
    innocents = [s for s in suspects if s != killer]
    targets = rng.sample(innocents, p.red_herrings)

    for s in suspects:
        lever = Metric.FEAR if s == killer or rng.random() < 0.4 else Metric.TRUST
        chars.append(
            CharSlot(
                s,
                CharacterRole.SUSPECT,
                lever,
                is_killer=s == killer,
                alibi_truthful=s != killer and s not in targets,
            )
        )
    for w in witnesses:
        lever = Metric.TRUST if rng.random() < 0.75 else Metric.FEAR
        chars.append(CharSlot(w, CharacterRole.WITNESS, lever))
    by_slot = {c.slot: c for c in chars}

    for c in chars:
        items.append(
            ItemSlot(
                f"{c.slot}_smalltalk",
                c.slot,
                ItemRole.SMALLTALK,
                Disclosure.VOLUNTEERED,
                {"type": "always"},
            )
        )

    # The three required clues. Some are found by searching, some must be coaxed out.
    testimonial = set(rng.sample(list(ASPECTS), p.testimonial_required))
    # Witnesses hold testimony first, then innocent suspects (those without a herring first).
    holders = witnesses + [s for s in innocents if s not in targets] + targets
    non_killers = witnesses + innocents
    holder_count = 0
    for aspect in ASPECTS:
        slot = f"c_{aspect.value}"
        establishes = [aspect]
        if aspect is TruthAspect.OPPORTUNITY:
            establishes.append(TruthAspect.ALIBI_BREAK)
        if aspect not in testimonial:
            clues.append(
                ClueSlot(
                    slot,
                    ClueRole.REQUIRED,
                    True,
                    aspect,
                    implicates=[killer],
                    establishes=establishes,
                )
            )
            continue

        holder = holders[holder_count % len(holders)]
        holder_count += 1
        lever = by_slot[holder].lever
        clues.append(
            ClueSlot(
                slot,
                ClueRole.REQUIRED,
                False,
                aspect,
                holder=holder,
                implicates=[killer],
                establishes=establishes,
            )
        )
        # The object that jogs the witness. At chain depth 2 it is itself held by someone.
        prompt = f"p_{aspect.value}"
        giver = None
        if p.chain_depth >= 2:
            giver = rng.choice([c for c in non_killers if c != holder])
        clues.append(
            ClueSlot(prompt, ClueRole.PROMPT, giver is None, aspect, holder=giver, about=slot)
        )
        if giver:
            items.append(
                ItemSlot(
                    f"{giver}_handover_{aspect.value}",
                    giver,
                    ItemRole.HANDOVER,
                    Disclosure.GUARDED,
                    threshold(by_slot[giver].lever, p.gate - 0.1),
                    clue=prompt,
                )
            )
        condition = gated(lever, p.gate, prompt, p.evidence_mode)
        if p.chain_depth >= 1:
            warmup = f"{holder}_warmup"
            if not any(i.slot == warmup for i in items):
                items.append(
                    ItemSlot(
                        warmup,
                        holder,
                        ItemRole.WARMUP,
                        Disclosure.GUARDED,
                        threshold(lever, p.gate - 0.15),
                    )
                )
            condition = all_of(revealed(warmup), condition)
        items.append(
            ItemSlot(
                f"{holder}_testimony_{aspect.value}",
                holder,
                ItemRole.TESTIMONY,
                Disclosure.GUARDED,
                condition,
                clue=slot,
            )
        )

    # The killer: admits the motive when cornered with it, then confesses.
    motive_gate = p.gate - 0.1 if p.evidence_mode == "either" else p.gate
    motive_secret = f"{killer}_motive"
    items.append(
        ItemSlot(
            motive_secret,
            killer,
            ItemRole.MOTIVE_SECRET,
            Disclosure.SECRET,
            all_of(evidence("c_motive"), threshold(Metric.FEAR, motive_gate)),
        )
    )
    clues.append(
        ClueSlot(
            "c_confession",
            ClueRole.CONFESSION,
            False,
            holder=killer,
            implicates=[killer],
            establishes=[TruthAspect.IDENTITY, *ASPECTS],
        )
    )
    items.append(
        ItemSlot(
            f"{killer}_confession",
            killer,
            ItemRole.CONFESSION,
            Disclosure.SECRET,
            all_of(
                revealed(motive_secret),
                evidence("c_means"),
                evidence("c_opportunity"),
                threshold(Metric.FEAR, p.gate + 0.15),
            ),
            clue="c_confession",
        )
    )

    # Red herrings: an innocent suspect with a guilty-looking secret and a false alibi.
    for n, target in enumerate(targets):
        h = HerringSlot(f"h{n}", target, f"m{n}", f"d{n}")
        herrings.append(h)
        by_slot[target].herring = h.slot
        clues.append(
            ClueSlot(
                h.misleading,
                ClueRole.MISLEADING,
                True,
                about=h.slot,
                implicates=[target],
                establishes=[TruthAspect.MOTIVE],
            )
        )
        clues.append(ClueSlot(h.debunk, ClueRole.DEBUNK, True, about=h.slot, exonerates=[target]))
        items.append(
            ItemSlot(
                f"{target}_secret",
                target,
                ItemRole.HERRING_SECRET,
                Disclosure.SECRET,
                any_of(evidence(h.debunk), threshold(by_slot[target].lever, p.gate)),
                herring=h.slot,
            )
        )

    # Everyone else gets something of their own to hide or hold back.
    for c in chars:
        if len([i for i in items if i.owner == c.slot]) > 1:
            continue
        if c.role is CharacterRole.SUSPECT:
            items.append(
                ItemSlot(
                    f"{c.slot}_secret",
                    c.slot,
                    ItemRole.PRIVATE_SECRET,
                    Disclosure.SECRET,
                    threshold(c.lever, p.gate - 0.05),
                )
            )
        else:
            items.append(
                ItemSlot(
                    f"{c.slot}_observation",
                    c.slot,
                    ItemRole.OBSERVATION,
                    Disclosure.GUARDED,
                    threshold(c.lever, p.gate - 0.15),
                )
            )

    # Leads: some clues are not found by a first search. Someone has to say where to look.
    # Decided last, so the choices above are the same with or without them.
    hideable = [
        c
        for c in clues
        if c.searchable and c.role in (ClueRole.REQUIRED, ClueRole.MISLEADING, ClueRole.DEBUNK)
    ]
    for clue in rng.sample(hideable, min(p.hidden_clues, len(hideable))):
        # Not the person the clue is about: nobody points at evidence against themselves.
        about = next((h.target for h in herrings if h.slot == clue.about), None)
        givers = [c for c in non_killers if c != about]
        if not givers:
            continue
        fewest = min(len([i for i in items if i.owner == g]) for g in givers)
        giver = rng.choice([g for g in givers if len([i for i in items if i.owner == g]) == fewest])
        items.append(
            ItemSlot(
                f"{giver}_lead_{clue.slot}",
                giver,
                ItemRole.LEAD,
                Disclosure.GUARDED,
                threshold(by_slot[giver].lever, p.gate - 0.15),
                unlocks=clue.slot,
            )
        )

    return Blueprint(p, chars, clues, items, herrings)
