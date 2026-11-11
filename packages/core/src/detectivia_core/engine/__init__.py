"""The interrogation engine: a plain library, playable from the terminal (``detectivia-play``).

Turn pipeline (``GameSession.talk``)::

    classifier (LLM) -> dynamics (rules) -> policy (rules) -> voice (LLM) -> leak check (LLM)
"""

from .classifier import Classification, TacticClassifier
from .dynamics import StateUpdate, apply_turn
from .leak_check import LeakChecker, LeakCheckResult
from .policy import NPCDecision, Policy, RulePolicy
from .scoring import Accusation, AccusationScore, Grade, score_accusation
from .session import GameError, GameSession, TurnResult
from .variety import TurnStyle, choose_style, repeated_reply
from .voice import NPCVoice, fallback_line

__all__ = [
    "Accusation",
    "AccusationScore",
    "Classification",
    "GameError",
    "GameSession",
    "Grade",
    "LeakCheckResult",
    "LeakChecker",
    "NPCDecision",
    "NPCVoice",
    "Policy",
    "RulePolicy",
    "StateUpdate",
    "TacticClassifier",
    "TurnResult",
    "TurnStyle",
    "apply_turn",
    "choose_style",
    "fallback_line",
    "repeated_reply",
    "score_accusation",
]
