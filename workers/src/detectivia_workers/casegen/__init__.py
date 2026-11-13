"""Case generation: difficulty knobs learned from play -> blueprint -> LLM stages -> checks.

See ``README.md`` in this folder. Entry points: ``CaseGenerator`` (library),
``detectivia-casegen`` (CLI) and the ``generate_case`` arq job in ``detectivia_workers.main``.
"""

from .checker import Finding, LLMChecker, lint
from .difficulty import (
    MAX_SUSPECTS,
    DifficultyLearner,
    DifficultyParams,
    Knobs,
    PlayOutcome,
    resolve,
)
from .draft import CaseSpec
from .pipeline import CaseGenerator, GenerationReport, GenerationResult, Paths, save
from .playtest import PlaytestResult, playtest

__all__ = [
    "MAX_SUSPECTS",
    "CaseGenerator",
    "CaseSpec",
    "DifficultyLearner",
    "DifficultyParams",
    "Finding",
    "GenerationReport",
    "GenerationResult",
    "Knobs",
    "LLMChecker",
    "Paths",
    "PlayOutcome",
    "PlaytestResult",
    "lint",
    "playtest",
    "resolve",
    "save",
]
