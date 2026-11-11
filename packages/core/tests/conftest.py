from pathlib import Path

import pytest

from detectivia_core.models import Case

CASES_DIR = Path(__file__).resolve().parents[3] / "data" / "cases"


@pytest.fixture
def case_json() -> str:
    return (CASES_DIR / "ashcombe_manor.json").read_text(encoding="utf-8")


@pytest.fixture
def case(case_json: str) -> Case:
    return Case.model_validate_json(case_json)
