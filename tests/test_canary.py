"""The canary secret every test runs with, which `make test` fails on if pytest prints it."""

from __future__ import annotations

import os
from pathlib import Path

from tests import conftest

ROOT = Path(__file__).resolve().parent.parent
CANARY_NAME = "SCRIBE_TEST_CANARY_API_KEY"


def _canary() -> str | None:
    value: object = getattr(conftest, "CANARY", None)
    return value if isinstance(value, str) and value else None


def test_every_test_runs_with_the_canary_set() -> None:
    canary = _canary()
    # Compared to a bool: a failing `==` on the value would print the canary itself.
    canary_set = canary is not None and os.environ.get(CANARY_NAME) == canary
    assert canary_set, f"{CANARY_NAME} is not set to the conftest canary"


def test_the_check_step_greps_for_the_conftest_canary() -> None:
    canary = _canary()
    script = ROOT / "scripts" / "check-canary.sh"
    greps_it = canary is not None and script.is_file() and canary in script.read_text()
    assert greps_it, "scripts/check-canary.sh does not grep for the conftest canary"


def test_make_test_runs_the_check_step() -> None:
    assert "scripts/check-canary.sh" in (ROOT / "Makefile").read_text()
