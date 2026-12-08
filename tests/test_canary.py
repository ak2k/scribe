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


def _passing_canary() -> str | None:
    value: object = getattr(conftest, "PASSING_CANARY", None)
    return value if isinstance(value, str) and value else None


def test_a_child_environment_carries_a_canary() -> None:
    # The secret-named canary never reaches a child: a second one under a name the
    # allowlist passes stands in for the credentials the children are given.
    from scribe.parakeet import child_env

    canary = _passing_canary()
    carried = canary is not None and canary in child_env().values()
    script = ROOT / "scripts" / "check-canary.sh"
    grepped = canary is not None and canary in script.read_text()
    assert carried, "no canary value reaches child_env()"
    assert grepped, "scripts/check-canary.sh does not grep for the passing canary"
