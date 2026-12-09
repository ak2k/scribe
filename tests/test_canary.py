"""The canary secret every test runs with, which `make test` fails on if pytest prints it."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from scribe.parakeet import child_env
from tests import conftest

ROOT = Path(__file__).resolve().parent.parent
CANARY_NAME = "SCRIBE_TEST_CANARY_API_KEY"
# A stub `uv` that runs its command, as `uv run` does.
UV_RUN = 'shift; exec "$@"'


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
    canary = _passing_canary()
    carried = canary is not None and canary in child_env().values()
    script = ROOT / "scripts" / "check-canary.sh"
    grepped = canary is not None and canary in script.read_text()
    assert carried, "no canary value reaches child_env()"
    assert grepped, "scripts/check-canary.sh does not grep for the passing canary"


def _run_check(
    tmp_path: Path,
    uv_body: str,
    grep_exit: int | None = None,
    marker: str | None = None,
    listed: list[str] | None = None,
    inherited: dict[str, str] | None = None,
    pytest_body: str | None = None,
) -> tuple[int, str, bool]:
    """Run check-canary.sh with stubs (`uv`, a failing `grep`, `pytest`) first on PATH.

    The canaries are removed from the child's environment, as they are before pytest's
    fixtures run, so only what the script itself sets can reach the stub; `inherited`
    is added to it, as an operator's shell exports it. The last value
    says whether the script's stdout shows `marker`, or a canary when no marker is given,
    or, given `listed`, whether stderr holds exactly those lines after the check's message.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    stubs = {"uv": uv_body, "pytest": pytest_body}
    if grep_exit is not None:
        stubs["grep"] = f"exit {grep_exit}"
    for name, body in stubs.items():
        if body is not None:
            stub = bin_dir / name
            _ = stub.write_text(f"#!/bin/sh\n{body}\n")
            stub.chmod(0o755)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in (CANARY_NAME, getattr(conftest, "PASSING_CANARY_NAME", ""))
    }
    env.update(inherited or {})
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    # Through bash found on PATH: the Nix build sandbox has no /usr/bin/env for
    # the script's shebang.
    bash = shutil.which("bash")
    assert bash is not None, "no bash on PATH"
    result = subprocess.run(  # noqa: S603  # a constant repo script, no shell
        [bash, str(ROOT / "scripts" / "check-canary.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    # Only the exit status, which message the check gave and a bool leave this helper:
    # the output holds the canary, and a failing assertion must not print it.
    if "check-canary: could not read" in result.stderr:
        said = "unreadable"
    elif "check-canary: canary " in result.stderr:
        said = "found"
    else:
        said = "nothing"
    canaries = (_canary(), _passing_canary())
    if listed is not None:
        shown = result.stderr.splitlines()[1:] == listed
    elif marker is None:
        shown = any(c is not None and c in result.stdout for c in canaries)
    else:
        shown = marker in result.stdout
    return result.returncode, said, shown


def test_output_before_the_fixtures_run_carries_the_canaries(tmp_path: Path) -> None:
    rc, err, _ = _run_check(tmp_path, 'echo "id[$SCRIBE_TEST_CANARY_API_KEY]"')
    assert rc == 1, "a collection-time print of the secret-named canary passed the check"
    assert err == "found", "the check did not name the canary it found"
    rc, _, _ = _run_check(tmp_path / "lc", 'echo "id[$LC_SCRIBE_TEST_CANARY]"')
    assert rc == 1, "a collection-time print of the passing canary passed the check"


def test_an_unreadable_log_fails_the_check(tmp_path: Path) -> None:
    rc, err, _ = _run_check(tmp_path, "echo clean", grep_exit=2)
    assert rc == 1, "a grep read error passed the check"
    assert err == "unreadable", "the check did not say it could not read"


def test_output_holding_a_canary_is_not_shown(tmp_path: Path) -> None:
    # -vv prints mappings pytest would otherwise truncate, so output that holds the
    # canary would hold a real key in full: it stays in the private log.
    rc, err, shown = _run_check(tmp_path, 'echo "env[$SCRIBE_TEST_CANARY_API_KEY]"; exit 1')
    assert rc == 1, "a canary in the output passed the check"
    assert err == "found", "the check did not name the canary it found"
    assert not shown, "the check showed output that holds the canary"


def test_clean_output_is_shown_with_pytest_status(tmp_path: Path) -> None:
    rc, _, shown = _run_check(tmp_path, "echo replay-marker; exit 3", marker="replay-marker")
    assert rc == 3, "the check did not return pytest's exit status"
    assert shown, "the check did not show pytest's output"


def test_a_passing_test_printing_a_canary_fails_the_check(tmp_path: Path) -> None:
    # The stub prints a passing test's captured output only when the report chars ask
    # for it (A or P), as pytest does; addopts' -ra alone never shows it.
    stub = (
        'for a in "$@"; do case "$a" in -r*[AP]*) '
        'echo "PASSED captured[$SCRIBE_TEST_CANARY_API_KEY]";; esac; done; exit 0'
    )
    rc, err, _ = _run_check(tmp_path, stub)
    assert rc == 1, "a passing test's printed canary passed the check"
    assert err == "found", "the check did not name the canary it found"


def test_the_check_names_only_the_report_sections_holding_a_canary(tmp_path: Path) -> None:
    # Under -rA every passing test that captured output has a section header, so the
    # first headers in the log need not include the test that printed the canary.
    stub = (
        'k="$SCRIBE_TEST_CANARY_API_KEY"; echo "id[$k] PASSED"; echo "==== PASSES ===="; '
        'i=0; while [ "$i" -lt 25 ]; do echo "____ test_innocent[$i] ____"; '
        'echo "innocent $i"; i=$((i + 1)); done; '
        'echo "____ test_culprit ____"; echo "---- Captured stdout call ----"; '
        'echo "env[$k]"; echo "____ test_param[$k] ____"; '
        'echo "==== short test summary info ===="; echo "PASSED test_param[$k]"; exit 0'
    )
    expected = [
        "(outside any report section)",
        "____ test_culprit ____",
        "____ test_param ____",
    ]
    rc, err, listed = _run_check(tmp_path, stub, listed=expected)
    assert rc == 1, "a passing test's printed canary passed the check"
    assert err == "found", "the check did not name the canary it found"
    assert listed, "the check did not list exactly the report sections that hold the canary"


def test_a_passing_test_printing_an_inherited_key_fails_the_check(tmp_path: Path) -> None:
    # A test that prints one provider key prints no canary unless the key reaches
    # pytest as one.
    key = "xai-inherited-5150"
    rc, err, shown = _run_check(
        tmp_path,
        UV_RUN,
        marker=key,
        inherited={"XAI_API_KEY": key},
        pytest_body='echo "PASSED captured[$XAI_API_KEY]"; exit 0',
    )
    assert rc == 1, "a passing test's printed provider key passed the check"
    assert err == "found", "the check did not name the canary it found"
    assert not shown, "the check showed an inherited provider key"


def test_a_passing_test_printing_an_inherited_url_password_fails_the_check(
    tmp_path: Path,
) -> None:
    # An index or proxy URL carries its password under a name no secret's word marks.
    secret = "index-pass-5150"
    rc, err, shown = _run_check(
        tmp_path,
        UV_RUN,
        marker=secret,
        inherited={"UV_INDEX_URL": f"https://user:{secret}@index.invalid/simple"},
        pytest_body='echo "PASSED captured[$UV_INDEX_URL]"; exit 0',
    )
    assert rc == 1, "a passing test's printed URL password passed the check"
    assert err == "found", "the check did not name the canary it found"
    assert not shown, "the check showed a password from an inherited URL"


def test_the_check_lists_no_parameter_id_or_canary_of_a_report_header(tmp_path: Path) -> None:
    # A parameter id can be built from the environment: it may hold either canary,
    # or a value no canary stands for, beside the one the scan matched.
    stub = (
        'k="$SCRIBE_TEST_CANARY_API_KEY"; l="$LC_SCRIBE_TEST_CANARY"; echo "==== PASSES ===="; '
        'echo "____ test_param[$l-private] ____"; echo "env[$k]"; '
        'echo "____ $l ____"; echo "env[$k]"; exit 0'
    )
    expected = ["____ test_param ____", "(a report section header that holds it)"]
    rc, err, listed = _run_check(tmp_path, stub, listed=expected)
    assert rc == 1, "a passing test's printed canary passed the check"
    assert err == "found", "the check did not name the canary it found"
    assert listed, "the check listed a header's parameter id or a canary in it"


def test_inherited_pytest_options_do_not_hide_a_passing_test_output(tmp_path: Path) -> None:
    # As pytest does, the stub drops the passes summary when an option from
    # PYTEST_ADDOPTS or, after it, the command line turns it off.
    stub = (
        'tb=auto; show=all; summary=1; for a in $PYTEST_ADDOPTS "$@"; do case "$a" in '
        "--tb=*) tb=${a#*=};; --show-capture=*) show=${a#*=};; --no-summary) summary=0;; "
        'esac; done; [ "$tb" = no ] || [ "$show" = no ] || [ "$summary" = 0 ] || '
        'echo "PASSED captured[$SCRIBE_TEST_CANARY_API_KEY]"; exit 0'
    )
    for i, opts in enumerate(("--tb=no", "--show-capture=no", "--no-summary")):
        rc, _, _ = _run_check(tmp_path / str(i), stub, inherited={"PYTEST_ADDOPTS": opts})
        assert rc == 1, f"PYTEST_ADDOPTS={opts} hid a passing test's printed canary"


def test_the_check_reads_a_long_title_padded_with_one_separator(tmp_path: Path) -> None:
    # pytest pads a section line or header that fills the width with one character a side.
    stub = (
        'k="$SCRIBE_TEST_CANARY_API_KEY"; echo "==== PASSES ===="; '
        'echo "____ test_clean[a] ____"; echo clean; '
        f'echo "_ test_long[{"x" * 90}] _"; echo "env[$k]"; '
        'echo "= short test summary info ="; echo "PASSED env[$k]"; exit 0'
    )
    expected = ["_ test_long _", "(outside any report section)"]
    rc, err, listed = _run_check(tmp_path, stub, listed=expected)
    assert rc == 1, "a passing test's printed canary passed the check"
    assert err == "found", "the check did not name the canary it found"
    assert listed, "the check missed a title padded with one separator character"
