"""The canary secret every test runs with, which `make test` fails on if pytest prints it."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import cast

from scribe.parakeet import child_env
from tests import conftest

ROOT = Path(__file__).resolve().parent.parent
CANARY_NAME = "SCRIBE_TEST_CANARY_API_KEY"
# A stub `uv` that runs its command as `uv run` does, with UV_ENV_FILE's variables
# added unless --no-env-file is given.
UV_RUN = (
    'shift; if [ "$1" = --no-env-file ]; then shift; elif [ -n "${UV_ENV_FILE-}" ]; then '
    'set -a; . "$UV_ENV_FILE"; set +a; fi; exec "$@"'
)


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
    tools: dict[str, str] | None = None,
    args: list[str] | None = None,
) -> tuple[int, str, bool]:
    """Run check-canary.sh with stubs (`uv`, a failing `grep`, `pytest`, `tools`) first on PATH.

    The canaries are removed from the child's environment, as they are before pytest's
    fixtures run, so only what the script itself sets can reach the stub; `inherited`
    is added to it, as an operator's shell exports it. The last value
    says whether the script's stdout shows `marker`, or a canary when no marker is given,
    or, given `listed`, whether stderr holds exactly those lines after the check's message.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    stubs = {"uv": uv_body, "pytest": pytest_body, **(tools or {})}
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
        [bash, str(ROOT / "scripts" / "check-canary.sh"), *(args or [])],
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
    word = "index-pass-5150"
    rc, err, shown = _run_check(
        tmp_path,
        UV_RUN,
        marker=word,
        inherited={"UV_INDEX_URL": f"https://user:{word}@index.invalid/simple"},
        pytest_body='echo "PASSED captured[$UV_INDEX_URL]"; exit 0',
    )
    assert rc == 1, "a passing test's printed URL password passed the check"
    assert err == "found", "the check did not name the canary it found"
    assert not shown, "the check showed a password from an inherited URL"


def test_a_git_configuration_name_reaches_pytest_unmasked(tmp_path: Path) -> None:
    # git rejects a GIT_CONFIG_KEY_<n> that is not a setting's name.
    rc, _, shown = _run_check(
        tmp_path,
        UV_RUN,
        marker="git[core.quotePath=false]",
        inherited={
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "core.quotePath",
            "GIT_CONFIG_VALUE_0": "false",
        },
        pytest_body='echo "git[$GIT_CONFIG_KEY_0=$GIT_CONFIG_VALUE_0]"; exit 0',
    )
    assert rc == 0, "a git setting's name failed the check"
    assert shown, "a git setting's name did not reach pytest"


def test_a_key_in_uvs_env_file_does_not_reach_pytest(tmp_path: Path) -> None:
    # uv adds the file's variables after the check has masked the environment.
    key = "xai-env-file-5150"
    env_file = tmp_path / "keys.env"
    _ = env_file.write_text(f"XAI_API_KEY={key}\n")
    rc, _, shown = _run_check(
        tmp_path / "run",
        UV_RUN,
        marker=key,
        inherited={"UV_ENV_FILE": str(env_file)},
        pytest_body='echo "PASSED captured[${XAI_API_KEY-}]"; exit 0',
    )
    assert rc == 0, "the check failed a clean run"
    assert not shown, "the check showed a key from uv's env file"


def test_a_failed_environment_listing_stops_the_check(tmp_path: Path) -> None:
    key = "xai-inherited-5150"
    rc, _, shown = _run_check(
        tmp_path,
        UV_RUN,
        marker=key,
        inherited={"XAI_API_KEY": key},
        pytest_body='echo "PASSED captured[$XAI_API_KEY]"; exit 0',
        tools={"awk": "exit 2"},
    )
    assert rc == 1, "the check ran pytest on keys it could not list to mask"
    assert not shown, "the check showed an inherited provider key"


# As pytest does, the stub drops the passes summary when an option from
# PYTEST_ADDOPTS or, after it, the command line turns it off; the last value wins.
HIDING_STUB = (
    'tb=auto; show=all; summary=1; r=fE; for a in $PYTEST_ADDOPTS "$@"; do case "$a" in '
    "--tb=*) tb=${a#*=};; --show-capture=*) show=${a#*=};; --no-summary) summary=0;; "
    '-r*) r=${a#-r};; esac; done; case "$r" in *[AP]*) ;; *) exit 0;; esac; '
    '[ "$tb" = no ] || [ "$show" = no ] || [ "$summary" = 0 ] || '
    'echo "PASSED captured[$SCRIBE_TEST_CANARY_API_KEY]"; exit 0'
)


def test_inherited_pytest_options_do_not_hide_a_passing_test_output(tmp_path: Path) -> None:
    for i, opts in enumerate(("--tb=no", "--show-capture=no", "--no-summary")):
        rc, _, _ = _run_check(tmp_path / str(i), HIDING_STUB, inherited={"PYTEST_ADDOPTS": opts})
        assert rc == 1, f"PYTEST_ADDOPTS={opts} hid a passing test's printed canary"


def test_options_to_the_check_do_not_hide_a_passing_test_output(tmp_path: Path) -> None:
    for i, opt in enumerate(("--tb=no", "--show-capture=no", "-rN", "--no-summary")):
        rc, _, _ = _run_check(tmp_path / str(i), HIDING_STUB, args=[opt])
        assert rc == 1, f"the option {opt} hid a passing test's printed canary"


def test_inherited_pytest_options_reach_pytest(tmp_path: Path) -> None:
    # Such as a plugin the caller requires, without which pytest fails the run.
    opts = "-o required_plugins=caller-plugin"
    rc, _, shown = _run_check(
        tmp_path,
        UV_RUN,
        marker=f"opts[{opts}]",
        inherited={"PYTEST_ADDOPTS": opts},
        pytest_body='echo "opts[${PYTEST_ADDOPTS-}]"; exit 0',
    )
    assert rc == 0, "the check failed a clean run"
    assert shown, "PYTEST_ADDOPTS did not reach pytest"


def test_the_check_shows_no_line_of_the_output_it_withholds(tmp_path: Path) -> None:
    # Any line may be a test's own print, one shaped as a report section header
    # included, and a parameter id may be built from the environment.
    stub = (
        'k="$SCRIBE_TEST_CANARY_API_KEY"; echo "==== PASSES ===="; '
        'echo "____ banner-private-7 ____"; echo "env[$k]"; '
        'echo "____ test_param[private-8] ____"; echo "env[$k]"; exit 0'
    )
    rc, err, listed = _run_check(tmp_path, stub, listed=[])
    assert rc == 1, "a passing test's printed canary passed the check"
    assert err == "found", "the check did not name the canary it found"
    assert listed, "the check printed a line of the output it withholds"


def test_the_fake_provider_keys_are_on_the_secret_scan_allowlist() -> None:
    # The secret scan reads every commit of a branch, so the values the tests above
    # assign to `key` stay in its history whatever later edits them.
    config = cast(
        "dict[str, dict[str, list[str]]]",
        tomllib.loads((ROOT / ".gitleaks.toml").read_text()),
    )
    rules = [re.compile(rule) for rule in config["allowlist"]["regexes"]]

    def allowed(value: str) -> bool:
        return any(rule.search(value) for rule in rules)

    assert allowed("xai-inherited-5150"), "the secret scan flags a fake inherited key"
    assert allowed("xai-env-file-5150"), "the secret scan flags a fake env file key"
    # A real xAI key is "xai-" and 80 letters and digits.
    near = ("xai-inherited-51500", "xai-env-file-5150x", "xai-" + "a1B2" * 20)
    assert not any(map(allowed, near)), "the secret scan allowlist passes a real key"
