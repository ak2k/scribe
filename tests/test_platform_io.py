"""The process policy every scribe command sets before it runs."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scribe.cli import app

runner = CliRunner()

# IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES, IOPOL_SCOPE_PROCESS, ..._ON
ON = (3, 0, 2)


class FakeSetIoPolicy:
    """Stands in for libSystem's setiopolicy_np: records each call."""

    def __init__(self, status: int = 0, error: OSError | None = None) -> None:
        self.calls: list[tuple[int, ...]] = []
        self.argtypes: object = None
        self.restype: object = None
        self._status = status
        self._error = error

    def __call__(self, *args: int) -> int:
        self.calls.append(args)
        if self._error is not None:
            raise self._error
        return self._status


class FakeLibc:
    def __init__(self, function: FakeSetIoPolicy | None) -> None:
        if function is not None:
            self.setiopolicy_np = function


def _load_instead(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    function: FakeSetIoPolicy | None,
    error: OSError | None = None,
) -> list[object]:
    """Run as `platform` with a fake C library; return the names CDLL was asked for."""
    loads: list[object] = []

    def load(name: object, *_args: object, **_kwargs: object) -> FakeLibc:
        loads.append(name)
        if error is not None:
            raise error
        return FakeLibc(function)

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(ctypes, "CDLL", load)
    return loads


def test_cli_start_on_darwin_turns_on_dataless_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    function = FakeSetIoPolicy()
    loads = _load_instead(monkeypatch, "darwin", function)

    result = runner.invoke(app, ["schema"])

    assert result.exit_code == 0, result.output
    assert function.calls == [ON]
    assert loads == [None]
    assert function.argtypes == (ctypes.c_int, ctypes.c_int, ctypes.c_int)
    assert function.restype is ctypes.c_int


@pytest.mark.parametrize(
    ("function", "load_error"),
    [
        pytest.param(FakeSetIoPolicy(status=-1), None, id="nonzero-return"),
        pytest.param(FakeSetIoPolicy(error=OSError("refused")), None, id="call-oserror"),
        pytest.param(FakeSetIoPolicy(), OSError("no library"), id="load-oserror"),
        pytest.param(None, None, id="no-symbol"),
    ],
)
def test_a_failed_policy_call_changes_nothing_a_command_shows(
    monkeypatch: pytest.MonkeyPatch,
    function: FakeSetIoPolicy | None,
    load_error: OSError | None,
) -> None:
    plain = runner.invoke(app, ["schema"])
    loads = _load_instead(monkeypatch, "darwin", function, load_error)

    result = runner.invoke(app, ["schema"])

    assert loads == [None]
    assert result.exit_code == 0, result.output
    assert result.stdout == plain.stdout
    assert result.stderr == ""


def test_off_macos_no_command_loads_the_c_library(monkeypatch: pytest.MonkeyPatch) -> None:
    loads = _load_instead(monkeypatch, "linux", FakeSetIoPolicy())

    result = runner.invoke(app, ["schema"])

    assert result.exit_code == 0, result.output
    assert loads == []


def test_the_readme_says_a_launchd_started_scribe_reads_online_only_files() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")

    assert (
        "On macOS every `scribe` command first turns on materialization of dataless files "
        "for its own process, so a `scribe` that launchd started (a pueue task, a "
        "LaunchAgent) can read an online-only Google Drive file and does not fail with "
        "`Resource deadlock avoided`."
    ) in " ".join(readme.split())
