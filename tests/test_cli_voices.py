"""`scribe voices`: the voice library's commands, off unless SCRIBE_VOICES_DIR names its folder."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from typer.testing import CliRunner

from scribe.cli import app

if TYPE_CHECKING:
    import pytest

runner = CliRunner()

_NOT_SET = (
    "SCRIBE_VOICES_DIR is not set; it names the voice library's folder, "
    "and `scribe voices` is off without it"
)


def test_voices_without_an_absolute_library_folder_exits_2_naming_the_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [
        (None, _NOT_SET),
        ("", _NOT_SET),
        ("voices", "SCRIBE_VOICES_DIR must be an absolute path, not voices"),
    ]
    for setting, said in cases:
        if setting is None:
            monkeypatch.delenv("SCRIBE_VOICES_DIR", raising=False)
        else:
            monkeypatch.setenv("SCRIBE_VOICES_DIR", setting)

        result = runner.invoke(app, ["voices"])

        assert result.stderr.splitlines() == [f"scribe: {said}"]
        assert result.exit_code == 2


def test_voices_with_a_library_that_is_no_folder_exits_2_naming_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    nowhere = tmp_path / "nowhere"
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(nowhere))

    result = runner.invoke(app, ["voices"])

    assert result.stderr.splitlines() == [
        f"scribe: SCRIBE_VOICES_DIR names {nowhere}, which is not a folder"
    ]
    assert result.exit_code == 2


def test_voices_with_a_library_path_the_system_cannot_stat_exits_2_naming_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A component longer than any file system allows: stat fails with ENAMETOOLONG.
    too_long = "/" + "a" * 300
    monkeypatch.setenv("SCRIBE_VOICES_DIR", too_long)

    result = runner.invoke(app, ["voices"])

    assert result.stderr.splitlines() == [
        f"scribe: SCRIBE_VOICES_DIR names {too_long}, which is not a folder"
    ]
    assert result.exit_code == 2


def test_voices_with_a_library_prints_the_group_help_and_exits_0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path))

    result = runner.invoke(app, ["voices"])

    assert result.exit_code == 0
    assert "Usage: " in result.stdout
    assert "voices" in result.stdout


def test_the_suite_runs_without_a_voice_library_setting() -> None:
    setting = os.environ.get("SCRIBE_VOICES_DIR")

    assert setting is None


def test_readme_names_the_voices_setting_and_its_exit_code() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    heading = "## Name speakers from their voices"
    assert heading in readme
    section = readme.split(heading, 1)[1].split("\n## ", 1)[0]

    assert "`SCRIBE_VOICES_DIR`" in section
    assert "exits 2" in section
