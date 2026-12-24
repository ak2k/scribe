"""A voices command that rewrites a call's markdown keeps its scribe merge line."""

from __future__ import annotations

from typing import TYPE_CHECKING

from scribe.cli import app
from scribe.schema import Transcript
from scribe.writers import to_markdown
from tests.voices_fakes import axis, hearing, library, runner, scanned, stage, swap

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _calibrated_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Enroll Bob from call1, calibrate, and stage call2 whose Speaker 1 has his voice."""
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    assert runner.invoke(app, ["voices", "name", str(first), "Speaker 1", "Bob"]).exit_code == 0
    assert runner.invoke(app, ["voices", "calibrate", str(calls)]).exit_code == 0
    target = stage(calls, "call2", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    return target


def test_apply_name_and_forget_keep_the_merge_line_of_the_markdown_they_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _calibrated_call(tmp_path, monkeypatch)
    markdown = target.with_name("call2.md")
    # Each command starts from its own line, below a heading and ended by CRLF: the line it
    # keeps is the one the markdown holds, and it goes at the top.
    steps = [
        ("apply", "1", ["voices", "apply", str(target)], {"Bob", "Speaker 2"}),
        ("name", "2", ["voices", "name", str(target), "Speaker 1", "Dan"], {"Dan", "Speaker 2"}),
        (
            "forget",
            "3",
            ["voices", "forget", "dan", "--in", str(target.parent)],
            {"Speaker 1", "Speaker 2"},
        ),
    ]
    kept: dict[str, bool] = {}

    for command, digit, args, speakers in steps:
        line = f"<!-- scribe merge sha256:{digit * 64} -->"
        markdown.write_bytes(f"# Notes\r\n{line}\r\n{markdown.read_text()}".encode())

        result = runner.invoke(app, args)

        assert result.exit_code == 0, result.output
        rendered = Transcript.load(target)
        assert {turn.speaker for turn in rendered.turns} == speakers
        kept[command] = markdown.read_bytes() == f"{line}\n{to_markdown(rendered)}".encode()

    # At the base: each command writes the markdown with no line.
    assert kept == {"apply": True, "name": True, "forget": True}


def test_apply_gives_a_markdown_that_is_absent_no_merge_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _calibrated_call(tmp_path, monkeypatch)
    markdown = target.with_name("call2.md")
    markdown.unlink()

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    assert markdown.read_text(encoding="utf-8") == to_markdown(Transcript.load(target))
