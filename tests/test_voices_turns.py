"""`scribe turns` renders the names a current voices file holds, with no worker run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import cast

import pytest

from scribe.cli import (
    _without_naming,  # pyright: ignore[reportPrivateUsage]  # a rerun's engine params are set by no command
    app,
    turns,
)
from scribe.schema import Engine
from tests.diarizer_fakes import FakeWorker, full_disk
from tests.voices_fakes import axis, hearing, library, runner, scanned, speakers_of, stage, swap

_FLAGS = ["--no-llm-speakers", "--no-audio-speakers"]


def _speakers(turns: Path) -> set[str]:
    stored = cast("dict[str, object]", json.loads(turns.read_text(encoding="utf-8")))
    return {
        cast("str", turn["speaker"]) for turn in cast("list[dict[str, object]]", stored["turns"])
    }


def _applied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A library with Bob enrolled, and call4 staged with voices apply run on it."""
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    named = runner.invoke(app, ["voices", "name", str(first), "Speaker 1", "Bob"])
    assert named.exit_code == 0, named.output
    calibrated = runner.invoke(app, ["voices", "calibrate", str(calls)])
    assert calibrated.exit_code == 0, calibrated.output
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    applied = runner.invoke(app, ["voices", "apply", str(target)])
    assert applied.exit_code == 0, applied.output
    swap(monkeypatch, FakeWorker(lambda _intervals: pytest.fail("a worker ran")))
    return calls, target


def test_turns_rerun_with_the_library_set_renders_the_applied_names_and_runs_no_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, target = _applied(tmp_path, monkeypatch)
    # voices apply rendered the turns file; the rerun builds them again from call4.json.
    assert _speakers(target) == {"Bob", "Speaker 2"}

    result = runner.invoke(app, ["turns", str(calls / "call4.json"), *_FLAGS])

    assert result.exit_code == 0, result.output
    assert _speakers(target) == {"Bob", "Speaker 2"}
    assert '"voices_named": 1' in target.read_text(encoding="utf-8")
    assert "Bob" in target.with_name("call4.md").read_text(encoding="utf-8")
    assert speakers_of(target)["Speaker 1"]["match"] is not None


def test_turns_with_the_library_unset_is_byte_identical_to_a_run_with_no_voices_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, target = _applied(tmp_path, monkeypatch)
    monkeypatch.delenv("SCRIBE_VOICES_DIR")
    off = runner.invoke(app, ["turns", str(calls / "call4.json"), *_FLAGS])
    assert off.exit_code == 0, off.output
    unset = (target.read_bytes(), target.with_name("call4.md").read_bytes())
    target.with_name("call4.voices.json").unlink()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))

    absent = runner.invoke(app, ["turns", str(calls / "call4.json"), *_FLAGS])

    assert absent.exit_code == 0, absent.output
    assert unset == (target.read_bytes(), target.with_name("call4.md").read_bytes())
    assert _speakers(target) == {"Speaker 1", "Speaker 2"}


def test_turns_renders_nothing_from_a_voices_file_of_other_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, target = _applied(tmp_path, monkeypatch)
    path = target.with_name("call4.voices.json")
    stored = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    stored["turns_fingerprint"] = "0" * 64
    path.write_text(json.dumps(stored), encoding="utf-8")

    result = runner.invoke(app, ["turns", str(calls / "call4.json"), *_FLAGS])

    assert result.exit_code == 0, result.output
    assert _speakers(target) == {"Speaker 1", "Speaker 2"}


def test_turns_renders_nothing_from_another_recordings_voices_file_of_the_same_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, target = _applied(tmp_path, monkeypatch)
    # call1 is another recording whose turns are call4's, and its voices file names Speaker 1 Bob.
    other = calls / "call1.voices.json"
    assert '"Bob"' in other.read_text(encoding="utf-8")
    target.with_name("call4.voices.json").write_bytes(other.read_bytes())

    result = runner.invoke(app, ["turns", str(calls / "call4.json"), *_FLAGS])

    assert result.exit_code == 0, result.output
    assert _speakers(target) == {"Speaker 1", "Speaker 2"}


def test_turns_with_a_bad_library_setting_warns_in_one_line_and_goes_on_unrendered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, target = _applied(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBE_VOICES_DIR", "relative/library")

    result = runner.invoke(app, ["turns", str(calls / "call4.json"), *_FLAGS])

    assert result.exit_code == 0, result.output
    lines = [line for line in result.output.splitlines() if line.startswith("scribe: voices:")]
    assert len(lines) == 1, result.output
    assert _speakers(target) == {"Speaker 1", "Speaker 2"}


_TURNS_CHILD = """
import sys
from scribe.cli import app
app(["turns", sys.argv[1], "--no-llm-speakers", "--no-audio-speakers"], prog_name="scribe")
"""


def test_turns_with_a_bad_library_setting_writes_its_turns_when_stderr_is_a_broken_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = tmp_path / "Calls"
    target = stage(calls, "call4", 2)
    target.unlink()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", "relative/library")
    argv = [sys.executable, "-c", _TURNS_CHILD, str(calls / "call4.json")]
    reader, writer = os.pipe()
    os.close(reader)
    try:
        # A real process: its shutdown flushes stderr again, which the runner's stream never does.
        # S603: this interpreter, a constant program and a test-chosen path.
        child = subprocess.run(  # noqa: S603
            argv, stdout=subprocess.DEVNULL, stderr=writer, check=False, timeout=60
        )
    finally:
        os.close(writer)

    assert child.returncode == 0
    assert _speakers(target) == {"Speaker 1", "Speaker 2"}


def _ffprobe(argv: list[str], **_settings: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, 0, stdout="12.5\n", stderr="")


_REFUSED = "scribe: voices: SCRIBE_VOICES_DIR must be an absolute path, not relative/library"


def _voices_lines(stderr: str) -> list[str]:
    return [line for line in stderr.splitlines() if line.startswith("scribe: voices:")]


def _stems_with_real_turns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A call's stems in tmp_path/rec whose merge writes two speakers; a refused library setting."""
    merged = stage(tmp_path / "staged", "call", 2).with_name("call.json").read_bytes()
    folder = tmp_path / "rec"
    folder.mkdir()
    mic, far = folder / "Call 20261118 0958 mic.mp4", folder / "Call 20261118 0958 app.mp4"
    mic.write_bytes(b"mic")
    far.write_bytes(b"app")

    def transcribe(audio_path: Path, diarize: bool = True) -> None:
        pass

    def merge(mic_path: Path, app_path: Path) -> None:
        mic.with_suffix(".merged.json").write_bytes(merged)

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr("scribe.call_publish.default_run", _ffprobe)
    monkeypatch.setattr("scribe.cli.transcribe", transcribe)
    monkeypatch.setattr("scribe.cli.merge", merge)
    # The call steps run turns with its defaults, and the speaker pass would call claude.
    monkeypatch.setattr(
        "scribe.cli.turns", partial(turns, llm_speakers=False, audio_speakers=False)
    )
    monkeypatch.setenv("SCRIBE_VOICES_DIR", "relative/library")
    return mic, far


def test_call_finish_with_a_bad_library_setting_says_so_in_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = _stems_with_real_turns(tmp_path, monkeypatch)

    result = runner.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert _voices_lines(result.stderr) == [_REFUSED]
    assert _speakers(mic.with_suffix(".merged.turns.json")) == {"Speaker 1", "Speaker 2"}


def test_call_finish_whose_turns_fail_after_reading_a_bad_library_setting_says_so_in_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = _stems_with_real_turns(tmp_path, monkeypatch)
    monkeypatch.setattr("scribe.cli._write_artifact", full_disk)

    result = runner.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert "cannot write artifacts" in result.stderr
    assert _voices_lines(result.stderr) == [_REFUSED]


def test_call_sweep_with_a_bad_library_setting_says_so_in_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = _stems_with_real_turns(tmp_path, monkeypatch)
    out = tmp_path / "Calls"
    out.mkdir()
    publishing = runner.invoke(app, ["call-publish", str(mic), str(far), "--to", str(out)])
    assert publishing.exit_code == 0, publishing.output
    published = Path(publishing.stdout.splitlines()[0])
    # An earlier call-finish merged the call, and its turns step failed.
    merged = published.with_suffix(".merged.json")
    merged.write_bytes(tmp_path.joinpath("staged", "call.json").read_bytes())
    stamp = (tmp_path / "rec" / "Call 20261118 0958.published.json").stat().st_mtime_ns + 10**9
    os.utime(merged, ns=(stamp, stamp))

    result = runner.invoke(app, ["call-sweep", str(tmp_path / "rec"), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert _voices_lines(result.stderr) == [_REFUSED]
    assert _speakers(published.with_suffix(".merged.turns.json")) == {"Speaker 1", "Speaker 2"}


def test_without_naming_drops_the_voices_params_an_earlier_run_left() -> None:
    engine = Engine(
        name="xai-stt", params={"diarize": True, "voices": "m@r", "voices_named": 2, "voices_x": 1}
    )

    assert _without_naming(engine).params == {"diarize": True}
