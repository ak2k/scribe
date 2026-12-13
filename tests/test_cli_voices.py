"""`scribe voices`: the voice library's commands, off unless SCRIBE_VOICES_DIR names its folder."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from typer.testing import CliRunner

from scribe.cli import app
from scribe.diarizer import DIMENSION, MODEL, REVISION, PyannoteDiarizer
from scribe.errors import InputValidationError
from scribe.schema import Engine, Source, Transcript, Word
from tests.diarizer_fakes import FakeWorker, answer, found

if TYPE_CHECKING:
    from types import ModuleType

runner = CliRunner()
# A word a second, so a turn of three is one 2.9 s centroid segment.
TURN_WORDS = 3
# One more than the 15 segments a centroid needs.
TURNS_EACH = 16
Voice = list[float]


def axis(index: int) -> Voice:
    """The unit voice along one axis."""
    return [float(at == index) for at in range(DIMENSION)]


def blend(*parts: tuple[int, float]) -> Voice:
    """The unit voice with `weight` on axis `index`, for each (index, weight)."""
    raw = [0.0] * DIMENSION
    for index, weight in parts:
        raw[index] += weight
    length = math.sqrt(sum(value * value for value in raw))
    return [value / length for value in raw]


def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make the voice library's folder and point SCRIBE_VOICES_DIR at it."""
    folder = tmp_path / "library"
    folder.mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(folder))
    return folder


def _audio(folder: Path, name: str) -> Source:
    audio = folder / f"{name}.mp3"
    audio.write_bytes(f"pretend this is the audio of {name}".encode())
    digest = hashlib.sha256(audio.read_bytes()).hexdigest()
    return Source(kind="audio", ref=str(audio), sha256=digest)


def _rendered(staged: Path) -> Path:
    result = runner.invoke(app, ["turns", str(staged), "--no-llm-speakers", "--no-audio-speakers"])
    assert result.exit_code == 0, result.output
    return staged.with_name(f"{staged.stem}.turns.json")


def stage(folder: Path, name: str, speakers: int, *, turns_each: int = TURNS_EACH) -> Path:
    """Write NAME.json with its audio in `folder`, run `scribe turns`, return NAME.turns.json.

    Speaker ids 0 to `speakers` - 1 take TURN_WORDS-word turns in rotation, so
    "Speaker N" is the voice at index N - 1 of the list `hearing` is given.
    """
    folder.mkdir(parents=True, exist_ok=True)
    words = [
        Word(text=f"w{index}", start=index, end=index + 0.9, speaker=index // TURN_WORDS % speakers)
        for index in range(speakers * turns_each * TURN_WORDS)
    ]
    staged = folder / f"{name}.json"
    Transcript(
        source=_audio(folder, name),
        engine=Engine(name="xai-stt", params={"diarize": True}),
        duration=float(len(words)),
        text=" ".join(word.text for word in words),
        words=words,
    ).dump(staged)
    return _rendered(staged)


def hearing(voices: list[Voice]) -> FakeWorker:
    """A worker that embeds each interval as the voice whose turn holds its middle."""

    def reply(intervals: list[list[float]]) -> dict[str, object]:
        heard = [
            voices[int((start + end) / 2) // TURN_WORDS % len(voices)] for start, end in intervals
        ]
        return answer(intervals, exclusive=[], embeddings=heard)

    return FakeWorker(reply)


def swap(monkeypatch: pytest.MonkeyPatch, fake: FakeWorker) -> None:
    """Send every pyannote run the CLI makes to `fake`."""

    def factory() -> PyannoteDiarizer:
        return PyannoteDiarizer(run=fake.run, which=found, host=lambda: ("Darwin", "arm64"))

    monkeypatch.setattr("scribe.cli.PyannoteDiarizer", factory)


def scanned(folder: Path, name: str, voices: list[Voice], monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stage NAME with one speaker per voice, scan it, and return NAME.turns.json."""
    turns = stage(folder, name, len(voices))
    swap(monkeypatch, hearing(voices))
    result = runner.invoke(app, ["voices", "scan", str(turns)])
    assert result.exit_code == 0, result.output
    return turns


def voices_path(turns: Path) -> Path:
    """NAME.voices.json, beside NAME.turns.json."""
    return turns.with_name(turns.name.removesuffix(".turns.json") + ".voices.json")


def speakers_of(turns: Path) -> dict[str, dict[str, object]]:
    """The voices file's speaker records, by label."""
    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text(encoding="utf-8")))
    records = cast("list[dict[str, object]]", stored["speakers"])
    return {cast("str", record["label"]): record for record in records}


def entries(folder: Path) -> list[dict[str, object]]:
    """The library's entries, in file name order."""
    return [
        cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(folder.glob("*.voice.json"))
    ]


def _near(items: list[object], vector: Voice) -> bool:
    return len(items) == len(vector) and all(
        isinstance(item, float | int) and math.isclose(item, value, abs_tol=1e-9)
        for item, value in zip(items, vector, strict=True)
    )


def close(found: object, expected: float | Voice) -> bool:
    """Whether `found` is `expected`, a number or a voice, to within rounding."""
    if not isinstance(expected, list):
        return isinstance(found, float | int) and math.isclose(found, expected, abs_tol=1e-9)
    return isinstance(found, list) and _near(cast("list[object]", found), expected)


def holds(path: Path, vector: Voice) -> bool:
    """Whether the JSON file at `path` holds `vector`, to within rounding, anywhere."""

    def found_in(node: object) -> bool:
        if isinstance(node, dict):
            return any(found_in(value) for value in cast("dict[str, object]", node).values())
        if not isinstance(node, list):
            return False
        items = cast("list[object]", node)
        return _near(items, vector) or any(found_in(item) for item in items)

    return found_in(cast("object", json.loads(path.read_text(encoding="utf-8"))))


_NOT_SET = (
    "SCRIBE_VOICES_DIR is not set; it names the voice library's folder, "
    "and `scribe voices` is off without it"
)


def test_scan_writes_each_unnamed_speakers_centroid_with_its_model_and_speech(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    request = cast("dict[str, object]", json.loads(fake.requests[0]))
    assert (len(fake.requests), request["timeline"]) == (1, False)
    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text(encoding="utf-8")))
    assert stored["model"] == f"{MODEL}@{REVISION}"
    speakers = speakers_of(turns)
    assert sorted(speakers) == ["Speaker 1", "Speaker 2"]
    for label, voice in [("Speaker 1", axis(0)), ("Speaker 2", axis(1))]:
        record = speakers[label]
        assert (record["segments"], record["reason"]) == (16, None)
        assert close(record["seconds"], 16 * 2.9)
        assert close(record["centroid"], voice)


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


def test_voices_help_without_a_library_prints_the_group_help_and_exits_0() -> None:
    result = runner.invoke(app, ["voices", "--help"])

    assert result.exit_code == 0
    assert result.stderr == ""
    assert "Usage: " in result.stdout
    assert "SCRIBE_VOICES_DIR" in result.stdout


def test_voices_help_describes_the_group_without_promising_a_command_it_lacks() -> None:
    result = runner.invoke(app, ["voices", "--help"])

    shown = " ".join(result.stdout.split())
    assert "The voice library's commands; off unless SCRIBE_VOICES_DIR names its folder." in shown
    assert "Name speakers" not in shown


def test_configured_is_none_unset_the_folder_set_and_refuses_a_bad_setting(
    tmp_path: Path,
) -> None:
    # The base has no scribe.voices: imported at the top, it stops this file collecting there.
    from scribe.voices import configured  # noqa: PLC0415  # see above

    assert configured({"SCRIBE_VOICES_DIR": str(tmp_path)}) == tmp_path
    assert configured({}) is None
    assert configured({"SCRIBE_VOICES_DIR": ""}) is None
    refused = [
        ("voices", "must be an absolute path, not voices"),
        (str(tmp_path / "nowhere"), "which is not a folder"),
    ]
    for setting, said in refused:
        with pytest.raises(InputValidationError, match=said):
            configured({"SCRIBE_VOICES_DIR": setting})


def test_this_file_loads_without_scribe_voices_as_its_red_run_at_the_base_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "scribe.voices", cast("ModuleType", None))
    spec = importlib.util.spec_from_file_location("voices_tests_at_the_base", __file__)
    assert spec is not None
    assert spec.loader is not None

    spec.loader.exec_module(importlib.util.module_from_spec(spec))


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
