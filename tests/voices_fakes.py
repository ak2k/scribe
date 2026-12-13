"""Calls staged as transcripts, and a faked worker that hears a chosen voice in each turn."""

from __future__ import annotations

import hashlib
import json
import math
from typing import TYPE_CHECKING, cast

from typer.testing import CliRunner

from scribe.cli import app
from scribe.diarizer import DIMENSION, PyannoteDiarizer
from scribe.schema import Engine, Source, Transcript, Word
from tests.diarizer_fakes import FakeWorker, answer, found

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

runner = CliRunner()
# A word a second, so a turn of three is one 2.9 s centroid segment.
TURN_WORDS = 3
# One more than the 15 segments a centroid needs.
TURNS_EACH = 16
Voice = list[float]


def axis(index: int) -> Voice:
    """The unit voice along one axis."""
    return [float(at == index) for at in range(DIMENSION)]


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
