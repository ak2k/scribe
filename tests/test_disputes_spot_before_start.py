"""A spot on a word timed before 0 is recorded from 0, so `scribe disputes` lists it."""

from __future__ import annotations

from pathlib import Path

from scribe.disputes import find_disputes
from scribe.errors import InputValidationError
from scribe.pick import Side, assemble, find_spots
from scribe.schema import Engine, Source, Transcript, Word


def _transcript(engine: str, words: list[Word]) -> Transcript:
    return Transcript(
        source=Source(kind="audio", ref="recording.mp3"),
        engine=Engine(name=engine),
        duration=None,
        text="",
        words=words,
    )


def _listed(start: float, end: float) -> tuple[str, list[tuple[float, float, str]], Word]:
    """Pick a spot on an opening word timed `start` to `end`, then list the disputes."""
    rest = [Word(text="had", start=1.0, end=1.5), Word(text="hats", start=2.0, end=2.5)]
    said = _transcript("xai-stt", [Word(text="cats", start=start, end=end), *rest])
    heard = _transcript("parakeet-mlx", [Word(text="bats", start=start, end=end), *rest])
    spots = find_spots(said.words, heard.words)
    sides: list[Side] = ["transcript"] * len(spots)
    picked = assemble(said, heard, spots, sides, {"pick_reference": "parakeet-mlx"})

    try:
        entries = find_disputes(picked, Path("m.json")).entries
    except InputValidationError as exc:
        return str(exc), [], picked.words[0]
    return "", [(entry.start, entry.end, entry.delivered) for entry in entries], picked.words[0]


def test_a_spot_on_a_word_timed_before_the_recording_is_listed_from_its_start() -> None:
    refused, entries, word = _listed(-0.2, 0.5)

    assert refused == ""
    assert entries == [(0.0, 0.5, "cats")]
    # Only the record is held at 0; the word keeps the recognizer's time.
    assert (word.start, word.end) == (-0.2, 0.5)


def test_a_spot_on_a_word_that_also_ends_before_the_recording_is_listed_at_its_start() -> None:
    refused, entries, _ = _listed(-0.5, -0.2)

    assert refused == ""
    assert entries == [(0.0, 0.0, "cats")]
