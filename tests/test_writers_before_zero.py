"""A time before 0, as a recognizer can give a word, is written as 0."""

from __future__ import annotations

from scribe import writers
from scribe.schema import Engine, Source, Transcript, Turn
from scribe.writers import build_cues, hms, to_srt, to_vtt


def _times(subtitles: str) -> list[str]:
    return [line for line in subtitles.splitlines() if " --> " in line]


def test_a_cue_timed_before_zero_starts_at_zero() -> None:
    turns = [
        Turn(speaker="Speaker 1", start=-0.3, end=-0.1, text="Yes."),
        Turn(speaker="Speaker 2", start=-0.02, end=0.9, text="Ready?"),
        Turn(speaker="Speaker 1", start=1.0, end=2.0, text="Good."),
    ]
    transcript = Transcript(
        source=Source(kind="audio", ref="fixture.mp3"),
        engine=Engine(name="xai-stt", model="grok-voice-transcribe-2.0"),
        text="Yes. Ready? Good.",
        turns=turns,
    )
    expected = [
        "00:00:00.000 --> 00:00:01.000",
        "00:00:00.000 --> 00:00:00.900",
        "00:00:01.000 --> 00:00:02.000",
    ]

    assert _times(to_vtt(transcript)) == expected
    assert _times(to_srt(transcript)) == [time.replace(".", ",") for time in expected]
    assert [cue.start for cue in build_cues(transcript)] == [0.0, 0.0, 1.0]
    assert hms(-1) == "00:00:00"
    stamp = writers._stamp  # pyright: ignore[reportPrivateUsage]  # no cue reaches it below 0
    assert stamp(-0.02, ".") == "00:00:00.000"
    assert "below 0 is written as 0" in " ".join((hms.__doc__ or "").split())
    assert "start below 0 is moved to 0" in " ".join((build_cues.__doc__ or "").split())
