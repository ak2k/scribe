from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import os
import resource
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, override

import pytest
from typer.testing import CliRunner

from scribe.cli import app, merge
from scribe.outputs import prove_writable
from scribe.schema import Engine, Source, Transcript, Word
from scribe.tracks import merge_tracks
from tests.cleanup_fakes import patch_backend

if TYPE_CHECKING:
    from collections.abc import Buffer, Generator

    from scribe.outputs import OutputPlan
    from scribe.tracks import Merged, TrackFile

FIXTURES = Path(__file__).parent / "fixtures"
runner = CliRunner()


def _write(
    path: Path,
    *said: tuple[str, float],
    speaker: int = 0,
    duration: float | None = 30.0,
    params: dict[str, float | int | bool | str] | None = None,
    language: str | None = None,
) -> Path:
    Transcript(
        source=Source(kind="audio", ref=f"{path.stem}.wav"),
        engine=Engine(name="xai-stt", params=params or {}),
        language=language,
        duration=duration,
        text=" ".join(text for text, _ in said),
        words=[
            Word(text=text, start=start, end=start + 0.2, speaker=speaker) for text, start in said
        ],
    ).dump(path)
    return path


def _pair(tmp_path: Path, *, mic_shift: float = 0.05) -> tuple[Path, Path]:
    app_said = [("we", 1.0), ("can", 1.3), ("ship", 1.6), ("it.", 1.9), ("Yeah.", 4.0)]
    copies = [(text, start + mic_shift) for text, start in app_said]
    mic_said = [("Hello", 0.2), *copies[:4], ("right", 3.0), copies[4], ("thanks", 6.0)]
    mic = _write(tmp_path / "call.mic.transcript.json", *mic_said, speaker=1)
    return mic, _write(tmp_path / "call.app.json", *app_said, speaker=4)


def test_merge_writes_beside_mic_and_prints_only_the_path(tmp_path: Path) -> None:
    mic, app_path = _pair(tmp_path)

    result = runner.invoke(app, ["merge", str(mic), str(app_path)])

    assert result.exit_code == 0, result.output
    written = tmp_path / "call.mic.merged.json"
    assert result.stdout == f"{written}\n"
    assert result.stderr == (
        "scribe: merged 5 app words and 3 of 8 mic words; 5 mic words dropped as bleed-1 "
        "copies, by run length 1/2/3+: 1/0/4; offset +0.000 s, from --offset\n"
    )
    merged = Transcript.load(written)
    assert merged.tracks is not None
    assert merged.tracks[0].label == "Me"


def test_out_and_me_name_the_output_and_the_operator(tmp_path: Path) -> None:
    mic, app_path = _pair(tmp_path)
    out = tmp_path / "elsewhere.json"

    result = runner.invoke(
        app, ["merge", str(mic), str(app_path), "--out", str(out), "--me", "Alice"]
    )

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    tracks = Transcript.load(out).tracks
    assert tracks is not None
    assert tracks[0].label == "Alice"


def test_the_offset_is_the_one_given_and_never_warned(tmp_path: Path) -> None:
    mic, app_path = _pair(tmp_path, mic_shift=0.7)
    out = tmp_path / "merged.json"

    result = runner.invoke(
        app, ["merge", str(mic), str(app_path), "--offset", "0.7", "--out", str(out)]
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == (
        "scribe: merged 5 app words and 3 of 8 mic words; 5 mic words dropped as bleed-1 "
        "copies, by run length 1/2/3+: 1/0/4; offset +0.700 s, from --offset\n"
    )
    assert Transcript.load(out).engine.params["merge_offset_s"] == 0.7


def test_no_offset_given_is_zero_whatever_the_stems_hold(tmp_path: Path) -> None:
    mic, app_path = _pair(tmp_path, mic_shift=0.7)
    out = tmp_path / "merged.json"

    result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert "8 of 8 mic words; 0 mic words dropped" in result.stderr
    assert Transcript.load(out).engine.params["merge_offset_s"] == 0.0


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def _merged(tmp_path: Path) -> Path:
    mic, app_path = _pair(tmp_path)
    out = tmp_path / "merged.json"
    runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])
    return out


@pytest.mark.parametrize(
    ("case", "message"),
    [
        pytest.param("missing", "cannot read transcript", id="missing"),
        pytest.param("not-a-transcript", "is not a transcript", id="not-a-transcript"),
        pytest.param("no-words", "neither has words", id="no-words"),
        pytest.param("merged", "merges two tracks already", id="merged"),
        pytest.param("same-file", "are one transcript", id="same-file"),
        pytest.param("skew", "30.0 s and APP", id="skew"),
        pytest.param("out-is-mic", "--out", id="out-is-mic"),
        pytest.param("nan", "--offset", id="offset-nan"),
        pytest.param("inf", "--offset", id="offset-inf"),
        pytest.param("-inf", "--offset", id="offset-minus-inf"),
        pytest.param("Speaker 1", "--me", id="me-numbered"),
        pytest.param(" speaker ? ", "--me", id="me-unattributed"),
        pytest.param("Speaker 1:", "--me", id="me-colon"),
        pytest.param("**Speaker 2**", "--me", id="me-bold"),
        pytest.param("no-duration", "APP", id="no-duration"),
    ],
)
def test_a_refused_merge_exits_two_and_writes_nothing(
    tmp_path: Path, case: str, message: str
) -> None:
    mic, app_path = _pair(tmp_path)
    extra: list[str] = []
    if case == "missing":
        app_path = tmp_path / "absent.json"
    elif case == "not-a-transcript":
        app_path.write_text('{"text": "hi"}', encoding="utf-8")
    elif case == "no-words":
        _write(mic)
        _write(app_path)
    elif case == "merged":
        shutil.copy(_merged(tmp_path), app_path)
    elif case == "same-file":
        app_path = mic
    elif case == "skew":
        _write(app_path, ("we", 1.0), duration=33.0)
    elif case == "no-duration":
        _write(app_path, ("we", 1.0), duration=None)
    elif case == "out-is-mic":
        extra = ["--out", str(mic)]
    elif "peaker" in case:
        extra = ["--me", case]
    else:
        extra = ["--offset", case]
    before = _snapshot(tmp_path)

    result = runner.invoke(app, ["merge", str(mic), str(app_path), *extra])

    assert result.exit_code == 2
    assert message in result.stderr
    assert result.stderr.count("\n") == 1
    assert result.stdout == ""
    assert _snapshot(tmp_path) == before


def test_a_wordless_app_side_keeps_every_mic_word_as_the_operators(tmp_path: Path) -> None:
    said = [("Hello", 0.2), ("anyone", 1.0), ("there?", 1.4)]
    mic = _write(tmp_path / "call.mic.json", *said, speaker=1)
    app_path = _write(tmp_path / "call.app.json")
    out = tmp_path / "merged.json"

    result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    assert result.stderr.splitlines()[0] == (
        f"scribe: APP {app_path} has no words; merged the other side's words alone"
    )
    assert result.stderr.count("\n") == 2
    merged = Transcript.load(out)
    assert merged.tracks is not None
    assert merged.tracks[0].label == "Me"
    assert [(w.text, w.start, w.speaker, w.track) for w in merged.words] == [
        (text, start, 0, 0) for text, start in said
    ]
    assert merged.engine.params["merge_mic_words"] == len(said)
    assert merged.engine.params["merge_app_words"] == 0


def test_a_wordless_mic_side_keeps_every_app_word_with_its_speaker(tmp_path: Path) -> None:
    said = [("we", 1.0), ("can", 1.3), ("ship", 1.6)]
    mic = _write(tmp_path / "call.mic.json", speaker=1)
    app_path = _write(tmp_path / "call.app.json", *said, speaker=4)
    out = tmp_path / "merged.json"

    result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    assert result.stderr.splitlines()[0] == (
        f"scribe: MIC {mic} has no words; merged the other side's words alone"
    )
    assert result.stderr.count("\n") == 2
    merged = Transcript.load(out)
    assert merged.tracks is not None
    assert [(w.text, w.start, w.speaker, w.track) for w in merged.words] == [
        (text, start, 4, 1) for text, start in said
    ]
    assert merged.engine.params["merge_mic_words"] == 0
    assert merged.engine.params["merge_app_words"] == len(said)


def test_two_wordless_sides_exit_two_naming_both(tmp_path: Path) -> None:
    mic = _write(tmp_path / "call.mic.json")
    app_path = _write(tmp_path / "call.app.json")
    # Bytes that differ, so the one-transcript refusal cannot be the one answering.
    assert mic.read_bytes() != app_path.read_bytes()
    before = _snapshot(tmp_path)

    result = runner.invoke(app, ["merge", str(mic), str(app_path)])

    assert result.exit_code == 2
    assert f"MIC {mic} and APP {app_path}" in result.stderr
    assert "neither has words" in result.stderr
    assert result.stderr.count("\n") == 1
    assert result.stdout == ""
    assert _snapshot(tmp_path) == before


def test_one_wordless_transcript_given_twice_is_refused_as_wordless(tmp_path: Path) -> None:
    mic = _write(tmp_path / "call.mic.json")
    app_path = tmp_path / "call.app.json"
    shutil.copy(mic, app_path)

    result = runner.invoke(app, ["merge", str(mic), str(app_path)])

    assert result.exit_code == 2
    assert "neither has words" in result.stderr


@pytest.mark.parametrize("wordless", ["MIC", "APP"])
def test_a_one_sided_merge_takes_the_language_of_the_side_with_words(
    tmp_path: Path, wordless: str
) -> None:
    said = [("we", 1.0), ("can", 1.3)]
    sides = {
        role: _write(tmp_path / f"call.{role}.json", language="")
        if role == wordless
        else _write(tmp_path / f"call.{role}.json", *said, language="en")
        for role in ("MIC", "APP")
    }
    mic, app_path = sides["MIC"], sides["APP"]
    out = tmp_path / "merged.json"

    result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert Transcript.load(out).language == "en"


def test_turns_holds_every_word_of_a_call_with_one_wordless_side(tmp_path: Path) -> None:
    said = [("Hello", 0.2), ("anyone", 1.0), ("there?", 1.4), ("Guess", 5.0), ("not.", 5.3)]
    mic = _write(tmp_path / "call.mic.json", *said, speaker=1)
    app_path = _write(tmp_path / "call.app.json")
    out = tmp_path / "merged.json"
    merged = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])
    assert merged.exit_code == 0, merged.output

    result = runner.invoke(
        app, ["turns", str(out), "--no-llm-speakers", "--no-audio-speakers", "--stdout"]
    )

    assert result.exit_code == 0, result.output
    assert all(text in result.stdout for text, _ in said)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["fill", "MERGED", "PLAIN"], id="fill-transcript"),
        pytest.param(["fill", "PLAIN", "MERGED"], id="fill-reference"),
        pytest.param(["vote", "MERGED", "PLAIN", "OTHER"], id="vote-backbone"),
        pytest.param(["vote", "PLAIN", "MERGED", "OTHER"], id="vote-primary"),
        pytest.param(["vote", "PLAIN", "OTHER", "MERGED"], id="vote-secondary"),
        pytest.param(["pick", "MERGED", "PLAIN", "--sides-from", "ABSENT"], id="pick-transcript"),
        pytest.param(["pick", "PLAIN", "MERGED", "--sides-from", "ABSENT"], id="pick-reference"),
        pytest.param(["gaps", "MERGED", "ABSENT"], id="gaps"),
        pytest.param(["gemini", "ABSENT", "--anchor", "MERGED"], id="gemini-anchor"),
        pytest.param(["disputes", "MERGED"], id="disputes"),
    ],
)
def test_a_merged_input_is_refused_where_its_tracks_would_be_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    # Nothing past the refusal may reach a model or the network.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    said = [("we", 1.0), ("can", 1.3), ("ship", 1.6)]
    paths = {
        "MERGED": _merged(tmp_path),
        "PLAIN": _write(tmp_path / "plain.json", *said),
        "OTHER": _write(tmp_path / "other.json", *said),
        "ABSENT": tmp_path / "absent.wav",
    }
    before = _snapshot(tmp_path)

    result = runner.invoke(app, [str(paths.get(arg, arg)) for arg in argv])

    assert result.exit_code == 2, result.output
    assert f"{paths['MERGED']} merges two tracks" in result.stderr
    assert result.stderr.count("\n") == 1
    assert result.stdout == ""
    assert _snapshot(tmp_path) == before


def test_turns_on_a_call_with_one_far_speaker_runs_neither_speaker_pass(tmp_path: Path) -> None:
    merged = _merged(tmp_path)

    result = runner.invoke(app, ["turns", str(merged), "--attendees", "Bruno", "--stdout"])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("**Me**")
    assert "**Speaker 1**" in result.stdout
    # The operator is no second speaker for the far side's passes to tell apart.
    assert result.stderr.splitlines() == [
        "scribe: names from the words: no speaker pass ran (fewer than two speakers), "
        "so nobody was named"
    ]


def test_turns_off_flags_on_a_merged_transcript_print_nothing_to_stderr(tmp_path: Path) -> None:
    merged = _merged(tmp_path)

    result = runner.invoke(
        app, ["turns", str(merged), "--no-llm-speakers", "--no-audio-speakers", "--stdout"]
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == ""


def test_the_recorded_sha256_is_of_the_bytes_merged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _pair(tmp_path)
    original = mic.read_bytes()
    replaced = _write(tmp_path / "replaced.json", ("Replaced", 0.2), speaker=1).read_bytes()
    read_bytes = Path.read_bytes
    reads = 0

    def replaced_after_one_read(self: Path) -> bytes:
        nonlocal reads
        if self != mic:
            return read_bytes(self)
        reads += 1
        return original if reads == 1 else replaced

    monkeypatch.setattr(Path, "read_bytes", replaced_after_one_read)
    out = tmp_path / "merged.json"

    result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 0, result.output
    merged = Transcript.load(out)
    assert "Replaced" not in merged.text
    assert merged.engine.params["merge_mic_sha256"] == hashlib.sha256(original).hexdigest()


def _reading_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *app_said: tuple[str, float]
) -> str:
    """The reading copy of a call whose mic recovered "remote." at 2.05 s in a second pass."""
    patch_backend(monkeypatch)
    mic = _write(
        tmp_path / "call.mic.json",
        ("Hi", 0.2),
        ("remote.", 2.05),
        ("thanks", 6.0),
        speaker=1,
        params={"fill_ranges": "[[2.0, 2.3]]"},
    )
    app_path = _write(tmp_path / "call.app.json", *app_said, speaker=4)
    merged, copy = tmp_path / "merged.json", tmp_path / "merged.curated.md"
    for argv in (
        ["merge", str(mic), str(app_path), "--out", str(merged)],
        ["turns", str(merged), "--no-llm-speakers", "--no-audio-speakers"],
        ["cleanup", str(tmp_path / "merged.turns.json"), "--curated", str(copy)],
    ):
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
    return copy.read_text(encoding="utf-8")


def test_a_fill_dropped_as_bleed_notes_no_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = _reading_copy(tmp_path, monkeypatch, ("We", 1.0), ("remote.", 2.0), ("ok", 3.0))

    assert "remote." in copy
    assert "recovered" not in copy


def test_a_kept_fill_notes_only_its_own_tracks_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = _reading_copy(tmp_path, monkeypatch, ("We", 1.0), ("talk", 2.1), ("ok", 3.0))

    assert copy.count("recovered") == 1
    assert "**Me | 00:00:02**\n[Includes speech recovered" in copy
    assert "**Speaker 1 | 00:00:02**\ntalk" in copy


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_an_out_that_is_a_fifo_with_no_reader_exits_2_not_a_hang(tmp_path: Path) -> None:
    mic, app_path = _pair(tmp_path)
    out = tmp_path / "merged.json"
    os.mkfifo(out)

    def hung(_signum: int, _frame: object) -> None:
        raise AssertionError("the run hung on the FIFO")

    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(30)
    try:
        result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith(f"scribe: cannot write {out}: "), result.stderr
    assert result.stdout == ""
    assert stat.S_ISFIFO(out.lstat().st_mode)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_an_out_that_is_a_fifo_with_a_waiting_reader_gets_the_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _pair(tmp_path)
    plain = tmp_path / "plain.json"
    written = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(plain)])
    assert written.exit_code == 0, written.output
    out = tmp_path / "merged.json"
    os.mkfifo(out)
    # Open before the run starts, as a reader waiting for it is.
    readers = [os.open(out, os.O_RDONLY | os.O_NONBLOCK)]

    def the_reader_reads(mic: TrackFile, app: TrackFile, *, me: str, offset: float) -> Merged:
        # The read a waiting reader makes once a writer comes: end of file sends it away.
        with contextlib.suppress(BlockingIOError):
            if os.read(readers[0], 1) == b"":
                os.close(readers.pop())
        return merge_tracks(mic, app, me=me, offset=offset)

    monkeypatch.setattr("scribe.cli.merge_tracks", the_reader_reads)
    with _hang_fails():
        result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])
    read = b"".join(os.read(reader, 1 << 20) for reader in readers)
    for reader in readers:
        os.close(reader)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    assert read == plain.read_bytes()


@contextlib.contextmanager
def _hang_fails() -> Generator[None]:
    def hung(_signum: int, _frame: object) -> None:
        raise AssertionError("the run hung on the FIFO")

    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(30)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_out_whose_reader_comes_after_the_check_exits_2_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _pair(tmp_path)
    out = tmp_path / "merged.json"
    os.mkfifo(out)
    readers: list[int] = []

    def a_reader_comes(plan: OutputPlan) -> None:
        readers.append(os.open(out, os.O_RDONLY | os.O_NONBLOCK))
        prove_writable(plan)
        # The read a reader such as `cat` makes once a writer comes: end of file sends it away.
        with contextlib.suppress(BlockingIOError):
            if os.read(readers[-1], 1) == b"":
                os.close(readers.pop())

    monkeypatch.setattr("scribe.cli.prove_writable", a_reader_comes)
    with _hang_fails():
        result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])
    for reader in readers:
        os.close(reader)

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith(f"scribe: cannot write {out}: "), result.stderr
    assert len(result.stderr.splitlines()) == 1
    assert result.stdout == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_out_whose_reader_leaves_before_the_write_exits_2_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _pair(tmp_path)
    out = tmp_path / "merged.json"
    os.mkfifo(out)
    reader = os.open(out, os.O_RDONLY | os.O_NONBLOCK)

    # As a reader does that stops waiting for its first byte.
    def the_reader_leaves(mic: TrackFile, app: TrackFile, *, me: str, offset: float) -> Merged:
        os.close(reader)
        return merge_tracks(mic, app, me=me, offset=offset)

    monkeypatch.setattr("scribe.cli.merge_tracks", the_reader_leaves)
    with _hang_fails():
        result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith(f"scribe: cannot write transcript to {out}: "), result.stderr
    assert len(result.stderr.splitlines()) == 1
    assert result.stdout == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_out_with_a_reader_needs_one_free_descriptor(tmp_path: Path) -> None:
    mic, app_path = _pair(tmp_path)
    plain = tmp_path / "plain.json"
    # Also makes every import the run needs before descriptors run short.
    written = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(plain)])
    assert written.exit_code == 0, written.output
    out = tmp_path / "merged.json"
    os.mkfifo(out)
    reader = os.open(out, os.O_RDONLY | os.O_NONBLOCK)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    # Every descriptor below the lowest free one is taken, so a limit one above leaves that one.
    free = os.open(os.devnull, os.O_RDONLY)
    os.close(free)
    resource.setrlimit(resource.RLIMIT_NOFILE, (free + 1, hard))
    try:
        with _hang_fails():
            result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    try:
        read = os.read(reader, 1 << 20)
    finally:
        os.close(reader)

    assert result.exit_code == 0, result.output
    assert read == plain.read_bytes()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_out_replaced_by_a_longer_file_before_its_open_holds_only_the_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _pair(tmp_path)
    plain = tmp_path / "plain.json"
    written = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(plain)])
    assert written.exit_code == 0, written.output
    out = tmp_path / "merged.json"
    os.mkfifo(out)
    real_open = os.open

    # Another process puts a file at the path between the run's look at it and its open.
    def replaced(
        path: str | os.PathLike[str], flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if os.fspath(path) == str(out) and stat.S_ISFIFO(out.lstat().st_mode):
            out.unlink()
            out.write_bytes(b"x" * 2 * len(plain.read_bytes()))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", replaced)
    with _hang_fails():
        result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert out.read_bytes() == plain.read_bytes()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_file_out_replaced_by_a_fifo_with_no_reader_during_the_merge_exits_2_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _pair(tmp_path)
    out = tmp_path / "merged.json"
    out.write_text("{}\n", encoding="utf-8")

    def a_fifo_takes_its_place(mic: TrackFile, app: TrackFile, *, me: str, offset: float) -> Merged:
        out.unlink()
        os.mkfifo(out)
        return merge_tracks(mic, app, me=me, offset=offset)

    monkeypatch.setattr("scribe.cli.merge_tracks", a_fifo_takes_its_place)
    with _hang_fails():
        result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith(f"scribe: cannot write transcript to {out}: "), result.stderr
    assert len(result.stderr.splitlines()) == 1
    assert result.stdout == ""


def test_a_merge_write_that_fails_partway_leaves_the_previous_output_whole(
    tmp_path: Path,
) -> None:
    mic, app_path = _pair(tmp_path)
    written = tmp_path / "call.mic.merged.json"
    written.write_text("previous\n")
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    # Ignored, SIGXFSZ turns a write past the cap into EFBIG, as a full disk fails a write.
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
    try:
        result = runner.invoke(app, ["merge", str(mic), str(app_path)])
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, handler)

    assert result.exit_code == 2, result.output
    assert f"cannot write transcript to {written}" in result.stderr
    assert written.read_text() == "previous\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [mic.name, app_path.name, written.name]
    )


def test_a_merge_write_that_fails_partway_with_no_previous_output_leaves_no_output(
    tmp_path: Path,
) -> None:
    mic, app_path = _pair(tmp_path)
    written = tmp_path / "call.mic.merged.json"
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
    try:
        result = runner.invoke(app, ["merge", str(mic), str(app_path)])
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, handler)

    assert result.exit_code == 2, result.output
    assert f"cannot write transcript to {written}" in result.stderr
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([mic.name, app_path.name])


def test_a_merge_over_an_existing_output_keeps_its_mode_and_leaves_no_temporary_file(
    tmp_path: Path,
) -> None:
    mic, app_path = _pair(tmp_path)
    written = tmp_path / "call.mic.merged.json"
    written.write_text("previous\n")
    written.chmod(0o640)

    result = runner.invoke(app, ["merge", str(mic), str(app_path)])

    assert result.exit_code == 0, result.output
    assert stat.S_IMODE(written.stat().st_mode) == 0o640
    assert written.read_text() != "previous\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [mic.name, app_path.name, written.name]
    )


def test_the_readme_says_a_failed_merge_write_leaves_the_output_as_it_was() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    flat = " ".join(readme.split())

    assert (
        "A write that fails partway (a full disk) leaves a regular output file as it was." in flat
    )


def test_an_out_that_becomes_a_file_after_the_look_is_not_cut_by_a_failed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _pair(tmp_path)
    out = tmp_path / "merged.json"
    out.symlink_to(os.devnull)
    real_open = os.open
    merged = False

    def merging(mic: TrackFile, app: TrackFile, *, me: str, offset: float) -> Merged:
        nonlocal merged
        merged = True
        return merge_tracks(mic, app, me=me, offset=offset)

    # Another process puts a file at the path after the run proved it, before the write's open.
    def replaced(
        path: str | os.PathLike[str], flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if merged and os.fspath(path) == str(out) and out.is_symlink():
            out.unlink()
            out.write_text("previous\n")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr("scribe.cli.merge_tracks", merging)
    monkeypatch.setattr(os, "open", replaced)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
    try:
        result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, handler)

    assert result.exit_code == 2, result.output
    assert f"cannot write transcript to {out}" in result.stderr
    assert out.read_text() == "previous\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [mic.name, app_path.name, out.name]
    )


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_file_out_replaced_by_a_fifo_with_no_reader_during_the_write_exits_2_and_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _pair(tmp_path)
    out = tmp_path / "merged.json"
    out.write_text("previous\n")
    real_fchmod = os.fchmod

    # Another process puts a FIFO at the path while the transcript is being written.
    def a_fifo_takes_its_place(descriptor: int, mode: int) -> None:
        real_fchmod(descriptor, mode)
        if out.is_file():
            out.unlink()
            os.mkfifo(out)

    monkeypatch.setattr(os, "fchmod", a_fifo_takes_its_place)
    with _hang_fails():
        result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith(f"scribe: cannot write transcript to {out}: "), result.stderr
    assert stat.S_ISFIFO(out.lstat().st_mode)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [mic.name, app_path.name, out.name]
    )


def test_a_merge_over_a_set_group_id_output_keeps_the_bit(tmp_path: Path) -> None:
    mic, app_path = _pair(tmp_path)
    written = tmp_path / "call.mic.merged.json"
    written.write_text("previous\n")
    try:
        written.chmod(0o2750)
    # The Nix build sandbox refuses every set-user-ID and set-group-ID bit.
    except PermissionError:
        pytest.skip("the sandbox refuses a set-group-ID bit")
    assert stat.S_IMODE(written.stat().st_mode) == 0o2750

    result = runner.invoke(app, ["merge", str(mic), str(app_path)])

    assert result.exit_code == 0, result.output
    assert stat.S_IMODE(written.stat().st_mode) == 0o2750
    assert written.read_text() != "previous\n"


def _folder_takes_no_new_file(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """As a folder with mode 0o555 does for a user other than root, which ignores modes."""
    real_open = os.open

    def no_new_file(path: str | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        if flags & os.O_CREAT and Path(path).parent == folder.resolve():
            raise PermissionError(13, "Permission denied")
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", no_new_file)


def test_merge_refuses_an_out_whose_folder_takes_no_new_file_before_merging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _pair(tmp_path)
    folder = tmp_path / "locked"
    folder.mkdir()
    out = folder / "m.json"
    out.write_text("previous\n", encoding="utf-8")
    _folder_takes_no_new_file(folder, monkeypatch)

    def never(*_args: object, **_kwargs: object) -> Merged:
        raise AssertionError("merged before the output was proven")

    monkeypatch.setattr("scribe.cli.merge_tracks", never)

    result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 2, result.output
    assert result.stderr == (
        f"scribe: cannot write transcript to {out}: "
        f"cannot add a file to {folder.resolve()}: Permission denied\n"
    ), result.stderr
    assert result.stdout == ""
    assert out.read_text(encoding="utf-8") == "previous\n"


def test_fill_refuses_an_out_whose_folder_takes_no_new_file_before_filling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said = [("we", 1.0), ("can", 1.3), ("ship", 1.6)]
    transcript = _write(tmp_path / "plain.json", *said)
    reference = _write(tmp_path / "other.json", *said)
    folder = tmp_path / "locked"
    folder.mkdir()
    out = folder / "f.json"
    out.write_text("previous\n", encoding="utf-8")
    _folder_takes_no_new_file(folder, monkeypatch)

    def never(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("filled before the output was proven")

    monkeypatch.setattr("scribe.cli.fill_holes", never)

    result = runner.invoke(app, ["fill", str(transcript), str(reference), "--out", str(out)])

    assert result.exit_code == 2, result.output
    assert result.stderr == (
        f"scribe: cannot write transcript to {out}: "
        f"cannot add a file to {folder.resolve()}: Permission denied\n"
    ), result.stderr
    assert result.stdout == ""
    assert out.read_text(encoding="utf-8") == "previous\n"


# Six far-side turns of eight words, no word said twice: (turn's start, its words).
_FAR_TURNS = [
    (20.0 * turn, [f"{chr(97 + turn)}{chr(97 + at)}word" for at in range(8)]) for turn in range(6)
]


def _far_pair(tmp_path: Path, lags: list[float]) -> tuple[Path, Path]:
    """A call whose mic holds a reply to each far-side turn, and that turn's words `lags` late."""
    far = [(text, at + 0.4 * n) for at, said in _FAR_TURNS for n, text in enumerate(said)]
    leaked = [
        (text, at + lag + 0.4 * n)
        for (at, said), lag in zip(_FAR_TURNS, lags, strict=False)
        for n, text in enumerate(said)
    ]
    replies = [(f"reply{chr(97 + turn)}", at + 12.0) for turn, (at, _) in enumerate(_FAR_TURNS)]
    mic_said = sorted([*leaked, *replies], key=lambda said: said[1])
    mic = _write(tmp_path / "call.mic.transcript.json", *mic_said, duration=130.0)
    return mic, _write(tmp_path / "call.app.json", *far, duration=130.0)


@pytest.mark.parametrize("lag", [1.2, -0.8, 0.5, 2.1, -2.1])
def test_a_mic_that_repeats_the_app_at_another_offset_is_warned_of(
    tmp_path: Path, lag: float
) -> None:
    mic, app_path = _far_pair(tmp_path, [lag] * 6)
    out = tmp_path / "merged.json"

    result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 0, result.output
    # Reported, not acted on: every word stays, and the offset applied is the one given.
    assert "54 of 54 mic words; 0 mic words dropped" in result.stderr
    assert Transcript.load(out).engine.params["merge_offset_s"] == 0.0
    assert f"merge again with --offset {lag:.2f}\n" in result.stderr

    again = runner.invoke(
        app, ["merge", str(mic), str(app_path), "--offset", f"{lag:.2f}", "--out", str(out)]
    )

    assert "6 of 54 mic words; 48 mic words dropped" in again.stderr
    assert "merge again" not in again.stderr


@pytest.mark.parametrize(
    "lags",
    [
        pytest.param([], id="no-leak"),
        pytest.param([0.06] * 6, id="leak-inside-the-window"),
        pytest.param([1.2, 1.2], id="two-turns-repeated-back"),
        pytest.param([0.5, 0.9, 1.3, 1.7, 3.0, 4.0], id="repeats-each-with-its-own-delay"),
        pytest.param([2.4] * 6, id="past-the-offsets-tried"),
    ],
)
def test_a_mic_with_no_steady_copy_of_the_app_is_not_warned_of(
    tmp_path: Path, lags: list[float]
) -> None:
    mic, app_path = _far_pair(tmp_path, lags)
    out = tmp_path / "merged.json"

    result = runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert "merge again" not in result.stderr


def _leaked_turns(tmp_path: Path, turns: list[tuple[int, float]]) -> tuple[Path, Path]:
    """A call of one far-side turn per (words, lag), each heard by the mic `lag` late."""
    far: list[tuple[str, float]] = []
    mic_said: list[tuple[str, float]] = []
    for turn, (count, lag) in enumerate(turns):
        for n in range(count):
            text, at = f"{chr(97 + turn)}{chr(97 + n)}word", 20.0 * turn + 0.4 * n
            far.append((text, at))
            mic_said.append((text, at + lag))
        mic_said.append((f"reply{chr(97 + turn)}", 20.0 * turn + 12.0))
    mic = _write(tmp_path / "call.mic.transcript.json", *mic_said, duration=330.0)
    return mic, _write(tmp_path / "call.app.json", *far, duration=330.0)


@pytest.mark.parametrize(
    ("turns", "named"),
    [
        pytest.param([(7, 1.2), (7, 1.2), (6, 1.2)], "1.20", id="20-words-in-3-runs"),
        pytest.param([(8, 0.0), *[(8, 1.2)] * 3], "1.20", id="over-twice-what-was-dropped"),
        pytest.param([*[(8, -0.8)] * 3, *[(8, 1.2)] * 4], "1.20", id="most-words-tried-last"),
        pytest.param([*[(8, -0.8)] * 4, *[(8, 1.2)] * 3], "-0.80", id="most-words-tried-first"),
        pytest.param([*[(8, 1.2)] * 3, *[(8, -0.8)] * 3], "-0.80", id="tie-first-tried"),
    ],
)
def test_a_steady_copy_that_meets_every_floor_is_warned_of(
    tmp_path: Path, turns: list[tuple[int, float]], named: str
) -> None:
    mic, app_path = _leaked_turns(tmp_path, turns)

    result = runner.invoke(app, ["merge", str(mic), str(app_path)])

    assert result.exit_code == 0, result.output
    assert f"merge again with --offset {named}\n" in result.stderr


@pytest.mark.parametrize(
    "turns",
    [
        pytest.param([(6, 1.2)] * 3, id="18-words-in-3-runs"),
        pytest.param([(12, 1.2)] * 2, id="24-words-in-2-runs"),
        pytest.param([(2, 1.2)] * 10, id="20-words-in-runs-of-2"),
        pytest.param([*[(8, 0.0)] * 2, *[(8, 1.2)] * 3], id="not-twice-what-was-dropped"),
    ],
)
def test_a_steady_copy_short_of_a_floor_is_not_warned_of(
    tmp_path: Path, turns: list[tuple[int, float]]
) -> None:
    mic, app_path = _leaked_turns(tmp_path, turns)

    result = runner.invoke(app, ["merge", str(mic), str(app_path)])

    assert result.exit_code == 0, result.output
    assert "merge again" not in result.stderr


def test_the_median_lag_is_named_though_short_runs_were_dropped(tmp_path: Path) -> None:
    # 26 words dropped in runs of 2, more than the 24 repeated; the mean lag is 1.27.
    turns = [*[(2, 0.0)] * 13, (8, 1.2), (8, 1.2), (8, 1.4)]
    mic, app_path = _leaked_turns(tmp_path, turns)

    result = runner.invoke(app, ["merge", str(mic), str(app_path)])

    assert "merge again with --offset 1.20\n" in result.stderr


def test_a_wrong_offset_given_is_warned_of_on_stderr_alone(tmp_path: Path) -> None:
    mic, app_path = _far_pair(tmp_path, [0.06] * 6)
    out = tmp_path / "merged.json"
    runner.invoke(app, ["merge", str(mic), str(app_path), "--out", str(out)])
    unwarned = Transcript.load(out).engine.params

    # Offsets tried around 3 s would miss 0.06 s: the ones tried are counted from zero.
    result = runner.invoke(
        app, ["merge", str(mic), str(app_path), "--offset", "3", "--out", str(out)]
    )

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[1:] == [
        "scribe: the mic repeats the app at offset +0.06 s, not the one applied, so the far "
        "side's words may stand as yours; merge again with --offset 0.06"
    ]
    assert Transcript.load(out).engine.params.keys() == unwarned.keys()


def test_the_readme_and_the_help_say_another_offset_is_reported_and_not_applied() -> None:
    readme = " ".join((FIXTURES.parents[1] / "README.md").read_text().split())
    help_text = " ".join((merge.__doc__ or "").split())

    assert (
        "When the microphone's words repeat the call app's at a steady offset other than the "
        "one applied, `merge` prints a second line naming that offset and does not apply it."
    ) in readme
    assert (
        "When MIC words repeat APP words at a steady offset other than the one applied, "
        "a second stderr line names it; merge does not apply it."
    ) in help_text
    assert "The offset applied is never measured from the words" in help_text
    assert "stderr has one summary line" in help_text


class _OneLineReader(io.BytesIO):
    """A stderr whose reader closes the pipe once it holds a whole line."""

    @override
    def write(self, data: Buffer, /) -> int:
        if b"\n" in self.getvalue():
            raise BrokenPipeError(errno.EPIPE, os.strerror(errno.EPIPE))
        return super().write(data)


def test_a_stderr_reader_that_leaves_after_one_line_does_not_fail_the_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mic, app_path = _far_pair(tmp_path, [1.2] * 6)
    out = tmp_path / "merged.json"
    reader = _OneLineReader()
    monkeypatch.setattr(
        sys, "stderr", io.TextIOWrapper(reader, encoding="utf-8", write_through=True)
    )

    with pytest.raises(SystemExit) as stopped:
        app(["merge", str(mic), str(app_path), "--out", str(out)])

    assert stopped.value.code == 0
    assert capsys.readouterr().out == f"{out}\n"
    assert reader.getvalue().startswith(b"scribe: merged 48 app words and 54 of 54 mic words")


def _pipe_with_room(free: int) -> tuple[int, int]:
    """The two ends of a pipe that takes `free` more bytes and refuses the next at once."""
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    # Filled once to learn its size.
    size = os.write(writer, bytes(1 << 20))
    os.read(reader, size)
    os.write(writer, bytes(size - free))
    return reader, writer


def test_a_stderr_pipe_with_room_for_the_summary_alone_does_not_fail_the_merge(
    tmp_path: Path,
) -> None:
    mic, app_path = _far_pair(tmp_path, [1.2] * 6)
    out = tmp_path / "merged.json"
    # The two lines take 298 bytes.
    reader, writer = _pipe_with_room(200)
    argv = [sys.executable, "-c", "from scribe.cli import app; app()", "merge", mic, app_path]

    # S603: this interpreter, a constant program and test-chosen paths. A run of its own, as a
    # line still held when the interpreter ends changes the exit code.
    result = subprocess.run(  # noqa: S603
        [*argv, "--out", out], stdout=subprocess.PIPE, stderr=writer, check=False
    )
    os.close(writer)
    said = os.read(reader, 1 << 20).lstrip(b"\0")
    os.close(reader)

    assert (result.returncode, result.stdout) == (0, f"{out}\n".encode())
    assert said.startswith(b"scribe: merged 48 app words and 54 of 54 mic words")
    assert said.count(b"\n") == 1


def test_a_line_that_did_not_fit_stderr_costs_no_later_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, app_path = _far_pair(tmp_path, [1.2] * 6)
    reader, writer = _pipe_with_room(200)
    with os.fdopen(writer, "w", encoding="utf-8") as stderr:
        monkeypatch.setattr(sys, "stderr", stderr)
        app(["merge", str(mic), str(app_path)], standalone_mode=False)
        os.read(reader, 1 << 20)
        # As call-finish and call-sweep do, which run the merge in their own process.
        stderr.write("a later line\n")
    said = os.read(reader, 1 << 20)
    os.close(reader)

    assert said == b"a later line\n"


def _far_pair_by_word(tmp_path: Path, lags: list[float]) -> tuple[Path, Path]:
    """A call whose mic holds a reply to each far-side turn, and its 48 words `lags` late."""
    far = [(text, at + 0.4 * n) for at, said in _FAR_TURNS for n, text in enumerate(said)]
    leaked = [(text, at + lag) for (text, at), lag in zip(far, lags, strict=True)]
    replies = [("reply", at + 12.0) for at, _ in _FAR_TURNS]
    mic_said = sorted([*leaked, *replies], key=lambda said: said[1])
    mic = _write(tmp_path / "call.mic.transcript.json", *mic_said, duration=130.0)
    return mic, _write(tmp_path / "call.app.json", *far, duration=130.0)


@pytest.mark.parametrize(
    ("given", "lag", "third"),
    [("1.12", 1.12, 1.42), ("1.124", 1.12, 1.42), ("1.13", 1.12, 1.42), ("1.12", 1.124, 1.372)],
)
def test_the_offset_applied_is_not_named_as_another_one(
    tmp_path: Path, given: str, lag: float, third: float
) -> None:
    # Every third word is later than the two before it: `lag` is the median, named as 1.12, and
    # merging at `given` drops only runs of 2, which do not count for the offset applied.
    mic, app_path = _far_pair_by_word(tmp_path, [lag, lag, third, lag, lag, third, lag, lag] * 6)

    first = runner.invoke(app, ["merge", str(mic), str(app_path)])
    again = runner.invoke(app, ["merge", str(mic), str(app_path), "--offset", given])

    assert "merge again with --offset 1.12\n" in first.stderr
    assert "36 mic words dropped as bleed-1 copies, by run length 1/2/3+: 0/36/0" in again.stderr
    assert "merge again" not in again.stderr


def test_an_offset_that_drops_more_is_named_though_it_rounds_to_the_one_applied(
    tmp_path: Path,
) -> None:
    # A lag of 0.872 is within 0.25 s of the median lag, 1.12, and not of 1.124.
    lags = [1.12, 0.872] * 24
    lags[7] = 1.12
    mic, app_path = _far_pair_by_word(tmp_path, lags)

    given = runner.invoke(app, ["merge", str(mic), str(app_path), "--offset", "1.124"])
    again = runner.invoke(app, ["merge", str(mic), str(app_path), "--offset", "1.12"])

    assert "25 mic words dropped" in given.stderr
    assert "merge again with --offset 1.12\n" in given.stderr
    assert "48 mic words dropped" in again.stderr
    assert "merge again" not in again.stderr


def test_a_lag_just_under_zero_is_named_without_a_minus_sign(tmp_path: Path) -> None:
    mic, app_path = _far_pair(tmp_path, [-0.003] * 6)

    result = runner.invoke(app, ["merge", str(mic), str(app_path), "--offset", "3"])

    assert "the mic repeats the app at offset +0.00 s" in result.stderr
    assert "merge again with --offset 0.00\n" in result.stderr


def _run_merge(
    tmp_path: Path, stderr: int, *, shared: bool = False, limit: str = "pass"
) -> tuple[int | None, bytes]:
    """The exit code of a merge that has a second line to say, None for a hang, and its stdout.

    `shared` sends stdout to `stderr` too; `limit` is run once the program is loaded.
    """
    mic, app_path = _far_pair(tmp_path, [1.2] * 6)
    program = f"import os, resource; from scribe.cli import app; {limit}; app()"
    argv = [sys.executable, "-c", program, "merge", mic, app_path, "--out", os.devnull]
    stdout = tmp_path / "stdout"
    with stdout.open("wb") as own:
        try:
            # S603: this interpreter, a program of this module's and test-chosen paths.
            code = subprocess.run(  # noqa: S603
                argv, stdout=stderr if shared else own, stderr=stderr, check=False, timeout=60
            ).returncode
        except subprocess.TimeoutExpired:
            code = None
    return code, stdout.read_bytes()


# The summary takes 151 bytes, the path 10 and the second line 147.
def test_a_pipe_shared_by_stdout_and_stderr_gets_the_path_when_the_second_line_does_not_fit(
    tmp_path: Path,
) -> None:
    reader, writer = _pipe_with_room(300)

    code, _ = _run_merge(tmp_path, writer, shared=True)
    os.close(writer)
    said = os.read(reader, 1 << 20).lstrip(b"\0").splitlines()
    os.close(reader)

    assert code == 0
    assert said[0].startswith(b"scribe: merged 48 app words and 54 of 54 mic words")
    assert said[1:] == [os.devnull.encode()]


def test_a_file_shared_by_stdout_and_stderr_gets_the_path_when_the_second_line_does_not_fit(
    tmp_path: Path,
) -> None:
    shared, size = tmp_path / "shared", 1 << 16
    shared.write_bytes(bytes(size - 200))

    with shared.open("ab") as log:
        limit = f"resource.setrlimit(resource.RLIMIT_FSIZE, ({size}, {size}))"
        code, _ = _run_merge(tmp_path, log.fileno(), shared=True, limit=limit)
    said = shared.read_bytes().lstrip(b"\0").splitlines()

    assert code == 0
    assert said[0].startswith(b"scribe: merged 48 app words and 54 of 54 mic words")
    assert said[1] == os.devnull.encode()


def test_a_path_that_stdout_refuses_does_not_cost_the_second_line(tmp_path: Path) -> None:
    said = tmp_path / "stderr"
    with said.open("wb") as log:
        code, _ = _run_merge(tmp_path, log.fileno(), limit="os.close(1)")

    assert code == 120
    assert "merge again with --offset 1.20\n" in said.read_text()


def test_a_second_line_that_does_not_fit_stderr_needs_no_free_descriptor_to_be_dropped(
    tmp_path: Path,
) -> None:
    reader, writer = _pipe_with_room(200)
    # Every descriptor below the lowest free one is taken, so a limit one above leaves that one,
    # which the merge needs to write its output.
    limit = (
        "free = os.open(os.devnull, os.O_RDONLY); os.close(free); "
        "resource.setrlimit(resource.RLIMIT_NOFILE, (free + 1, free + 1))"
    )

    result = _run_merge(tmp_path, writer, limit=limit)
    os.close(writer)
    said = os.read(reader, 1 << 20).lstrip(b"\0")
    os.close(reader)

    assert result == (0, f"{os.devnull}\n".encode())
    assert said.startswith(b"scribe: merged 48 app words and 54 of 54 mic words")
    assert said.count(b"\n") == 1


def test_a_second_line_that_would_wait_for_a_reader_of_stderr_does_not_hang_the_merge(
    tmp_path: Path,
) -> None:
    reader, writer = _pipe_with_room(200)
    # A write that does not fit now waits, as for a caller that reads the path and exit code first.
    os.set_blocking(writer, True)

    result = _run_merge(tmp_path, writer)
    os.close(writer)
    said = os.read(reader, 1 << 20).lstrip(b"\0")
    os.close(reader)

    assert result == (0, f"{os.devnull}\n".encode())
    assert said.startswith(b"scribe: merged 48 app words and 54 of 54 mic words")
    assert said.count(b"\n") == 1


def test_a_second_line_that_fits_stderr_follows_the_path(tmp_path: Path) -> None:
    reader, writer = os.pipe()

    code, _ = _run_merge(tmp_path, writer, shared=True)
    os.close(writer)
    said = os.read(reader, 1 << 20).decode().splitlines()
    os.close(reader)

    assert code == 0
    assert said[1:] == [
        os.devnull,
        "scribe: the mic repeats the app at offset +1.20 s, not the one applied, so the far "
        "side's words may stand as yours; merge again with --offset 1.20",
    ]


# The offset with the most words is tried first at sign 1, and last at sign -1.
@pytest.mark.parametrize(("sign", "named"), [(1, "0.54"), (-1, "-0.54")])
def test_an_offset_that_drops_nothing_more_does_not_hide_one_that_does(
    tmp_path: Path, sign: int, named: str
) -> None:
    # 0.25 s pairs 24 words of a median lag of 0, the offset applied, and 0.5 s pairs 21.
    lags = [0.0, 0.0, 0.3, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, *[0.54] * 7] * 3
    # Reversed too at sign -1, so that no mic word starts before the one it followed.
    mic, app_path = _far_pair_by_word(tmp_path, [sign * lag for lag in lags][::sign])

    first = runner.invoke(app, ["merge", str(mic), str(app_path)])
    again = runner.invoke(app, ["merge", str(mic), str(app_path), "--offset", named])

    assert "21 mic words dropped" in first.stderr
    assert f"merge again with --offset {named}\n" in first.stderr
    assert "27 mic words dropped" in again.stderr


def test_a_caller_that_reads_stderr_after_the_path_gets_the_second_line(tmp_path: Path) -> None:
    mic, app_path = _far_pair(tmp_path, [1.2] * 6)
    reader, writer = _pipe_with_room(200)
    os.set_blocking(writer, True)
    # The alarm ends a merge that hangs, and with it the reads below.
    program = "import signal; signal.alarm(30); from scribe.cli import app; app()"
    argv = [sys.executable, "-c", program, "merge", mic, app_path]

    # S603: this interpreter, a constant program and test-chosen paths.
    with subprocess.Popen(  # noqa: S603
        [*argv, "--out", os.devnull], stdout=subprocess.PIPE, stderr=writer
    ) as merging:
        os.close(writer)
        assert merging.stdout is not None
        path = merging.stdout.readline()
        # Long enough that the merge has found stderr full, and well inside its wait for room.
        time.sleep(0.2)
        with os.fdopen(reader, "rb") as stderr:
            said = stderr.read().lstrip(b"\0")

    assert (merging.returncode, path) == (0, f"{os.devnull}\n".encode())
    assert said.endswith(b"merge again with --offset 1.20\n")
