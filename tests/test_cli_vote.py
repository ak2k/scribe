from __future__ import annotations

import contextlib
import os
import resource
import signal
import stat
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from scribe.cli import app
from scribe.outputs import prove_writable
from scribe.schema import Engine, Source, Transcript, Word
from scribe.vote import vote_transcripts

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from scribe.outputs import OutputPlan

runner = CliRunner()


def _write(path: Path, engine: str, *said: tuple[str, float]) -> Path:
    """Write a transcript whose words each last 0.4 s from the given start."""
    words = [Word(text=text, start=start, end=start + 0.4, speaker=0) for text, start in said]
    Transcript(
        source=Source(kind="audio", ref="meeting.mp3"),
        engine=Engine(name=engine),
        language="en",
        duration=9.0,
        text=" ".join(text for text, _ in said),
        words=words,
    ).dump(path)
    return path


def _inputs(tmp_path: Path, backbone: str = "meeting.transcript.json") -> list[Path]:
    return [
        _write(tmp_path / backbone, "xai-stt", ("the", 0.0), ("cat", 0.5), ("sat", 1.0)),
        _write(tmp_path / "parakeet.json", "parakeet", ("the", 0.0), ("hat", 0.5), ("sat", 1.0)),
        _write(tmp_path / "gemini.json", "gemini", ("the", 0.0), ("hat", 0.5), ("sat", 1.0)),
    ]


def test_vote_writes_the_voted_transcript_beside_the_backbone(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)

    result = runner.invoke(app, ["vote", *map(str, inputs)])

    assert result.exit_code == 0, result.output
    written = tmp_path / "meeting.voted.json"
    assert result.stdout == f"{written}\n"
    voted = Transcript.load(written)
    assert voted.text == "the hat sat"
    assert voted.words[1] == Word(text="hat", start=0.5, end=0.9, speaker=0)
    assert voted.engine.name == "rover"
    assert voted.engine.params["primary"] == "parakeet"
    assert (voted.source, voted.language, voted.duration) == (
        Transcript.load(inputs[0]).source,
        "en",
        9.0,
    )


@pytest.mark.parametrize(
    ("backbone", "voted"),
    [
        ("xai.transcript.json", "xai.voted.json"),
        ("xai.json", "xai.voted.json"),
        ("xai", "xai.voted.json"),
    ],
)
def test_the_default_output_replaces_the_backbones_suffix(
    tmp_path: Path, backbone: str, voted: str
) -> None:
    result = runner.invoke(app, ["vote", *map(str, _inputs(tmp_path, backbone))])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{tmp_path / voted}\n"


def test_out_names_the_output(tmp_path: Path) -> None:
    out = tmp_path / "elsewhere.json"

    result = runner.invoke(app, ["vote", *map(str, _inputs(tmp_path)), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    assert Transcript.load(out).text == "the hat sat"
    assert not (tmp_path / "meeting.voted.json").exists()


def _unsorted(inputs: list[Path]) -> str:
    _write(inputs[1], "parakeet", ("the", 0.0), ("hat", 0.9), ("sat", 0.5))
    return f"PRIMARY {inputs[1]} word 2 starts at 0.5 s"


def _wordless(inputs: list[Path]) -> str:
    _write(inputs[2], "gemini")
    return f"SECONDARY {inputs[2]} has no words"


def _not_a_transcript(inputs: list[Path]) -> str:
    inputs[0].write_text("{}", encoding="utf-8")
    return "is not a transcript"


def _missing(inputs: list[Path]) -> str:
    inputs[0].unlink()
    return "cannot read transcript"


@pytest.mark.parametrize("breakage", [_unsorted, _wordless, _not_a_transcript, _missing])
def test_a_bad_input_is_one_stderr_line_and_exit_two(
    tmp_path: Path, breakage: Callable[[list[Path]], str]
) -> None:
    inputs = _inputs(tmp_path)
    expected = breakage(inputs)

    result = runner.invoke(app, ["vote", *map(str, inputs)])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert result.stderr.startswith("scribe: ")
    assert len(result.stderr.splitlines()) == 1
    assert expected in result.stderr
    assert not (tmp_path / "meeting.voted.json").exists()


def test_an_out_that_is_an_input_is_refused(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)

    result = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(inputs[1])])

    assert result.exit_code == 2
    assert result.stderr == f"scribe: --out {inputs[1]} is PRIMARY\n"
    assert Transcript.load(inputs[1]).engine.name == "parakeet"


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
def test_an_unwritable_out_is_one_stderr_line_and_exit_two(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        result = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(locked / "v.json")])
    finally:
        locked.chmod(0o755)

    assert result.exit_code == 2
    assert result.stderr.startswith(f"scribe: cannot write artifacts to {locked}: ")
    assert len(result.stderr.splitlines()) == 1
    assert list(locked.iterdir()) == []


def test_inputs_transcribed_from_different_recordings_are_refused(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    for path, digest in zip(inputs, ["a" * 64, "a" * 64, "b" * 64], strict=True):
        transcript = Transcript.load(path)
        source = Source(kind="audio", ref="meeting.mp3", sha256=digest)
        transcript.model_copy(update={"source": source}).dump(path)

    result = runner.invoke(app, ["vote", *map(str, inputs)])

    assert result.exit_code == 2
    assert result.stderr.startswith("scribe: ")
    assert len(result.stderr.splitlines()) == 1
    assert str(inputs[2]) in result.stderr
    assert not (tmp_path / "meeting.voted.json").exists()


def test_an_input_without_a_sha256_is_not_compared(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    for path in inputs[1:]:
        transcript = Transcript.load(path)
        source = Source(kind="audio", ref="meeting.mp3", sha256="a" * 64)
        transcript.model_copy(update={"source": source}).dump(path)

    result = runner.invoke(app, ["vote", *map(str, inputs)])

    assert result.exit_code == 0, result.output
    assert Transcript.load(tmp_path / "meeting.voted.json").text == "the hat sat"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_an_out_that_is_a_fifo_with_no_reader_exits_2_not_a_hang(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    out = tmp_path / "voted.json"
    os.mkfifo(out)

    def hung(_signum: int, _frame: object) -> None:
        raise AssertionError("the run hung on the FIFO")

    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(30)
    try:
        result = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(out)])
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
    inputs = _inputs(tmp_path)
    plain = tmp_path / "plain.json"
    written = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(plain)])
    assert written.exit_code == 0, written.output
    out = tmp_path / "voted.json"
    os.mkfifo(out)
    # Open before the run starts, as a reader waiting for it is.
    readers = [os.open(out, os.O_RDONLY | os.O_NONBLOCK)]

    def the_reader_reads(
        backbone: Transcript, primary: Transcript, secondary: Transcript
    ) -> Transcript:
        # The read a waiting reader makes once a writer comes: end of file sends it away.
        with contextlib.suppress(BlockingIOError):
            if os.read(readers[0], 1) == b"":
                os.close(readers.pop())
        return vote_transcripts(backbone, primary, secondary)

    monkeypatch.setattr("scribe.cli.vote_transcripts", the_reader_reads)
    with _hang_fails():
        result = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(out)])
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
    inputs = _inputs(tmp_path)
    out = tmp_path / "voted.json"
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
        result = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(out)])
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
    inputs = _inputs(tmp_path)
    out = tmp_path / "voted.json"
    os.mkfifo(out)
    reader = os.open(out, os.O_RDONLY | os.O_NONBLOCK)

    # As a reader does that stops waiting for its first byte.
    def the_reader_leaves(
        backbone: Transcript, primary: Transcript, secondary: Transcript
    ) -> Transcript:
        os.close(reader)
        return vote_transcripts(backbone, primary, secondary)

    monkeypatch.setattr("scribe.cli.vote_transcripts", the_reader_leaves)
    with _hang_fails():
        result = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(out)])

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith(f"scribe: cannot write transcript to {out}: "), result.stderr
    assert len(result.stderr.splitlines()) == 1
    assert result.stdout == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_out_with_a_reader_needs_one_free_descriptor(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    plain = tmp_path / "plain.json"
    # Also makes every import the run needs before descriptors run short.
    written = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(plain)])
    assert written.exit_code == 0, written.output
    out = tmp_path / "voted.json"
    os.mkfifo(out)
    reader = os.open(out, os.O_RDONLY | os.O_NONBLOCK)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    # Every descriptor below the lowest free one is taken, so a limit one above leaves that one.
    free = os.open(os.devnull, os.O_RDONLY)
    os.close(free)
    resource.setrlimit(resource.RLIMIT_NOFILE, (free + 1, hard))
    try:
        with _hang_fails():
            result = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(out)])
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    try:
        read = os.read(reader, 1 << 20)
    finally:
        os.close(reader)

    assert result.exit_code == 0, result.output
    assert read == plain.read_bytes()


def test_vote_refuses_an_out_whose_folder_takes_no_new_file_before_voting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _inputs(tmp_path)
    folder = tmp_path / "locked"
    folder.mkdir()
    out = folder / "v.json"
    out.write_text("previous\n", encoding="utf-8")
    real_open = os.open

    # As a folder with mode 0o555 does for a user other than root, which ignores modes.
    def no_new_file(path: str | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        if flags & os.O_CREAT and Path(path).parent == folder.resolve():
            raise PermissionError(13, "Permission denied")
        return real_open(path, flags, mode)

    def never(*_args: object) -> Transcript:
        raise AssertionError("voted before the output was proven")

    monkeypatch.setattr(os, "open", no_new_file)
    monkeypatch.setattr("scribe.cli.vote_transcripts", never)

    result = runner.invoke(app, ["vote", *map(str, inputs), "--out", str(out)])

    assert result.exit_code == 2, result.output
    assert result.stderr == (
        f"scribe: cannot write transcript to {out}: "
        f"cannot add a file to {folder.resolve()}: Permission denied\n"
    ), result.stderr
    assert result.stdout == ""
    assert out.read_text(encoding="utf-8") == "previous\n"
