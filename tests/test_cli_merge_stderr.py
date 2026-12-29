from __future__ import annotations

import errno
import io
import os
import pty
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, override

import pytest

from scribe.cli import app
from scribe.schema import Engine, Source, Transcript, Word

if TYPE_CHECKING:
    from collections.abc import Buffer


class _OneLineReader(io.BytesIO):
    """A stderr whose reader closes the pipe once it holds a whole line."""

    @override
    def write(self, data: Buffer, /) -> int:
        if b"\n" in self.getvalue():
            raise BrokenPipeError(errno.EPIPE, os.strerror(errno.EPIPE))
        return super().write(data)


def _side(path: Path, *said: str) -> Path:
    Transcript(
        source=Source(kind="audio", ref=f"{path.stem}.wav"),
        engine=Engine(name="xai-stt", params={}),
        language=None,
        duration=30.0,
        text=" ".join(said),
        words=[
            Word(text=text, start=float(at), end=at + 0.2, speaker=0)
            for at, text in enumerate(said)
        ],
    ).dump(path)
    return path


def test_a_stderr_reader_that_leaves_after_the_wordless_line_does_not_fail_the_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / "call.app.json")
    out = tmp_path / "merged.json"
    reader = _OneLineReader()
    monkeypatch.setattr(
        sys, "stderr", io.TextIOWrapper(reader, encoding="utf-8", write_through=True)
    )

    with pytest.raises(SystemExit) as stopped:
        app(["merge", str(mic), str(far), "--out", str(out)])

    assert [word.text for word in Transcript.load(out).words] == ["Hello", "anyone", "there?"]
    assert (stopped.value.code, capsys.readouterr().out) == (0, f"{out}\n")
    assert reader.getvalue().decode() == (
        f"scribe: APP {far} has no words; merged the other side's words alone\n"
    )


def test_a_stderr_with_no_reader_does_not_fail_a_merge_with_a_wordless_side(
    tmp_path: Path,
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / "call.app.json")
    out = tmp_path / "merged.json"
    reader, writer = os.pipe()
    os.close(reader)
    argv = [sys.executable, "-c", "from scribe.cli import app; app()", "merge", mic, far]

    # S603: this interpreter, a constant program and test-chosen paths. A run of its own, as a
    # line still held when the interpreter ends changes the exit code.
    result = subprocess.run(  # noqa: S603
        [*argv, "--out", out], stdout=subprocess.PIPE, stderr=writer, check=False, timeout=60
    )
    os.close(writer)

    assert (result.returncode, result.stdout) == (0, f"{out}\n".encode())


def test_a_pipe_with_room_in_its_last_page_gets_both_lines_as_the_stream_spells_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    # A name that is not UTF-8, with a letter that latin-1 and UTF-8 spell differently.
    far = _side(tmp_path / "far.json").rename(tmp_path / "caf\u00e9\udcff.json")
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    # Every page of the pipe is in use and the last has room: `select` says it is not writable.
    size = os.write(writer, bytes(1 << 20))
    os.read(reader, size)
    os.write(writer, bytes(size - 2000))

    with os.fdopen(writer, "w", encoding="latin-1", errors="backslashreplace") as stderr:
        monkeypatch.setattr(sys, "stderr", stderr)
        app(
            ["merge", str(mic), str(far), "--out", str(tmp_path / "out.json")],
            standalone_mode=False,
        )
    said = os.read(reader, 1 << 20).lstrip(b"\0").splitlines()
    os.close(reader)

    line = f"scribe: APP {far} has no words; merged the other side's words alone"
    assert said[0] == line.encode("latin-1", "backslashreplace")
    assert said[1].startswith(b"scribe: merged 0 app words and 3 of 3 mic words")
    assert len(said) == 2


def test_a_terminal_escape_in_a_wordless_name_is_printed_only_on_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / "a\x1b[31mb.json")
    said: list[bytes] = []
    for reader, writer in (os.pipe(), pty.openpty()):
        with os.fdopen(writer, "w", encoding="utf-8") as stderr:
            monkeypatch.setattr(sys, "stderr", stderr)
            app(["merge", str(mic), str(far)], standalone_mode=False)
            said.append(os.read(reader, 1 << 16).partition(b" has no words")[0])
        os.close(reader)

    start = f"scribe: APP {tmp_path}/a"
    assert said == [f"{start}b.json".encode(), f"{start}\x1b[31mb.json".encode()]


# A stderr that passes its bytes on through a buffer of its own, over a reader that leaves.
_WRAPPED = {
    "a buffer over a stream with no descriptor": """
class Reader(io.BytesIO):
    def write(self, data):
        if self.getvalue():
            raise BrokenPipeError
        return super().write(data)
sys.stderr = io.TextIOWrapper(io.BufferedWriter(Reader()), encoding="utf-8")
""",
    "a compressor over a pipe": """
sys.stderr = io.TextIOWrapper(gzip.GzipFile(fileobj=sys.stderr.buffer, mode="wb"), "utf-8")
""",
}


@pytest.mark.parametrize("wrap", _WRAPPED.values(), ids=_WRAPPED)
def test_a_line_that_a_buffer_still_holds_at_shutdown_does_not_fail_the_merge(
    tmp_path: Path, wrap: str
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / "call.app.json")
    out = tmp_path / "merged.json"
    program = f"import gzip, io, sys; from scribe.cli import app{wrap}app()"
    reader, writer = os.pipe()
    os.close(reader)

    # S603: this interpreter, a program of this module's and test-chosen paths. A run of its
    # own, as only the interpreter's end flushes the line still held.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", program, "merge", mic, far, "--out", out],
        stdout=subprocess.PIPE,
        stderr=writer,
        check=False,
        timeout=60,
    )
    os.close(writer)

    assert (result.returncode, result.stdout) == (0, f"{out}\n".encode())


def test_the_readme_says_a_failed_write_to_stderr_does_not_fail_a_finished_merge() -> None:
    readme = Path(__file__).parent.parent / "README.md"

    assert (
        "A finished merge still prints its path and exits 0 when writing that line or the "
        "summary to stderr fails."
    ) in " ".join(readme.read_text(encoding="utf-8").split())
