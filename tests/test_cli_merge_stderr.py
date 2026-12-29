from __future__ import annotations

import codecs
import errno
import gzip
import io
import os
import pty
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import IO, TYPE_CHECKING, cast, override

import pytest

from scribe.cli import app
from scribe.schema import Engine, Source, Transcript, Word
from tests.test_cli_merge import (
    _far_pair,  # pyright: ignore[reportPrivateUsage]  # its pair
    _pipe_with_room,  # pyright: ignore[reportPrivateUsage]  # its pipe
)

if TYPE_CHECKING:
    from collections.abc import Buffer, Callable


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


def _said(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    over: Callable[[IO[bytes]], IO[str]],
    name: str = "call.app.json",
) -> tuple[bytes, str]:
    """What merge leaves in a file under the stderr `over` builds, and the wordless-side line."""
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / "far.json").rename(tmp_path / name)
    log = tmp_path / "stderr"
    with log.open("wb") as raw, over(raw) as stderr:
        monkeypatch.setattr(sys, "stderr", stderr)
        app(["merge", str(mic), str(far)], standalone_mode=False)
    return log.read_bytes(), f"scribe: APP {far} has no words; merged the other side's words alone"


_SUMMARY = "scribe: merged 0 app words and 3 of 3 mic words"


def test_a_stderr_that_names_no_encoding_gets_both_lines_and_the_path_is_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    said, line = _said(
        tmp_path, monkeypatch, lambda raw: cast("IO[str]", codecs.getwriter("utf-8")(raw))
    )

    assert capsys.readouterr().out == f"{tmp_path / 'call.mic.merged.json'}\n"
    first, second = said.decode().splitlines()
    assert first == line
    assert second.startswith(_SUMMARY)


class _Adapter:
    """A caller's own stderr that can print and no more: no descriptor, encoding or terminal."""

    def __init__(self) -> None:
        self.text = io.StringIO()

    def write(self, text: str) -> int:
        return self.text.write(text)

    def flush(self) -> None:
        pass


def test_a_stderr_that_can_only_print_gets_the_summary_and_the_offset_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = _far_pair(tmp_path, [1.2] * 6)
    adapter = _Adapter()
    monkeypatch.setattr(sys, "stderr", adapter)

    app(["merge", str(mic), str(far)], standalone_mode=False)

    summary, offset = adapter.text.getvalue().splitlines()
    assert summary.startswith("scribe: merged 48 app words and 54 of 54 mic words")
    assert offset.endswith("merge again with --offset 1.20")


# typer writes UTF-8 to a stream that says ASCII; the others start with one byte-order mark.
@pytest.mark.parametrize(
    ("encoding", "spelled"), [("ascii", "utf-8"), ("utf-8-sig", "utf-8-sig"), ("utf-16", "utf-16")]
)
def test_both_lines_are_encoded_as_one_text_by_the_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str, spelled: str
) -> None:
    said, line = _said(
        tmp_path,
        monkeypatch,
        lambda raw: io.TextIOWrapper(raw, encoding, "backslashreplace"),
        "caf\u00e9.json",
    )

    first, second = said.decode(spelled).splitlines()
    assert first == line
    assert second.startswith(_SUMMARY)


def test_a_stderr_that_compresses_gets_both_lines_in_its_own_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said, line = _said(
        tmp_path,
        monkeypatch,
        lambda raw: io.TextIOWrapper(gzip.GzipFile(fileobj=raw, mode="wb"), "utf-8"),
    )

    assert b"scribe: " not in said
    first, second = gzip.decompress(said).decode().splitlines()
    assert first == line
    assert second.startswith(_SUMMARY)


@pytest.mark.parametrize("color", [True, False])
def test_an_explicit_color_setting_decides_on_an_escape_in_a_name_over_the_kind_of_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, color: bool
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / "a\x1b[31mb.json")
    # The kind that decides the other way when no color is set.
    reader, writer = os.pipe() if color else pty.openpty()

    with os.fdopen(writer, "w", encoding="utf-8") as stderr:
        monkeypatch.setattr(sys, "stderr", stderr)
        app(["merge", str(mic), str(far)], standalone_mode=False, color=color)
        said = os.read(reader, 1 << 16).partition(b" has no words")[0]
    os.close(reader)

    shown = "a\x1b[31mb.json" if color else "ab.json"
    assert said == f"scribe: APP {tmp_path}/{shown}".encode()


def test_a_stderr_with_strict_errors_gets_a_name_it_cannot_encode_escaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said, _ = _said(
        tmp_path, monkeypatch, lambda raw: io.TextIOWrapper(raw, "utf-8"), "caf\udce9.json"
    )

    first, second = said.decode().splitlines()
    assert first.startswith(f"scribe: APP {tmp_path}/caf\\udce9.json has no words;")
    assert second.startswith(_SUMMARY)


@pytest.mark.parametrize("over", [io.TextIOWrapper, codecs.getwriter("utf-8")])
def test_lines_that_a_full_stderr_loses_cost_no_later_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, over: Callable[[IO[bytes]], IO[str]]
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / "call.app.json")
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    os.write(writer, bytes(1 << 20))

    with os.fdopen(writer, "wb") as raw, over(raw) as stderr:
        monkeypatch.setattr(sys, "stderr", stderr)
        app(["merge", str(mic), str(far)], standalone_mode=False)
        os.read(reader, 1 << 20)
        # As call-finish does, which runs the merge in its own process.
        stderr.write("a later line\n")
    said = os.read(reader, 1 << 20)
    os.close(reader)

    # A codecs writer keeps the line that it could not write, and writes it first.
    assert said.splitlines()[-1:] == [b"a later line"]


def _run_wrapped(
    tmp_path: Path, wrap: str, stderr: int, name: str = "call.app.json"
) -> tuple[int, bytes, Path]:
    """The exit code and stdout of a merge run whose standard streams `wrap` builds, and --out."""
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / name)
    out = tmp_path / "merged.json"
    program = f"import gzip, io, sys\nfrom scribe.cli import app\n{wrap}\napp()"

    # S603: this interpreter, a program of this module's and test-chosen paths. A run of its
    # own, as the interpreter's end flushes the standard streams and sets the exit code.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", program, "merge", mic, far, "--out", out],
        stdout=subprocess.PIPE,
        stderr=stderr,
        check=False,
        timeout=60,
    )
    return result.returncode, result.stdout, out


def test_a_path_that_a_compressed_stream_shared_with_stderr_cannot_write_fails_the_run(
    tmp_path: Path,
) -> None:
    reader, writer = _pipe_with_room(0)

    code, _, out = _run_wrapped(
        tmp_path,
        'shared = gzip.GzipFile(fileobj=sys.stderr.buffer, mode="wb")\n'
        "sys.stdout = sys.stderr = io.TextIOWrapper(shared)",
        writer,
    )
    os.close(writer)
    said = os.read(reader, 1 << 20).lstrip(b"\0")
    os.close(reader)

    assert len(Transcript.load(out).words) == 3
    assert said == b""
    assert code != 0


def test_a_compressed_stderr_that_was_full_gets_a_later_line_once_it_has_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / "call.app.json")
    reader, writer = _pipe_with_room(0)

    with (
        os.fdopen(writer, "wb") as pipe,
        io.TextIOWrapper(gzip.GzipFile(fileobj=pipe, mode="wb"), "utf-8") as stderr,
    ):
        monkeypatch.setattr(sys, "stderr", stderr)
        app(["merge", str(mic), str(far)], standalone_mode=False)
        os.read(reader, 1 << 20)
        stderr.write("a later line\n")
    said = os.read(reader, 1 << 20)
    os.close(reader)

    assert gzip.decompress(said).decode().splitlines()[-1:] == ["a later line"]


_LEAVING = """
class Reader(io.BytesIO):
    def write(self, data):
        if self.getvalue():
            raise BrokenPipeError
        return super().write(data)
class Forwarding:
    def __init__(self, stream):
        self.write, self.flush = stream.write, stream.flush
"""


@pytest.mark.parametrize(
    "stream",
    [
        'io.TextIOWrapper(io.BufferedRWPair(io.BytesIO(), Reader()), "utf-8")',
        'Forwarding(io.TextIOWrapper(io.BufferedWriter(Reader()), "utf-8"))',
    ],
    ids=["a two-way buffer", "an adapter that forwards"],
)
def test_a_line_that_a_stream_with_no_descriptor_still_holds_does_not_fail_the_merge(
    tmp_path: Path, stream: str
) -> None:
    code, printed, out = _run_wrapped(
        tmp_path, f"{_LEAVING}sys.stderr = {stream}", subprocess.DEVNULL
    )

    assert (code, printed) == (0, f"{out}\n".encode())


def test_text_that_a_stdout_of_its_own_loses_still_fails_a_run_whose_stderr_lost_a_line(
    tmp_path: Path,
) -> None:
    lose_stdout = """
@atexit.register
def lose():
    reader, writer = os.pipe()
    os.close(reader)
    os.dup2(writer, 1)
    sys.stdout.write("more")
"""

    code, printed, out = _run_wrapped(
        tmp_path,
        f"import atexit, os{_LEAVING}sys.stderr = "
        f'io.TextIOWrapper(io.BufferedRWPair(io.BytesIO(), Reader()), "utf-8"){lose_stdout}',
        subprocess.DEVNULL,
    )

    assert (code, printed) == (120, f"{out}\n".encode())


class _Delegating(io.RawIOBase):
    """A raw writer that takes its methods from the one it stands for."""

    def __init__(self, raw: io.FileIO) -> None:
        self.write = raw.write
        self.writable = raw.writable


def test_a_line_that_does_not_fit_leaves_a_delegated_writer_for_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / f"{'x' * 150}.json")
    reader, writer = _pipe_with_room(160)
    raised = None

    with io.FileIO(writer, "w") as raw:
        stderr = io.TextIOWrapper(io.BufferedWriter(_Delegating(raw)), "utf-8")
        monkeypatch.setattr(sys, "stderr", stderr)
        try:
            app(["merge", str(mic), str(far)], standalone_mode=False)
        except NotImplementedError as exc:
            raised = exc
    said = os.read(reader, 1 << 20).lstrip(b"\0")
    os.close(reader)

    assert raised is None
    assert capsys.readouterr().out == f"{tmp_path / 'call.mic.merged.json'}\n"
    assert said.startswith(_SUMMARY.encode())
    assert said.count(b"\n") == 1


# Room for either the caller's text or one line of the merge, and for neither until it is read.
@pytest.mark.parametrize("room", [100, 0])
def test_text_that_stderr_held_before_the_merge_is_not_lost_with_a_line_that_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, room: int
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / "call.app.json")
    reader, writer = _pipe_with_room(room)

    with os.fdopen(writer, "w", encoding="utf-8") as stderr:
        monkeypatch.setattr(sys, "stderr", stderr)
        stderr.write("caller: result ready\n")
        app(["merge", str(mic), str(far)], standalone_mode=False)
        said = os.read(reader, 1 << 20).lstrip(b"\0")
    if not room:
        said = os.read(reader, 1 << 20)
    os.close(reader)

    assert said == b"caller: result ready\n"


@pytest.mark.parametrize(
    ("over", "name", "shown"),
    [
        (partial(io.TextIOWrapper, encoding="utf-8"), "caf\u00e9\udcff", "caf\u00e9\\udcff"),
        (partial(io.TextIOWrapper, encoding="cp1252"), "\u20ac\u4e00", "\u20ac\\u4e00"),
        (codecs.getwriter("cp1252"), "\u20ac\u4e00\u20ac\u4e01", "\u20ac\\u4e00\u20ac\\u4e01"),
    ],
    ids=["utf-8", "cp1252", "a codecs writer"],
)
def test_strict_errors_escape_only_the_letters_that_the_stream_cannot_encode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    over: Callable[[IO[bytes]], IO[str]],
    name: str,
    shown: str,
) -> None:
    said, _ = _said(tmp_path, monkeypatch, over, f"{name}.json")

    encoding = "utf-8" if "\u00e9" in name else "cp1252"
    first, second = said.decode(encoding).splitlines()
    assert first.startswith(f"scribe: APP {tmp_path}/{shown}.json has no words;")
    assert second.startswith(_SUMMARY)


class _SmallWrites(io.BytesIO):
    """A stderr that refuses a write of more than `most` bytes."""

    most = 320

    @override
    def write(self, data: Buffer, /) -> int:
        if memoryview(data).nbytes > self.most:
            raise BlockingIOError(errno.EAGAIN, os.strerror(errno.EAGAIN))
        return super().write(data)


def test_a_utf_16_stderr_that_refuses_the_first_line_still_starts_with_its_byte_order_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic = _side(tmp_path / "call.mic.json", "Hello", "anyone", "there?")
    far = _side(tmp_path / f"{'x' * 150}.json")
    log = _SmallWrites()
    stderr = io.TextIOWrapper(io.BufferedWriter(cast("io.RawIOBase", log)), "utf-16")
    monkeypatch.setattr(sys, "stderr", stderr)

    app(["merge", str(mic), str(far)], standalone_mode=False)
    log.most = 1 << 20
    stderr.write("a later line\n")
    stderr.flush()

    said = log.getvalue()
    assert said.startswith("".encode("utf-16"))
    assert said.decode("utf-16").splitlines()[-1] == "a later line"


def test_an_offset_line_lost_after_the_path_on_one_stream_does_not_fail_the_merge(
    tmp_path: Path,
) -> None:
    mic, far = _far_pair(tmp_path, [1.2] * 6)
    out = tmp_path / "merged.json"
    # One stream of no descriptor for stdout and stderr, whose reader leaves once it has the path.
    program = """
import io, os, sys
from scribe.cli import app
class Reader(io.RawIOBase):
    said = b""
    def writable(self):
        return True
    def write(self, data):
        if self.said.endswith(b"merged.json\\n"):
            raise BrokenPipeError
        self.said += bytes(data)
        return os.write(1, data)
sys.stdout = sys.stderr = io.TextIOWrapper(io.BufferedRWPair(io.BytesIO(), Reader()), "utf-8")
app()
"""

    # S603: this interpreter, a program of this module's and test-chosen paths. A run of its
    # own, as the interpreter's end flushes the standard streams and sets the exit code.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", program, "merge", mic, far, "--out", out],
        stdout=subprocess.PIPE,
        check=False,
        timeout=60,
    )

    summary, path = result.stdout.decode().splitlines()
    assert summary.startswith("scribe: merged 48 app words and 54 of 54 mic words")
    assert (result.returncode, path) == (0, str(out))


def test_the_readme_says_a_failed_write_to_stderr_does_not_fail_a_finished_merge() -> None:
    readme = Path(__file__).parent.parent / "README.md"

    assert (
        "A finished merge still prints its path and exits 0 when writing that line or the "
        "summary to stderr fails."
    ) in " ".join(readme.read_text(encoding="utf-8").split())
