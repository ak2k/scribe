from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import threading
from functools import partial
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn

import pytest
import typer
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from scribe import ensemble
from scribe.cli import app
from scribe.errors import ExternalServiceError
from scribe.parakeet import (
    DEFAULT_TIMEOUT_S,
    ParakeetBackend,
    ParakeetCpp,
    ParakeetMlx,
    parakeet_backend,
    parse_output,
    parse_segments,
    run_in_own_group,
)
from scribe.schema import Engine, Source, Transcript, Word
from tests.child_env_cases import ALL_BUT_THE_WORKER, DROPPED, KEPT, TOKENS

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import CodeType, FrameType

UVX = "/opt/nowhere/bin/uvx"
SOURCE = Source(kind="audio", ref="clip.wav")
runner = CliRunner()


def _token(text: str, start: float, end: float) -> dict[str, object]:
    return {"text": text, "start": start, "end": end, "duration": end - start, "confidence": 0.9}


def _sentence(*tokens: dict[str, object]) -> dict[str, object]:
    return {
        "text": "".join(str(token["text"]) for token in tokens),
        **{key: 0.0 for key in ("start", "end", "duration")},
        "confidence": 0.9,
        "tokens": list(tokens),
    }


def _output(*sentences: dict[str, object]) -> str:
    return json.dumps({"text": "".join(str(s["text"]) for s in sentences), "sentences": sentences})


SAMPLE = _output(
    _sentence(_token(" Hel", 0.0, 0.2), _token("lo", 0.2, 0.4), _token(" there.", 0.5, 0.9)),
    # Opens a word without a leading space; a lone space opens an empty one
    # that the next piece fills, and a lone space before a boundary is dropped.
    _sentence(_token(".", 0.7, 0.8), _token(" ", 1.3, 1.4), _token("ok", 1.4, 1.6)),
    _sentence(_token(" So", 2.0, 2.2), _token(" ", 2.3, 2.4), _token(" n", 2.5, 2.6)),
)
SAMPLE_WORDS = [
    Word(text="Hello", start=0.0, end=0.4),
    Word(text="there.", start=0.5, end=0.9),
    Word(text=".", start=0.7, end=0.8),
    Word(text="ok", start=1.3, end=1.6),
    Word(text="So", start=2.0, end=2.2),
    Word(text="n", start=2.5, end=2.6),
]


class FakeParakeet:
    """Stands in for the child: writes `body` where the argv tells the tool to."""

    def __init__(
        self,
        body: str | None = SAMPLE,
        *,
        returncode: int = 0,
        stdout: str = "",
        error: Exception | None = None,
        seconds: float = 2.6,
    ) -> None:
        self.body, self.returncode, self.stdout, self.error = body, returncode, stdout, error
        self.seconds = seconds
        self.calls: list[list[str]] = []
        # ffprobe asked for the audio's length, kept apart from the tool's calls.
        self.probes: list[list[str]] = []
        self.env: dict[str, str] = {}
        self.timeout = 0.0
        self.workdir = Path()

    def run(
        self, argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if "format=duration" in argv:
            self.probes.append(argv)
            return subprocess.CompletedProcess(argv, 0, f"{self.seconds}\n", "")
        self.calls.append(argv)
        self.env, self.timeout = env, timeout
        self.workdir = Path(argv[argv.index("--output-dir") + 1])
        if self.error is not None:
            raise self.error
        if self.body is not None:
            name = argv[argv.index("--output-template") + 1]
            (self.workdir / f"{name}.json").write_text(self.body, encoding="utf-8")
        return subprocess.CompletedProcess(argv, self.returncode, self.stdout, "uvx: resolved")


def _found(_name: str) -> str | None:
    return UVX


def _backend(
    fake: FakeParakeet,
    *,
    host: tuple[str, str] = ("Darwin", "arm64"),
    which: Callable[[str], str | None] = _found,
) -> ParakeetMlx:
    return ParakeetMlx(run=fake.run, which=which, host=lambda: host)


def _audio(tmp_path: Path) -> Path:
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"pretend this is audio")
    return clip


def test_words_are_rebuilt_from_pieces_within_each_sentence(tmp_path: Path) -> None:
    transcript = _backend(FakeParakeet()).transcribe(_audio(tmp_path), source=SOURCE)

    assert transcript.words == SAMPLE_WORDS
    assert transcript.text == "Hello there. . ok So n"
    assert transcript.source == SOURCE
    assert transcript.engine == Engine(
        name="parakeet-mlx",
        model="mlx-community/parakeet-tdt-0.6b-v3",
        params={"package_version": "0.5.2", "exclude_newer": "2026-09-24T00:00:00Z"},
    )


def test_the_mlx_backend_records_the_audios_length_as_ffprobe_reports_it(tmp_path: Path) -> None:
    fake = FakeParakeet(seconds=125.5)

    transcript = _backend(fake).transcribe(_audio(tmp_path), source=SOURCE)

    assert transcript.duration == 125.5
    assert transcript.words == SAMPLE_WORDS


def _probe_fails(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, 1, "12.5\n", "ffprobe: no such file")


def _probe_missing(_argv: list[str]) -> subprocess.CompletedProcess[str]:
    raise FileNotFoundError(2, "No such file or directory", "ffprobe")


def _probe_hangs(argv: list[str]) -> subprocess.CompletedProcess[str]:
    raise subprocess.TimeoutExpired(argv, 30.0)


def _probe_says(text: str) -> Callable[[list[str]], subprocess.CompletedProcess[str]]:
    return lambda argv: subprocess.CompletedProcess(argv, 0, text, "")


@pytest.mark.parametrize(
    "probe",
    [
        pytest.param(_probe_fails, id="exits_nonzero"),
        pytest.param(_probe_missing, id="not_installed"),
        pytest.param(_probe_hangs, id="times_out"),
        pytest.param(_probe_says(""), id="prints_nothing"),
        pytest.param(_probe_says("N/A\n"), id="not_a_number"),
        pytest.param(_probe_says("nan\n"), id="nan"),
        pytest.param(_probe_says("inf\n"), id="infinite"),
        pytest.param(_probe_says("0.0\n"), id="zero"),
        pytest.param(_probe_says("-4.0\n"), id="negative"),
    ],
)
def test_a_probe_that_gives_no_length_leaves_the_duration_unset(
    tmp_path: Path, probe: Callable[[list[str]], subprocess.CompletedProcess[str]]
) -> None:
    fake = FakeParakeet()

    def run(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        return (
            probe(argv) if "format=duration" in argv else fake.run(argv, env=env, timeout=timeout)
        )

    backend = ParakeetMlx(run=run, which=_found, host=lambda: ("Darwin", "arm64"))

    transcript = backend.transcribe(_audio(tmp_path), source=SOURCE)

    assert transcript.duration is None
    assert transcript.words == SAMPLE_WORDS


def test_the_length_is_asked_of_ffprobe_after_the_tool_has_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeParakeet()
    _audio(tmp_path)
    monkeypatch.chdir(tmp_path)

    _backend(fake).transcribe(Path("clip.wav"), source=SOURCE)

    argv = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
    # Absolute, so an audio name that begins with "-" is not read as an option.
    assert fake.probes == [[*argv, str(tmp_path.absolute() / "clip.wav")]]
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    ("body", "returncode"),
    [
        pytest.param(SAMPLE, 1, id="tool_fails"),
        pytest.param(None, 0, id="writes_nothing"),
        pytest.param("{", 0, id="unreadable"),
    ],
)
def test_a_failed_run_never_asks_ffprobe(tmp_path: Path, body: str | None, returncode: int) -> None:
    fake = FakeParakeet(body, returncode=returncode)

    with pytest.raises(ExternalServiceError):
        _backend(fake).transcribe(_audio(tmp_path), source=SOURCE)

    assert fake.probes == []


def test_the_child_runs_the_pinned_tool_with_its_own_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PARAKEET_MAX_WORDS", "3")
    monkeypatch.setenv("PARAKEET_CACHE_DIR", str(tmp_path))
    fake = FakeParakeet()
    clip = _audio(tmp_path)

    _backend(fake).transcribe(clip, source=SOURCE)

    argv = fake.calls[0]
    pinned = [UVX, "--exclude-newer", "2026-09-24T00:00:00Z", "--from", "parakeet-mlx==0.5.2"]
    pinned += ["parakeet-mlx", str(clip.absolute())]
    pinned += ["--model", "mlx-community/parakeet-tdt-0.6b-v3", "--output-format", "json"]
    assert argv == [*pinned, "--output-dir", str(fake.workdir), "--output-template", argv[-1]]
    assert fake.timeout == DEFAULT_TIMEOUT_S
    # Bound first: an assert over the environment itself would print its values.
    names, cache, columns = set(fake.env), fake.env.get("PARAKEET_CACHE_DIR"), fake.env["COLUMNS"]
    assert "PARAKEET_MAX_WORDS" not in names
    assert cache == str(tmp_path)
    assert int(columns) >= 1000
    assert not fake.workdir.exists()


@pytest.mark.parametrize("name", [*DROPPED, *TOKENS])
def test_the_child_is_not_given(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, "secret")
    fake = FakeParakeet()

    _backend(fake).transcribe(_audio(tmp_path), source=SOURCE)

    names = set(fake.env)
    assert name not in names


@pytest.mark.parametrize("name", [*KEPT, *ALL_BUT_THE_WORKER])
def test_the_child_is_given(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, str(tmp_path))
    fake = FakeParakeet()

    _backend(fake).transcribe(_audio(tmp_path), source=SOURCE)

    names = set(fake.env)
    assert name in names


def test_the_index_url_reaches_the_child_with_its_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # uv resolves through it, credentials and all.
    index = "https://user:pass@index.invalid/simple"
    monkeypatch.setenv("UV_INDEX_URL", index)
    fake = FakeParakeet()

    _backend(fake).transcribe(_audio(tmp_path), source=SOURCE)

    given = fake.env.get("UV_INDEX_URL")
    assert given == index


_pieces = st.text(alphabet="ab. \t", max_size=4)
_spans = st.floats(min_value=0, max_value=5)


@st.composite
def _sentences(draw: st.DrawFn) -> dict[str, object]:
    tokens: list[dict[str, object]] = []
    start = 0.0
    for text, gap, length in draw(st.lists(st.tuples(_pieces, _spans, _spans), min_size=1)):
        start += gap
        tokens.append(_token(text, start, start + length))
    return _sentence(*tokens)


@given(st.lists(_sentences(), max_size=4))
def test_every_piece_lands_in_a_word_and_starts_never_decrease(
    sentences: list[dict[str, object]],
) -> None:
    per_sentence = [parse_output(_output(sentence).encode()) for sentence in sentences]

    for sentence, words in zip(sentences, per_sentence, strict=True):
        joined = "".join(word.text for word in words)
        assert "".join(joined.split()) == "".join(str(sentence["text"]).split())
        starts = [word.start for word in words]
        assert starts == sorted(starts)
    flat = [word for words in per_sentence for word in words]
    floors = list(accumulate((word.start for word in flat), max))
    assert parse_output(_output(*sentences).encode()) == [
        Word(text=word.text, start=floor, end=max(word.end, floor))
        for word, floor in zip(flat, floors, strict=True)
    ]


def test_a_word_timed_before_an_earlier_one_keeps_its_place_with_a_clamped_start() -> None:
    raw = _output(
        _sentence(_token(" limit", 5.0, 5.4), _token(" Right?", 6.0, 6.3)),
        _sentence(_token(" So", 1.0, 1.2), _token(" I'm", 1.5, 6.1), _token(" and", 7.0, 7.2)),
    ).encode()

    assert [(word.text, word.start, word.end) for word in parse_output(raw)] == [
        ("limit", 5.0, 5.4),
        ("Right?", 6.0, 6.3),
        ("So", 6.0, 6.0),
        ("I'm", 6.0, 6.1),
        ("and", 7.0, 7.2),
    ]


def _swap(monkeypatch: pytest.MonkeyPatch, backend: ParakeetBackend) -> None:
    monkeypatch.setattr("scribe.cli.parakeet_backend", lambda: backend)


def test_a_temporary_directory_that_cannot_be_made_exits_2_with_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeParakeet()
    _swap(monkeypatch, _backend(fake))
    clip = _audio(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "no-such-dir"))

    result = runner.invoke(app, ["parakeet", str(clip)])

    assert result.exit_code == 2, result.output
    errors = [line for line in result.stderr.splitlines() if line.startswith("scribe:")]
    assert len(errors) == 1, result.stderr
    assert errors[0].startswith("scribe: cannot make a temporary directory: "), errors
    assert fake.calls == []


def _ffprobe(argv: list[str], **_settings: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, 0, stdout="3.0\n", stderr="")


def test_vote_exits_2_with_one_line_when_parakeets_temporary_directory_cannot_be_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeParakeet()
    _swap(monkeypatch, _backend(fake))
    voted = partial(ensemble.transcribe_voted, run=_ffprobe, which=_found)
    monkeypatch.setattr(ensemble, "transcribe_voted", voted)
    monkeypatch.setenv("XAI_API_KEY", "xai-key-never-sent")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key-never-sent")
    clip = _audio(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "no-such-dir"))

    result = runner.invoke(app, ["transcribe", str(clip), "--vote"])

    assert result.exit_code == 2, result.output
    assert result.stdout == ""
    lines = result.stderr.splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith("scribe: cannot make a temporary directory: "), lines
    assert fake.calls == []
    assert [path.name for path in tmp_path.iterdir()] == ["clip.wav"]


def test_the_command_writes_beside_the_audio_and_prints_only_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeParakeet()
    _swap(monkeypatch, _backend(fake))
    clip = _audio(tmp_path)

    result = runner.invoke(app, ["parakeet", str(clip)])

    assert result.exit_code == 0, result.output
    written = tmp_path / "clip.parakeet.json"
    assert result.stdout == f"{written}\n"
    assert "can take minutes" in result.stderr
    transcript = Transcript.load(written)
    digest = hashlib.sha256(clip.read_bytes()).hexdigest()
    assert transcript.source == Source(kind="audio", ref=str(clip), sha256=digest)
    assert transcript.words == SAMPLE_WORDS
    assert not (tmp_path / "clip.transcript.json").exists()


def test_out_names_the_file_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _swap(monkeypatch, _backend(FakeParakeet()))
    out = tmp_path / "elsewhere.json"

    result = runner.invoke(app, ["parakeet", str(_audio(tmp_path)), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    assert Transcript.load(out).words == SAMPLE_WORDS


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS file names are always UTF-8")
def test_an_audio_name_that_is_not_utf8_exits_two_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _swap(monkeypatch, _backend(FakeParakeet()))
    # The byte decodes to a lone surrogate, which the transcript's source path
    # cannot carry into UTF-8 JSON.
    clip = Path(os.fsdecode(os.fsencode(tmp_path) + b"/\xffclip.wav"))
    clip.write_bytes(b"pretend this is audio")

    result = runner.invoke(app, ["parakeet", str(clip)])

    assert (result.exit_code, result.stdout) == (2, ""), result.exception
    errors = [line for line in result.stderr.splitlines() if line.startswith("scribe:")]
    assert len(errors) == 1, result.stderr


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
def test_a_read_only_output_is_refused_before_spawning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeParakeet()
    _swap(monkeypatch, _backend(fake))
    locked = tmp_path / "clip.parakeet.json"
    locked.write_text("kept\n", encoding="utf-8")
    locked.chmod(0o444)
    try:
        result = runner.invoke(app, ["parakeet", str(_audio(tmp_path))])
    finally:
        locked.chmod(0o644)

    assert result.exit_code == 2
    assert "cannot write" in result.stderr
    assert fake.calls == []
    assert locked.read_text(encoding="utf-8") == "kept\n"


_TIMEOUT = subprocess.TimeoutExpired(["uvx"], DEFAULT_TIMEOUT_S)


@pytest.mark.parametrize(
    ("fake", "expected"),
    [
        (FakeParakeet(returncode=1, stdout="Error loading model: gone"), "exited 1: Error loading"),
        (FakeParakeet(None, stdout="Error transcribing file: no ffmpeg"), "a transcript: Error"),
        (FakeParakeet(""), "exited 0 without writing a transcript: uvx: resolved"),
        (FakeParakeet("[not json"), "unexpected transcript"),
        (FakeParakeet('{"text": "", "sentences": [], "language": "en"}'), "at language"),
        (FakeParakeet(error=_TIMEOUT), f"did not finish within {DEFAULT_TIMEOUT_S:g} s"),
        (FakeParakeet(error=OSError("exec format error")), "cannot run uvx"),
    ],
    ids=["exit-1", "missing", "empty", "not-json", "extra-field", "timeout", "unrunnable"],
)
def test_a_failed_run_exits_2_with_one_line_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: FakeParakeet, expected: str
) -> None:
    _swap(monkeypatch, _backend(fake))
    clip = _audio(tmp_path)

    result = runner.invoke(app, ["parakeet", str(clip)])

    assert result.exit_code == 2
    errors = [line for line in result.stderr.splitlines() if line.startswith("scribe:")]
    assert len(errors) == 1, result.stderr
    assert expected in errors[0]
    assert result.stdout == ""
    assert sorted(tmp_path.iterdir()) == [clip]
    assert not fake.workdir.exists()


@pytest.mark.parametrize(
    ("host", "found", "expected"),
    [
        (("Linux", "x86_64"), UVX, "needs Apple silicon"),
        (("Linux", "aarch64"), UVX, "needs Apple silicon"),
        (("Darwin", "x86_64"), UVX, "needs Apple silicon"),
        (("Darwin", "arm64"), None, "uvx is not on PATH"),
    ],
)
def test_an_unusable_machine_exits_2_before_spawning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: tuple[str, str],
    found: str | None,
    expected: str,
) -> None:
    fake = FakeParakeet()
    _swap(monkeypatch, _backend(fake, host=host, which=lambda _name: found))

    result = runner.invoke(app, ["parakeet", str(_audio(tmp_path))])

    assert result.exit_code == 2
    assert result.stderr.startswith("scribe: ")
    assert expected in result.stderr
    assert len(result.stderr.splitlines()) == 1
    assert fake.calls == []


def test_the_backend_refuses_output_it_cannot_read() -> None:
    with pytest.raises(ExternalServiceError, match=r"at sentences\.0\.tokens\.0\.start"):
        parse_output(_output(_sentence(_token(" a", float("nan"), 1.0))).encode())


def test_a_key_holding_a_line_break_is_named_on_one_line() -> None:
    raw = json.dumps({"text": "", "sentences": [], "a\nb": 1}).encode()

    with pytest.raises(ExternalServiceError) as caught:
        parse_output(raw)

    assert str(caught.value).endswith("(at a b)")


def test_the_help_states_the_timeout() -> None:
    result = runner.invoke(app, ["parakeet", "--help"], terminal_width=200)

    assert result.exit_code == 0
    assert f"stopped after {DEFAULT_TIMEOUT_S / 60:g} minutes" in " ".join(result.stdout.split())


@pytest.mark.parametrize("times_out", [False, True])
def test_the_default_runner_starts_its_own_group_and_kills_that_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times_out: bool
) -> None:
    started: list[dict[str, object]] = []
    killed: list[tuple[int, int]] = []

    class Child:
        pid, returncode = 4242, 3

        def __init__(self, _argv: list[str], **kwargs: object) -> None:
            started.append(kwargs)

        def __enter__(self) -> Child:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def communicate(self, timeout: float) -> tuple[str, str]:
            if times_out:
                raise subprocess.TimeoutExpired("uvx", timeout)
            return "Error loading model", ""

    def killpg(pgid: int, sig: int) -> None:
        killed.append((pgid, sig))
        # The group may be gone already, which is no failure of its own.
        raise ProcessLookupError

    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(os, "killpg", killpg)
    backend = ParakeetMlx(which=_found, host=lambda: ("Darwin", "arm64"))

    expected = "did not finish" if times_out else "exited 3: Error loading model"
    with pytest.raises(ExternalServiceError, match=expected):
        backend.transcribe(_audio(tmp_path), source=SOURCE)
    assert started[0]["start_new_session"] is True
    assert killed == ([(4242, signal.SIGKILL)] if times_out else [])


def test_a_terminating_signal_kills_the_group_and_exits(  # noqa: PLR0915  # one item, every case
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    killed: list[tuple[int, int]] = []
    seen: list[tuple[object, object]] = []

    class Child:
        pid, returncode = 4242, 0
        signum = signal.SIGTERM

        def __init__(self, _argv: list[str], **_kwargs: object) -> None:
            pass

        def __enter__(self) -> Child:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def communicate(self, timeout: float) -> tuple[str, str]:
            del timeout
            # What the signal would run, called directly so a missing handler
            # cannot kill the test process. Python runs it on the main thread only.
            handler = signal.getsignal(self.signum)
            if callable(handler) and threading.current_thread() is threading.main_thread():
                handler(self.signum, None)
            return "", ""

    def killpg(pgid: int, sig: int) -> None:
        killed.append((pgid, sig))

    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(os, "killpg", killpg)
    for signum in (signal.SIGTERM, signal.SIGHUP):
        Child.signum = signum
        killed.clear()
        # The default disposition, whatever pytest inherited: nohup ignores SIGHUP.
        inherited = signal.signal(signum, signal.SIG_DFL)
        exits: list[object] = []
        try:
            try:
                run_in_own_group(["uvx"], env={}, timeout=5.0)
            except SystemExit as exc:
                exits.append(exc.code)
            after = signal.getsignal(signum)
        finally:
            signal.signal(signum, inherited)
        seen.append((exits, killed[:]))
        assert after == signal.SIG_DFL
    assert seen == [([143], [(4242, signal.SIGKILL)]), ([129], [(4242, signal.SIGKILL)])]

    # A worker thread cannot install a handler: it runs as before, with none,
    # whatever handler the main thread has, as a test runner may.
    Child.signum = signal.SIGTERM
    outcomes: list[object] = []

    def harness(signum: int, _frame: FrameType | None) -> None:
        raise SystemExit(128 + signum)

    def in_a_thread() -> None:
        try:
            outcomes.append(run_in_own_group(["uvx"], env={}, timeout=5.0).returncode)
        except BaseException as exc:  # noqa: BLE001  # the thread reports what escaped
            outcomes.append(exc)

    main_handler = signal.signal(signal.SIGTERM, harness)
    try:
        worker = threading.Thread(target=in_a_thread)
        worker.start()
        worker.join()
    finally:
        signal.signal(signal.SIGTERM, main_handler)
    assert outcomes == [0]

    # Under nohup SIGHUP arrives ignored, and it stays ignored through the run.
    Child.signum = signal.SIGHUP
    killed.clear()
    kept = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        try:
            outcome: object = run_in_own_group(["uvx"], env={}, timeout=5.0).returncode
        except SystemExit as exc:
            outcome = exc.code
        ignored = signal.getsignal(signal.SIGHUP)
    finally:
        signal.signal(signal.SIGHUP, kept)
    assert (outcome, killed, ignored) == (0, [], signal.SIG_IGN)


@pytest.mark.parametrize("landing", [signal.SIGTERM, signal.SIGHUP], ids=["SIGTERM", "SIGHUP"])
def test_a_signal_landing_as_its_handler_goes_in_kills_the_group_and_restores(
    monkeypatch: pytest.MonkeyPatch, landing: int
) -> None:
    killed: list[tuple[int, int]] = []

    class Child:
        pid, returncode = 4242, 0

        def __init__(self, _argv: list[str], **_kwargs: object) -> None:
            pass

        def __enter__(self) -> Child:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def communicate(self, timeout: float) -> tuple[str, str]:
            del timeout
            return "", ""

    def killpg(pgid: int, sig: int) -> None:
        killed.append((pgid, sig))

    install = signal.signal

    def land_as_installed(
        signum: int, handler: Callable[[int, FrameType | None], object] | int | None
    ) -> Callable[[int, FrameType | None], object] | int | None:
        previous = install(signum, handler)
        # The signal arrives the moment its handler is in, before the child is waited on.
        if signum == landing and callable(handler):
            handler(signum, None)
        return previous

    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(os, "killpg", killpg)
    inherited = {
        signum: install(signum, signal.SIG_DFL) for signum in (signal.SIGTERM, signal.SIGHUP)
    }
    monkeypatch.setattr(signal, "signal", land_as_installed)
    exits: list[object] = []
    try:
        try:
            run_in_own_group(["uvx"], env={}, timeout=5.0)
        except SystemExit as exc:
            exits.append(exc.code)
        after = [signal.getsignal(signum) for signum in inherited]
    finally:
        for signum, handler in inherited.items():
            install(signum, handler)
    assert (exits, killed, after) == (
        [128 + landing],
        [(4242, signal.SIGKILL)],
        [signal.SIG_DFL] * 2,
    )


class _Landings:
    """Runs of the runner on a stub child, each landing signals on chosen lines of its module.

    `run([n])` lands the signal on the n-th line the module executes, and
    `run([n, m])` the other signal on the m-th as well. A landing calls what
    `signal.getsignal` returns, as the signal would; under Python's default the
    process would end there, so only the child's state at that moment counts.
    """

    def __init__(self, landing: int, *, tool: int) -> None:
        self.signals = (landing, signal.SIGHUP if landing == signal.SIGTERM else signal.SIGTERM)
        self.tool = tool
        self.file = run_in_own_group.__code__.co_filename
        self.child: list[str] = []
        self.killed: list[tuple[int, int]] = []
        self.plan: list[int] = []
        self.lines = 0
        self.landed: list[tuple[int, int, str]] = []
        self.died: list[str] = []
        self.states: list[str] = []
        self.broken: list[tuple[object, ...]] = []

    def state(self) -> str:
        return self.child[-1] if self.child else "not started"

    def on_line(self, code: CodeType, line: int) -> None:
        if code.co_filename != self.file or self.died or len(self.landed) == len(self.plan):
            return
        self.lines += 1
        if self.lines == self.plan[len(self.landed)]:
            signum = self.signals[len(self.landed)]
            self.landed.append((signum, line, self.state()))
            handler = signal.getsignal(signum)
            if handler == signal.SIG_DFL:
                self.died.append(self.state())
            elif callable(handler):
                handler(signum, None)

    def run(self, plan: list[int]) -> bool:
        """Run once; False when the run ends before the plan's last landing."""
        self.plan, self.lines = plan, 0
        for record in (self.child, self.killed, self.landed, self.died):
            record.clear()
        for signum in self.signals:
            signal.signal(signum, signal.SIG_DFL)
        outcome: object = "returned"
        sys.monitoring.set_events(self.tool, sys.monitoring.events.LINE)
        try:
            run_in_own_group(["uvx"], env={}, timeout=5.0)
        except SystemExit as exc:
            outcome = exc.code
        except subprocess.TimeoutExpired:
            outcome = "timed out"
        finally:
            sys.monitoring.set_events(self.tool, sys.monitoring.events.NO_EVENTS)
        if len(self.landed) < len(plan):
            return False
        self.states.extend(state for *_, state in self.landed)
        after = [signal.getsignal(signum) for signum in sorted(self.signals)]
        # No child left running; unless the process died, the signal not lost,
        # the old handlers back, and the group killed at most once.
        fine = (
            self.died[0] != "running"
            if self.died
            else outcome in {128 + signum for signum, *_ in self.landed}
            and after == [signal.SIG_DFL] * 2
            and self.state() != "running"
            and len(self.killed) <= 1
        )
        if not fine:
            self.broken.append((self.landed[:], self.died[:], outcome, self.state(), after))
        return True


@pytest.mark.parametrize("times_out", [False, True], ids=["returns", "times-out"])
@pytest.mark.parametrize("landing", [signal.SIGTERM, signal.SIGHUP], ids=["SIGTERM", "SIGHUP"])
def test_a_signal_landing_on_any_line_of_the_runner_kills_the_group_and_restores(
    monkeypatch: pytest.MonkeyPatch, landing: int, times_out: bool
) -> None:
    monitoring = sys.monitoring
    tool = next(tool for tool in (3, 4) if monitoring.get_tool(tool) is None)
    sweep = _Landings(landing, tool=tool)

    class Child:
        pid, returncode = 4242, 0

        def __init__(self, _argv: list[str], **_kwargs: object) -> None:
            sweep.child.append("running")

        def __enter__(self) -> Child:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def communicate(self, timeout: float) -> tuple[str, str]:
            if times_out:
                raise subprocess.TimeoutExpired("uvx", timeout)
            sweep.child.append("reaped")
            return "", ""

    def killpg(pgid: int, sig: int) -> None:
        sweep.killed.append((pgid, sig))
        sweep.child.append("killed")

    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(os, "killpg", killpg)
    inherited = {signum: signal.getsignal(signum) for signum in sweep.signals}
    monitoring.use_tool_id(tool, "signal landing")
    monitoring.register_callback(tool, monitoring.events.LINE, sweep.on_line)
    try:
        first = 1
        while sweep.run([first]):
            second = first + 1
            if not sweep.died:
                while sweep.run([first, second]):
                    second += 1
            first += 1
    finally:
        monitoring.register_callback(tool, monitoring.events.LINE, None)
        monitoring.free_tool_id(tool)
        for signum, handler in inherited.items():
            signal.signal(signum, handler)
    assert {"not started", "running"} <= set(sweep.states)
    assert sweep.broken == []


def test_the_default_host_probe_reads_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")

    with pytest.raises(ExternalServiceError, match="this is Linux x86_64"):
        ParakeetMlx(run=FakeParakeet().run, which=_found).resolve()


def test_a_relative_audio_name_is_recorded_as_given_and_passed_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeParakeet()
    _swap(monkeypatch, _backend(fake))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "-x.wav").write_bytes(b"pretend this is audio")

    result = runner.invoke(app, ["parakeet", "--", "-x.wav"])

    assert result.exit_code == 0, result.output
    assert Transcript.load(tmp_path / "-x.parakeet.json").source.ref == "-x.wav"
    passed = Path(fake.calls[0][fake.calls[0].index("parakeet-mlx") + 1])
    assert passed.is_absolute()
    assert passed.samefile(tmp_path / "-x.wav")


def test_audio_that_is_not_a_regular_file_is_refused_before_spawning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeParakeet()
    _swap(monkeypatch, _backend(fake))
    folder = tmp_path / "clip.wav"
    folder.mkdir()

    result = runner.invoke(app, ["parakeet", str(folder)])

    assert result.exit_code == 2
    assert "not an audio file" in result.stderr
    assert fake.calls == []


def test_the_first_run_notice_comes_before_the_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    fake = FakeParakeet()

    def run(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        events.append("spawn")
        return fake.run(argv, env=env, timeout=timeout)

    echo = typer.echo

    def recording_echo(message: str, *, err: bool = False) -> None:
        events.append(message)
        echo(message, err=err)

    monkeypatch.setattr(typer, "echo", recording_echo)
    _swap(monkeypatch, ParakeetMlx(run=run, which=_found, host=lambda: ("Darwin", "arm64")))

    result = runner.invoke(app, ["parakeet", str(_audio(tmp_path))])

    assert result.exit_code == 0, result.output
    notice = next(i for i, event in enumerate(events) if "can take minutes" in event)
    assert notice < events.index("spawn")


_REPORT = (
    "Error transcribing file /a/clip.wav: Failed to load audio: ffmpeg version 8\n"
    + "  configuration: --enable-something\n" * 20
    + "Error opening input files: Invalid data found when processing input\n\n\n"
    + "parakeet-tdt-0.6b-v3 transcription complete. Outputs saved in '/tmp/x'.\n"
)


def test_a_long_tool_report_keeps_the_file_and_the_cause_but_not_the_closing_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _swap(monkeypatch, _backend(FakeParakeet(None, stdout=_REPORT)))

    result = runner.invoke(app, ["parakeet", str(_audio(tmp_path))])

    assert result.exit_code == 2
    line = result.stderr.splitlines()[-1]
    assert "exited 0 without writing a transcript: Error transcribing file /a/clip.wav" in line
    assert line.endswith("Error opening input files: Invalid data found when processing input")
    assert "transcription complete" not in line


CLI = "/opt/nowhere/bin/parakeet-cli"
FFMPEG = "/opt/nowhere/bin/ffmpeg"
# The opening of a real `parakeet-cli --print-segments` run on a recorded call:
# its log cut to a few lines and its tokens to the first 60, the counts edited to match.
CAPTURED = Path(__file__).parent / "fixtures" / "parakeet_cli_segments.txt"
CAPTURED_OPENING = [
    ("Is", 10.56, 10.8),
    ("he", 10.8, 10.88),
    ("the", 11.2, 11.28),
    ("same", 11.28, 11.44),
    ("team", 11.6, 11.76),
    ("as", 11.92, 12.0),
    ("uh?", 12.24, 12.48),
    ("Yep,", 16.08, 16.56),
    ("yeah.", 16.72, 17.04),
    ("So", 17.12, 17.28),
]

type _Piece = tuple[str, int, int, bool]


def _token_line(index: int, piece: _Piece) -> str:
    text, t0, t1, start = piece
    flag = "true" if start else "false"
    return (
        f"  [{index:2d}] id= 1976 frame={t0 // 8:3d} dur_idx= 4 dur_val= 4 p=0.9996 "
        f'plog=-15.6206 t0={t0:4d} t1={t1:4d} word_start={flag} "{text}"'
    )


def _segments(*segments: list[_Piece]) -> str:
    lines = ["load_backend: loaded CPU backend", "Successfully loaded Parakeet model", ""]
    lines.append(f"Segments ({len(segments)}):")
    for number, pieces in enumerate(segments):
        lines.append(f'Segment {number}: [0 -> 1101] "{"".join(p[0] for p in pieces)}"')
        lines.append(f"Tokens [{len(pieces)}]:")
        lines += [_token_line(index, piece) for index, piece in enumerate(pieces)]
    return "\n".join(lines) + "\n"


SPOKEN: list[_Piece] = [
    ("▁And", 24, 56, True),
    ("▁so", 56, 88, True),
    (",", 88, 88, False),
    ("▁f", 128, 136, True),
    ("ell", 136, 152, False),
    ("ow", 152, 176, False),
    ("▁Amer", 176, 208, True),
    ("ic", 208, 240, False),
    ("ans", 240, 272, False),
    (".", 272, 272, False),
]
SPOKEN_WORDS = [
    Word(text="And", start=0.24, end=0.56),
    Word(text="so,", start=0.56, end=0.88),
    Word(text="fellow", start=1.28, end=1.76),
    Word(text="Americans.", start=1.76, end=2.72),
]


class FakeCpp:
    """Stands in for ffmpeg, which writes its output, and parakeet-cli, which prints `report`.

    A list of reports is one per parakeet-cli run. `failing_run` limits `returncode`
    and `error` to that run, counted from 0.
    """

    def __init__(
        self,
        report: str | list[str] | None = None,
        *,
        returncode: int = 0,
        ffmpeg_exit: int = 0,
        error: Exception | None = None,
        seconds: float = 3.0,
        failing_run: int | None = None,
    ) -> None:
        self.report = _segments(SPOKEN) if report is None else report
        self.returncode, self.ffmpeg_exit, self.error = returncode, ffmpeg_exit, error
        self.seconds = seconds
        self.failing_run = failing_run
        self.calls: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.timeouts: list[float] = []
        self.on_disk: list[list[str]] = []

    def run(
        self, argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        self.envs.append(env)
        self.timeouts.append(timeout)
        if argv[0] == FFMPEG:
            if self.ffmpeg_exit == 0:
                # Sparse: 16 kHz mono 16-bit audio of that length, without writing it.
                with Path(argv[-1]).open("wb") as wav:
                    wav.truncate(44 + int(self.seconds * 32000))
            return subprocess.CompletedProcess(argv, self.ffmpeg_exit, "", "Invalid data found")
        number = len(self.on_disk)
        self.on_disk.append(sorted(path.name for path in Path(argv[-1]).parent.iterdir()))
        failing = self.failing_run in (None, number)
        if failing and self.error is not None:
            raise self.error
        report = self.report if isinstance(self.report, str) else self.report[number]
        returncode = self.returncode if failing else 0
        return subprocess.CompletedProcess(argv, returncode, "And so, fellow\n", report)


def _model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    model = tmp_path / "ggml-parakeet-tdt-0.6b-v3-f16.bin"
    model.write_bytes(b"pretend this is a model")
    monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", str(model))
    monkeypatch.delenv("SCRIBE_PARAKEET_CLI", raising=False)
    monkeypatch.delenv("SCRIBE_PARAKEET_THREADS", raising=False)
    monkeypatch.delenv("SCRIBE_PARAKEET_PACE", raising=False)
    return model


def _tools(name: str) -> str | None:
    return {"parakeet-cli": CLI, "ffmpeg": FFMPEG}.get(name)


def _cpp(fake: FakeCpp, which: Callable[[str], str | None] = _tools) -> ParakeetCpp:
    return ParakeetCpp(run=fake.run, which=which)


def test_words_are_rebuilt_from_a_captured_parakeet_cli_run() -> None:
    words = parse_segments(CAPTURED.read_text(encoding="utf-8"))

    assert [(word.text, word.start, word.end) for word in words[:10]] == CAPTURED_OPENING
    assert len(words) == 37
    assert "don't" in [word.text for word in words]
    assert not [word for word in words if "\N{LOWER ONE EIGHTH BLOCK}" in word.text]
    starts = [word.start for word in words]
    assert starts == sorted(starts)


def test_pieces_join_into_words_and_punctuation_joins_the_word_before() -> None:
    assert parse_segments(_segments(SPOKEN)) == SPOKEN_WORDS


def test_times_are_hundredths_of_a_second() -> None:
    # The tool counts 10 ms mel frames, each encoder step being 8 of them.
    words = parse_segments(_segments([("▁late", 187_300, 187_340, True)]))

    assert [(word.start, word.end) for word in words] == [(1873.0, 1873.4)]


def test_a_token_that_is_a_double_quote_is_read_whole() -> None:
    pieces: list[_Piece] = [("▁said", 0, 40, True), ('"', 40, 40, False), ('▁"hi', 48, 80, True)]

    assert [word.text for word in parse_segments(_segments(pieces))] == ['said"', '"hi']


def test_a_word_timed_before_the_one_before_it_keeps_its_place_with_a_clamped_start() -> None:
    first: list[_Piece] = [("▁limit", 500, 540, True), ("▁right", 600, 630, True)]
    second: list[_Piece] = [("▁so", 100, 120, True), ("▁and", 700, 720, True)]

    words = parse_segments(_segments(first, second))

    assert [(word.text, word.start, word.end) for word in words] == [
        ("limit", 5.0, 5.4),
        ("right", 6.0, 6.3),
        ("so", 6.0, 6.0),
        ("and", 7.0, 7.2),
    ]


def test_a_piece_with_no_word_before_it_opens_one() -> None:
    pieces: list[_Piece] = [(".", 0, 0, False), ("▁", 8, 16, True), ("ok", 16, 32, False)]

    assert [word.text for word in parse_segments(_segments(pieces))] == [".", "ok"]


def test_a_run_that_heard_nothing_has_no_words() -> None:
    assert parse_segments(_segments()) == []


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ("Successfully loaded Parakeet model\n", "without printing its segments"),
        (_segments(SPOKEN).replace(" word_start=true", " word_start=maybe", 1), "word_start=maybe"),
        (_segments(SPOKEN).replace("Tokens [10]:", "Tokens [11]:"), "10 of 11 tokens"),
        (_segments(SPOKEN).replace("Segments (1):", "Segments (2):"), "1 of 2 segments"),
        (_segments(SPOKEN).replace("Segment 0: [0", "Segment 0 [0"), "Segment 0 [0 -> 1101]"),
        (_segments(SPOKEN).replace("Tokens [10]:", "Tokens: 10"), "Tokens: 10"),
    ],
    ids=["no-segments", "bad-token", "short-tokens", "short-segments", "bad-segment", "bad-count"],
)
def test_output_of_another_shape_is_refused_naming_the_line(report: str, expected: str) -> None:
    with pytest.raises(ExternalServiceError, match="parakeet-cli") as caught:
        parse_segments(report)

    assert expected in str(caught.value)
    assert "\n" not in str(caught.value)


@pytest.mark.parametrize(
    ("host", "kind"),
    [
        (("Darwin", "arm64"), ParakeetMlx),
        (("Darwin", "x86_64"), ParakeetCpp),
        (("Linux", "x86_64"), ParakeetCpp),
        (("Linux", "aarch64"), ParakeetCpp),
    ],
)
def test_apple_silicon_runs_parakeet_mlx_and_every_other_host_parakeet_cli(
    host: tuple[str, str], kind: type[object]
) -> None:
    assert type(parakeet_backend(host=lambda: host)) is kind


def test_the_cpp_backend_converts_the_audio_and_runs_the_tool_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(tmp_path, monkeypatch)
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    monkeypatch.setenv("XAI_API_KEY", "secret")
    fake = FakeCpp()
    clip = _audio(tmp_path)

    transcript = _cpp(fake).transcribe(clip, source=SOURCE)

    convert, transcribe = fake.calls
    wav = Path(convert[-1])
    assert convert[0] == FFMPEG
    assert convert[convert.index("-i") + 1] == str(clip.absolute())
    assert convert[convert.index("-ar") + 1] == "16000"
    assert convert[convert.index("-ac") + 1] == "1"
    assert wav.suffix == ".wav"
    assert transcribe == [CLI, "-m", str(model), "-t", "8", "--print-segments", "-f", str(wav)]
    assert not wav.parent.exists()
    assert all(0 < timeout <= DEFAULT_TIMEOUT_S for timeout in fake.timeouts)
    assert not [env for env in fake.envs if "XAI_API_KEY" in env]
    assert transcript.words == SPOKEN_WORDS
    assert transcript.text == "And so, fellow Americans."
    assert transcript.engine == Engine(name="parakeet-cpp", model=model.name)


@pytest.mark.parametrize("seconds", [3.0, 125.5, 31 * 60 + 1])
def test_the_cpp_backend_records_the_converted_audios_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: float
) -> None:
    _model(tmp_path, monkeypatch)

    transcript = _cpp(FakeCpp(seconds=seconds)).transcribe(_audio(tmp_path), source=SOURCE)

    assert transcript.duration is not None
    assert abs(transcript.duration - seconds) < 1


@pytest.mark.parametrize(("cpus", "setting", "expected"), [(4, None, "4"), (32, "3", "3")])
def test_the_thread_count_is_capped_unless_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpus: int,
    setting: str | None,
    expected: str,
) -> None:
    _model(tmp_path, monkeypatch)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    if setting is not None:
        monkeypatch.setenv("SCRIBE_PARAKEET_THREADS", setting)
    fake = FakeCpp()

    _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    argv = fake.calls[1]
    assert argv[argv.index("-t") + 1] == expected


def test_the_cli_named_by_the_environment_is_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBE_PARAKEET_CLI", "/opt/elsewhere/parakeet-cli")
    fake = FakeCpp()

    def which(name: str) -> str | None:
        return name if name.startswith("/opt/elsewhere/") else _tools(name)

    _cpp(fake, which).transcribe(_audio(tmp_path), source=SOURCE)

    assert fake.calls[1][0] == "/opt/elsewhere/parakeet-cli"


def _no_model(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SCRIBE_PARAKEET_MODEL")


def _relative_model(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", "models/parakeet.bin")


def _absent_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", str(tmp_path / "gone.bin"))


def _named_cli_missing(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBE_PARAKEET_CLI", "/opt/gone/parakeet-cli")


def _too_long_a_model_name(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", "/" + "m" * 300)


def _bad_threads(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBE_PARAKEET_THREADS", "0")


def _wordy_threads(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBE_PARAKEET_THREADS", "eight")


def _as_is(_tmp_path: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    return None


@pytest.mark.parametrize(
    ("arrange", "missing", "expected"),
    [
        (_as_is, "parakeet-cli", "parakeet-cli is not on PATH"),
        (_named_cli_missing, None, "SCRIBE_PARAKEET_CLI names /opt/gone/parakeet-cli"),
        (_no_model, None, "SCRIBE_PARAKEET_MODEL is not set"),
        (_relative_model, None, "SCRIBE_PARAKEET_MODEL must be an absolute path"),
        (_absent_model, None, "which is not a file"),
        (_too_long_a_model_name, None, "which is not a file"),
        (_as_is, "ffmpeg", "ffmpeg is not on PATH"),
        (_bad_threads, None, "SCRIBE_PARAKEET_THREADS must be a whole number above 0"),
        (_wordy_threads, None, "above 0, not 'eight'"),
    ],
)
def test_a_host_without_what_parakeet_cli_needs_exits_2_before_spawning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arrange: Callable[[Path, pytest.MonkeyPatch], None],
    missing: str | None,
    expected: str,
) -> None:
    _model(tmp_path, monkeypatch)
    arrange(tmp_path, monkeypatch)
    fake = FakeCpp()

    def which(name: str) -> str | None:
        return None if name == missing or name.startswith("/opt/gone/") else _tools(name)

    _swap(monkeypatch, _cpp(fake, which))

    result = runner.invoke(app, ["parakeet", str(_audio(tmp_path))])

    assert result.exit_code == 2
    assert result.stderr.startswith("scribe: ")
    assert expected in result.stderr
    assert len(result.stderr.splitlines()) == 1
    assert fake.calls == []


_CPP_TIMEOUT = subprocess.TimeoutExpired([CLI], DEFAULT_TIMEOUT_S)


@pytest.mark.parametrize(
    ("fake", "expected"),
    [
        (FakeCpp(ffmpeg_exit=1), "ffmpeg exited 1: Invalid data found"),
        (FakeCpp("error: failed to load Parakeet model\n", returncode=1), "exited 1: error: fail"),
        (
            FakeCpp("load_backend: x\nerror: failed to read audio file 'a.wav'\n"),
            "without printing its segments: error: failed to read audio file 'a.wav'",
        ),
        (FakeCpp(error=_CPP_TIMEOUT), f"did not finish within {DEFAULT_TIMEOUT_S:g} s"),
        (FakeCpp(error=OSError("exec format error")), "cannot run parakeet-cli"),
    ],
    ids=["ffmpeg-exit-1", "exit-1", "unread", "timeout", "unrunnable"],
)
def test_a_failed_parakeet_cli_run_exits_2_with_one_line_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: FakeCpp, expected: str
) -> None:
    _model(tmp_path, monkeypatch)
    _swap(monkeypatch, _cpp(fake))
    clip = _audio(tmp_path)

    result = runner.invoke(app, ["parakeet", str(clip)])

    assert result.exit_code == 2
    errors = [line for line in result.stderr.splitlines() if line.startswith("scribe:")]
    assert len(errors) == 1, result.stderr
    assert expected in errors[0]
    assert result.stdout == ""
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "clip.wav",
        "ggml-parakeet-tdt-0.6b-v3-f16.bin",
    ]


def test_the_command_on_linux_runs_parakeet_cli_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    _swap(monkeypatch, _cpp(FakeCpp()))

    result = runner.invoke(app, ["parakeet", str(_audio(tmp_path))])

    assert result.exit_code == 0, result.output
    assert "running parakeet-cli locally, 6 to 28 min per audio hour" in result.stderr
    assert "download" not in result.stderr
    assert Transcript.load(tmp_path / "clip.parakeet.json").words == SPOKEN_WORDS


def test_the_help_says_what_each_platform_runs_and_where_the_model_comes_from() -> None:
    result = runner.invoke(app, ["parakeet", "--help"], terminal_width=200)

    shown = " ".join(result.stdout.split())
    for needed in ["Apple silicon", "parakeet-mlx", "parakeet-cli", "SCRIBE_PARAKEET_MODEL"]:
        assert needed in shown, needed
    assert "overlapping pieces of about 30 min" in shown
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "overlapping pieces of about 30 min, one at a time." in " ".join(readme.split())
    assert "6 to 28 min per audio hour" in shown
    assert "SCRIBE_PARAKEET_PACE" in shown


def _piece(word: str, seconds: float) -> _Piece:
    tick = round(seconds * 100)
    return (f"▁{word}", tick, tick + 30, True)


def _cuts(fake: FakeCpp) -> list[list[str]]:
    return [argv for argv in fake.calls if "-ss" in argv]


def _flag(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else None


def test_audio_of_exactly_the_whole_limit_makes_the_same_two_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=31 * 60)

    transcript = _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    assert transcript.words == SPOKEN_WORDS
    assert [Path(argv[0]).name for argv in fake.calls] == ["ffmpeg", "parakeet-cli"]
    assert _flag(fake.calls[1], "-f") == fake.calls[0][-1]


@pytest.mark.parametrize(
    ("seconds", "starts", "span"),
    [
        (31 * 60 + 1, ["0", "922"], "937"),
        (2 * 1800 - 15, ["0", "1784"], "1799"),
        (2 * 1800 - 14, ["0", "1190", "2380"], "1205"),
    ],
)
def test_audio_over_the_whole_limit_is_cut_into_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int, starts: list[str], span: str
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=seconds)

    _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    cuts = _cuts(fake)
    assert [_flag(argv, "-ss") for argv in cuts] == starts
    assert [_flag(argv, "-t") for argv in cuts] == [span] * (len(starts) - 1) + [None]
    assert [Path(argv[0]).name for argv in fake.calls] == ["ffmpeg"] + (
        ["ffmpeg", "parakeet-cli"] * len(starts)
    )


def test_a_piece_is_cut_exactly_from_the_converted_audio_and_is_what_the_tool_hears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=3000)

    _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    wav = fake.calls[0][-1]
    first, _, second, _ = fake.calls[1:]
    opening = [FFMPEG, "-nostdin", "-v", "error", "-ss"]
    closing = ["-i", wav, "-c:a", "pcm_s16le"]
    assert first[:-1] == [*opening, "0", "-t", "1507", *closing]
    assert second[:-1] == [*opening, "1492", *closing]
    assert [_flag(argv, "-f") for argv in fake.calls[2::2]] == [first[-1], second[-1]]
    assert first[-1] != second[-1]


@pytest.mark.parametrize("seconds", [1861, 3000, 3585, 3586, 5370, 5371, 7200, 12007])
def test_every_piece_stays_in_the_measured_range_and_overlaps_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=seconds)

    # A limit that lets the longest row past the timeout check.
    backend = ParakeetCpp(run=fake.run, which=_tools, timeout_s=36000)
    backend.transcribe(_audio(tmp_path), source=SOURCE)

    cuts = _cuts(fake)
    starts = [int(_flag(argv, "-ss") or "") for argv in cuts]
    spans = [int(_flag(argv, "-t") or "") for argv in cuts[:-1]]
    assert starts[0] == 0
    assert [start + span - 15 for start, span in zip(starts, spans, strict=False)] == starts[1:]
    assert all(span <= 1800 for span in spans)
    assert seconds - starts[-1] <= 31 * 60
    # Under about 11 min of audio the tool costs more per hour.
    assert seconds - starts[-1] > 11 * 60


# Two seconds are 25 of the tool's 80 ms frames: pieces opening an odd second apart
# hear on grids half a frame apart, and a word at the seam doubles or drops.
@pytest.mark.parametrize("seconds", [1861, 3000, 3585, 3586, 5370, 5371, 7200, 12007])
def test_every_piece_opens_on_an_even_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=seconds)

    ParakeetCpp(run=fake.run, which=_tools, timeout_s=36000).transcribe(
        _audio(tmp_path), source=SOURCE
    )

    starts = [int(_flag(argv, "-ss") or "") for argv in _cuts(fake)]
    assert [start % 2 for start in starts] == [0] * len(starts)


# At 1.9 min per audio hour the default limit admits the first three lengths; the
# last needs a longer one. Past 110684 s no even step over the fewest pieces keeps
# the last piece within the whole limit.
@pytest.mark.parametrize(
    ("seconds", "timeout_s"),
    [
        (110684, DEFAULT_TIMEOUT_S),
        (110685, DEFAULT_TIMEOUT_S),
        (112469, DEFAULT_TIMEOUT_S),
        (156565, 6000.0),
    ],
    ids=["110684", "110685", "112469", "156565"],
)
def test_the_last_piece_stays_within_the_whole_limit_at_a_fast_pace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int, timeout_s: float
) -> None:
    _model(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBE_PARAKEET_PACE", "1.9")
    fake = FakeCpp(seconds=seconds)

    ParakeetCpp(run=fake.run, which=_tools, timeout_s=timeout_s).transcribe(
        _audio(tmp_path), source=SOURCE
    )

    cuts = _cuts(fake)
    starts = [int(_flag(argv, "-ss") or "") for argv in cuts]
    spans = [int(_flag(argv, "-t") or "") for argv in cuts[:-1]]
    assert seconds - starts[-1] <= 31 * 60
    assert [start + span - 15 for start, span in zip(starts, spans, strict=False)] == starts[1:]
    assert all(span <= 1800 for span in spans)
    assert [start % 2 for start in starts] == [0] * len(starts)


def test_only_one_piece_is_on_disk_when_the_tool_hears_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=5000)

    _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    assert len(fake.on_disk) == 3
    assert all(len(names) == 2 and "audio.wav" in names for names in fake.on_disk)


def test_each_pieces_words_are_timed_from_the_start_of_the_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    pieces = [
        _segments([_piece("opening", 1.0)]),
        _segments([_piece("closing", 10.12)]),
    ]

    transcript = _cpp(FakeCpp(pieces, seconds=3000)).transcribe(_audio(tmp_path), source=SOURCE)

    assert transcript.words == [
        Word(text="opening", start=1.0, end=1.3),
        Word(text="closing", start=1502.12, end=1502.42),
    ]
    assert transcript.text == "opening closing"


def test_the_boundary_in_the_overlap_gives_each_seam_word_to_one_piece(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 3000 s cuts at 1492 s, so the overlap's boundary is at 1499.5 s, 7.5 s into the second piece.
    _model(tmp_path, monkeypatch)
    pieces = [
        _segments([_piece("a0", 1499.4), _piece("b0", 1499.5), _piece("c0", 1499.6)]),
        _segments([_piece("a1", 7.4), _piece("b1", 7.5), _piece("c1", 7.6), _piece("d1", 9.0)]),
    ]

    transcript = _cpp(FakeCpp(pieces, seconds=3000)).transcribe(_audio(tmp_path), source=SOURCE)

    assert [(word.text, word.start) for word in transcript.words] == [
        ("a0", 1499.4),
        ("b1", 1499.5),
        ("c1", 1499.6),
        ("d1", 1501.0),
    ]


def test_starts_stay_monotone_over_the_whole_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5000 s cuts at 0, 1662 and 3324 s, with boundaries at 1669.5 and 3331.5 s.
    _model(tmp_path, monkeypatch)
    pieces = [
        _segments([_piece("a", 5.0), _piece("late", 1669.4)]),
        _segments([_piece("heard-twice", 7.4), _piece("b", 7.6), _piece("c", 1669.4)]),
        _segments([_piece("heard-twice", 7.4), _piece("d", 7.6), _piece("e", 1600.0)]),
    ]

    transcript = _cpp(FakeCpp(pieces, seconds=5000)).transcribe(_audio(tmp_path), source=SOURCE)

    assert [word.text for word in transcript.words] == ["a", "late", "b", "c", "d", "e"]
    starts = [word.start for word in transcript.words]
    assert starts == sorted(starts)
    assert starts[-1] == 4924.0


@pytest.mark.parametrize(
    ("returncode", "error", "message"),
    [
        (3, None, "parakeet-cli exited 3"),
        (0, subprocess.TimeoutExpired("parakeet-cli", 1.0), "did not finish within"),
        (0, OSError("gone"), "cannot run parakeet-cli"),
    ],
)
def test_a_second_piece_that_fails_fails_the_whole_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    error: Exception | None,
    message: str,
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=5000, failing_run=1, returncode=returncode, error=error)

    with pytest.raises(ExternalServiceError, match=message):
        _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    assert [Path(argv[0]).name for argv in fake.calls].count("parakeet-cli") == 2


@pytest.mark.parametrize(
    ("report", "message"),
    [
        ("error: failed to read audio file", "finished without printing its segments"),
        ('Segments (1):\nSegment 0: [0 -> 1] "x"\nTokens [2]:\n', "printed 0 of 2 tokens"),
    ],
)
def test_a_second_piece_with_an_unreadable_report_fails_the_whole_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report: str, message: str
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp([_segments(SPOKEN), report], seconds=3000)

    with pytest.raises(ExternalServiceError, match=message):
        _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)


def test_a_silent_piece_adds_no_words_and_does_not_fail_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What the tool prints for a minute of digital silence, with exit 0.
    _model(tmp_path, monkeypatch)
    silent = "Segments (0):\n"
    fake = FakeCpp([_segments(SPOKEN), silent], seconds=3000)

    transcript = _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    assert transcript.words == SPOKEN_WORDS


def test_a_failed_cut_fails_the_whole_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=3000)

    def run(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if _flag(argv, "-ss") == "1492":
            return subprocess.CompletedProcess(argv, 1, "", "Invalid data found")
        return fake.run(argv, env=env, timeout=timeout)

    with pytest.raises(ExternalServiceError, match="ffmpeg exited 1"):
        ParakeetCpp(run=run, which=_tools).transcribe(_audio(tmp_path), source=SOURCE)


def test_the_pieces_share_one_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _model(tmp_path, monkeypatch)
    now = [0.0]
    monkeypatch.setattr("scribe.parakeet.time", SimpleNamespace(monotonic=lambda: now[0]))
    fake = FakeCpp(seconds=3000)

    def run(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        now[0] += 100.0
        return fake.run(argv, env=env, timeout=timeout)

    ParakeetCpp(run=run, which=_tools, timeout_s=2000).transcribe(_audio(tmp_path), source=SOURCE)

    assert fake.timeouts == [2000.0, 1900.0, 1800.0, 1700.0, 1600.0]


def test_audio_the_timeout_cannot_cover_is_refused_before_any_piece_is_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # At 28 min per audio hour, the default 60 min of running holds 7714 s of audio
    # heard. 7655 s is cut into 5 pieces, so its 4 overlaps bring it to 7715 s.
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=7655)

    with pytest.raises(
        ExternalServiceError, match=r"at up to 28 min per audio hour.*within 3600 s"
    ):
        _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    assert [Path(argv[0]).name for argv in fake.calls] == ["ffmpeg"]
    assert not Path(fake.calls[0][-1]).parent.exists()


def test_audio_just_under_what_the_timeout_covers_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=7654)

    _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    assert len(_cuts(fake)) == 5


def test_the_timeout_check_counts_the_conversion_and_the_cuts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 7600 s is cut into 5 pieces and heard as 7660 s, 3574.7 s at the slow pace. Of the
    # 3600 s, a 20 s conversion leaves 3580 s, and the cuts, budgeted the conversion's
    # own 20 s, leave 3560 s, which does not hold it.
    _model(tmp_path, monkeypatch)
    now = [0.0]
    monkeypatch.setattr("scribe.parakeet.time", SimpleNamespace(monotonic=lambda: now[0]))
    fake = FakeCpp(seconds=7600)

    def run(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if not fake.calls:
            now[0] += 20.0
        return fake.run(argv, env=env, timeout=timeout)

    with contextlib.suppress(ExternalServiceError):
        ParakeetCpp(run=run, which=_tools).transcribe(_audio(tmp_path), source=SOURCE)

    assert [Path(argv[0]).name for argv in fake.calls] == ["ffmpeg"]


def test_the_timeout_check_counts_the_overlaps_heard_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 3586 s fits 1680 s at the slow pace; with its two overlaps, 3616 s does not.
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=3586)
    backend = ParakeetCpp(run=fake.run, which=_tools, timeout_s=1680)

    with pytest.raises(ExternalServiceError, match="would not finish within 1680 s"):
        backend.transcribe(_audio(tmp_path), source=SOURCE)

    assert len(fake.calls) == 1


@pytest.mark.parametrize(("minutes", "refused"), [(20, False), (25, True)])
def test_audio_the_slow_pace_cannot_finish_within_the_timeout_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, minutes: int, refused: bool
) -> None:
    # At 28 min per audio hour, 10 min of running holds about 21 min of audio.
    _model(tmp_path, monkeypatch)
    fake = FakeCpp(seconds=minutes * 60)
    backend = ParakeetCpp(run=fake.run, which=_tools, timeout_s=600)

    if refused:
        with pytest.raises(ExternalServiceError, match="would not finish within 600 s"):
            backend.transcribe(_audio(tmp_path), source=SOURCE)
        assert len(fake.calls) == 1
    else:
        assert backend.transcribe(_audio(tmp_path), source=SOURCE).words == SPOKEN_WORDS


@pytest.mark.parametrize(("seconds", "refused"), [(2900, False), (3100, True)])
def test_the_pace_setting_sets_what_the_timeout_covers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int, refused: bool
) -> None:
    # At 12 min per audio hour, 10 min of running holds 3000 s of audio heard; each
    # length is cut in two, so one overlap is heard twice. At 28, neither fits.
    _model(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBE_PARAKEET_PACE", "12")
    fake = FakeCpp(seconds=seconds)
    backend = ParakeetCpp(run=fake.run, which=_tools, timeout_s=600)

    if refused:
        with pytest.raises(
            ExternalServiceError, match=r"at up to 12 min per audio hour.*within 600 s"
        ):
            backend.transcribe(_audio(tmp_path), source=SOURCE)
        assert len(fake.calls) == 1
    else:
        backend.transcribe(_audio(tmp_path), source=SOURCE)
        assert len(_cuts(fake)) == 2


def test_a_fractional_pace_is_read_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBE_PARAKEET_PACE", "7.5")
    fake = FakeCpp(seconds=5000)

    with pytest.raises(ExternalServiceError, match=r"at up to 7\.5 min per audio hour"):
        ParakeetCpp(run=fake.run, which=_tools, timeout_s=600).transcribe(
            _audio(tmp_path), source=SOURCE
        )


@pytest.mark.parametrize("setting", ["", "fast", "0", "-3", "nan", "inf", "12 min"])
def test_a_pace_that_is_no_positive_number_fails_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    _model(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBE_PARAKEET_PACE", setting)
    fake = FakeCpp()

    with pytest.raises(ExternalServiceError, match="SCRIBE_PARAKEET_PACE") as caught:
        _cpp(fake).resolve()

    assert repr(setting) in str(caught.value)
    assert fake.calls == []


def test_the_pace_announced_is_the_one_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _model(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBE_PARAKEET_PACE", "12")
    _swap(monkeypatch, _cpp(FakeCpp()))

    result = runner.invoke(app, ["parakeet", str(_audio(tmp_path))])

    assert result.exit_code == 0, result.output
    assert "running parakeet-cli locally, up to 12 min per audio hour" in result.stderr
    assert "28 min" not in result.stderr
    assert "up to 12 min per audio hour" in ParakeetCpp().pace
    assert "28 min" not in ParakeetCpp().pace


def test_the_pace_setting_leaves_parakeet_mlx_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SCRIBE_PARAKEET_PACE", raising=False)
    before = (ParakeetMlx().pace, ParakeetMlx().notice)
    monkeypatch.setenv("SCRIBE_PARAKEET_PACE", "12")

    assert (ParakeetMlx().pace, ParakeetMlx().notice) == before


_GGML = ("GGML_SCHED_MAX_COPIES", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")


@pytest.mark.parametrize("name", _GGML)
def test_the_parakeet_cli_child_gets_the_ggml_runtime_settings(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    monkeypatch.setenv(name, "1")
    fake = FakeCpp()

    _cpp(fake).transcribe(_audio(tmp_path), source=SOURCE)

    given = [set(env) for env in fake.envs]
    assert all(name in names for names in given)


@pytest.mark.parametrize("name", _GGML)
def test_the_parakeet_mlx_child_does_not_get_them(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "1")
    fake = FakeParakeet()

    _backend(fake).transcribe(_audio(tmp_path), source=SOURCE)

    names = set(fake.env)
    assert name not in names


def test_choosing_a_backend_and_asking_its_inputs_spawn_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)

    def refuse(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("spawned a process")

    monkeypatch.setattr("subprocess.Popen", refuse)
    monkeypatch.setattr("os.posix_spawn", refuse)

    parakeet_backend(lambda: ("Linux", "x86_64")).inputs()
    parakeet_backend(lambda: ("Darwin", "arm64")).inputs()
    parakeet_backend().inputs()


def test_a_model_setting_that_names_a_loop_or_too_long_a_name_is_no_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = tmp_path / "loop.bin"
    loop.symlink_to(loop)
    for named in [loop, tmp_path / ("x" * 300)]:
        monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", str(named))
        assert ParakeetCpp().inputs() == {}


@pytest.mark.parametrize("setting", [None, ""])
def test_no_model_setting_is_no_input(monkeypatch: pytest.MonkeyPatch, setting: str | None) -> None:
    if setting is None:
        monkeypatch.delenv("SCRIBE_PARAKEET_MODEL", raising=False)
    else:
        monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", setting)

    assert ParakeetCpp().inputs() == {}


def test_the_model_setting_is_an_input_before_the_file_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "not-yet.bin"
    monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", str(missing))

    assert ParakeetCpp().inputs() == {"the Parakeet model": missing}


def test_out_cannot_be_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(tmp_path, monkeypatch)
    fake = FakeCpp()
    _swap(monkeypatch, _cpp(fake))

    result = runner.invoke(app, ["parakeet", str(_audio(tmp_path)), "--out", str(model)])

    assert result.exit_code == 2
    assert f"--out {model} is the Parakeet model" in result.stderr
    assert fake.calls == []
    assert model.read_bytes() == b"pretend this is a model"


def test_parakeet_cli_exits_2_with_one_line_when_its_temporary_directory_cannot_be_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model(tmp_path, monkeypatch)
    fake = FakeCpp()
    _swap(monkeypatch, _cpp(fake))
    clip = _audio(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "no-such-dir"))

    result = runner.invoke(app, ["parakeet", str(clip)])

    assert result.exit_code == 2, result.output
    errors = [line for line in result.stderr.splitlines() if line.startswith("scribe:")]
    assert len(errors) == 1, result.stderr
    assert errors[0].startswith("scribe: cannot make a temporary directory: "), errors
    assert fake.calls == []
