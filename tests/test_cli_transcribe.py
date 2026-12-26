from __future__ import annotations

import contextlib
import errno
import hashlib
import inspect
import os
import resource
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from scribe.cleanup import read_regular_bytes
from scribe.cli import app
from scribe.schema import Transcript
from scribe.xai_stt import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_VAD_THRESHOLD,
    MAX_UPLOAD_BYTES,
    RETRY_ATTEMPTS,
    XaiStt,
)
from tests.xai_fixtures import xai_payload

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    import httpcore
    import httpx

runner = CliRunner()


def _clip(tmp_path: Path) -> Path:
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"pretend this is audio")
    return clip


def _stub_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    payload: dict[str, object] | None = None,
    during: Callable[[Path], None] | None = None,
) -> list[dict[str, object]]:
    """Replace the real client; return the list its calls are recorded into."""
    calls: list[dict[str, object]] = []
    body = xai_payload() if payload is None else payload

    class Stub:
        def __init__(
            self,
            api_key: str,
            *,
            base_url: str = DEFAULT_BASE_URL,
            transport: httpx.BaseTransport | None = None,
            timeout_seconds: float = 600,
            max_bytes: int = MAX_UPLOAD_BYTES,
            attempts: int = RETRY_ATTEMPTS,
            deadline_seconds: float | None = None,
            keep_alive: bool = False,
            network_backend: httpcore.NetworkBackend | None = None,
            attempt_seconds: float | None = None,
        ) -> None:
            # Only settings off their defaults are recorded, so a test expecting the
            # key alone also pins the CLI to the client's 5 attempts and 600 s.
            settings: dict[str, object] = {
                "timeout_seconds": timeout_seconds,
                "attempts": attempts,
                "deadline_seconds": deadline_seconds,
                "keep_alive": keep_alive,
                "network_backend": network_backend,
                "attempt_seconds": attempt_seconds,
            }
            defaults: dict[str, object] = {
                "timeout_seconds": 600,
                "attempts": RETRY_ATTEMPTS,
                "deadline_seconds": None,
                "keep_alive": False,
                "network_backend": None,
                "attempt_seconds": None,
            }
            changed = {name: value for name, value in settings.items() if value != defaults[name]}
            calls.append({"api_key": api_key, **changed})

        def transcribe(
            self,
            path: Path,
            *,
            model: str = DEFAULT_MODEL,
            language: str | None = "en",
            format_text: bool = True,
            diarize: bool = True,
            keyterms: Sequence[str] = (),
            vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        ) -> dict[str, object]:
            calls.append(
                {
                    "path": path,
                    "model": model,
                    "language": language,
                    "format_text": format_text,
                    "diarize": diarize,
                    "keyterms": list(keyterms),
                    "vad_threshold": vad_threshold,
                }
            )
            if during is not None:
                during(path)
            return body

    # Signatures, defaults included, so the stub cannot keep accepting a call
    # the real client has stopped accepting, or keep a default it has changed.
    assert inspect.signature(Stub.__init__) == inspect.signature(XaiStt.__init__)
    assert inspect.signature(Stub.transcribe) == inspect.signature(XaiStt.transcribe)
    monkeypatch.setattr("scribe.cli.XaiStt", Stub)
    monkeypatch.setenv("XAI_API_KEY", "key-from-the-environment")
    return calls


def test_it_writes_a_transcript_beside_the_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)

    result = runner.invoke(app, ["transcribe", str(clip), "--no-cross-check"])

    assert result.exit_code == 0, result.output
    written = tmp_path / "clip.transcript.json"
    assert result.output.strip().endswith(str(written))
    assert "11.8 s of audio" in result.output
    transcript = Transcript.load(written)
    assert transcript.text.startswith("In the beginning")
    assert len(transcript.words) == 29
    assert transcript.source.sha256 == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert transcript.source.ref == str(clip)
    assert transcript.engine.model == "grok-voice-transcribe-2.0"
    assert transcript.engine.params == {
        "language": "en",
        "format": True,
        "diarize": True,
        "vad_threshold": 0.0,
    }
    assert calls[0] == {"api_key": "key-from-the-environment"}
    assert calls[1]["language"] == "en"
    assert calls[1]["format_text"] is True
    assert calls[1]["diarize"] is True
    assert calls[1]["keyterms"] == []
    assert calls[1]["vad_threshold"] == 0.0


def test_keyterms_from_flags_and_a_file_reach_the_client_and_the_engine_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"
    terms.write_text("# people\nAnn Lee\n\n  Acme Widget  \nClaude\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "transcribe",
            str(clip),
            "--keyterm-file",
            str(terms),
            "--keyterm",
            "Claude",
            "--keyterm",
            "Fable",
            "--no-cross-check",
        ],
    )

    assert result.exit_code == 0, result.output
    # File first, then flags; a repeat is sent once.
    assert calls[1]["keyterms"] == ["Ann Lee", "Acme Widget", "Claude", "Fable"]
    params = Transcript.load(tmp_path / "clip.transcript.json").engine.params
    assert params["keyterms"] == '["Ann Lee", "Acme Widget", "Claude", "Fable"]'


def test_too_many_keyterms_exit_two_before_the_key_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    monkeypatch.delenv("XAI_API_KEY")
    clip = _clip(tmp_path)
    flags = [arg for index in range(101) for arg in ("--keyterm", f"term{index}")]

    result = runner.invoke(app, ["transcribe", str(clip), *flags])

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert "at most 100" in result.output
    assert calls == []
    assert list(tmp_path.glob("*.transcript.json")) == []


@pytest.mark.parametrize("threshold", ["-0.1", "1.5", "nan"])
def test_a_vad_threshold_outside_zero_to_one_exits_two_before_the_key_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threshold: str
) -> None:
    calls = _stub_client(monkeypatch)
    monkeypatch.delenv("XAI_API_KEY")

    result = runner.invoke(app, ["transcribe", str(_clip(tmp_path)), "--vad-threshold", threshold])

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert "from 0 to 1" in result.output
    assert calls == []


def test_the_help_says_which_keyterms_to_list() -> None:
    result = runner.invoke(app, ["transcribe", "--help"], terminal_width=200)

    assert result.exit_code == 0
    shown = " ".join(result.stdout.split())
    assert "list distinctive names and terms" in shown
    assert "can be forced in where a similar word was said" in shown


def test_a_keyterm_with_a_newline_exits_two_before_the_key_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    monkeypatch.delenv("XAI_API_KEY")
    clip = _clip(tmp_path)

    result = runner.invoke(app, ["transcribe", str(clip), "--keyterm", "Ann\nLee"])

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert "control character" in result.output
    assert calls == []


def test_a_byte_order_mark_is_not_part_of_the_first_keyterm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"
    terms.write_text("\N{BYTE ORDER MARK}Ann Lee\nAcme\n", encoding="utf-8")

    result = runner.invoke(
        app, ["transcribe", str(clip), "--keyterm-file", str(terms), "--no-cross-check"]
    )

    assert result.exit_code == 0, result.output
    assert calls[1]["keyterms"] == ["Ann Lee", "Acme"]


def test_an_unreadable_keyterm_file_exits_two_before_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)

    result = runner.invoke(
        app, ["transcribe", str(clip), "--keyterm-file", str(tmp_path / "absent.txt")]
    )

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert "--keyterm-file" in result.output
    assert calls == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_given_as_the_keyterm_file_exits_two_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    pipe = tmp_path / "pipe.txt"
    os.mkfifo(pipe)

    def hung(_signum: int, _frame: object) -> None:
        raise AssertionError("the run hung on the FIFO")

    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(20)
    try:
        result = runner.invoke(app, ["transcribe", str(clip), "--keyterm-file", str(pipe)])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert "--keyterm-file" in result.output
    assert calls == []


def test_a_device_given_as_the_keyterm_file_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)

    result = runner.invoke(app, ["transcribe", str(clip), "--keyterm-file", "/dev/null"])

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert "--keyterm-file" in result.output
    assert calls == []


# Takes a write lease on argv[1] and gives it up when an open breaks it.
_LEASE_HOLDER = """
import fcntl, os, signal, sys, time
fd = os.open(sys.argv[1], os.O_RDONLY)
def give_up(*_):
    fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_UNLCK)
signal.signal(signal.SIGIO, give_up)
try:
    fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_WRLCK)
except OSError:
    print("refused", flush=True)
else:
    print("leased", flush=True)
time.sleep(60)
"""


@contextlib.contextmanager
def _leased(path: Path) -> Generator[None]:
    argv = [sys.executable, "-c", _LEASE_HOLDER, str(path)]
    # S603: this interpreter, a constant program and a test-chosen path.
    with subprocess.Popen(argv, stdout=subprocess.PIPE, text=True) as holder:  # noqa: S603
        try:
            assert holder.stdout is not None
            said = holder.stdout.readline()
            if said == "refused\n":
                pytest.skip("the file system grants no lease")
            # A helper that crashed says nothing: that fails, it is no skip.
            assert said == "leased\n", f"the lease holder said {said!r}"
            yield
        finally:
            holder.kill()


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has file leases")
def test_a_keyterm_file_another_process_leases_is_read_once_the_lease_is_given_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"
    terms.write_text("Ann Lee\n", encoding="utf-8")
    with _leased(terms):
        result = runner.invoke(
            app, ["transcribe", str(clip), "--keyterm-file", str(terms), "--no-cross-check"]
        )

    assert result.exit_code == 0, result.output
    assert calls[1]["keyterms"] == ["Ann Lee"]


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has file leases")
def test_a_keyterm_file_another_process_leases_is_read_with_one_descriptor_free(
    tmp_path: Path,
) -> None:
    terms = tmp_path / "terms.txt"
    terms.write_text("Ann Lee\n", encoding="utf-8")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    with _leased(terms):
        # The lowest free descriptor becomes the only one the limit allows.
        free = os.open(os.devnull, os.O_RDONLY)
        os.close(free)
        resource.setrlimit(resource.RLIMIT_NOFILE, (free + 1, hard))
        try:
            data = read_regular_bytes(terms, "--keyterm-file")
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

    assert data == b"Ann Lee\n"


def test_a_keyterm_file_leased_again_after_each_break_exits_two_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"
    terms.write_text("Ann Lee\n", encoding="utf-8")
    monkeypatch.setattr("scribe.cleanup._LEASE_WAIT_SECONDS", 0.5)
    real_open = os.open
    refused: list[Path] = []

    # Stands in for the holder: a real one leaves the file free for a moment
    # between two leases, and a read in that moment rightly succeeds.
    def refuse(file: str | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        if flags & os.O_NONBLOCK and Path(file) == terms:
            refused.append(terms)
            raise BlockingIOError(11, "Resource temporarily unavailable")
        return real_open(file, flags, mode)

    def hung(_signum: int, _frame: object) -> None:
        raise AssertionError("the run hung on the leased file")

    monkeypatch.setattr(os, "open", refuse)
    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(20)
    try:
        result = runner.invoke(
            app, ["transcribe", str(clip), "--keyterm-file", str(terms), "--no-cross-check"]
        )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    assert result.exit_code == 2, result.output
    assert _one_line_failure(result.output)
    assert "--keyterm-file" in result.output
    assert len(refused) > 1
    assert calls == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_refusing_a_non_blocking_open_exits_two_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    pipe = tmp_path / "pipe.txt"
    os.mkfifo(pipe)
    real_open = os.open

    # Stands in for a special file whose driver refuses a non-blocking open.
    def refuse(file: str | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        if flags & os.O_NONBLOCK and Path(file) == pipe:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        return real_open(file, flags, mode)

    def hung(_signum: int, _frame: object) -> None:
        raise AssertionError("the run hung on the FIFO")

    monkeypatch.setattr(os, "open", refuse)
    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(20)
    try:
        result = runner.invoke(app, ["transcribe", str(clip), "--keyterm-file", str(pipe)])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    assert result.exit_code == 2
    assert "not a regular file" in result.output
    assert calls == []


def test_an_out_that_is_the_keyterm_file_is_refused_before_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"
    terms.write_text("Claude\n", encoding="utf-8")

    result = runner.invoke(
        app, ["transcribe", str(clip), "--keyterm-file", str(terms), "--out", str(terms)]
    )

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert calls == [{"api_key": "key-from-the-environment"}]
    assert terms.read_text(encoding="utf-8") == "Claude\n"


def test_the_flags_reach_the_client_and_the_engine_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    out = tmp_path / "named.json"

    result = runner.invoke(
        app,
        [
            "transcribe",
            str(clip),
            "--out",
            str(out),
            "--language",
            "",
            "--no-format",
            "--no-diarize",
            "--model",
            "grok-voice-transcribe-1.0",
            "--vad-threshold",
            "0.35",
            "--no-cross-check",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls[1]["language"] is None
    assert calls[1]["model"] == "grok-voice-transcribe-1.0"
    assert calls[1]["vad_threshold"] == 0.35
    transcript = Transcript.load(out)
    # No language was sent, so `format` could not have been either.
    assert transcript.engine.params == {
        "language": "",
        "format": False,
        "diarize": False,
        "vad_threshold": 0.35,
    }
    assert not (tmp_path / "clip.transcript.json").exists()


def test_turns_renders_what_transcribe_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_client(monkeypatch)
    clip = _clip(tmp_path)

    written = runner.invoke(app, ["transcribe", str(clip), "--no-cross-check"])
    assert written.exit_code == 0, written.output

    rendered = runner.invoke(app, ["turns", str(tmp_path / "clip.transcript.json"), "--stdout"])

    assert rendered.exit_code == 0, rendered.output
    assert "In the beginning" in rendered.stdout
    assert rendered.stdout.startswith("**Speaker 1** [00:00:00]")


def _one_line_failure(result_output: str) -> bool:
    return "Traceback" not in result_output and len(result_output.strip().splitlines()) == 1


def test_a_missing_key_is_one_stderr_line_and_exit_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    clip = _clip(tmp_path)

    result = runner.invoke(app, ["transcribe", str(clip)])

    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert _one_line_failure(result.output)
    assert "XAI_API_KEY" in result.output
    assert list(tmp_path.glob("*.transcript.json")) == []


def test_a_missing_input_is_one_stderr_line_and_exit_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real client, not the stub: it must reject the path before it would
    # need a network.
    monkeypatch.setenv("XAI_API_KEY", "unused-by-a-failing-path")

    result = runner.invoke(app, ["transcribe", str(tmp_path / "absent.wav")])

    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert _one_line_failure(result.output)
    assert "absent.wav" in result.output
    assert list(tmp_path.iterdir()) == []


def test_an_unwritable_out_exits_two_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.mkdir()

    result = runner.invoke(app, ["transcribe", str(clip), "--out", str(blocker)])

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert calls == [{"api_key": "key-from-the-environment"}]


def test_an_out_in_a_missing_directory_is_refused_before_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)

    result = runner.invoke(
        app, ["transcribe", str(clip), "--out", str(tmp_path / "typo" / "out.json")]
    )

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert calls == [{"api_key": "key-from-the-environment"}]
    assert [p.name for p in tmp_path.iterdir()] == ["clip.wav"]


def test_a_non_finite_number_in_the_response_exits_two_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An Infinity that reached the artifact would serialize as null and make
    # `scribe turns` reject the file this command reported as written.
    payload: dict[str, object] = {
        "text": "hi",
        "language": "en",
        "duration": 1.0,
        "words": [{"text": "hi", "start": float("inf"), "end": 2.0, "speaker": 0}],
    }
    _stub_client(monkeypatch, payload=payload)
    clip = _clip(tmp_path)

    result = runner.invoke(app, ["transcribe", str(clip)])

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert list(tmp_path.glob("*.transcript.json")) == []


def test_a_lone_surrogate_in_the_response_exits_two_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A lone surrogate is valid JSON on the way in and cannot be encoded as
    # UTF-8 on the way out, so it fails at the write rather than at the parse.
    payload: dict[str, object] = {"text": "a\ud800b", "language": "en", "duration": 1.0}
    _stub_client(monkeypatch, payload=payload)
    clip = _clip(tmp_path)

    result = runner.invoke(app, ["transcribe", str(clip)])

    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert _one_line_failure(result.output)
    assert list(tmp_path.glob("*.transcript.json")) == []


def test_a_clip_that_vanishes_during_the_upload_still_records_its_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = _clip(tmp_path)
    digest = hashlib.sha256(clip.read_bytes()).hexdigest()
    # Hashing before the request is what ties the recorded digest to the bytes
    # that were sent, however the file changes once the upload is under way.
    _stub_client(monkeypatch, during=Path.unlink)

    result = runner.invoke(app, ["transcribe", str(clip), "--no-cross-check"])

    assert result.exit_code == 0, result.output
    assert not clip.exists()
    assert Transcript.load(tmp_path / "clip.transcript.json").source.sha256 == digest


def test_an_out_that_is_the_audio_is_refused_before_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)

    result = runner.invoke(app, ["transcribe", str(clip), "--out", str(clip)])

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert calls == [{"api_key": "key-from-the-environment"}]
    assert clip.read_bytes() == b"pretend this is audio"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_input_exits_two_before_the_client_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Opening a FIFO blocks until a writer arrives, so anything that reads the
    # input before the regular-file check hangs the command instead of failing.
    calls = _stub_client(monkeypatch)
    pipe = tmp_path / "pipe.wav"
    os.mkfifo(pipe)

    result = runner.invoke(app, ["transcribe", str(pipe)])

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert "not an audio file" in result.output
    assert calls == [{"api_key": "key-from-the-environment"}]


def test_a_clip_that_disappears_after_the_check_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every path the CLI can name is rejected before the hash, by the input
    # check or by the framework's own readable-path test, so the hash's guard
    # catches only a file that changes between the two. A check that waves the
    # path through stands in for losing that race.
    def passes(_path: Path, _max_bytes: int) -> None:
        return

    _stub_client(monkeypatch)
    monkeypatch.setattr("scribe.cli.check_input", passes)

    result = runner.invoke(app, ["transcribe", str(tmp_path / "absent.wav")])

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert "cannot read audio file" in result.output


def test_a_keyterm_file_line_past_the_limits_is_named_by_its_number_not_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"
    line = "the board agreed to move the closing date " * 3
    terms.write_text(f"# names\nAcme\n{line}\n", encoding="utf-8")

    result = runner.invoke(
        app, ["transcribe", str(clip), "--keyterm-file", str(terms), "--no-cross-check"]
    )

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert f"{terms}:3" in result.output
    assert "board agreed" not in result.output
    assert calls == []


def test_a_keyterm_file_line_with_a_control_character_is_named_by_its_number_not_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"
    terms.write_text("Acme\nquarterly\x07review\n", encoding="utf-8")

    result = runner.invoke(
        app, ["transcribe", str(clip), "--keyterm-file", str(terms), "--no-cross-check"]
    )

    assert result.exit_code == 2
    assert _one_line_failure(result.output)
    assert f"{terms}:2" in result.output
    assert "control character" in result.output
    assert "quarterly" not in result.output
    assert calls == []


def test_a_keyterm_file_line_with_a_vertical_tab_or_next_line_is_refused_not_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"

    for mark in ("\x0b", "\x85"):
        terms.write_text(f"Acme\nquarterly{mark}review\n", encoding="utf-8")

        result = runner.invoke(
            app, ["transcribe", str(clip), "--keyterm-file", str(terms), "--no-cross-check"]
        )

        assert result.exit_code == 2, result.output
        assert _one_line_failure(result.output)
        assert f"{terms}:2" in result.output
        assert "control character" in result.output
        assert "quarterly" not in result.output
    assert calls == []


def test_a_keyterm_file_line_with_a_line_separator_is_named_by_its_number_not_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"

    for mark in ("\u2028", "\u2029"):
        terms.write_text(f"Acme\nquarterly{mark}review\n", encoding="utf-8")

        result = runner.invoke(
            app, ["transcribe", str(clip), "--keyterm-file", str(terms), "--no-cross-check"]
        )

        assert result.exit_code == 2, result.output
        assert _one_line_failure(result.output)
        assert f"{terms}:2" in result.output
        assert "line or paragraph separator" in result.output
        assert "quarterly" not in result.output
    assert calls == []


def test_a_keyterm_file_line_with_a_zero_width_character_is_named_by_its_number_not_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    terms = tmp_path / "terms.txt"
    # The last line is past the length limit too: it is named for the character.
    past_limit = "quarterly\u200breview of the closing date " * 3

    for line in (
        "quarterly\u200breview",
        "quarterly\u2060review",
        "quarterly\ufeffreview",
        past_limit,
    ):
        terms.write_text(f"Acme\n{line}\n", encoding="utf-8")

        result = runner.invoke(
            app, ["transcribe", str(clip), "--keyterm-file", str(terms), "--no-cross-check"]
        )

        assert result.exit_code == 2, result.output
        assert _one_line_failure(result.output)
        assert f"{terms}:2: holds an invisible zero-width character" in result.output
        assert "quarterly" not in result.output
    assert calls == []


def test_a_transcript_write_that_fails_partway_leaves_the_previous_out_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    folder = tmp_path / "out"
    folder.mkdir()
    out = folder / "clip.transcript.json"
    out.write_text("previous\n")
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    # Ignored, SIGXFSZ turns a write past the cap into EFBIG, as a full disk fails a write.
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
    try:
        result = runner.invoke(
            app, ["transcribe", str(clip), "--no-cross-check", "--out", str(out)]
        )
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, handler)

    assert result.exit_code == 2, result.output
    # The upload ran and the cap's error is named: the write itself failed, not a check before it.
    assert len(calls) == 2
    assert result.stderr == (
        f"scribe: cannot write transcript to {out}: "
        f"[Errno {errno.EFBIG}] {os.strerror(errno.EFBIG)}\n"
    )
    assert out.read_text() == "previous\n"
    assert [path.name for path in folder.iterdir()] == [out.name]


def test_the_readme_says_a_failed_transcript_write_leaves_the_out_as_it_was() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    flat = " ".join(readme.split())

    assert (
        "Without `--vote`, a write that fails partway (a full disk) leaves a regular `--out` "
        "file as it was." in flat
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
def test_a_regular_out_in_a_folder_that_takes_no_new_file_exits_two_before_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    folder = tmp_path / "locked"
    folder.mkdir()
    out = folder / "clip.transcript.json"
    out.write_text("previous\n")
    folder.chmod(0o555)
    try:
        result = runner.invoke(
            app, ["transcribe", str(clip), "--no-cross-check", "--out", str(out)]
        )
    finally:
        folder.chmod(0o755)

    assert result.exit_code == 2, result.output
    assert calls == [{"api_key": "key-from-the-environment"}]
    assert result.stderr == (
        f"scribe: cannot write transcript to {out}: "
        f"cannot add a file to {folder}: Permission denied\n"
    )
    assert out.read_text() == "previous\n"
    assert [path.name for path in folder.iterdir()] == [out.name]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_out_in_a_folder_that_takes_no_new_file_gets_the_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    folder = tmp_path / "locked"
    folder.mkdir()
    fifo = folder / "out.json"
    os.mkfifo(fifo)
    folder.chmod(0o555)
    # Without an open reader, the command's open of the FIFO for writing fails.
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        result = runner.invoke(
            app, ["transcribe", str(clip), "--no-cross-check", "--out", str(fifo)]
        )
        sent = os.read(reader, 1 << 16)
    finally:
        os.close(reader)
        folder.chmod(0o755)

    assert result.exit_code == 0, result.output
    assert Transcript.model_validate_json(sent).text.startswith("In the beginning")


def test_a_probe_whose_close_fails_is_removed_and_the_run_exits_two_before_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    folder = tmp_path / "out"
    folder.mkdir()
    out = folder / "clip.transcript.json"
    out.write_text("previous\n")
    real_close = os.close

    def close(descriptor: int) -> None:
        opened = os.fstat(descriptor)
        real_close(descriptor)
        added = (path.stat() for path in folder.iterdir() if path != out)
        if any((entry.st_dev, entry.st_ino) == (opened.st_dev, opened.st_ino) for entry in added):
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(os, "close", close)
    result = runner.invoke(app, ["transcribe", str(clip), "--no-cross-check", "--out", str(out)])

    assert result.exit_code == 2, result.output
    assert calls == [{"api_key": "key-from-the-environment"}]
    assert result.stderr == (
        f"scribe: cannot write transcript to {out}: "
        f"cannot add a file to {folder}: {os.strerror(errno.EIO)}\n"
    )
    assert out.read_text() == "previous\n"
    assert [path.name for path in folder.iterdir()] == [out.name]


def test_a_folder_whose_path_has_no_room_for_the_temporary_name_exits_two_before_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_client(monkeypatch)
    clip = _clip(tmp_path)
    limit = os.pathconf(tmp_path, "PC_PATH_MAX")
    # 18 bytes short of the limit: room for a short --out, none for a slash and
    # the 17-character name the whole write gives its temporary file.
    folder = tmp_path
    while (short := limit - 18 - len(os.fsencode(folder))) > 255:
        folder /= "d" * 149
    folder /= "d" * (short - 1)
    folder.mkdir(parents=True)
    try:
        out = folder / "a.json"
        out.write_text("previous\n")

        result = runner.invoke(
            app, ["transcribe", str(clip), "--no-cross-check", "--out", str(out)]
        )

        assert result.exit_code == 2, result.output
        assert calls == [{"api_key": "key-from-the-environment"}]
        assert result.stderr == (
            f"scribe: cannot write transcript to {out}: "
            f"cannot add a file to {folder}: {os.strerror(errno.ENAMETOOLONG)}\n"
        )
        assert out.read_text() == "previous\n"
        assert [path.name for path in folder.iterdir()] == [out.name]
    finally:
        # Outside a build sandbox this tree sits under a longer prefix, past PATH_MAX,
        # where the build cannot remove it. rmtree works down by folder descriptors.
        shutil.rmtree(tmp_path / folder.relative_to(tmp_path).parts[0])


def test_the_no_room_test_leaves_no_path_near_path_max_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_a_folder_whose_path_has_no_room_for_the_temporary_name_exits_two_before_the_upload(
        tmp_path, monkeypatch
    )

    # A build sandbox's leftovers are removed from outside it, under a longer prefix:
    # half of PATH_MAX leaves that prefix room.
    limit = os.pathconf(tmp_path, "PC_PATH_MAX")
    longest = max(len(os.fsencode(path)) for path in tmp_path.rglob("*"))
    assert longest < limit // 2
