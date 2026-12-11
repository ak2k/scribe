"""`scribe recheck`: a vote per engine on each fill and unresolved span, written as JSON."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest
import stamina
from typer.testing import CliRunner

from scribe import recheck
from scribe.cli import app
from scribe.ear import LocalEars
from scribe.recheck import HeardWord, Recheck
from scribe.schema import Engine, Source, Transcript
from scribe.xai_stt import DEFAULT_MODEL, XaiStt

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from typer.testing import Result

runner = CliRunner()


@pytest.fixture(autouse=True)
def instant_retries() -> Iterator[None]:
    with stamina.set_testing(True, attempts=5, cap=True):
        yield


@pytest.fixture(autouse=True)
def refused_ears(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ears as a host they cannot run on has them, so no test spawns a recognizer."""
    monkeypatch.setattr("scribe.cli.LocalEars", lambda: LocalEars(host=lambda: ("Linux", "x86_64")))


class Calls:
    """What the fakes were asked to do."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.cuts: list[list[str]] = []


def _fakes(
    monkeypatch: pytest.MonkeyPatch, *, status: int = 200, ffmpeg: bool = True, failing: int = 0
) -> Calls:
    calls = Calls()

    def answer(request: httpx.Request) -> httpx.Response:
        request.read()
        calls.requests.append(request)
        if status != 200:
            return httpx.Response(status, text="no")
        # Unauthorized is not retried, so each of the first `failing` requests fails one span.
        if len(calls.requests) <= failing:
            return httpx.Response(401, text="no")
        words = [{"text": "one", "start": 1.0, "end": 1.5}]
        return httpx.Response(200, json={"text": "one", "duration": 9.0, "words": words})

    def cut(argv: list[str], **_settings: object) -> subprocess.CompletedProcess[str]:
        calls.cuts.append(argv)
        Path(argv[-1]).write_bytes(b"clip")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    located = "/usr/bin/ffmpeg" if ffmpeg else None
    monkeypatch.setattr("scribe.cli.XaiStt", partial(XaiStt, transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(
        "scribe.cli.recheck_spans",
        partial(recheck.recheck, run=cut, which=lambda _name: located),
    )
    monkeypatch.setenv("XAI_API_KEY", "key-from-the-environment")
    return calls


def _meeting(
    tmp_path: Path,
    *,
    fills: Sequence[tuple[float, float]] = ((10.0, 12.0),),
    unresolved: Sequence[tuple[float, float]] = ((60.0, 90.0),),
    model: str = DEFAULT_MODEL,
) -> tuple[Path, Path]:
    audio = tmp_path / "recording.mp3"
    audio.write_bytes(b"pretend this is audio")
    params: dict[str, float | bool | str] = {
        "fill_reference": "parakeet-cpp model.bin",
        "fill_ranges": json.dumps([list(span) for span in fills]),
        "fill_unresolved_ranges": json.dumps([list(span) for span in unresolved]),
        "language": "en",
        "format": True,
        "vad_threshold": 0.0,
    }
    transcript = Transcript(
        source=Source(
            kind="audio", ref=str(audio), sha256=hashlib.sha256(audio.read_bytes()).hexdigest()
        ),
        engine=Engine(name="xai-stt", model=model, params=params),
        duration=120.0,
        text="",
        words=[],
    )
    path = tmp_path / "meeting.transcript.json"
    transcript.dump(path)
    return path, audio


def _invoke(transcript: Path, audio: Path, out: Path) -> Result:
    argv = ["recheck", str(transcript), "--audio", str(audio), "--out", str(out)]
    return runner.invoke(app, argv)


def test_it_writes_one_vote_per_engine_per_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fakes(monkeypatch)
    transcript, audio = _meeting(tmp_path)
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == str(out)
    # Read back strictly: a field the file holds and the model does not name fails here.
    written = Recheck.model_validate_json(out.read_text(encoding="utf-8"))
    assert written.transcript_sha256 == hashlib.sha256(transcript.read_bytes()).hexdigest()
    assert written.source_sha256 == hashlib.sha256(audio.read_bytes()).hexdigest()
    assert written.model == DEFAULT_MODEL
    assert [span.kind for span in written.spans] == ["fill", "unresolved"]
    assert [span.proposed_by for span in written.spans] == ["parakeet-cpp model.bin"] * 2
    statuses = [[vote.status for vote in span.votes] for span in written.spans]
    assert statuses == [["heard", "not run", "not run"]] * 2
    assert written.spans[0].votes[0].words == [HeardWord(text="one", start=6.0, end=6.5)]
    assert len(calls.requests) == 2
    assert "2 spans" in result.stderr


def test_no_heard_xai_vote_exits_5_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fakes(monkeypatch, status=500)
    transcript, audio = _meeting(tmp_path)
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 5, result.output
    assert "500" in result.stderr
    assert not out.exists()


def test_no_heard_xai_vote_removes_an_earlier_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fakes(monkeypatch, status=500)
    transcript, audio = _meeting(tmp_path)
    out = tmp_path / "meeting.recheck.json"
    out.write_text("an earlier run's votes", encoding="utf-8")

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 5, result.output
    assert not out.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root unlinks in a read-only directory")
def test_an_earlier_out_that_cannot_be_removed_is_an_input_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fakes(monkeypatch, status=500)
    transcript, audio = _meeting(tmp_path)
    kept = tmp_path / "kept"
    kept.mkdir()
    out = kept / "meeting.recheck.json"
    out.write_text("an earlier run's votes", encoding="utf-8")
    kept.chmod(0o555)
    try:
        result = _invoke(transcript, audio, out)
    finally:
        kept.chmod(0o755)

    assert result.exit_code == 2, result.output
    assert f"cannot remove {out}" in result.stderr


def test_every_span_out_of_range_exits_5_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fakes(monkeypatch)
    transcript, audio = _meeting(tmp_path, fills=((130.0, 131.0),), unresolved=((150.0, 160.0),))
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 5, result.output
    assert "recording's end" in result.stderr
    assert calls.requests == []
    assert not out.exists()


def test_a_span_failure_beside_a_heard_vote_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fakes(monkeypatch, failing=1)
    transcript, audio = _meeting(tmp_path)
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 0, result.output
    written = Recheck.model_validate_json(out.read_text(encoding="utf-8"))
    assert [span.votes[0].status for span in written.spans] == ["failed", "heard"]
    assert "401" in (written.spans[0].votes[0].reason or "")


def test_a_lone_surrogate_in_a_reply_ends_in_a_documented_exit_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fakes(monkeypatch)
    # A lone surrogate is valid JSON on the way in and cannot be encoded as
    # UTF-8 on the way out, so it fails at the write rather than at the parse.
    body = rb'{"text": "a\ud800b", "duration": 9.0, "words": []}'

    def answer(request: httpx.Request) -> httpx.Response:
        request.read()
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    monkeypatch.setattr("scribe.cli.XaiStt", partial(XaiStt, transport=httpx.MockTransport(answer)))
    transcript, audio = _meeting(tmp_path)
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    # Refused as a bad reply (2) or recorded as a failed vote on every span (5): either
    # is a documented exit; a traceback is not.
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(
        result.exception
    )
    assert result.exit_code in {2, 5}, result.output
    assert result.stdout == ""
    assert not out.exists()


def test_a_reply_utf8_cannot_encode_exits_2_saying_it_cannot_write_the_out_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fakes(monkeypatch)
    body = rb'{"text": "a\ud800b", "duration": 9.0, "words": []}'

    def answer(request: httpx.Request) -> httpx.Response:
        request.read()
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    monkeypatch.setattr("scribe.cli.XaiStt", partial(XaiStt, transport=httpx.MockTransport(answer)))
    transcript, audio = _meeting(tmp_path)
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith(f"scribe: cannot write {out}: "), result.stderr
    assert result.stdout == ""
    assert not out.exists()


def test_no_spans_writes_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fakes(monkeypatch)
    transcript, audio = _meeting(tmp_path, fills=(), unresolved=())
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 0, result.output
    assert Recheck.model_validate_json(out.read_text(encoding="utf-8")).spans == []
    assert calls.requests == []
    assert calls.cuts == []


def test_refuses_bad_inputs_no_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fakes(monkeypatch)
    monkeypatch.delenv("XAI_API_KEY")
    transcript, audio = _meeting(tmp_path)
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 2
    assert "XAI_API_KEY" in result.stderr
    assert calls.requests == []
    assert not out.exists()


def test_refuses_bad_inputs_no_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fakes(monkeypatch, ffmpeg=False)
    transcript, audio = _meeting(tmp_path)
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 2
    assert "ffmpeg" in result.stderr
    assert calls.requests == []
    assert not out.exists()


@pytest.mark.parametrize("which", ["transcript", "audio"])
def test_refuses_bad_inputs_out_is_an_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    calls = _fakes(monkeypatch)
    transcript, audio = _meeting(tmp_path)
    before = (transcript.read_bytes(), audio.read_bytes())

    result = _invoke(transcript, audio, transcript if which == "transcript" else audio)

    assert result.exit_code == 2
    assert calls.requests == []
    assert (transcript.read_bytes(), audio.read_bytes()) == before


def test_refuses_a_transcript_of_another_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fakes(monkeypatch)
    transcript, audio = _meeting(tmp_path, model="some-other-model")
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, audio, out)

    assert result.exit_code == 2
    assert "some-other-model" in result.stderr
    assert calls.requests == []
    assert not out.exists()


def test_refuses_audio_that_is_not_the_transcripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fakes(monkeypatch)
    transcript, _ = _meeting(tmp_path)
    other = tmp_path / "other.mp3"
    other.write_bytes(b"some other audio")
    out = tmp_path / "meeting.recheck.json"

    result = _invoke(transcript, other, out)

    assert result.exit_code == 2
    assert "is not the audio" in result.stderr
    assert calls.requests == []
    assert not out.exists()
