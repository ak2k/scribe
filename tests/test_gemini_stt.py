from __future__ import annotations

import decimal
import hashlib
import json
import os
import re
import signal
import subprocess
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

import httpx
import pytest
import stamina
from structlog.testing import capture_logs
from typer.testing import CliRunner

from scribe import gemini_stt
from scribe.cli import app
from scribe.errors import ExternalServiceError, InputValidationError, SpendCapError
from scribe.gemini_stt import Chunk, retime
from scribe.schema import Engine, Source, Transcript, Word

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

KEY = "gemini-test-key-never-logged"
SOURCE = Source(kind="audio", ref="meeting.mp3")
# `_reply`'s usage (15,362 in, 5,000 out, 1,000 thinking) and one attempt's worst case,
# at $2 / $12 per 1M.
REPLY_USD = 15362 * 2e-6 + (5000 + 1000) * 12e-6
WORST_USD = 25_000 * 2e-6 + 32768 * 12e-6
cli = CliRunner()


@pytest.fixture(autouse=True)
def instant_retries() -> Iterator[None]:
    with stamina.set_testing(True, attempts=gemini_stt.RETRY_ATTEMPTS, cap=True):
        yield


def _anchor(*timed: tuple[str, float]) -> Transcript:
    return Transcript(
        source=SOURCE,
        engine=Engine(name="parakeet"),
        text=" ".join(text for text, _ in timed),
        words=[Word(text=text, start=start, end=start + 0.2) for text, start in timed],
    )


def _runner(
    duration: str = "100.0",
    *,
    calls: list[list[str]] | None = None,
    missing: str | None = None,
    failing: str | None = None,
    write: bool = True,
) -> Callable[..., subprocess.CompletedProcess[str]]:
    seen = [] if calls is None else calls

    def run(argv: list[str], **_settings: object) -> subprocess.CompletedProcess[str]:
        if argv[0] == missing:
            raise FileNotFoundError(2, "No such file or directory")
        seen.append(argv)
        if argv[0] == "ffmpeg" and write:
            Path(argv[-1]).write_bytes(b"mp3 bytes")
        return subprocess.CompletedProcess(
            argv, int(argv[0] == failing), stdout=f"{duration}\n", stderr="Invalid data"
        )

    return run


def _reply(
    text: str = "Hello, there.",
    *,
    finish: str = "STOP",
    body: str | None = None,
    usage: bool = True,
    output_tokens: int = 5000,
    prompt_tokens: int = 15362,
) -> httpx.Response:
    segments = {"segments": [{"start_seconds": 1.5, "speaker": "S1", "text": text}]}
    parts = [
        {"text": "thinking it over", "thought": True},
        {"text": json.dumps(segments) if body is None else body},
    ]
    payload: dict[str, object] = {
        "candidates": [{"content": {"parts": parts}, "finishReason": finish}],
        "modelVersion": gemini_stt.MODEL,
    }
    if usage:
        payload["usageMetadata"] = {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": output_tokens,
            "thoughtsTokenCount": 1000,
        }
    return httpx.Response(200, json=payload)


def _serve(*answers: httpx.Response | Exception) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    """Answer requests in order, repeating the last answer."""
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        answer = answers[min(len(seen), len(answers) - 1)]
        seen.append(request)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return httpx.MockTransport(handle), seen


def _transcribe(
    transport: httpx.MockTransport,
    *,
    max_usd: float = 3.0,
    run: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    anchor: Transcript | None = None,
) -> Transcript:
    return gemini_stt.transcribe(
        Path("meeting.mp3"),
        _anchor(("Hello", 1.0), ("there", 1.5)) if anchor is None else anchor,
        source=SOURCE,
        api_key=KEY,
        max_usd=max_usd,
        run=_runner() if run is None else run,
        transport=transport,
    )


def _cost_or_refusal(
    transport: httpx.MockTransport, max_usd: float, anchor: Transcript, duration: str
) -> object:
    try:
        transcript = _transcribe(transport, max_usd=max_usd, anchor=anchor, run=_runner(duration))
    except SpendCapError as exc:
        return str(exc)
    return transcript.engine.params["cost_usd"]


def _invoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: httpx.MockTransport,
    *args: str,
    run: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> tuple[int, str]:
    run = _runner() if run is None else run
    patched = partial(gemini_stt.transcribe, run=run, transport=transport)
    monkeypatch.setattr(gemini_stt, "transcribe", patched)
    (tmp_path / "meeting.mp3").write_bytes(b"audio")
    _anchor(("Hello,", 1.0), ("there.", 1.5)).dump(tmp_path / "anchor.json")
    argv = ["gemini", str(tmp_path / "meeting.mp3"), "--anchor", str(tmp_path / "anchor.json")]
    result = cli.invoke(app, [*argv, *args])
    return result.exit_code, result.output


def test_retime_takes_anchor_times_and_keeps_each_chunk_to_its_half_of_the_overlap() -> None:
    anchor = _anchor(
        ("One,", 1.0),
        ("two", 2.0),
        ("three.", 3.0),
        ("four", 596.0),
        ("five", 598.0),
        ("six", 599.0),
        ("seven", 600.0),
    ).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]
    replies = [["Uh, one two", "and three", "four five six"], ["Four five\u2014six seven eight"]]

    words = retime(chunks, replies, anchor)

    assert [(word.text, round(word.start, 9)) for word in words] == [
        ("uh", 0.7),
        ("one", 1.0),
        ("two", 2.0),
        ("and", 2.5),
        ("three", 3.0),
        ("four", 596.0),
        ("five", 598.0),
        ("six", 599.0),
        ("seven", 600.0),
        ("eight", 600.3),
    ]
    assert all(word.end == word.start and word.speaker is None for word in words)


def test_retime_puts_a_chunk_with_nothing_aligned_at_its_offset() -> None:
    words = retime([Chunk(0.0, 9.0)], [["Don\u2019t stop/go"]], [])

    assert [(word.text, word.start) for word in words] == [
        ("don't", 0.0),
        ("stop", 0.0),
        ("go", 0.0),
    ]


def test_retime_aligns_to_anchor_words_up_to_a_second_outside_the_chunk() -> None:
    anchor = _anchor(("alpha", 19.5), ("mid", 25.0), ("omega", 30.5)).words

    words = retime([Chunk(20.0, 10.0)], [["alpha mid omega"]], anchor)

    assert [(word.text, word.start) for word in words] == [
        ("alpha", 19.5),
        ("mid", 25.0),
        ("omega", 30.5),
    ]


def test_retime_lets_the_last_chunk_keep_a_tail_too_short_for_its_own_chunk() -> None:
    anchor = _anchor(("one", 1.0), ("late", 1192.6), ("word", 1192.8)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 598.0)]

    words = retime(chunks, [["One"], ["late word"]], anchor)

    assert [(word.text, word.start) for word in words] == [
        ("one", 1.0),
        ("late", 1192.6),
        ("word", 1192.8),
    ]


def test_retime_keeps_a_later_chunk_with_no_anchor_words_inside_its_own_span() -> None:
    anchor = _anchor(("one", 1.0)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 600.0)]

    words = retime(chunks, [["One"], ["late words here"]], anchor)

    assert [word.text for word in words] == ["one", "late", "words", "here"]
    assert all(597.5 <= word.start < 1195.0 for word in words[1:])


@pytest.mark.parametrize(
    ("duration", "planned"),
    [
        (0.0, []),
        (1190.0, [(0.0, 600.0), (595.0, 595.0)]),
        (1195.0, [(0.0, 600.0), (595.0, 600.0)]),
        (1195.5, [(0.0, 600.0), (595.0, 600.0), (1190.0, 5.5)]),
    ],
)
def test_a_tail_inside_the_previous_chunk_gets_no_chunk_of_its_own(
    duration: float, planned: list[tuple[float, float]]
) -> None:
    chunks = gemini_stt.plan_chunks(duration)

    assert [(chunk.offset, chunk.duration) for chunk in chunks] == planned


def test_a_short_tail_is_not_sent() -> None:
    transport, seen = _serve(_reply())

    _transcribe(transport, run=_runner("1193"))

    assert len(seen) == 2


def test_the_command_writes_retimed_words_and_the_key_stays_in_its_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, seen = _serve(_reply())
    calls: list[list[str]] = []
    monkeypatch.setenv("GEMINI_API_KEY", KEY)

    code, output = _invoke(tmp_path, monkeypatch, transport, run=_runner(calls=calls))

    assert code == 0, output
    written = tmp_path / "meeting.gemini.json"
    transcript = Transcript.load(written)
    assert [(word.text, word.start, word.end) for word in transcript.words] == [
        ("hello", 1.0, 1.0),
        ("there", 1.5, 1.5),
    ]
    assert transcript.text == "hello there"
    assert transcript.source.sha256 == hashlib.sha256(b"audio").hexdigest()
    assert transcript.engine.model == "gemini-3.1-pro-preview"
    assert transcript.engine.params == {
        "chunk_seconds": 600.0,
        "step_seconds": 595.0,
        "cost_usd": round(REPLY_USD, 4),
        "anchor_engine": "parakeet",
    }
    assert f"for ${round(REPLY_USD, 4)}" in output
    assert "gemini.preflight" in output
    assert str(seen[0].url) == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.1-pro-preview:generateContent"
    )
    assert seen[0].headers["x-goog-api-key"] == KEY
    assert KEY not in str(seen[0].url)
    assert KEY not in output
    assert KEY not in written.read_text(encoding="utf-8")
    sent = seen[0].content.decode()
    assert json.dumps(gemini_stt.PROMPT.format(dur=100.0)) in sent
    assert '"maxOutputTokens":32768' in sent
    audio = str((tmp_path / "meeting.mp3").absolute())
    assert calls[1][:-1] == [
        *["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", "0.000", "-t", "600.000"],
        *["-i", audio, "-ac", "1", "-ar", "16000", "-b:a", "64k"],
    ]
    assert not Path(calls[1][-1]).parent.exists()


@pytest.mark.parametrize(
    ("args", "run", "message"),
    [
        (["--max-usd", "0.01"], _runner(), "the expected cost of $0.02 plus room"),
        ([], _runner(missing="ffmpeg"), "cannot run ffmpeg: No such file or directory"),
        ([], _runner(missing="ffprobe"), "cannot run ffprobe: No such file or directory"),
        *(
            ([f"--max-usd={cap}"], _runner(), "--max-usd must be a finite amount above 0")
            for cap in ("nan", "inf", "0", "-1")
        ),
    ],
)
def test_a_run_refused_before_any_call_is_one_line_and_exit_two(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    run: Callable[..., subprocess.CompletedProcess[str]],
    message: str,
) -> None:
    transport, seen = _serve(_reply())
    monkeypatch.setenv("GEMINI_API_KEY", KEY)

    code, output = _invoke(tmp_path, monkeypatch, transport, *args, run=run)

    assert code == 2
    assert output.startswith(f"scribe: {message}")
    assert len(output.splitlines()) == 1
    assert seen == []
    assert not (tmp_path / "meeting.gemini.json").exists()


def test_the_command_logs_its_preflight_but_not_each_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, seen = _serve(_reply())
    monkeypatch.setenv("GEMINI_API_KEY", KEY)

    code, output = _invoke(tmp_path, monkeypatch, transport, run=_runner("1000"))

    assert code == 0, output
    assert len(seen) == 2
    assert output.count("gemini.preflight") == 1
    assert "gemini.chunk" not in output


def test_preflight_prices_the_chunks_after_running_only_ffprobe() -> None:
    calls: list[list[str]] = []

    planned = gemini_stt.preflight(Path("meeting.mp3"), 3.0, _runner("1195.5", calls=calls))

    assert planned.duration == 1195.5
    assert [(chunk.offset, chunk.duration) for chunk in planned.chunks] == [
        (0.0, 600.0),
        (595.0, 600.0),
        (1190.0, 5.5),
    ]
    assert planned.expected_usd == gemini_stt.expected_usd(planned.chunks)
    assert [argv[0] for argv in calls] == ["ffprobe"]


def test_preflight_refuses_a_cap_that_is_no_amount_before_running_anything() -> None:
    calls: list[list[str]] = []

    with pytest.raises(InputValidationError, match="finite amount above 0"):
        gemini_stt.preflight(Path("meeting.mp3"), float("nan"), _runner(calls=calls))

    assert calls == []


def test_a_missing_key_exits_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transport, seen = _serve(_reply())
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    code, output = _invoke(tmp_path, monkeypatch, transport)

    assert (code, output, seen) == (2, "scribe: GEMINI_API_KEY is not set\n", [])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_a_fifo_given_as_the_audio_exits_two_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, seen = _serve(_reply())
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setattr(
        gemini_stt, "transcribe", partial(gemini_stt.transcribe, run=_runner(), transport=transport)
    )
    _anchor(("Hello,", 1.0), ("there.", 1.5)).dump(tmp_path / "anchor.json")
    pipe = tmp_path / "meeting.mp3"
    os.mkfifo(pipe)

    def hung(_signum: int, _frame: object) -> None:
        raise AssertionError("the run hung on the FIFO")

    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(20)
    try:
        result = cli.invoke(app, ["gemini", str(pipe), "--anchor", str(tmp_path / "anchor.json")])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    assert result.exit_code == 2, result.output
    assert str(pipe) in result.output
    assert seen == []


def test_a_character_device_given_as_the_audio_exits_two_and_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, seen = _serve(_reply())
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setattr(
        gemini_stt, "transcribe", partial(gemini_stt.transcribe, run=_runner(), transport=transport)
    )
    _anchor(("Hello,", 1.0), ("there.", 1.5)).dump(tmp_path / "anchor.json")
    out = tmp_path / "out.json"

    # --out: the default destination beside /dev/null is unwritable, a second reason to exit 2.
    result = cli.invoke(
        app, ["gemini", "/dev/null", "--anchor", str(tmp_path / "anchor.json"), "--out", str(out)]
    )

    assert result.exit_code == 2, result.output
    assert result.output == "scribe: not an audio file: /dev/null\n"
    assert seen == []
    assert not out.exists()


def test_a_reply_off_its_schema_twice_exits_two_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, seen = _serve(_reply(body='{"segments": [{"text": "no time or speaker"}]}'))
    monkeypatch.setenv("GEMINI_API_KEY", KEY)

    code, output = _invoke(tmp_path, monkeypatch, transport)

    assert code == 2
    assert "reply to chunk 1 of 1 was unusable twice" in output
    assert "Field required (at segments.0.start_seconds)" in output
    assert len(seen) == 2
    assert not (tmp_path / "meeting.gemini.json").exists()


def test_a_transcript_that_cannot_be_written_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dump = Transcript.dump

    def refuse(self: Transcript, path: Path) -> None:
        if path.name.endswith(".gemini.json"):
            raise OSError("disk full")
        dump(self, path)

    monkeypatch.setattr(Transcript, "dump", refuse)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)

    code, output = _invoke(tmp_path, monkeypatch, _serve(_reply())[0])

    assert code == 2
    assert "cannot write transcript to" in output


def test_a_reply_cut_short_is_asked_once_more_and_charged_in_full() -> None:
    transport, seen = _serve(_reply(finish="MAX_TOKENS", usage=False), _reply())

    transcript = _transcribe(transport)

    assert len(seen) == 2
    assert transcript.text == "hello there"
    assert transcript.engine.params["cost_usd"] == round(WORST_USD + REPLY_USD, 4)


def test_a_reply_billed_0_09615_records_a_cost_of_0_0962() -> None:
    # 15,003 tokens in and 4,512 + 1,000 out are billed $0.09615 exactly.
    transport, _ = _serve(_reply(prompt_tokens=15003, output_tokens=4512))

    transcript = _transcribe(transport)

    assert transcript.engine.params["cost_usd"] == 0.0962


def test_a_cap_of_exactly_one_worst_case_affords_one_call() -> None:
    transport, seen = _serve(_reply())

    transcript = _transcribe(transport, max_usd=gemini_stt.WORST_CASE_USD)

    assert len(seen) == 1
    assert transcript.text == "hello there"


def test_a_cap_short_of_a_worst_case_by_under_a_micro_dollar_refuses_it() -> None:
    spend = gemini_stt.Spend(gemini_stt.WORST_CASE_USD - 4e-7)

    refused = False
    try:
        spend.reserve(gemini_stt.WORST_CASE_USD)
    except SpendCapError:
        refused = True

    assert refused


def test_a_cap_holds_under_a_callers_three_digit_decimal_precision() -> None:
    # Chunk 1 ($0.102724) and chunk 2's worst case come to $0.54594, past $0.5456.
    anchor = _anchor(("Hello", 1.0), ("there", 1.5), ("goodbye", 700.0))
    transport, seen = _serve(_reply("Hello, there."), _reply("goodbye"))

    with decimal.localcontext(prec=3):
        cost = _cost_or_refusal(transport, 0.5456, anchor, "1000.0")

    assert cost == (
        "the next Gemini call's worst case of $0.44 would pass the --max-usd cap of $0.55;"
        " $0.1027 spent"
    )
    assert len(seen) == 1


def test_a_429_is_retried() -> None:
    transport, seen = _serve(httpx.Response(429, text="slow down"), _reply())

    transcript = _transcribe(transport)

    assert len(seen) == 2
    assert transcript.text == "hello there"
    # An HTTP error is not billed, so only the reply is charged.
    assert transcript.engine.params["cost_usd"] == round(REPLY_USD, 4)


@pytest.mark.parametrize(
    ("answer", "sent", "spent", "message"),
    [
        (httpx.Response(400, text=f"bad key {KEY}"), 1, 0.0, "HTTP 400: bad key [redacted]"),
        (httpx.Response(200, text="not json"), 1, WORST_USD, "not a reply envelope"),
        (
            httpx.ConnectError("unreachable"),
            gemini_stt.RETRY_ATTEMPTS,
            gemini_stt.RETRY_ATTEMPTS * WORST_USD,
            "request failed",
        ),
    ],
)
def test_a_failed_request_is_an_error_naming_the_spend(
    answer: httpx.Response | Exception, sent: int, spent: float, message: str
) -> None:
    transport, seen = _serve(answer)

    with pytest.raises(ExternalServiceError, match=re.escape(message)) as raised:
        _transcribe(transport)

    assert len(seen) == sent
    assert f"${spent:.4f} spent" in str(raised.value)
    assert KEY not in str(raised.value)


@pytest.mark.parametrize(
    ("duration", "answers", "max_usd", "sent"),
    [
        # A first chunk dearer than expected leaves no room for the second's worst case.
        ("1000", [_reply(output_tokens=20000)], 0.6, 1),
        # A reply cut short without usage is charged in full before the re-ask.
        ("100", [_reply(finish="MAX_TOKENS", usage=False)], 0.6, 1),
        # A timeout may still be billed, so it is charged its worst case before the retry.
        ("100", [httpx.ReadTimeout("slow"), _reply()], 0.88, 1),
    ],
)
def test_an_attempt_whose_worst_case_passes_the_cap_is_not_sent(
    duration: str, answers: list[httpx.Response | Exception], max_usd: float, sent: int
) -> None:
    transport, seen = _serve(*answers)

    with pytest.raises(SpendCapError, match=re.escape("worst case of $0.44 would pass")):
        _transcribe(transport, max_usd=max_usd, run=_runner(duration))

    assert len(seen) == sent


@pytest.mark.parametrize(
    ("run", "message"),
    [
        (_runner("N/A"), "ffprobe reported no usable duration"),
        (_runner("inf"), "ffprobe reported no usable duration"),
        (_runner(failing="ffmpeg"), "ffmpeg exited 1: Invalid data"),
        (_runner(write=False), "cannot read a cut chunk"),
    ],
)
def test_a_tool_failure_is_an_error_and_leaves_no_chunks_behind(
    run: Callable[..., subprocess.CompletedProcess[str]], message: str
) -> None:
    calls: list[list[str]] = []
    transport, seen = _serve(_reply())

    def recorded(argv: list[str], **settings: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return run(argv, **settings)

    with pytest.raises(ExternalServiceError, match=message):
        _transcribe(transport, run=recorded)

    assert seen == []
    assert all(not Path(argv[-1]).parent.exists() for argv in calls if argv[0] == "ffmpeg")


@pytest.mark.parametrize(("duration", "max_usd"), [("18000", 3.0), ("12600", 2.0)])
def test_a_run_the_last_call_could_not_afford_is_refused_before_any_call(
    duration: str, max_usd: float
) -> None:
    # Expected cost under the cap, but not with room for the last call's worst case.
    calls: list[list[str]] = []
    transport, seen = _serve(_reply())

    with pytest.raises(SpendCapError, match="plus room for the last call's worst case"):
        _transcribe(transport, max_usd=max_usd, run=_runner(duration, calls=calls))

    assert seen == []
    assert [argv[0] for argv in calls] == ["ffprobe"]


def test_an_anchor_without_words_is_refused() -> None:
    transport, seen = _serve(_reply())

    with pytest.raises(InputValidationError, match="no words"):
        _transcribe(transport, anchor=_anchor())

    assert seen == []


def test_a_chunk_that_stops_early_with_stop_is_asked_once_more_for_its_tail() -> None:
    tail = [
        "alpha",
        "bravo",
        "charlie",
        "delta",
        "echo",
        "foxtrot",
        "golf",
        "hotel",
        "india",
        "juliet",
        "kilo",
        "lima",
    ]
    anchor = _anchor(
        ("Hello", 1.0), ("there", 1.5), *((word, 40.0 + 4.0 * i) for i, word in enumerate(tail))
    )
    transport, seen = _serve(_reply("Hello, there."), _reply(" ".join(tail)))
    calls: list[list[str]] = []

    transcript = _transcribe(transport, anchor=anchor, run=_runner(calls=calls))

    assert len(seen) == 2
    assert transcript.text == " ".join(["hello", "there", *tail])
    # The tail is cut from the first anchor word past the reply to the chunk's end.
    assert calls[-1][calls[-1].index("-ss") : calls[-1].index("-i")] == [
        *["-ss", "40.000", "-t", "60.000"]
    ]
    assert transcript.engine.params["cost_usd"] == round(2 * REPLY_USD, 4)


def test_a_tail_ask_whose_worst_case_passes_the_cap_is_skipped_not_an_error() -> None:
    words = [f"w{i}" for i in range(10)]
    anchor = _anchor(("Hello", 1.0), ("there", 1.5), *((w, 40.0 + i) for i, w in enumerate(words)))
    transport, seen = _serve(_reply("Hello, there."), _reply(" ".join(words)))

    transcript = _transcribe(transport, max_usd=gemini_stt.WORST_CASE_USD + 0.01, anchor=anchor)

    assert len(seen) == 1
    assert transcript.text == "hello there"
    assert transcript.engine.params["cost_usd"] == round(REPLY_USD, 4)


def test_a_tail_ask_that_would_leave_no_room_for_the_next_chunk_is_skipped() -> None:
    # 1000 s is two chunks; the cap covers them (preflight needs about $0.5351)
    # but not them and a tail ask's worst case as well.
    words = [f"w{i}" for i in range(10)]
    anchor = _anchor(
        ("Hello", 1.0), ("there", 1.5), *((w, 40.0 + i) for i, w in enumerate(words)),
        ("goodbye", 700.0),
    )  # fmt: skip
    transport, seen = _serve(_reply("Hello, there."), _reply("goodbye"))

    cost: object = None
    try:
        cost = _transcribe(
            transport, max_usd=0.5559, anchor=anchor, run=_runner("1000.0")
        ).engine.params["cost_usd"]
    except SpendCapError as exc:
        cost = str(exc)

    assert cost == round(2 * REPLY_USD, 4)
    assert len(seen) == 2


def test_a_tail_ask_leaves_the_last_chunk_room_for_its_worst_case_not_its_estimate() -> None:
    # $0.62 covers chunk 1, a tail ask's worst case and chunk 2's estimate, but not
    # chunk 2's worst case once the tail is charged.
    words = [f"w{i}" for i in range(10)]
    anchor = _anchor(
        ("Hello", 1.0), ("there", 1.5), *((w, 40.0 + i) for i, w in enumerate(words)),
        ("goodbye", 700.0),
    )  # fmt: skip
    transport, seen = _serve(_reply("Hello, there."), _reply("goodbye"))

    assert _cost_or_refusal(transport, 0.62, anchor, "1000.0") == round(2 * REPLY_USD, 4)
    assert len(seen) == 2


def test_a_tail_ask_leaves_the_chunks_before_the_last_room_for_their_estimate() -> None:
    # 3400 s is six chunks, which $1.00 covers without a tail ask. After chunk 1 it covers
    # a tail ask's worst case and the last chunk's, but not chunks 2 to 5 as well.
    words = [f"w{i}" for i in range(10)]
    anchor = _anchor(("Hello", 1.0), ("there", 1.5), *((w, 40.0 + i) for i, w in enumerate(words)))
    transport, seen = _serve(_reply("Hello, there."), _reply("more"))

    assert _cost_or_refusal(transport, 1.0, anchor, "3400.0") == round(6 * REPLY_USD, 4)
    assert len(seen) == 6


def test_a_tail_ask_charged_its_worst_case_at_an_exact_cap_leaves_the_next_chunk_room() -> None:
    # Chunk 1 ($0.060568) and two worst cases come to the $0.947 cap exactly. The tail
    # reply has no usage, so it is charged its worst case, and chunk 2's still fits.
    words = [f"w{i}" for i in range(10)]
    anchor = _anchor(
        ("Hello", 1.0), ("there", 1.5), *((w, 40.0 + i) for i, w in enumerate(words)),
        ("goodbye", 700.0),
    )  # fmt: skip
    transport, seen = _serve(
        _reply("Hello, there.", output_tokens=1487),
        _reply(" ".join(words), usage=False),
        _reply("goodbye"),
    )
    first = 15362 * 2e-6 + (1487 + 1000) * 12e-6

    cost = _cost_or_refusal(transport, 0.947, anchor, "1000.0")

    assert cost == round(first + WORST_USD + REPLY_USD, 4)
    assert len(seen) == 3


def test_a_tail_ask_whose_room_meets_the_cap_exactly_is_asked() -> None:
    # 2385 s is four 600 s chunks. Chunk 1 ($0.07972), a tail ask's worst case, chunks
    # 2 and 3 at their estimate ($0.091924 each) and chunk 4's worst case come to $1.15.
    words = [f"w{i}" for i in range(10)]
    anchor = _anchor(("Hello", 1.0), ("there", 1.5), *((w, 40.0 + i) for i, w in enumerate(words)))
    transport, seen = _serve(
        _reply("Hello, there.", output_tokens=3083),
        _reply(" ".join(words)),
        _reply("more", output_tokens=4100),
    )
    first = 15362 * 2e-6 + (3083 + 1000) * 12e-6
    estimate = 15362 * 2e-6 + (4100 + 1000) * 12e-6

    cost = _cost_or_refusal(transport, 1.15, anchor, "2385.0")

    assert cost == round(first + REPLY_USD + 3 * estimate, 4)
    assert len(seen) == 5


@pytest.mark.parametrize(
    ("unanswered", "charged"),
    [
        (httpx.ReadTimeout("slow"), WORST_USD),
        (_reply(finish="MAX_TOKENS", output_tokens=31768), 15362 * 2e-6 + 32768 * 12e-6),
    ],
    ids=["retried-after-a-timeout", "asked-again-after-a-cut-short-reply"],
)
def test_every_attempt_at_a_tail_leaves_the_next_chunk_room(
    unanswered: httpx.Response | Exception, charged: float
) -> None:
    # $1.00 covers chunk 1, one attempt at the tail and chunk 2's worst case, but not a
    # second attempt at the tail as well.
    words = [f"w{i}" for i in range(10)]
    anchor = _anchor(
        ("Hello", 1.0), ("there", 1.5), *((w, 40.0 + i) for i, w in enumerate(words)),
        ("goodbye", 700.0),
    )  # fmt: skip
    transport, seen = _serve(_reply("Hello, there."), unanswered, _reply("goodbye"))

    cost = _cost_or_refusal(transport, 1.0, anchor, "1000.0")

    assert cost == round(REPLY_USD + charged + REPLY_USD, 4)
    assert len(seen) == 3


def test_a_chunk_with_nine_anchor_words_past_its_reply_is_not_asked_again() -> None:
    words = [f"w{i}" for i in range(9)]
    anchor = _anchor(("Hello", 1.0), ("there", 1.5), *((w, 40.0 + i) for i, w in enumerate(words)))
    transport, seen = _serve(_reply("Hello, there."), _reply(" ".join(words)))

    transcript = _transcribe(transport, anchor=anchor)

    assert len(seen) == 1
    assert transcript.text == "hello there"


def test_an_anchor_whose_starts_decrease_is_refused_before_anything_runs() -> None:
    transport, seen = _serve(_reply("alpha mid zebra"))
    calls: list[list[str]] = []
    refusal = ""

    try:
        _transcribe(
            transport,
            run=_runner(calls=calls),
            anchor=_anchor(("zebra", 50.0), ("alpha", 1.0), ("mid", 25.0)),
        )
    except InputValidationError as exc:
        refusal = str(exc)

    assert calls == []
    assert seen == []
    assert "word 1 starts" in refusal


def test_a_chunk_whose_reply_has_no_words_is_not_asked_for_its_tail() -> None:
    words = [f"w{i}" for i in range(12)]
    anchor = _anchor(("Hello", 1.0), *((w, 40.0 + i) for i, w in enumerate(words)))
    transport, seen = _serve(_reply(""))

    transcript = _transcribe(transport, anchor=anchor)

    assert len(seen) == 1
    assert transcript.text == ""


def test_a_skipped_tail_ask_is_logged_as_a_warning() -> None:
    words = [f"w{i}" for i in range(10)]
    anchor = _anchor(("Hello", 1.0), ("there", 1.5), *((w, 40.0 + i) for i, w in enumerate(words)))
    transport, _ = _serve(_reply("Hello, there."), _reply(" ".join(words)))

    with capture_logs() as logs:
        _transcribe(transport, max_usd=gemini_stt.WORST_CASE_USD + 0.01, anchor=anchor)

    events = cast("list[dict[str, object]]", logs)
    assert [e["log_level"] for e in events if e["event"] == "gemini.tail_skipped"] == ["warning"]


def test_retime_keeps_both_copies_of_a_phrase_on_either_side_of_a_chunk_seam() -> None:
    anchor = _anchor(("ship", 594.2), ("it", 594.5), ("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["Ship it, ship it."], ["Ship it."]], anchor)

    assert [(word.text, word.start) for word in words] == [
        ("ship", 594.2),
        ("it", 594.5),
        ("ship", 599.0),
        ("it", 599.3),
    ]


@pytest.mark.parametrize(
    ("middle", "last"),
    [
        (["Ship it."], ["Ship it, ship it."]),
        (["And so we decided, um, ship it."], ["Decided, ship it, ship it now."]),
    ],
)
def test_retime_keeps_both_copies_of_a_phrase_at_a_middle_chunks_end_seam(
    middle: list[str], last: list[str]
) -> None:
    timed = [("and", 1189.0), ("so", 1189.3), ("we", 1189.6), ("decided", 1190.4)]
    copies = [("ship", 1191.0), ("it", 1191.3), ("ship", 1195.2), ("it", 1195.5)]
    anchor = _anchor(("one", 1.0), *timed, *copies, ("now", 1195.8)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 600.0), Chunk(1190.0, 20.0)]

    words = retime(chunks, [["One"], middle, last], anchor)

    assert [(word.text, word.start) for word in words if word.text in {"ship", "it"}] == copies


def test_retime_times_each_copy_of_a_phrase_said_three_times_across_a_chunk_seam_once() -> None:
    copies = [("ship", 594.2), ("it", 594.5), ("ship", 598.0), ("it", 598.3)]
    anchor = _anchor(*copies, ("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["Ship it, ship it, ship it."], ["Ship it, ship it."]], anchor)

    assert [(word.text, word.start) for word in words] == [*copies, ("ship", 599.0), ("it", 599.3)]


def test_retime_keeps_an_unanchored_word_before_a_seam_copy_of_a_phrase_once() -> None:
    anchor = _anchor(("ship", 594.2), ("it", 594.5), ("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["Ship it. Well, ship it."], ["Well, ship it."]], anchor)

    assert [(word.text, word.start) for word in words] == [
        ("ship", 594.2),
        ("it", 594.5),
        ("well", 596.75),
        ("ship", 599.0),
        ("it", 599.3),
    ]


def test_retime_keeps_a_seam_copy_of_a_phrase_that_recurs_at_the_next_seam() -> None:
    copies = [("ship", 594.2), ("it", 594.5), ("ship", 599.0), ("it", 599.3)]
    anchor = _anchor(*copies, ("ship", 1195.2), ("it", 1195.5)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 600.0), Chunk(1190.0, 20.0)]

    words = retime(chunks, [["Ship it, ship it."], ["Ship it."], ["Ship it."]], anchor)

    assert [(word.text, word.start) for word in words] == [
        *copies,
        ("ship", 1195.2),
        ("it", 1195.5),
    ]


SHIP_IT_TWICE = [("ship", 594.2), ("it", 594.5), ("ship", 599.0), ("it", 599.3)]


@pytest.mark.parametrize(
    ("replies", "said", "kept"),
    [
        pytest.param(
            [["Ship it, ship it."], ["Ship it."]],
            [*SHIP_IT_TWICE[:3], ("uh", 599.2), ("it", 599.4)],
            [*SHIP_IT_TWICE[:3], ("it", 599.4)],
            id="anchor-filler-inside-the-later-copy",
        ),
        pytest.param(
            [["Okay, ship it. Yes, please ship it."], ["Okay. Yes, ship it."]],
            [("okay", 596.0), ("ship", 596.2), ("it", 596.4), ("ship", 599.2), ("it", 599.4)],
            [
                ("okay", 596.0),
                ("ship", 596.2),
                ("it", 596.4),
                ("yes", 597.333),
                ("ship", 599.2),
                ("it", 599.4),
            ],
            id="word-between-a-kept-anchor-and-the-moved-copy",
        ),
        pytest.param(
            [["Ship it. Ship it now."], ["Ship it now."]],
            [("ship", 597.1), ("it", 597.4), ("ship", 599.4), ("it", 599.7)],
            [("ship", 597.1), ("it", 597.4), ("ship", 599.4), ("it", 599.7), ("now", 600.0)],
            id="word-after-the-moved-copy-said-by-both-chunks",
        ),
        pytest.param(
            [["Ship it, ship it."], ["Ship, thanks, it."]],
            SHIP_IT_TWICE,
            [*SHIP_IT_TWICE[:3], ("thanks", 599.15), ("it", 599.3)],
            id="reply-word-inside-the-moved-copy",
        ),
        pytest.param(
            [["Ship it, ship it."], ["Ship it, thanks."]],
            SHIP_IT_TWICE,
            [*SHIP_IT_TWICE, ("thanks", 599.6)],
            id="word-after-the-moved-copy-said-by-the-later-chunk",
        ),
    ],
)
def test_retime_keeps_each_word_around_a_phrase_said_twice_at_a_chunk_seam_once(
    replies: list[list[str]], said: list[tuple[str, float]], kept: list[tuple[str, float]]
) -> None:
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, replies, _anchor(*said).words)

    assert [(word.text, round(word.start, 3)) for word in words] == kept


def test_a_temporary_directory_that_cannot_be_made_exits_2_with_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, seen = _serve(_reply())
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setattr(gemini_stt.tempfile, "tempdir", str(tmp_path / "no-such-dir"))

    code, output = _invoke(tmp_path, monkeypatch, transport)

    assert code == 2, output
    assert output.startswith("scribe: cannot make a temporary directory: "), output
    assert len(output.splitlines()) == 1
    assert seen == []
    assert not (tmp_path / "meeting.gemini.json").exists()


def test_norm_tokens_keeps_a_point_or_colon_between_digits() -> None:
    assert gemini_stt.norm_tokens("About 2.5 million, at 3:30.") == [
        "about",
        "2.5",
        "million",
        "at",
        "3:30",
    ]


def test_retime_times_an_unanchored_word_in_the_overlap_once() -> None:
    anchor = _anchor(("x", 594.2), ("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["X. Well, ship it."], ["Well, ship it."]], anchor)

    assert [(word.text, round(word.start, 3)) for word in words] == [
        ("x", 594.2),
        ("well", 596.6),
        ("ship", 599.0),
        ("it", 599.3),
    ]


def test_retime_times_a_word_both_chunks_said_past_the_seam_by_the_earlier_chunk() -> None:
    anchor = _anchor(("x", 596.0), ("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["X. Well, ship it."], ["Well, ship it."]], anchor)

    assert [(word.text, round(word.start, 3)) for word in words] == [
        ("x", 596.0),
        ("well", 597.5),
        ("ship", 599.0),
        ("it", 599.3),
    ]


def test_retime_keeps_a_word_only_the_earlier_chunk_said_past_the_seam() -> None:
    # The later chunk never said "well", so the earlier chunk is the only one that can time it.
    anchor = _anchor(("x", 594.2), ("well", 598.5), ("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["X. Well, ship it."], ["Ship it."]], anchor)

    assert [(word.text, round(word.start, 3)) for word in words] == [
        ("x", 594.2),
        ("well", 598.5),
        ("ship", 599.0),
        ("it", 599.3),
    ]


def test_retime_does_not_double_a_word_the_later_chunk_also_said_past_the_seam() -> None:
    # Each chunk ties its "well" to a different anchor word past the seam, so they are no pair;
    # the later chunk said it before its cut, so only the later chunk times it.
    anchor = _anchor(("x", 594.4), ("well", 597.9), ("well", 598.2), ("ship", 599.4)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["X, well, ship."], ["Well, ship."]], anchor)

    assert [(word.text, round(word.start, 3)) for word in words] == [
        ("x", 594.4),
        ("well", 598.2),
        ("ship", 599.4),
    ]


@pytest.mark.parametrize(
    ("replies", "said", "kept"),
    [
        pytest.param(
            [["Please just wait here. Please wait."], ["Please wait here."]],
            [
                ("please", 595.2),
                ("just", 596.0),
                ("wait", 596.8),
                ("here", 598.1),
                ("please", 598.5),
                ("wait", 599.0),
            ],
            [
                ("please", 595.2),
                ("just", 596.0),
                ("wait", 596.8),
                ("please", 598.5),
                ("wait", 599.0),
                ("here", 599.3),
            ],
            id="unanchored-while-the-earlier-chunk-hears-is-not-doubled",
        ),
        pytest.param(
            [["X. Well, ship it."], ["Ship it. Well."]],
            [("x", 594.2), ("well", 598.5), ("ship", 599.0), ("it", 599.3), ("well", 599.8)],
            [("x", 594.2), ("well", 598.5), ("ship", 599.0), ("it", 599.3), ("well", 599.8)],
            id="tied-to-its-own-anchor-word-keeps-both",
        ),
        pytest.param(
            [["X. Well, ship it."], ["Ship it. Well."]],
            [("x", 594.2), ("well", 598.5), ("ship", 599.0), ("it", 599.8)],
            [("x", 594.2), ("well", 598.5), ("ship", 599.0), ("it", 599.8), ("well", 600.1)],
            id="unanchored-after-the-earlier-chunk-ends-keeps-both",
        ),
        pytest.param(
            [["Please follow up."], ["Follow up."]],
            [("please", 594.4), ("follow", 597.9), ("follow-up", 599.4)],
            [("please", 594.4), ("follow", 599.4), ("up", 599.4)],
            id="at-its-cut-tied-to-another-token-of-the-cut-anchor-word-is-not-doubled",
        ),
        pytest.param(
            [["X. Well, ship it. Well."], ["Ship it. Well."]],
            [("x", 594.2), ("well", 598.5), ("ship", 599.0), ("it", 599.3)],
            [("x", 594.2), ("well", 598.5), ("ship", 599.0), ("it", 599.3), ("well", 599.6)],
            id="also-said-after-the-earlier-chunk-cut-keeps-the-earlier-copy",
        ),
    ],
)
def test_retime_with_a_word_the_later_chunk_said_after_its_cut(
    replies: list[list[str]], said: list[tuple[str, float]], kept: list[tuple[str, float]]
) -> None:
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, replies, _anchor(*said).words)

    assert [(word.text, round(word.start, 3)) for word in words] == kept


def test_retime_keeps_a_repeated_word_only_the_earlier_chunk_said_past_the_seam() -> None:
    # The later chunk's one "well" is tied to the anchor word the earlier chunk's first "well" is.
    anchor = _anchor(("well", 595.3), ("done", 596.0), ("well", 598.5), ("ship", 599.4)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["Well done. Well, ship."], ["Well done. Ship."]], anchor)

    assert [(word.text, round(word.start, 3)) for word in words] == [
        ("well", 595.3),
        ("done", 596.0),
        ("well", 598.5),
        ("ship", 599.4),
    ]


def test_retime_keeps_a_word_said_again_after_the_cut_once() -> None:
    anchor = _anchor(("x", 594.2), ("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["X. Well, ship it. Well"], ["Well, ship it."]], anchor)

    assert [(word.text, round(word.start, 3)) for word in words] == [
        ("x", 594.2),
        ("well", 596.6),
        ("ship", 599.0),
        ("it", 599.3),
    ]


def test_retime_cuts_the_pair_at_the_first_anchor_both_chunks_matched() -> None:
    anchor = _anchor(("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["Ship, well, it."], ["Ship, well, also, it."]], anchor)

    assert [(word.text, round(word.start, 3)) for word in words] == [
        ("ship", 599.0),
        ("well", 599.1),
        ("also", 599.2),
        ("it", 599.3),
    ]


@pytest.mark.parametrize(
    ("chunks", "replies", "said", "kept"),
    [
        pytest.param(
            [Chunk(0.0, 600.0), Chunk(595.0, 20.0)],
            [["Well. X. Ship it."], ["Well, ship it."]],
            [("well", 10.0), ("x", 594.2), ("ship", 599.0), ("it", 599.3)],
            [("well", 10.0), ("x", 594.2), ("well", 598.7), ("ship", 599.0), ("it", 599.3)],
            id="earlier-chunk-said-it-long-before",
        ),
        pytest.param(
            [Chunk(0.0, 600.0), Chunk(595.0, 600.0), Chunk(1190.0, 20.0)],
            [["So, x."], ["So, x. Y. Ship it."], ["So, ship it."]],
            [("x", 596.0), ("y", 1189.2), ("ship", 1194.0), ("it", 1194.3)],
            [
                ("so", 595.7),
                ("x", 596.0),
                ("y", 1189.2),
                ("so", 1193.7),
                ("ship", 1194.0),
                ("it", 1194.3),
            ],
            id="middle-chunk-said-it-at-its-start",
        ),
    ],
)
def test_retime_keeps_a_seam_word_the_earlier_chunk_said_only_before_the_overlap(
    chunks: list[Chunk],
    replies: list[list[str]],
    said: list[tuple[str, float]],
    kept: list[tuple[str, float]],
) -> None:
    words = retime(chunks, replies, _anchor(*said).words)

    assert [(word.text, round(word.start, 3)) for word in words] == kept


def test_retime_keeps_a_seam_word_each_chunk_matched_to_another_anchor_word() -> None:
    said = [("well", 595.6), ("x", 596.0), ("well", 598.4), ("ship", 599.0), ("it", 599.3)]
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["Well. X. Ship it."], ["Well, ship it."]], _anchor(*said).words)

    assert [(word.text, round(word.start, 3)) for word in words] == said


@pytest.mark.parametrize(
    ("replies", "said", "kept"),
    [
        pytest.param(
            [["Ready. Please do ship it."], ["Please do ship it."]],
            [("ready", 592.8), ("ship", 599.0), ("it", 599.3)],
            [
                ("ready", 592.8),
                ("please", 595.0),
                ("do", 596.933),
                ("ship", 599.0),
                ("it", 599.3),
            ],
            id="earlier-chunk-interpolated-it-before-the-later-chunk",
        ),
        pytest.param(
            [["Ready. Well, bye."], ["Well, bye now."]],
            [("ready", 594.2), ("bye-bye", 599.0), ("now", 599.3)],
            [("ready", 594.2), ("well", 596.6), ("bye", 599.0), ("now", 599.3)],
            id="each-chunk-tied-another-part-of-a-hyphenated-anchor-word",
        ),
    ],
)
def test_retime_times_a_word_both_chunks_said_before_the_cut_once(
    replies: list[list[str]], said: list[tuple[str, float]], kept: list[tuple[str, float]]
) -> None:
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, replies, _anchor(*said).words)

    assert [(word.text, round(word.start, 3)) for word in words] == kept


def test_retime_keeps_a_seam_word_a_middle_chunk_timed_before_its_own_half() -> None:
    # The middle chunk interpolates its 'well' across a long unanchored stretch to before its
    # own first bound, so only the last chunk's copy can stand for it.
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 600.0), Chunk(1190.0, 20.0)]
    replies = [["Intro, begin."], ["Begin, well, " + "pad " * 300 + "ship."], ["Well, ship."]]
    said = [("intro", 4.0), ("begin", 595.1), ("ship", 1194.0)]

    words = retime(chunks, replies, _anchor(*said).words)

    assert [(word.text, round(word.start, 3)) for word in words if word.text != "pad"] == [
        ("intro", 4.0),
        ("begin", 595.1),
        ("well", 1193.7),
        ("ship", 1194.0),
    ]


@pytest.mark.parametrize(
    ("replies", "said", "kept"),
    [
        pytest.param(
            [["Well, well. X. Ship it."], ["Well, ship it."]],
            [("well", 595.6), ("x", 596.0), ("well", 598.4), ("ship", 599.0), ("it", 599.3)],
            [
                ("well", 595.3),
                ("well", 595.6),
                ("x", 596.0),
                ("well", 598.4),
                ("ship", 599.0),
                ("it", 599.3),
            ],
            id="earlier-copy-before-the-anchor-word-the-later-copy-is-tied-to",
        ),
        pytest.param(
            [["Ready, well, go, ship."], ["Go, well, ship."]],
            [("ready", 595.0), ("go", 597.0), ("ship", 599.0)],
            [("ready", 595.0), ("well", 596.0), ("go", 597.0), ("well", 598.0), ("ship", 599.0)],
            id="an-anchor-word-between-the-copies",
        ),
        pytest.param(
            [["Ready, well, x, ship."], ["Well, ship."]],
            [("ready", 590.0), ("x", 595.0), ("ship", 599.0)],
            [("ready", 590.0), ("well", 592.5), ("x", 595.0), ("well", 598.7), ("ship", 599.0)],
            id="earlier-copy-before-an-anchor-word-at-the-later-chunk-start",
        ),
        pytest.param(
            [["X, well."], ["X, x, well."]],
            [("x", 595.3), ("so", 596.3), ("well", 599.9)],
            [("x", 595.3), ("x", 597.6), ("well", 599.9)],
            id="later-copy-after-the-anchor-word-the-earlier-copy-is-tied-to",
        ),
    ],
)
def test_retime_keeps_both_seam_copies_anchor_words_set_apart(
    replies: list[list[str]], said: list[tuple[str, float]], kept: list[tuple[str, float]]
) -> None:
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, replies, _anchor(*said).words)

    assert [(word.text, round(word.start, 3)) for word in words] == kept


def test_retime_times_a_word_both_chunks_said_no_earlier_than_the_later_chunks_offset() -> None:
    # The later chunk heard "thanks", so it was said at or after that chunk's first second.
    anchor = _anchor(("topic", 575.0), ("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["Topic thanks ship it."], ["Thanks ship it."]], anchor)

    assert [(word.text, round(word.start, 3)) for word in words] == [
        ("topic", 575.0),
        ("thanks", 595.0),
        ("ship", 599.0),
        ("it", 599.3),
    ]


def test_retime_times_an_earlier_chunk_word_after_a_shared_one_no_earlier_than_the_offset() -> None:
    # "so" follows "thanks", which the later chunk heard, so "so" was said after its offset too.
    anchor = _anchor(("topic", 575.0), ("ship", 599.0), ("it", 599.3)).words
    chunks = [Chunk(0.0, 600.0), Chunk(595.0, 20.0)]

    words = retime(chunks, [["Topic thanks so ship it."], ["Thanks ship it."]], anchor)

    assert [(word.text, round(word.start, 3)) for word in words] == [
        ("topic", 575.0),
        ("thanks", 595.0),
        ("so", 595.0),
        ("ship", 599.0),
        ("it", 599.3),
    ]
