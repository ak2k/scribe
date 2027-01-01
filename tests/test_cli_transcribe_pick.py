"""`scribe transcribe` picks, where its filled words and Parakeet's disagree, which was said."""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, override

import pytest
from typer.testing import CliRunner

from scribe import cli, ensemble, gaps
from scribe.claude_cli import ClaudeCliBackend
from scribe.cli import app
from scribe.coverage import fill_holes
from scribe.errors import ExternalServiceError
from scribe.parakeet import ParakeetMlx
from scribe.pick import DEFAULT_PICK_MODEL, PICK_PROMPT_VERSION, system_prompt
from scribe.schema import Transcript, Word
from tests.pick_fakes import answering, choosing, numbered
from tests.speakers_fakes import FakeSpeakerBackend

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import FrameType

    from typer.testing import Result

Timed = tuple[str, float, float]

SAID: list[Timed] = [("Hello", 0.0, 0.4), ("there.", 0.5, 0.9), ("Bye.", 8.0, 8.4)]
# Parakeet hears "there." as "bear.", and three words in the hole xAI left.
HEARD: list[Timed] = [
    *(("Hello", 0.0, 0.4), ("bear.", 0.5, 0.9)),
    *(("we", 3.0, 3.3), ("lost", 4.0, 4.3), ("this", 5.0, 5.3), ("Bye.", 8.0, 8.4)),
]
FILLED = ["Hello", "there.", "we", "lost", "this", "Bye."]
FILL_LINES = [
    "scribe: cross-checking against Parakeet, run locally "
    "(about 45 s per audio hour; a first run downloads a ~1.2 GB model)",
    "scribe: filled 00:00:03.0-00:00:05.3 (3 words from Parakeet, no speaker)",
    "scribe: cross-check: 1 span filled with 3 words from Parakeet, 0 unresolved",
]
KEPT = "; --out keeps the filled words"
PICKED = (
    "scribe: picked the reference's reading at 1 of 1 disputed spots (0 unsure) "
    f"with {DEFAULT_PICK_MODEL}, prompt {PICK_PROMPT_VERSION}"
)
# The fill's span in band A, and the one spot in band D: its two readings differ by one word.
LISTED = "2 entries: A 1, B 0, C 0, D 1, E 0; 1 fill span, 0 unresolved"
LINUX = ("Linux", "x86_64")
runner = CliRunner()


def _setup(
    monkeypatch: pytest.MonkeyPatch,
    *,
    said: Sequence[Timed] = SAID,
    heard: Sequence[Timed] = HEARD,
    duration: float = 9.0,
    host: tuple[str, str] = ("Darwin", "arm64"),
) -> None:
    words = [{"text": text, "start": start, "end": end, "speaker": 0} for text, start, end in said]
    payload: dict[str, object] = {
        "text": " ".join(text for text, _, _ in said),
        "duration": duration,
        "words": words,
    }

    class Xai:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def transcribe(self, _path: Path, **_options: object) -> dict[str, object]:
            return payload

    def run_parakeet(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if "format=duration" in argv:
            return subprocess.CompletedProcess(argv, 0, "9.0\n", "")
        tokens = [
            {
                "text": f" {text}",
                "start": start,
                "end": end,
                "duration": end - start,
                "confidence": 0.9,
            }
            for text, start, end in heard
        ]
        timing = {"start": 0.0, "end": 0.0, "duration": 0.0, "confidence": 0.9}
        output = {"text": "", "sentences": [{"text": "", **timing, "tokens": tokens}]}
        workdir = Path(argv[argv.index("--output-dir") + 1])
        (workdir / "transcript.json").write_text(json.dumps(output), encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    backend = ParakeetMlx(
        run=run_parakeet, which=lambda name: f"/opt/bin/{name}", host=lambda: host
    )
    monkeypatch.setattr("scribe.cli.XaiStt", Xai)
    monkeypatch.setattr("scribe.cli.parakeet_backend", lambda: backend)
    monkeypatch.setenv("XAI_API_KEY", "xai-key")


def _patch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reply: Callable[[str], str] | None = None,
    fail_when: Callable[[str], bool] | None = None,
) -> list[FakeSpeakerBackend]:
    made: list[FakeSpeakerBackend] = []

    def factory(*, model: str, disable_tools: bool) -> FakeSpeakerBackend:
        assert disable_tools
        backend = FakeSpeakerBackend(
            model=model,
            reply=answering(choosing({"bear.", "x100", "x4000"})) if reply is None else reply,
            fail_when=fail_when,
        )
        made.append(backend)
        return backend

    monkeypatch.setattr("scribe.cli.ClaudeCliBackend", factory)
    return made


def _transcribe(tmp_path: Path, *args: str) -> Result:
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"pretend this is audio")
    return runner.invoke(app, ["transcribe", str(clip), *args])


def _texts(path: Path) -> list[str]:
    return [word.text for word in Transcript.load(path).words]


def _pick_params(path: Path) -> list[str]:
    return [key for key in Transcript.load(path).engine.params if key.startswith("pick_")]


def test_the_default_run_takes_parakeets_reading_where_the_model_picks_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    made = _patch(monkeypatch)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    picked = Transcript.load(out)
    assert [(word.text, word.speaker) for word in picked.words] == [
        *(("Hello", 0), ("bear.", 0), ("we", None), ("lost", None), ("this", None), ("Bye.", 0))
    ]
    params = picked.engine.params
    assert params["fill_ranges"] == "[[3.0, 5.3]]"
    assert params["fill_counts"] == "[3]"
    assert (params["pick_model"], params["pick_spots"], params["pick_to_reference"]) == (
        DEFAULT_PICK_MODEL,
        1,
        1,
    )
    assert params["pick_reference"] == "parakeet-mlx mlx-community/parakeet-tdt-0.6b-v3"
    assert result.stderr.splitlines()[1:] == [
        *FILL_LINES,
        PICKED,
        f"scribe: listed the disputes in {tmp_path / 'clip.disputes.md'}: {LISTED}",
    ]
    assert [system for system, _ in made[0].calls] == [system_prompt()]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        *("clip.disputes.md", "clip.parakeet.json", "clip.transcript.json", "clip.wav")
    ]


def _filled(tmp_path: Path) -> bytes:
    """The bytes the fill alone makes of xAI's words and the Parakeet transcript kept."""
    xai = tmp_path / "xai.json"
    assert _transcribe(tmp_path, "--no-cross-check", "--out", str(xai)).exit_code == 0
    filled, _ = fill_holes(Transcript.load(xai), Transcript.load(tmp_path / "clip.parakeet.json"))
    expected = tmp_path / "expected.json"
    filled.dump(expected)
    return expected.read_bytes()


def test_no_pick_builds_no_backend_and_writes_the_fill_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    made = _patch(monkeypatch)

    result = _transcribe(tmp_path, "--no-pick")

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    assert result.stderr.splitlines()[1:] == FILL_LINES
    assert out.read_bytes() == _filled(tmp_path)
    assert made == []


def _nowhere(_name: str) -> str | None:
    return None


class _NoClaude(FakeSpeakerBackend):
    """Fails to resolve as the real backend does with no claude on PATH."""

    @override
    def resolve(self) -> str:
        return ClaudeCliBackend(self.model, disable_tools=True, which=_nowhere).resolve()


def _no_claude(monkeypatch: pytest.MonkeyPatch) -> list[FakeSpeakerBackend]:
    made: list[FakeSpeakerBackend] = []

    def factory(*, model: str, disable_tools: bool) -> FakeSpeakerBackend:
        assert disable_tools
        made.append(_NoClaude(model=model))
        return made[-1]

    monkeypatch.setattr("scribe.cli.ClaudeCliBackend", factory)
    return made


def _every_chunk_fails(monkeypatch: pytest.MonkeyPatch) -> list[FakeSpeakerBackend]:
    return _patch(monkeypatch, fail_when=lambda _target: True)


def _rewrite_fails(monkeypatch: pytest.MonkeyPatch) -> list[FakeSpeakerBackend]:
    dump = Transcript.dump

    def refuse(self: Transcript, path: Path) -> None:
        if "pick_record" in self.engine.params:
            raise OSError("disk full")
        dump(self, path)

    monkeypatch.setattr(Transcript, "dump", refuse)
    return _patch(monkeypatch)


def _out_of_order(monkeypatch: pytest.MonkeyPatch) -> list[FakeSpeakerBackend]:
    _setup(monkeypatch, said=[SAID[1], SAID[0], SAID[2]])
    return _patch(monkeypatch)


@pytest.mark.parametrize(
    ("arrange", "message", "built", "called"),
    [
        (_no_claude, "not picking: claude is not on PATH", True, False),
        (_every_chunk_fails, "the pick failed on 1 of 1 chunks", True, True),
        (_rewrite_fails, "cannot write the picked transcript to ", True, True),
        (
            _out_of_order,
            "not picking: the filled transcript's word 1 starts before word 0",
            False,
            False,
        ),
    ],
    ids=["no-claude", "every-chunk-failed", "rewrite-fails", "out-of-order"],
)
def test_a_pick_that_fails_is_one_line_and_keeps_the_filled_words(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arrange: Callable[[pytest.MonkeyPatch], list[FakeSpeakerBackend]],
    message: str,
    built: bool,
    called: bool,
) -> None:
    _setup(monkeypatch)
    made = arrange(monkeypatch)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    lines = result.stderr.splitlines()
    assert lines[-1].startswith(f"scribe: {message}"), lines
    assert lines[-1].endswith(KEPT)
    assert not [line for line in lines[1:-1] if "pick" in line], lines
    assert (len(made), bool(made and made[0].calls)) == (int(built), called)
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".")]
    assert out.read_bytes() == _filled(tmp_path)


def test_some_chunks_failing_prints_both_lines_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def timed(words: list[Word]) -> list[Timed]:
        return [(word.text, word.start, word.end) for word in words]

    changed = {100: "x100", 4000: "x4000"}
    _setup(
        monkeypatch,
        said=timed(numbered(4500)),
        heard=timed(numbered(4500, changed)),
        duration=4500.0,
    )
    _patch(monkeypatch, fail_when=lambda target: "[#1 " in target)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    assert result.stderr.splitlines()[-3:-1] == [
        "scribe: picked the reference's reading at 1 of 2 disputed spots (0 unsure) "
        f"with {DEFAULT_PICK_MODEL}, prompt {PICK_PROMPT_VERSION}",
        "scribe: the pick failed on 1 of 2 chunks (0); their 1 spots keep the transcript's words",
    ]
    words = _texts(out)
    assert (words[100], words[4000]) == ("w100", "x4000")


def test_no_spot_builds_no_backend_and_prints_nothing_of_the_pick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch, heard=[SAID[0], SAID[1], *HEARD[2:]])
    made = _patch(monkeypatch)

    result = _transcribe(tmp_path, "--pick")

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    assert result.stderr.splitlines()[1:] == FILL_LINES
    assert _texts(out) == FILLED
    assert _pick_params(out) == []
    assert made == []


def _voted(_audio: Path, _source: object, destination: Path, *_args: object, **_kw: object) -> Path:
    return destination


def _refuse(*_args: object, **_kwargs: object) -> NoReturn:
    raise AssertionError("reached the pick")


@pytest.mark.parametrize("flag", ["--vote", "--no-cross-check"])
def test_no_pick_runs_with_vote_or_without_the_cross_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    _setup(monkeypatch)
    made = _patch(monkeypatch)
    monkeypatch.setattr(ensemble, "transcribe_voted", _voted)
    monkeypatch.setattr("scribe.cli.find_spots", _refuse)
    monkeypatch.setattr("scribe.cli.pick_readings", _refuse)

    result = _transcribe(tmp_path, flag, "--pick")

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{tmp_path / 'clip.transcript.json'}\n"
    assert made == []


def test_pick_model_and_context_reach_the_pick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    made = _patch(monkeypatch)

    result = _transcribe(
        tmp_path, "--pick-model", "sonnet", "--pick-context", " People at this meeting: Ann Lee "
    )

    assert result.exit_code == 0, result.output
    assert "with sonnet, prompt" in result.stderr
    assert [system for system, _ in made[0].calls] == [
        system_prompt("People at this meeting: Ann Lee")
    ]
    params = Transcript.load(tmp_path / "clip.transcript.json").engine.params
    assert (params["pick_model"], params["pick_context_chars"]) == ("sonnet", 31)


def _refuse_dump(monkeypatch: pytest.MonkeyPatch, refused: Callable[[str], bool]) -> None:
    dump = Transcript.dump

    def refuse(self: Transcript, path: Path) -> None:
        if refused(path.name):
            raise OSError("disk full")
        dump(self, path)

    monkeypatch.setattr(Transcript, "dump", refuse)


def _fill_write_fails(monkeypatch: pytest.MonkeyPatch) -> list[FakeSpeakerBackend]:
    # The fill rewrites --out through a temporary file beside it.
    _refuse_dump(monkeypatch, lambda name: name.startswith(".clip.transcript.json"))
    return _patch(monkeypatch)


def test_a_fill_that_cannot_be_written_is_not_picked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    made = _fill_write_fails(monkeypatch)

    result = _transcribe(tmp_path, "--pick")

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[-1].endswith("disk full; it keeps xAI's words")
    assert _texts(tmp_path / "clip.transcript.json") == [text for text, _, _ in SAID]
    assert made == []


def test_the_help_says_what_the_pick_sends_and_how_to_turn_it_off() -> None:
    result = runner.invoke(app, ["transcribe", "--help"], terminal_width=200)

    assert result.exit_code == 0
    shown = " ".join(result.stdout.split())
    for needed in ["not the audio, go to Anthropic", "--no-pick", "--pick-model", "--pick-context"]:
        assert needed in shown, needed


class _NoUpload:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def transcribe(self, *_args: object, **_options: object) -> NoReturn:
        raise AssertionError("uploaded")


@pytest.mark.parametrize("flag", ["--no-pick", "--vote", "--no-cross-check"])
def test_pick_context_with_no_pick_to_take_it_exits_two_before_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    _setup(monkeypatch)
    monkeypatch.setattr("scribe.cli.XaiStt", _NoUpload)
    monkeypatch.setattr(ensemble, "transcribe_voted", _NoUpload("").transcribe)

    result = _transcribe(tmp_path, flag, "--pick-context", "People at this meeting: Ann Lee")

    assert result.exit_code == 2, result.output
    assert result.stdout == ""
    assert result.stderr == (
        "scribe: --pick-context is background for the pick, which --no-pick, --vote "
        "and --no-cross-check each turn off\n"
    )
    assert [path.name for path in tmp_path.iterdir()] == ["clip.wav"]


def test_a_run_whose_pick_rewrote_out_lists_its_disputes_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    listed = tmp_path / "clip.disputes.md"
    assert result.stderr.splitlines()[-1] == f"scribe: listed the disputes in {listed}: {LISTED}"
    alone = tmp_path / "alone.md"
    written = runner.invoke(app, ["disputes", str(out), "--out", str(alone)])
    assert written.exit_code == 0, written.output
    assert listed.read_bytes() == alone.read_bytes()


def _voting(monkeypatch: pytest.MonkeyPatch) -> list[FakeSpeakerBackend]:
    monkeypatch.setattr(ensemble, "transcribe_voted", _voted)
    return _patch(monkeypatch)


def _no_parakeet(monkeypatch: pytest.MonkeyPatch) -> list[FakeSpeakerBackend]:
    _setup(monkeypatch, host=LINUX)
    # Loud throughout: the loudness check that stands in for Parakeet finds speech.
    levels = "".join(
        f"frame:{i} pts:{i}\nlavfi.astats.Overall.RMS_level=-20.0\n" for i in range(180)
    )

    def run_ffmpeg(argv: list[str], **_settings: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 0, stdout=levels, stderr="")

    checked = partial(gaps.check_gaps, run=run_ffmpeg, which=lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr("scribe.cli.check_gaps", checked)
    return _patch(monkeypatch)


def _no_spot(monkeypatch: pytest.MonkeyPatch) -> list[FakeSpeakerBackend]:
    _setup(monkeypatch, heard=[SAID[0], SAID[1], *HEARD[2:]])
    return _patch(monkeypatch)


@pytest.mark.parametrize(
    ("arrange", "flags"),
    [
        (_patch, ["--no-pick"]),
        (_patch, ["--no-cross-check"]),
        (_voting, ["--vote"]),
        (_no_parakeet, []),
        (_fill_write_fails, []),
        (_out_of_order, []),
        (_no_spot, []),
        (_no_claude, []),
        (_every_chunk_fails, []),
        (_rewrite_fails, []),
    ],
    ids=[
        *("no-pick", "no-cross-check", "vote", "no-parakeet", "fill-write-fails"),
        *("out-of-order", "no-spot", "no-claude", "every-chunk-failed", "rewrite-fails"),
    ],
)
def test_a_run_that_lists_nothing_removes_an_earlier_list_and_keeps_a_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arrange: Callable[[pytest.MonkeyPatch], list[FakeSpeakerBackend]],
    flags: list[str],
) -> None:
    _setup(monkeypatch)
    arrange(monkeypatch)
    out = tmp_path / "clip.transcript.json"
    listed = tmp_path / "clip.disputes.md"
    listed.write_text("an earlier run's list\n", encoding="utf-8")

    result = _transcribe(tmp_path, *flags)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    assert not listed.exists()
    assert str(listed) not in result.stderr
    kept = listed / "notes.txt"
    listed.mkdir()
    kept.write_text("not scribe's\n", encoding="utf-8")

    again = _transcribe(tmp_path, *flags)

    assert again.exit_code == 0, again.output
    assert again.stdout == f"{out}\n"
    assert kept.read_text(encoding="utf-8") == "not scribe's\n"
    assert str(listed) not in again.stderr


def test_a_link_an_earlier_run_left_goes_and_what_it_points_to_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    target = tmp_path / "elsewhere.md"
    target.write_text("an earlier run's list\n", encoding="utf-8")
    listed = tmp_path / "clip.disputes.md"
    listed.symlink_to(target)

    result = _transcribe(tmp_path, "--no-pick")

    assert result.exit_code == 0, result.output
    assert not listed.is_symlink()
    assert target.read_text(encoding="utf-8") == "an earlier run's list\n"


class _XaiDown:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def transcribe(self, *_args: object, **_options: object) -> NoReturn:
        raise ExternalServiceError("xAI is down")


def _xai_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scribe.cli.XaiStt", _XaiDown)


def _whole_write_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_text: str, _path: Path) -> NoReturn:
        raise OSError("disk full")

    monkeypatch.setattr(cli, "_write_whole", refuse)


def _out_write_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _whole_write_fails(monkeypatch)


def _vote_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*_args: object, **_kwargs: object) -> NoReturn:
        raise ExternalServiceError("Gemini is down")

    monkeypatch.setattr(ensemble, "transcribe_voted", down)


@pytest.mark.parametrize(
    ("arrange", "flags"),
    [(_xai_fails, []), (_out_write_fails, []), (_vote_fails, ["--vote"])],
    ids=["xai-fails", "out-write-fails", "vote-fails"],
)
def test_a_run_that_exits_two_leaves_an_earlier_list_as_it_was(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arrange: Callable[[pytest.MonkeyPatch], None],
    flags: list[str],
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    arrange(monkeypatch)
    listed = tmp_path / "clip.disputes.md"
    listed.write_text("an earlier run's list\n", encoding="utf-8")

    result = _transcribe(tmp_path, *flags)

    assert result.exit_code == 2, result.output
    assert listed.read_text(encoding="utf-8") == "an earlier run's list\n"


def test_a_run_that_exits_two_once_it_wrote_out_partway_leaves_out_and_the_list_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    _whole_write_fails(monkeypatch)
    listed = tmp_path / "clip.disputes.md"
    listed.write_text("an earlier run's list\n", encoding="utf-8")
    out = tmp_path / "clip.transcript.json"
    out.write_text("previous\n", encoding="utf-8")

    result = _transcribe(tmp_path)

    assert result.exit_code == 2, result.output
    assert result.stderr == f"scribe: cannot write transcript to {out}: disk full\n"
    assert out.read_text(encoding="utf-8") == "previous\n"
    assert listed.read_text(encoding="utf-8") == "an earlier run's list\n"


def _interrupted(*_args: object, **_kwargs: object) -> NoReturn:
    raise KeyboardInterrupt


def test_a_run_stopped_in_the_pick_leaves_no_earlier_list_beside_the_rewritten_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    monkeypatch.setattr("scribe.cli.pick_readings", _interrupted)
    listed = tmp_path / "clip.disputes.md"
    listed.write_text("an earlier run's list\n", encoding="utf-8")

    result = _transcribe(tmp_path)

    assert result.exit_code != 0, result.output
    assert _texts(tmp_path / "clip.transcript.json") == FILLED
    assert not listed.exists()


def _looping_sidecar(tmp_path: Path) -> Path:
    sidecar = tmp_path / "clip.parakeet.json"
    sidecar.symlink_to(sidecar)
    return tmp_path / "clip.transcript.json"


def _sidecar_name_too_long(tmp_path: Path) -> Path:
    # Short enough for --out and the fill's temporary file; too long once .parakeet.json is added.
    return tmp_path / f"{'x' * 238}.txt"


@pytest.mark.parametrize(
    "arrange", [_looping_sidecar, _sidecar_name_too_long], ids=["loop", "too-long"]
)
def test_a_parakeet_transcript_that_cannot_be_planned_is_not_kept_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arrange: Callable[[Path], Path]
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    out = arrange(tmp_path)

    result = _transcribe(tmp_path, "--out", str(out))

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    lines = result.stderr.splitlines()
    assert lines[1].startswith("scribe: not keeping Parakeet's transcript: "), lines
    assert _texts(out) == ["Hello", "bear.", "we", "lost", "this", "Bye."]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
def test_a_list_that_cannot_be_written_is_one_line_and_leaves_no_earlier_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    listed = tmp_path / "clip.disputes.md"
    listed.write_text("an earlier run's list\n", encoding="utf-8")
    listed.chmod(0o444)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    lines = result.stderr.splitlines()
    assert lines[1:-1] == [*FILL_LINES, PICKED]
    assert lines[-1].startswith(f"scribe: not listing the disputes: cannot write {listed}: "), lines
    assert not listed.exists()
    assert _texts(out) == ["Hello", "bear.", "we", "lost", "this", "Bye."]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
@pytest.mark.parametrize(
    ("flags", "failed"),
    [(["--no-pick"], ""), ([], "not listing the disputes: cannot write {path}: ")],
    ids=["no-pick", "write-fails"],
)
def test_a_list_that_cannot_be_removed_is_named_in_the_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], failed: str
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    listed = tmp_path / "clip.disputes.md"
    listed.write_text("an earlier run's list\n", encoding="utf-8")
    listed.chmod(0o444)
    unlink = Path.unlink

    def refuse(self: Path, missing_ok: bool = False) -> None:
        if self == listed:
            raise PermissionError(1, "Operation not permitted", str(self))
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)

    result = _transcribe(tmp_path, *flags)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{tmp_path / 'clip.transcript.json'}\n"
    lines = result.stderr.splitlines()
    assert [line for line in lines if str(listed) in line] == [lines[-1]], lines
    assert lines[-1].startswith(f"scribe: {failed.format(path=listed)}"), lines
    assert lines[-1].endswith(
        f"cannot remove the stale {listed}: [Errno 1] Operation not permitted: '{listed}'"
    )
    assert listed.read_text(encoding="utf-8") == "an earlier run's list\n"


def test_a_directory_at_the_lists_path_is_one_line_and_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    listed = tmp_path / "clip.disputes.md"
    kept = listed / "notes.txt"
    listed.mkdir()
    kept.write_text("not scribe's\n", encoding="utf-8")

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    assert result.stderr.splitlines()[1:] == [
        *FILL_LINES,
        PICKED,
        f"scribe: not listing the disputes: the disputes list {listed} is a directory",
    ]
    assert kept.read_text(encoding="utf-8") == "not scribe's\n"
    assert _texts(out) == ["Hello", "bear.", "we", "lost", "this", "Bye."]


@pytest.mark.parametrize(
    ("flags", "refused"),
    [([], "not listing the disputes: "), (["--no-pick"], "not removing {path}: ")],
    ids=["pick", "no-pick"],
)
def test_the_audio_at_the_lists_path_is_never_written_or_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], refused: str
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    audio = tmp_path / "clip.disputes.md"
    audio.write_bytes(b"pretend this is audio")
    out = tmp_path / "clip.transcript.json"

    result = runner.invoke(app, ["transcribe", str(audio), "--out", str(out), *flags])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    assert audio.read_bytes() == b"pretend this is audio"
    assert result.stderr.splitlines()[-1] == (
        f"scribe: {refused.format(path=audio)}the disputes list {audio} is the audio file"
    )


def _model_at(monkeypatch: pytest.MonkeyPatch, model: Path) -> None:
    model.write_bytes(b"pretend this is a model")

    def inputs(_self: ParakeetMlx) -> dict[str, Path]:
        return {"the Parakeet model": model}

    monkeypatch.setattr(ParakeetMlx, "inputs", inputs)


@pytest.mark.parametrize(
    ("arrange", "flags", "refused"),
    [
        (_patch, [], "not listing the disputes: "),
        (_patch, ["--no-pick"], "not removing {path}: "),
        (_voting, ["--vote"], "not removing {path}: "),
        (_voting, ["--vote", "--no-cross-check"], "not removing {path}: "),
    ],
    ids=["pick", "no-pick", "vote", "vote-no-cross-check"],
)
def test_the_model_at_the_lists_path_is_never_written_or_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arrange: Callable[[pytest.MonkeyPatch], list[FakeSpeakerBackend]],
    flags: list[str],
    refused: str,
) -> None:
    _setup(monkeypatch)
    arrange(monkeypatch)
    model = tmp_path / "clip.disputes.md"
    _model_at(monkeypatch, model)

    result = _transcribe(tmp_path, *flags)

    assert model.read_bytes() == b"pretend this is a model"
    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[-1] == (
        f"scribe: {refused.format(path=model)}the disputes list {model} is the Parakeet model"
    )


def test_a_link_to_the_model_at_the_lists_path_is_not_written_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    model = tmp_path / "parakeet.bin"
    _model_at(monkeypatch, model)
    listed = tmp_path / "clip.disputes.md"
    listed.symlink_to(model)

    result = _transcribe(tmp_path)

    assert model.read_bytes() == b"pretend this is a model"
    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[-1] == (
        f"scribe: not listing the disputes: the disputes list {listed} is the Parakeet model"
    )


def test_with_no_cross_check_a_file_at_the_lists_path_is_a_stale_list_even_if_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    model = tmp_path / "clip.disputes.md"
    _model_at(monkeypatch, model)

    result = _transcribe(tmp_path, "--no-cross-check")

    assert result.exit_code == 0, result.output
    assert not model.exists()


def test_a_link_to_out_at_the_lists_path_is_not_written_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    out = tmp_path / "clip.transcript.json"
    listed = tmp_path / "clip.disputes.md"
    listed.symlink_to(out)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[-1] == (
        f"scribe: not listing the disputes: the disputes list {listed} is --out"
    )
    assert _texts(out) == ["Hello", "bear.", "we", "lost", "this", "Bye."]


@pytest.mark.parametrize(
    ("flags", "refused"),
    [([], "not listing the disputes: "), (["--no-pick"], "not removing {path}: ")],
    ids=["pick", "no-pick"],
)
def test_the_keyterm_file_at_the_lists_path_is_never_written_or_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], refused: str
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    terms = tmp_path / "clip.disputes.md"
    terms.write_text("Ann Lee\n", encoding="utf-8")

    result = _transcribe(tmp_path, "--keyterm-file", str(terms), *flags)

    assert result.exit_code == 0, result.output
    assert terms.read_text(encoding="utf-8") == "Ann Lee\n"
    assert result.stderr.splitlines()[-1] == (
        f"scribe: {refused.format(path=terms)}the disputes list {terms} is the --keyterm-file"
    )


def test_a_link_to_parakeets_transcript_at_the_lists_path_is_not_written_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    kept = tmp_path / "clip.parakeet.json"
    listed = tmp_path / "clip.disputes.md"
    listed.symlink_to(kept)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[-1] == (
        f"scribe: not listing the disputes: the disputes list {listed} is the Parakeet transcript"
    )
    assert [word.text for word in Transcript.load(kept).words] == [text for text, _, _ in HEARD]


# A hang never returns, so the bound need only outlast an honest run. The longest measured
# is the unread FIFO's: about 14 s without coverage and 45 s under it, on 32 CPUs at load 100.
HANG_SECONDS = 300


def _within(seconds: int, run: Callable[[], Result]) -> Result:
    """Fail, rather than hang the suite, if `run` blocks for `seconds`."""

    def hung(_signum: int, _frame: FrameType | None) -> NoReturn:
        # Not an OSError, which the write would report as one line and carry on.
        raise AssertionError(f"the run hung for {seconds} s")

    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(seconds)
    try:
        return run()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_a_fifo_at_the_lists_path_is_one_line_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    listed = tmp_path / "clip.disputes.md"
    os.mkfifo(listed)

    result = _within(HANG_SECONDS, partial(_transcribe, tmp_path))

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{tmp_path / 'clip.transcript.json'}\n"
    lines = result.stderr.splitlines()
    assert lines[-1].startswith(f"scribe: not listing the disputes: cannot write {listed}: "), lines
    assert stat.S_ISFIFO(listed.lstat().st_mode)


def test_a_fifo_whose_reader_never_reads_is_one_line_not_a_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every third word heard otherwise: a list of some 80 kB, more than a pipe holds.
    changed = {index: f"x{index}" for index in range(2, 3000, 3)}
    _setup(
        monkeypatch,
        said=[(word.text, word.start, word.end) for word in numbered(3000)],
        heard=[(word.text, word.start, word.end) for word in numbered(3000, changed)],
        duration=3000.0,
    )
    _patch(monkeypatch)
    listed = tmp_path / "clip.disputes.md"
    os.mkfifo(listed)
    # Held open and never read: a writer can open the FIFO, then blocks once it is full.
    reader = os.open(listed, os.O_RDONLY | os.O_NONBLOCK)
    try:
        result = _within(HANG_SECONDS, partial(_transcribe, tmp_path))
    finally:
        os.close(reader)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{tmp_path / 'clip.transcript.json'}\n"
    assert result.stderr.splitlines()[-1] == (
        f"scribe: not listing the disputes: cannot write {listed}: not a regular file"
    )
    assert stat.S_ISFIFO(listed.lstat().st_mode)


@pytest.mark.parametrize(
    ("flags", "refused"),
    [([], "not listing the disputes: "), (["--no-pick"], "not removing {path}: ")],
    ids=["pick", "no-pick"],
)
def test_a_link_to_itself_at_the_lists_path_is_one_line_and_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], refused: str
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    listed = tmp_path / "clip.disputes.md"
    listed.symlink_to(listed)

    result = _transcribe(tmp_path, *flags)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{tmp_path / 'clip.transcript.json'}\n"
    lines = result.stderr.splitlines()
    assert lines[-1].startswith(f"scribe: {refused.format(path=listed)}"), lines
    assert listed.is_symlink()


def test_a_list_name_too_long_to_look_up_is_nothing_to_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    # Short enough to write, too long once .disputes.md is added.
    out = tmp_path / f"{'x' * 250}.txt"

    result = _transcribe(tmp_path, "--no-cross-check", "--out", str(out))

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    assert len(result.stderr.splitlines()) == 1, result.stderr


def test_a_list_path_that_cannot_be_looked_up_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    _patch(monkeypatch)
    listed = tmp_path / "clip.disputes.md"
    is_symlink = Path.is_symlink

    def refuse(self: Path) -> bool:
        if self == listed:
            raise PermissionError(13, "Permission denied", str(self))
        return is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", refuse)

    result = _transcribe(tmp_path, "--no-pick")

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{tmp_path / 'clip.transcript.json'}\n"
    assert result.stderr.splitlines()[-1] == (
        f"scribe: not removing {listed}: [Errno 13] Permission denied: '{listed}'"
    )


def test_the_help_says_where_the_disputes_list_goes() -> None:
    result = runner.invoke(app, ["transcribe", "--help"], terminal_width=200)

    assert result.exit_code == 0
    shown = " ".join(result.stdout.split())
    for needed in ["scribe disputes", "BASE.disputes.md"]:
        assert needed in shown, needed
