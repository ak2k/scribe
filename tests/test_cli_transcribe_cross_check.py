"""`scribe transcribe` cross-checks xAI's words against Parakeet; no failure there fails the run."""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import tempfile
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import pytest
from typer.testing import CliRunner

from scribe import cli, gaps, parakeet
from scribe.cli import app
from scribe.errors import InputValidationError
from scribe.outputs import sibling
from scribe.parakeet import ParakeetMlx
from scribe.schema import Engine, Source, Transcript, Word

if TYPE_CHECKING:
    from collections.abc import Callable

    from typer.testing import Result

SAID = [("Hello", 0.0, 0.4), ("there.", 0.5, 0.9), ("Bye.", 8.0, 8.4)]
XAI_WORDS = [Word(text=text, start=start, end=end, speaker=0) for text, start, end in SAID]
# Parakeet also hears the three words in the hole xAI left.
HEARD = [(" we", 3.0, 3.3), (" lost", 4.0, 4.3), (" this", 5.0, 5.3)]
ANNOUNCED = (
    "scribe: cross-checking against Parakeet, run locally "
    "(about 45 s per audio hour; a first run downloads a ~1.2 GB model)"
)
runner = CliRunner()


@dataclass
class Calls:
    """What the swapped-in Parakeet and ffmpeg were asked to run."""

    parakeet: list[list[str]] = field(default_factory=list[list[str]])
    ffmpeg: list[list[str]] = field(default_factory=list[list[str]])


def _setup(
    monkeypatch: pytest.MonkeyPatch,
    *,
    host: tuple[str, str] = ("Darwin", "arm64"),
    parakeet_exit: int = 0,
    parakeet_hears: bool = True,
    ffmpeg: bool = True,
    ffmpeg_exit: int = 0,
    uploaded: Callable[[], None] = lambda: None,
) -> Calls:
    calls = Calls()
    words = [{"text": text, "start": start, "end": end, "speaker": 0} for text, start, end in SAID]
    payload: dict[str, object] = {"text": "Hello there. Bye.", "duration": 9.0, "words": words}

    class Xai:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def transcribe(self, _path: Path, **_options: object) -> dict[str, object]:
            uploaded()
            return payload

    def run_parakeet(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if "format=duration" in argv:
            calls.parakeet.append(argv)
            return subprocess.CompletedProcess(argv, 0, "9.0\n", "")
        calls.parakeet.append(argv)
        heard = [(f" {text}", start, end) for text, start, end in SAID[:2]] + HEARD
        heard.append((" Bye.", 8.0, 8.4))
        tokens = [
            {"text": text, "start": start, "end": end, "duration": end - start, "confidence": 0.9}
            for text, start, end in heard
        ]
        timing = {"start": 0.0, "end": 0.0, "duration": 0.0, "confidence": 0.9}
        sentences = [{"text": "", **timing, "tokens": tokens}] if parakeet_hears else []
        output = {"text": "", "sentences": sentences}
        workdir = Path(argv[argv.index("--output-dir") + 1])
        (workdir / "transcript.json").write_text(json.dumps(output), encoding="utf-8")
        return subprocess.CompletedProcess(argv, parakeet_exit, "Error loading model", "")

    # Loud throughout: xAI's 7.1 s hole sounds like speech.
    levels = "".join(
        f"frame:{i} pts:{i}\nlavfi.astats.Overall.RMS_level=-20.0\n" for i in range(180)
    )

    def run_ffmpeg(argv: list[str], **_settings: object) -> subprocess.CompletedProcess[str]:
        calls.ffmpeg.append(argv)
        return subprocess.CompletedProcess(argv, ffmpeg_exit, stdout=levels, stderr="bad audio")

    backend = ParakeetMlx(
        run=run_parakeet, which=lambda name: f"/opt/bin/{name}", host=lambda: host
    )
    monkeypatch.setattr("scribe.cli.XaiStt", Xai)
    monkeypatch.setattr("scribe.cli.parakeet_backend", lambda: backend)
    found = "/usr/bin/ffmpeg" if ffmpeg else None
    checked = partial(gaps.check_gaps, run=run_ffmpeg, which=lambda _name: found)
    monkeypatch.setattr("scribe.cli.check_gaps", checked)
    monkeypatch.setenv("XAI_API_KEY", "xai-key")
    return calls


def _transcribe(tmp_path: Path, *args: str) -> Result:
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"pretend this is audio")
    return runner.invoke(app, ["transcribe", str(clip), *args])


def _transcribe_to_fifo(tmp_path: Path, fifo: Path) -> tuple[Result, bytes]:
    """Run transcribe with --out a FIFO made at `fifo`; return the result and what was read."""
    os.mkfifo(fifo)
    # Without an open reader, the command's open of the FIFO for writing blocks.
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        result = _transcribe(tmp_path, "--out", str(fifo))
        return result, b"".join(iter(partial(os.read, reader, 65536), b""))
    finally:
        os.close(reader)


def test_the_cross_check_fills_the_hole_xai_left_with_parakeets_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _setup(monkeypatch)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    filled = Transcript.load(out)
    assert [(word.text, word.speaker) for word in filled.words] == [
        *(("Hello", 0), ("there.", 0), ("we", None), ("lost", None), ("this", None), ("Bye.", 0))
    ]
    assert filled.engine.params["fill_ranges"] == "[[3.0, 5.3]]"
    assert filled.engine.params["fill_counts"] == "[3]"
    reference = Transcript.load(tmp_path / "clip.parakeet.json")
    assert [word.text for word in reference.words] == [
        "Hello",
        "there.",
        "we",
        "lost",
        "this",
        "Bye.",
    ]
    assert result.stderr.splitlines()[1:] == [
        ANNOUNCED,
        "scribe: filled 00:00:03.0-00:00:05.3 (3 words from Parakeet, no speaker)",
        "scribe: cross-check: 1 span filled with 3 words from Parakeet, 0 unresolved",
    ]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        *("clip.parakeet.json", "clip.transcript.json", "clip.wav")
    ]
    assert (len(calls.parakeet), calls.ffmpeg) == (2, [])


def _linux_cpp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int = 9) -> list[str]:
    """Run the real chooser as on Linux, its parakeet-cli and ffmpeg faked; return what ran."""
    _setup(monkeypatch)
    model = tmp_path / "parakeet.bin"
    model.write_bytes(b"pretend this is a model")
    monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", str(model))
    monkeypatch.delenv("SCRIBE_PARAKEET_CLI", raising=False)
    monkeypatch.delenv("SCRIBE_PARAKEET_THREADS", raising=False)
    monkeypatch.delenv("SCRIBE_PARAKEET_PACE", raising=False)
    heard = [*SAID[:2], *((text.strip(), start, end) for text, start, end in HEARD), SAID[2]]
    tokens = [
        f"  [{i:2d}] id= 1 frame=  1 dur_idx= 1 dur_val= 1 p=0.9 plog=-0.1 "
        f't0={round(start * 100):4d} t1={round(end * 100):4d} word_start=true "▁{text}"'
        for i, (text, start, end) in enumerate(heard)
    ]
    report = "\n".join(["Segments (1):", 'Segment 0: [0 -> 900] ""', "Tokens [6]:", *tokens])
    ran: list[str] = []

    def run(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        ran.append(Path(argv[0]).name)
        if argv[0].endswith("ffmpeg"):
            # Sparse: the clip as 16 kHz mono 16-bit audio.
            with Path(argv[-1]).open("wb") as wav:
                wav.truncate(44 + seconds * 32000)
        return subprocess.CompletedProcess(argv, 0, "", report)

    def refuse() -> NoReturn:
        raise AssertionError("chose parakeet-mlx on Linux")

    backend = parakeet.ParakeetCpp(run=run, which=lambda name: f"/opt/bin/{name}")
    monkeypatch.setattr("scribe.parakeet.ParakeetCpp", lambda: backend)
    monkeypatch.setattr("scribe.parakeet.ParakeetMlx", refuse)
    chooser = partial(parakeet.parakeet_backend, host=lambda: LINUX)
    monkeypatch.setattr("scribe.cli.parakeet_backend", chooser)
    return ran


def test_a_linux_host_cross_checks_with_parakeet_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = _linux_cpp(tmp_path, monkeypatch)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    assert ran == ["ffmpeg", "parakeet-cli"]
    announced = next(line for line in result.stderr.splitlines() if "cross-checking" in line)
    assert "parakeet-cli, 6 to 28 min per audio hour" in announced
    assert "1.2 GB" not in announced
    filled = Transcript.load(tmp_path / "clip.transcript.json")
    assert [word.text for word in filled.words] == ["Hello", "there.", "we", "lost", "this", "Bye."]
    assert Transcript.load(tmp_path / "clip.parakeet.json").engine.name == "parakeet-cpp"


def _the_model(_tmp_path: Path, model: Path, _monkeypatch: pytest.MonkeyPatch) -> Path:
    return model


def _a_symlink_to_the_model(tmp_path: Path, model: Path, _monkeypatch: pytest.MonkeyPatch) -> Path:
    alias = tmp_path / "alias.json"
    alias.symlink_to(model)
    return alias


def _a_hard_link_to_the_model(
    tmp_path: Path, model: Path, _monkeypatch: pytest.MonkeyPatch
) -> Path:
    alias = tmp_path / "alias.json"
    os.link(model, alias)
    return alias


def _what_the_setting_links_to(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    alias = tmp_path / "alias.bin"
    alias.symlink_to(model)
    monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", str(alias))
    return model


@pytest.mark.parametrize(
    "out_at",
    [_the_model, _a_symlink_to_the_model, _a_hard_link_to_the_model, _what_the_setting_links_to],
)
def test_out_on_the_model_is_refused_at_the_first_plan_with_nothing_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    out_at: Callable[[Path, Path, pytest.MonkeyPatch], Path],
) -> None:
    ran = _linux_cpp(tmp_path, monkeypatch)
    model = tmp_path / "parakeet.bin"
    out = out_at(tmp_path, model, monkeypatch)
    before = sorted(path.name for path in tmp_path.iterdir())

    result = _transcribe(tmp_path, "--out", str(out))

    assert model.read_bytes() == b"pretend this is a model"
    assert result.exit_code == 2, result.output
    assert f"--out {out} is the Parakeet model" in result.stderr
    assert "transcribed" not in result.stderr
    assert ran == []
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted({*before, "clip.wav"})


def test_with_no_cross_check_the_model_is_not_an_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = _linux_cpp(tmp_path, monkeypatch)
    model = tmp_path / "parakeet.bin"

    result = _transcribe(tmp_path, "--out", str(model), "--no-cross-check")

    assert result.exit_code == 0, result.output
    assert Transcript.load(model).text == "Hello there. Bye."
    assert ran == []


def test_a_link_to_the_model_at_parakeets_transcript_path_is_not_written_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _linux_cpp(tmp_path, monkeypatch)
    model = tmp_path / "parakeet.bin"
    kept = tmp_path / "clip.parakeet.json"
    kept.symlink_to(model)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    assert model.read_bytes() == b"pretend this is a model"
    assert f"the Parakeet transcript {kept} is the Parakeet model" in result.stderr


def _a_link_that_loops(tmp_path: Path) -> Path:
    loop = tmp_path / "loop.bin"
    loop.symlink_to(loop)
    return loop


def _a_name_too_long(tmp_path: Path) -> Path:
    return tmp_path / ("x" * 300)


@pytest.mark.parametrize("named", [_a_link_that_loops, _a_name_too_long])
def test_a_model_setting_naming_no_file_still_falls_back_to_loudness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: Callable[[Path], Path]
) -> None:
    _linux_cpp(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBE_PARAKEET_MODEL", str(named(tmp_path)))

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    assert "which is not a file; checking the holes by loudness instead" in result.stderr


def test_audio_parakeet_cli_could_not_finish_in_time_is_checked_by_loudness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = _linux_cpp(tmp_path, monkeypatch, seconds=4 * 3600)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    assert ran == ["ffmpeg"]
    refused = [line for line in result.stderr.splitlines() if "would not finish within" in line]
    assert len(refused) == 1, result.stderr
    assert refused[0].endswith("checking the holes by loudness instead")
    assert result.stderr.splitlines()[-len(LOUDNESS) :] == LOUDNESS


def test_a_pace_set_for_a_faster_host_cross_checks_a_long_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = _linux_cpp(tmp_path, monkeypatch, seconds=4 * 3600)
    monkeypatch.setenv("SCRIBE_PARAKEET_PACE", "12")

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    assert ran.count("parakeet-cli") == 9
    announced = next(line for line in result.stderr.splitlines() if "cross-checking" in line)
    assert "parakeet-cli, up to 12 min per audio hour" in announced
    assert "would not finish" not in result.stderr


def test_a_pace_that_is_no_number_is_named_where_the_cross_check_gives_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = _linux_cpp(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBE_PARAKEET_PACE", "fast")

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    assert ran == []
    refused = [line for line in result.stderr.splitlines() if "SCRIBE_PARAKEET_PACE" in line]
    assert len(refused) == 1, result.stderr
    assert refused[0].endswith("checking the holes by loudness instead")


def test_no_cross_check_writes_xais_transcript_and_runs_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _setup(monkeypatch)

    result = _transcribe(tmp_path, "--no-cross-check")

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["clip.transcript.json", "clip.wav"]
    written = Transcript.load(out)
    assert (written.words, written.text) == (XAI_WORDS, "Hello there. Bye.")
    assert not [key for key in written.engine.params if key.startswith("fill_")]
    assert len(result.stderr.splitlines()) == 1
    assert calls == Calls()


def _sibling_is_a_directory(tmp_path: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "clip.parakeet.json").mkdir()


def _refuse_writing(ending: str) -> Callable[[Path, pytest.MonkeyPatch], None]:
    def arrange(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        dump = Transcript.dump

        def refuse(self: Transcript, path: Path) -> None:
            # A name the rewrite's temporary file starts with, or the sibling's ending.
            if path.name.startswith(ending) or path.name.endswith(ending):
                raise OSError("disk full")
            dump(self, path)

        monkeypatch.setattr(Transcript, "dump", refuse)

    return arrange


def _refuse_keeping(ending: str) -> Callable[[Path, pytest.MonkeyPatch], None]:
    def arrange(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        write = cli._write_artifact  # pyright: ignore[reportPrivateUsage]  # the writer under test

        def refuse(path: Path, text: str) -> None:
            if path.name.endswith(ending):
                raise OSError("disk full")
            write(path, text)

        monkeypatch.setattr("scribe.cli._write_artifact", refuse)

    return arrange


def _nothing(_tmp_path: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    return


def _no_temporary_directory(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_options: object) -> NoReturn:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", refuse)


def _not_of_this_audio(_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_transcript: Transcript, _audio: Path) -> NoReturn:
        raise InputValidationError(
            "no word falls within the audio's 0.1 s; the transcript is not of this audio"
        )

    monkeypatch.setattr("scribe.cli.check_gaps", refuse)


LINUX = ("Linux", "x86_64")
LOUDNESS = [
    "scribe: possible dropped speech 00:00:00.9-00:00:08.0; listen to that span",
    "scribe: cross-check by loudness: 1 hole flagged",
]


@pytest.mark.parametrize(
    ("setup", "arrange", "message", "inserted", "after"),
    [
        (_setup, _sibling_is_a_directory, "is a directory", 3, []),
        (_setup, _refuse_keeping(".parakeet.json"), "clip.parakeet.json: disk full", 3, []),
        (partial(_setup, host=LINUX), _nothing, "needs Apple silicon", 0, LOUDNESS),
        (partial(_setup, parakeet_exit=1), _nothing, "parakeet-mlx exited 1", 0, LOUDNESS),
        (partial(_setup, parakeet_hears=False), _nothing, "it heard no words", 0, LOUDNESS),
        (_setup, _no_temporary_directory, "No space left on device", 0, LOUDNESS),
        (partial(_setup, host=LINUX, ffmpeg=False), _nothing, "ffmpeg is not on PATH", 0, []),
        (partial(_setup, host=LINUX, ffmpeg_exit=1), _nothing, "ffmpeg exited 1", 0, []),
        (partial(_setup, host=LINUX), _not_of_this_audio, "not of this audio", 0, []),
        (_setup, _refuse_writing(".clip.transcript.json"), "keeps xAI's words", 0, []),
    ],
)
def test_a_cross_check_that_fails_is_one_line_and_keeps_xais_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setup: Callable[[pytest.MonkeyPatch], Calls],
    arrange: Callable[[Path, pytest.MonkeyPatch], None],
    message: str,
    inserted: int,
    after: list[str],
) -> None:
    setup(monkeypatch)
    arrange(tmp_path, monkeypatch)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    out = tmp_path / "clip.transcript.json"
    assert result.stdout == f"{out}\n"
    lines = result.stderr.splitlines()
    assert len([line for line in lines if message in line]) == 1, lines
    assert all(line.startswith("scribe: ") for line in lines[1:])
    assert lines[len(lines) - len(after) :] == after
    written = Transcript.load(out)
    assert [word for word in written.words if word.speaker is not None] == XAI_WORDS
    assert len(written.words) == len(XAI_WORDS) + inserted
    assert ("fill_spans" in written.engine.params) == bool(inserted)
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".")]


def test_the_rewrite_keeps_outs_mode_and_writes_through_a_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    (tmp_path / "kept").mkdir()
    target = tmp_path / "kept" / "clip.json"
    target.write_text("{}", encoding="utf-8")
    target.chmod(0o640)
    link = tmp_path / "clip.transcript.json"
    link.symlink_to(target)

    result = _transcribe(tmp_path)

    assert result.exit_code == 0, result.output
    assert link.is_symlink()
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert len(Transcript.load(target).words) == len(XAI_WORDS) + len(HEARD)


def test_an_input_where_parakeets_transcript_would_go_is_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(monkeypatch)
    terms = tmp_path / "clip.parakeet.json"
    terms.write_text("Acme\n", encoding="utf-8")

    result = _transcribe(tmp_path, "--keyterm-file", str(terms))

    assert result.exit_code == 0, result.output
    assert terms.read_text(encoding="utf-8") == "Acme\n"
    refused = [line for line in result.stderr.splitlines() if "is the --keyterm-file" in line]
    assert len(refused) == 1, result.stderr
    filled = Transcript.load(tmp_path / "clip.transcript.json")
    assert len(filled.words) == len(XAI_WORDS) + len(HEARD)


def test_the_help_says_what_the_cross_check_costs_and_how_to_turn_it_off() -> None:
    result = runner.invoke(app, ["transcribe", "--help"], terminal_width=200)

    assert result.exit_code == 0
    shown = " ".join(result.stdout.split())
    for needed in ["about 45 s per audio hour", "~1.2 GB model", "locally", "--no-cross-check"]:
        assert needed in shown, needed


def test_an_out_that_is_not_a_regular_file_is_not_cross_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _setup(monkeypatch)

    # The files beside --out are named in tmp_path, not beside the real device.
    def beside(path: Path, suffix: str) -> Path:
        return sibling(tmp_path / path.name, suffix)

    monkeypatch.setattr("scribe.cli.sibling", beside)
    (tmp_path / "null.disputes.md").write_text("an earlier run's list\n", encoding="utf-8")

    result = _transcribe(tmp_path, "--out", os.devnull)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{os.devnull}\n"
    assert calls == Calls()
    skipped = f"scribe: not cross-checking: {os.devnull} is not a regular file"
    assert skipped in result.stderr.splitlines(), result.stderr
    assert sorted(path.name for path in tmp_path.iterdir()) == ["clip.wav"]


def test_a_fifo_out_gets_the_transcript_and_stays_a_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _setup(monkeypatch)
    fifo = tmp_path / "out.json"

    result, sent = _transcribe_to_fifo(tmp_path, fifo)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{fifo}\n"
    assert calls == Calls()
    assert stat.S_ISFIFO(fifo.lstat().st_mode)
    assert Transcript.model_validate_json(sent).text == "Hello there. Bye."
    skipped = f"scribe: not cross-checking: {fifo} is not a regular file"
    assert skipped in result.stderr.splitlines(), result.stderr
    assert sorted(path.name for path in tmp_path.iterdir()) == ["clip.wav", "out.json"]


def test_an_out_that_cannot_be_looked_up_after_the_upload_still_prints_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fifo = tmp_path / "out.json"
    denied: set[Path] = set()
    calls = _setup(monkeypatch, uploaded=lambda: denied.add(fifo))
    look_up = Path.stat

    def deny(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self in denied:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return look_up(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", deny)

    result, sent = _transcribe_to_fifo(tmp_path, fifo)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{fifo}\n"
    assert calls == Calls()
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode)
    assert Transcript.model_validate_json(sent).text == "Hello there. Bye."
    denial = PermissionError(errno.EACCES, "Permission denied", str(fifo))
    skipped = [line for line in result.stderr.splitlines() if "not cross-checking" in line]
    assert skipped == [f"scribe: not cross-checking: cannot look up {fifo}: {denial}"]


def test_a_fifo_out_whose_reader_removes_it_once_written_is_not_cross_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _setup(monkeypatch)
    fifo = tmp_path / "out.json"
    written = cli._dump  # pyright: ignore[reportPrivateUsage]  # wraps the writer under test

    def dump_then_remove(transcript: Transcript, path: Path, held: int | None) -> None:
        written(transcript, path, held)
        # The reader holds its end open and removes the name it no longer needs.
        if path == fifo:
            path.unlink()

    monkeypatch.setattr(cli, "_dump", dump_then_remove)

    result, sent = _transcribe_to_fifo(tmp_path, fifo)

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{fifo}\n"
    assert calls == Calls()
    assert Transcript.model_validate_json(sent).text == "Hello there. Bye."
    skipped = f"scribe: not cross-checking: {fifo} is not a regular file"
    assert skipped in result.stderr.splitlines(), result.stderr
    assert sorted(path.name for path in tmp_path.iterdir()) == ["clip.wav"]


def test_a_fifo_put_at_out_once_the_run_looked_gets_the_transcript_and_is_not_cross_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _setup(monkeypatch)
    fifo = tmp_path / "out.json"
    written = cli._dump  # pyright: ignore[reportPrivateUsage]  # wraps the writer under test
    readers: list[int] = []

    def fifo_then_dump(transcript: Transcript, path: Path, held: int | None) -> None:
        # Another program puts a FIFO at the absent --out, with its reader open.
        os.mkfifo(path)
        readers.append(os.open(path, os.O_RDONLY | os.O_NONBLOCK))
        written(transcript, path, held)

    monkeypatch.setattr(cli, "_dump", fifo_then_dump)
    try:
        result = _transcribe(tmp_path, "--out", str(fifo))
        sent = b"".join(iter(partial(os.read, readers[0], 65536), b""))
    finally:
        for reader in readers:
            os.close(reader)

    assert result.exit_code == 0, result.output
    assert calls == Calls()
    assert stat.S_ISFIFO(fifo.lstat().st_mode)
    assert Transcript.model_validate_json(sent).text == "Hello there. Bye."
    skipped = f"scribe: not cross-checking: {fifo} is not a regular file"
    assert skipped in result.stderr.splitlines(), result.stderr


def test_the_out_writer_says_to_leave_a_fifo_put_at_out_during_its_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_out = cli._write_out  # pyright: ignore[reportPrivateUsage]  # the helper under test
    written = cli._dump  # pyright: ignore[reportPrivateUsage]  # wraps the writer it calls
    source, engine = Source(kind="audio", ref="clip.wav"), Engine(name="xai-stt")
    transcript = Transcript(source=source, engine=engine, text="Hello.")
    fifo = tmp_path / "out.json"
    readers: list[int] = []

    def fifo_then_dump(value: Transcript, path: Path, held: int | None) -> None:
        os.mkfifo(path)
        readers.append(os.open(path, os.O_RDONLY | os.O_NONBLOCK))
        written(value, path, held)

    monkeypatch.setattr(cli, "_dump", fifo_then_dump)
    try:
        kept = write_out(transcript, fifo, cross_check=True)
        sent = b"".join(iter(partial(os.read, readers[0], 65536), b""))
    finally:
        for reader in readers:
            os.close(reader)

    assert kept == f"{fifo} is not a regular file"
    assert Transcript.model_validate_json(sent) == transcript


def test_the_skip_line_names_the_fifo_out_as_it_is_spelled_on_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _setup(monkeypatch)
    folder = tmp_path / "two  spaces\nand a line break"
    folder.mkdir()
    fifo = folder / "out.json"

    result, _sent = _transcribe_to_fifo(tmp_path, fifo)

    assert result.exit_code == 0, result.output
    assert calls == Calls()
    shown = str(fifo).replace("\n", "\\n")
    skipped = f"scribe: not cross-checking: {shown} is not a regular file"
    assert skipped in result.stderr.splitlines(), result.stderr


def test_the_readme_says_only_a_run_without_vote_skips_the_cross_check_on_such_an_out() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    shown = " ".join(readme.split())
    assert shown.count("Without `--vote`, so does an `--out` that exists and is not a regular") == 1
