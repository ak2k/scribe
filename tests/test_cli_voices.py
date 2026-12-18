"""`scribe voices`: the voice library's commands, off unless SCRIBE_VOICES_DIR names its folder."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import signal
import stat
import sys
from collections.abc import MutableMapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, cast, override

import pytest

from scribe import cli
from scribe.cleanup import read_regular_bytes
from scribe.cli import app
from scribe.diarizer import MODEL, REVISION
from scribe.errors import InputValidationError
from scribe.schema import Engine, Source, Transcript, Word
from tests.diarizer_fakes import FFMPEG, FakeWorker, answer
from tests.voices_fakes import (
    TURN_WORDS,
    TURNS_EACH,
    axis,
    close,
    hearing,
    library,
    runner,
    scanned,
    speakers_of,
    stage,
    swap,
    voices_path,
)

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Callable, Iterator, Sequence
    from types import ModuleType

    from typer.testing import Result

    from scribe.voices import Calibration, VoiceEntry

_NOT_SET = (
    "SCRIBE_VOICES_DIR is not set; it names the voice library's folder, "
    "and `scribe voices` is off without it"
)


@pytest.fixture(autouse=True)
def no_token_for_the_fake_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hand the fake worker a made-up environment, never the caller's Hugging Face token."""

    def made_up(*_granted: str) -> dict[str, str]:
        return {"PATH": "/opt/nowhere/bin"}

    monkeypatch.setattr("scribe.diarizer.child_env", made_up)


def blend(*parts: tuple[int, float]) -> list[float]:
    """The unit voice made of weighted axes."""
    raw = [0.0] * len(axis(0))
    for index, weight in parts:
        raw[index] = weight
    norm = math.sqrt(sum(value * value for value in raw))
    return [value / norm for value in raw]


def entries(folder: Path) -> list[dict[str, object]]:
    """The library's entry files, parsed, in file-name order."""
    return [
        cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(folder.glob("*.voice.json"))
    ]


def _holds(found: object, vector: list[float]) -> bool:
    if isinstance(found, list):
        items = cast("list[object]", found)
        return close(items, vector) or any(_holds(item, vector) for item in items)
    if isinstance(found, dict):
        return any(_holds(item, vector) for item in cast("dict[str, object]", found).values())
    return False


def holds(path: Path, vector: list[float]) -> bool:
    """Whether the JSON file at `path` holds `vector` anywhere in it."""
    return _holds(cast("object", json.loads(path.read_text(encoding="utf-8"))), vector)


def _call_audio(folder: Path, name: str) -> Source:
    audio = folder / f"{name}.mp3"
    audio.write_bytes(f"pretend this is the audio of {name}".encode())
    digest = hashlib.sha256(audio.read_bytes()).hexdigest()
    return Source(kind="audio", ref=str(audio), sha256=digest)


def stage_call(
    folder: Path, name: str, far: int, *, turns_each: int = TURNS_EACH, me: str | None = None
) -> Path:
    """Merge a mic side and an app side of `far` speakers into NAME.json, then run turns.

    The mic and app speakers 0 to `far` - 1 take turns in that rotation, so the
    list `hearing` is given starts with the mic's voice. `me` is merge's --me when
    given. Returns NAME.turns.json.
    """
    folder.mkdir(parents=True, exist_ok=True)
    seats = far + 1
    count = seats * turns_each * TURN_WORDS
    sides: dict[str, list[Word]] = {"mic": [], "app": []}
    for index in range(count):
        seat = index // TURN_WORDS % seats
        speaker = None if seat == 0 else seat - 1
        word = Word(text=f"w{index}", start=index, end=index + 0.9, speaker=speaker)
        sides["mic" if seat == 0 else "app"].append(word)
    for role, words in sides.items():
        side = folder / f"{name} {role}.json"
        Transcript(
            source=_call_audio(folder, f"{name} {role}"),
            engine=Engine(name="xai-stt", params={"diarize": role == "app"}),
            duration=float(count),
            text=" ".join(word.text for word in words),
            words=words,
        ).dump(side)
    merged = folder / f"{name}.json"
    result = runner.invoke(
        app,
        [
            "merge",
            str(folder / f"{name} mic.json"),
            str(folder / f"{name} app.json"),
            "--out",
            str(merged),
            *([] if me is None else ["--me", me]),
        ],
    )
    assert result.exit_code == 0, result.output
    rendered = runner.invoke(
        app, ["turns", str(merged), "--no-llm-speakers", "--no-audio-speakers"]
    )
    assert rendered.exit_code == 0, rendered.output
    return merged.with_name(f"{merged.stem}.turns.json")


def mic_entry_name(folder: Path, kind: str) -> str:
    """The library file name of an entry of `kind` named Me, from `call mic.mp3` in `folder`."""
    sha = hashlib.sha256((folder / "call mic.mp3").read_bytes()).hexdigest()
    parts = ["self", sha] if kind == "self" else [kind, "me", sha]
    joined = "\0".join([*parts, f"{MODEL}@{REVISION}"])
    return f"me.{hashlib.sha256(joined.encode()).hexdigest()[:16]}.voice.json"


def _name(turns: Path, label: str, person: str) -> Result:
    return runner.invoke(app, ["voices", "name", str(turns), label, person])


def test_scan_of_a_merged_call_enrolls_the_mic_side_under_its_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    fake = hearing([axis(5), axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    made = entries(voices)
    assert [(entry["name"], entry["kind"], entry["segments"]) for entry in made] == [
        ("Me", "self", 16)
    ]
    assert close(made[0]["vector"], axis(5))
    assert len(fake.requests) == 2
    assert not holds(voices_path(turns), axis(5))


def test_a_merged_call_decodes_the_app_recording_then_the_mic_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    fake = hearing([axis(5), axis(0), axis(1)])
    run = fake.run
    decoded: list[str] = []

    def hashing(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # The fake hears a voice by interval alone, so only the decoded bytes tell the sides apart.
        if argv[0] == FFMPEG:
            read = Path(argv[argv.index("-i") + 1]).read_bytes()
            decoded.append(hashlib.sha256(read).hexdigest())
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", hashing)
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    sides = [calls / "call app.mp3", calls / "call mic.mp3"]
    assert decoded == [hashlib.sha256(side.read_bytes()).hexdigest() for side in sides]


def test_a_rescan_of_a_merged_call_writes_no_second_self_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    voices_path(turns).unlink()

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    names = [path.name for path in voices.glob("*.voice.json")]
    assert names == [mic_entry_name(tmp_path / "Calls", "self")]


def test_a_merged_call_with_a_thin_mic_side_writes_the_reason_and_no_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2, turns_each=3)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text(encoding="utf-8")))
    mic = cast("dict[str, object]", stored["mic"])
    assert (mic["label"], mic["segments"], mic["entry"], mic["reason"]) == ("Me", 3, None, "thin")
    assert entries(voices) == []


def test_name_refuses_a_person_that_is_the_name_of_a_self_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0

    result = _name(turns, "Speaker 1", "ME")

    assert result.exit_code == 2, result.output
    assert "self entry" in result.output


def test_a_mic_recording_that_changed_fails_the_transcript_and_writes_no_voices_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    (tmp_path / "Calls" / "call mic.mp3").write_bytes(b"another recording")
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert "is not the audio the transcript was made from" in result.output
    assert not voices_path(turns).exists()
    assert entries(voices) == []


def test_a_merged_call_relabeled_while_the_mic_embeds_writes_no_self_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    fake = hearing([axis(5), axis(0), axis(1)])
    run = fake.run

    def relabeling(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # The operator names Speaker 1 while the worker embeds.
        if argv[0] != FFMPEG:
            relabeled = turns.read_text("utf-8").replace('"Speaker 1"', '"Lee"')
            turns.write_text(relabeled, encoding="utf-8")
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", relabeling)
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: the transcript changed while the scan read it",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert len(fake.requests) == 2
    assert not voices_path(turns).exists()
    assert entries(voices) == []


def test_a_mic_run_of_a_call_merged_with_an_offset_stops_at_an_app_word_by_the_mic_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    folder = tmp_path / "Calls"
    folder.mkdir()
    mic_words = [
        Word(text="a", start=10.0, end=10.4),
        Word(text="x", start=10.45, end=10.5),
        Word(text="b", start=10.6, end=12.8),
    ]
    app_words = [Word(text="x", start=9.45, end=9.5, speaker=0)] + [
        Word(text=f"y{n}", start=20.0 + n, end=20.5 + n, speaker=0) for n in range(4)
    ]
    for role, words in (("mic", mic_words), ("app", app_words)):
        Transcript(
            source=_call_audio(folder, f"call {role}"),
            engine=Engine(name="xai-stt", params={"diarize": role == "app"}),
            duration=30.0,
            text=" ".join(word.text for word in words),
            words=words,
        ).dump(folder / f"call {role}.json")
    merged = folder / "call.json"
    done = runner.invoke(
        app,
        [
            "merge",
            str(folder / "call mic.json"),
            str(folder / "call app.json"),
            "--out",
            str(merged),
            "--offset",
            "1",
        ],
    )
    assert done.exit_code == 0, done.output
    rendered = runner.invoke(
        app, ["turns", str(merged), "--no-llm-speakers", "--no-audio-speakers"]
    )
    assert rendered.exit_code == 0, rendered.output
    turns = merged.with_name("call.turns.json")
    fake = hearing([axis(5), axis(0)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    request = cast("dict[str, object]", json.loads(fake.requests[-1]))
    assert request["intervals"] == [[10.6, 12.8]]


def test_a_merge_offset_too_large_for_a_float_enrolls_the_mic_side_as_with_no_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    held = Transcript.load(turns)
    params = {**held.engine.params, "merge_offset_s": 10**400}
    engine = held.engine.model_copy(update={"params": params})
    held.model_copy(update={"engine": engine}).dump(turns)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert [(entry["name"], entry["kind"], entry["segments"]) for entry in entries(voices)] == [
        ("Me", "self", 16)
    ]


def test_a_single_file_transcript_still_makes_one_worker_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "one", 2)
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert len(fake.requests) == 1
    assert entries(voices) == []


def test_list_prints_a_self_name_with_its_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0

    result = runner.invoke(app, ["voices", "list"])

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "Me (self): 1 entry, 46.4 s of speech; 1 held: uncalibrated"
    ]


def test_list_prints_a_self_entry_held_while_seeding_after_calibrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    calibrated = runner.invoke(app, ["voices", "calibrate", str(calls)])
    assert calibrated.exit_code == 0, calibrated.output

    result = runner.invoke(app, ["voices", "list"])

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "Me (self): 1 entry, 46.4 s of speech; 1 held: seeding: 1 of 3"
    ]


def test_list_never_leaves_out_an_entry_of_a_kind_it_does_not_print(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The base has no scribe.voices: imported at the top, it stops this file collecting there.
    from scribe.voices import read_entries  # noqa: PLC0415  # see above

    library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0

    def with_a_guest(folder: Path, warn: Callable[[str], None]) -> list[tuple[str, VoiceEntry]]:
        held = read_entries(folder, warn)
        # No file parses into a kind outside EntryKind, so the copy skips validation.
        guest = held[0][1].model_copy(update={"kind": "guest", "name": "Pat"})
        return [*held, ("pat.0123456789abcdef.voice.json", guest)]

    monkeypatch.setattr("scribe.cli.read_entries", with_a_guest)

    result = runner.invoke(app, ["voices", "list"])

    assert "Pat" in result.stdout or "'guest'" in str(result.exception), result.output


@pytest.mark.parametrize("me", ["", "  "])
def test_an_empty_mic_label_runs_no_mic_worker_and_enrolls_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, me: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2, me=me)
    fake = hearing([axis(5), axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert len(fake.requests) == 1
    assert entries(voices) == []


def test_a_mic_label_with_a_comma_enrolls_a_self_entry_that_forget_of_that_label_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2, me="Smith, Ann")
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    made = [(entry["name"], entry["kind"]) for entry in entries(voices)]

    result = runner.invoke(app, ["voices", "forget", "Smith, Ann", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert (made, entries(voices)) == ([("Smith, Ann", "self")], [])


def test_a_padded_mic_label_enrolls_a_self_entry_that_forget_of_that_label_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2, me=" Ann ")
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0

    result = runner.invoke(app, ["voices", "forget", " Ann ", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert entries(voices) == []


def test_a_rescan_after_the_self_entry_file_is_renamed_writes_no_second_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    (made,) = voices.glob("*.voice.json")
    renamed = made.rename(voices / f"operator{made.name.removeprefix('me')}")
    voices_path(turns).unlink()

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert [path.name for path in voices.glob("*.voice.json")] == [renamed.name]
    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text(encoding="utf-8")))
    assert cast("dict[str, object]", stored["mic"])["entry"] == renamed.name


def test_a_damaged_copy_sorting_first_hides_no_self_entry_from_a_rescan_or_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    (made,) = voices.glob("*.voice.json")
    kept = made.rename(voices / f"operator{made.name.removeprefix('me')}")
    damaged = {**cast("dict[str, object]", json.loads(kept.read_text("utf-8"))), "vector": [1.0]}
    copy = voices / f"aaa{made.name.removeprefix('me')}"
    copy.write_text(json.dumps(damaged), encoding="utf-8")
    voices_path(turns).unlink()

    result = runner.invoke(app, ["voices", "scan", str(turns)])
    listed = runner.invoke(app, ["voices", "list"])

    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    assert sorted(path.name for path in voices.glob("*.voice.json")) == [copy.name, kept.name]
    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text(encoding="utf-8")))
    assert cast("dict[str, object]", stored["mic"])["entry"] == kept.name
    assert listed.stdout.splitlines() == [
        "Me (self): 1 entry, 46.4 s of speech; 1 held: uncalibrated"
    ]


@pytest.mark.parametrize("me", ["Alex", "Me."])
def test_a_rescan_under_another_mic_label_of_an_enrolled_recording_fails_and_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, me: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    scanned_text = voices_path(turns).read_text(encoding="utf-8")
    # Merged again from the same sides; "Me." has the slug of "Me", "Alex" does not.
    assert stage_call(calls, "call", 2, me=me) == turns

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    kept = mic_entry_name(calls, "self")
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: the mic recording is enrolled as Me in {kept}, "
        f"not as {me}; nothing was changed",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert [path.name for path in voices.glob("*.voice.json")] == [kept]
    assert voices_path(turns).read_text(encoding="utf-8") == scanned_text


def test_a_mic_source_replaced_while_the_mic_embeds_fails_the_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    fake = hearing([axis(5), axis(0), axis(1)])
    run = fake.run

    def replacing(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # The second worker run is the mic's: the turns stay, the mic's recording does not.
        if argv[0] != FFMPEG and len(fake.requests) == 1:
            data = cast("dict[str, object]", json.loads(turns.read_text(encoding="utf-8")))
            for track in cast("list[dict[str, object]]", data["tracks"]):
                if track["role"] == "mic":
                    cast("dict[str, object]", track["source"])["sha256"] = "0" * 64
            turns.write_text(json.dumps(data), encoding="utf-8")
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", replacing)
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: the transcript changed while the scan read it",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert len(fake.requests) == 2
    assert not voices_path(turns).exists()
    assert entries(voices) == []


def test_list_prints_a_self_entry_beside_a_named_entry_of_its_name_and_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    # A named entry of Me from the same recording, as `name` makes from a scan of the mic alone.
    made = (voices / mic_entry_name(calls, "self")).read_text(encoding="utf-8")
    named = json.dumps({**cast("dict[str, object]", json.loads(made)), "kind": "named"})
    (voices / mic_entry_name(calls, "named")).write_text(named, encoding="utf-8")

    result = runner.invoke(app, ["voices", "list"])

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "Me: 1 entry, 46.4 s of speech",
        "Me (self): 1 entry, 46.4 s of speech; 1 held: uncalibrated",
    ]


def test_show_counts_a_recording_once_for_a_name_with_a_named_and_a_self_entry_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    made = (voices / mic_entry_name(calls, "self")).read_text(encoding="utf-8")
    named = {**cast("dict[str, object]", json.loads(made)), "kind": "named"}
    named["vector"] = blend((5, 1.0), (6, 1.0))
    (voices / mic_entry_name(calls, "named")).write_text(json.dumps(named), encoding="utf-8")
    other = scanned(calls, "other", [axis(5), axis(1)], monkeypatch)

    result = runner.invoke(app, ["voices", "show", str(other)])

    assert result.exit_code == 0, result.output
    (line,) = [each for each in result.stdout.splitlines() if each.startswith("Speaker 1:")]
    # One entry's vector scores 1.00 or 0.71; the mean of both, 0.92, counts it twice.
    assert "top Me 1.00;" in line or "top Me 0.71;" in line, line


def test_a_damaged_file_at_the_self_entry_name_fails_the_transcript_and_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage_call(tmp_path / "Calls", "call", 2)
    damaged = voices / mic_entry_name(tmp_path / "Calls", "self")
    damaged.write_text('{"schema_version": 1, "na', encoding="utf-8")
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: {damaged} exists and is no self entry of Me from "
        "this recording; nothing was changed",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert not voices_path(turns).exists()
    assert damaged.read_text(encoding="utf-8") == '{"schema_version": 1, "na'


def test_the_self_entry_another_scan_writes_after_the_lookup_is_kept_and_the_scan_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The base has no scribe.voices: imported at the top, it stops this file collecting there.
    from scribe.voices import write_entry  # noqa: PLC0415  # see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))

    def raced(folder: Path, entry: VoiceEntry, *, dir_fd: int) -> tuple[str, bool]:
        # Another scan of the same call writes the same entry first.
        write_entry(folder, entry, dir_fd=dir_fd)
        return write_entry(folder, entry, dir_fd=dir_fd)

    monkeypatch.setattr("scribe.cli.write_entry", raced)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    kept = mic_entry_name(calls, "self")
    assert [path.name for path in voices.glob("*.voice.json")] == [kept]
    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text(encoding="utf-8")))
    assert cast("dict[str, object]", stored["mic"])["entry"] == kept


def test_a_voices_file_with_no_mic_side_has_no_mic_key_after_scan_or_forget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = scanned(calls, "one", [axis(0), axis(1)], monkeypatch)
    path = voices_path(turns)
    keys = [list(cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8"))))]

    result = runner.invoke(app, ["voices", "forget", "--unnamed", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    keys.append(list(cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))))
    # A reader from before the mic side refuses an unknown key, so it would rescan the file.
    assert [[key for key in each if key == "mic"] for each in keys] == [[], []]


def test_forget_removes_every_entry_for_the_name_and_leaves_no_copy_of_its_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    bob = [axis(0), blend((0, 1.0), (6, 0.2))]
    first = scanned(calls, "call1", [bob[0], axis(1)], monkeypatch)
    second = scanned(calls, "call2", [bob[1], axis(2)], monkeypatch)
    # Bob's voice again, never named: a copy the forget must not leave behind.
    third = scanned(calls, "call3", [axis(3), bob[0]], monkeypatch)
    for turns, label, person in [
        (first, "Speaker 1", "Bob"),
        (first, "Speaker 2", "Carol"),
        (second, "Speaker 1", "Bob"),
    ]:
        named = runner.invoke(app, ["voices", "name", str(turns), label, person])
        assert named.exit_code == 0, named.output

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert [entry["name"] for entry in entries(voices)] == ["Carol"]
    copies = [path for path in tmp_path.rglob("*.json") for vector in bob if holds(path, vector)]
    assert copies == []
    assert close(speakers_of(third)["Speaker 1"]["centroid"], axis(3))


def test_name_refuses_a_label_look_alike_a_line_break_a_case_variant_and_a_second_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "call", [axis(0), axis(1)], monkeypatch)
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    other = scanned(tmp_path / "Calls", "other", [axis(2), axis(3)], monkeypatch)

    refused = [
        (turns, "Speaker 2", "Speaker 3"),
        (turns, "Speaker 2", "Bo\nb"),
        # Another recording, so only the case rule refuses it.
        (other, "Speaker 1", "BOB"),
        (turns, "Speaker 2", "Bob"),
        # Named, so the record holds no centroid.
        (turns, "Speaker 1", "Carol"),
        (turns, "Speaker 9", "Carol"),
        # How an argument of bytes that are not UTF-8 arrives.
        (turns, "Speaker 2", "Bo\udcffb"),
    ]
    for each, label, person in refused:
        result = _name(each, label, person)
        assert result.exit_code == 2, (person, result.output)
        assert result.stderr.count("\n") == 1, result.stderr

    assert [entry["name"] for entry in entries(voices)] == ["Bob"]


def test_name_reruns_after_a_failure_between_its_two_writes_without_a_second_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "call", [axis(0), axis(1)], monkeypatch)
    kept = voices_path(turns).read_bytes()
    # Two moments, so an entry the rerun wrote again would not hold the same bytes.
    stamps = iter(["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"])
    monkeypatch.setattr("scribe.cli.now", lambda: next(stamps))
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    written = {path.name: path.read_bytes() for path in voices.glob("*.voice.json")}
    (entry,) = voices.glob("*.voice.json")
    voices_path(turns).write_bytes(kept)

    # Held open, so a file put in its place cannot take its inode number.
    with entry.open("rb") as held:
        rerun = _name(turns, "Speaker 1", "Bob")
        assert entry.stat().st_ino == os.fstat(held.fileno()).st_ino

    assert rerun.exit_code == 0, rerun.output
    assert {path.name: path.read_bytes() for path in voices.glob("*.voice.json")} == written
    record = speakers_of(turns)["Speaker 1"]
    assert (record["centroid"], record["reason"]) == (None, "named")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    assert fake.requests == []


def test_name_refuses_a_file_at_the_entry_name_that_is_not_its_entry_and_keeps_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "call", [axis(0), axis(1)], monkeypatch)
    kept = voices_path(turns).read_bytes()
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    voices_path(turns).write_bytes(kept)
    (taken,) = voices.glob("*.voice.json")
    taken.write_text("{", encoding="utf-8")

    result = _name(turns, "Speaker 1", "Bob")

    assert result.exit_code == 2, result.output
    assert taken.read_text(encoding="utf-8") == "{"
    record = speakers_of(turns)["Speaker 1"]
    assert close(record["centroid"], axis(0))
    assert (record["reason"], record["named"]) == (None, None)


def test_list_prints_one_line_per_name_in_casefold_order_and_leaves_out_a_conflict_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1), axis(2)], monkeypatch)
    second = scanned(calls, "b", [axis(0), axis(4)], monkeypatch)
    for turns, label, person in [
        (first, "Speaker 1", "bob"),
        (first, "Speaker 2", "Álvaro"),
        (first, "Speaker 3", "carol"),
        (second, "Speaker 1", "bob"),
    ]:
        assert _name(turns, label, person).exit_code == 0
    entry = next(voices.glob("bob.*.voice.json"))
    copy = entry.with_name(entry.name.replace(".voice.json", " (1).voice.json"))
    copy.write_bytes(entry.read_bytes().replace(b'"bob"', b'"zed"'))

    result = runner.invoke(app, ["voices", "list"])

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert [line.split(":")[0] for line in lines] == ["bob", "carol", "Álvaro"]
    assert lines[0].startswith("bob: 2 entries, ")
    assert lines[1].startswith("carol: 1 entry, ")
    assert lines[1].endswith(" s of speech")


def test_forget_clears_a_conflict_copy_and_unnamed_clears_every_stored_centroid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    entry = next(voices.glob("bob.*.voice.json"))
    copy = entry.with_name(entry.name.replace(".voice.json", " (1).voice.json"))
    copy.write_bytes(entry.read_bytes())
    both = runner.invoke(app, ["voices", "forget", "--in", str(calls)])
    neither = runner.invoke(app, ["voices", "forget", "Bob", "--unnamed", "--in", str(calls)])
    assert (both.exit_code, neither.exit_code) == (2, 2)

    result = runner.invoke(app, ["voices", "forget", "BOB", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert list(voices.glob("*.json")) == []
    assert "trash and version history" in result.stderr
    purged = runner.invoke(app, ["voices", "forget", "--unnamed", "--in", str(calls)])
    assert purged.exit_code == 0, purged.output
    record = speakers_of(turns)["Speaker 2"]
    assert (record["centroid"], record["reason"]) == (None, "purged")


def test_forget_clears_at_the_cut_in_conflict_copies_and_only_in_files_of_the_entrys_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    near = blend((0, 0.65), (5, math.sqrt(1 - 0.65**2)))
    far = blend((0, 0.55), (6, math.sqrt(1 - 0.55**2)))
    second = scanned(calls, "b", [near, far], monkeypatch)
    other = scanned(calls, "c", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    copy = voices_path(second).with_name("b (1).voices.json")
    copy.write_bytes(voices_path(second).read_bytes())
    stored = cast("dict[str, object]", json.loads(voices_path(other).read_text(encoding="utf-8")))
    model = json.dumps({**stored, "model": "pyannote/other@v9"})
    voices_path(other).write_text(model, encoding="utf-8")

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    for path in (voices_path(second), copy):
        data = json.loads(path.read_text(encoding="utf-8"))
        cleared, kept = cast("list[dict[str, object]]", data["speakers"])
        assert (cleared["centroid"], cleared["reason"]) == (None, "forgotten"), path.name
        assert close(kept["centroid"], far), path.name
        assert kept["reason"] is None
    record = speakers_of(other)["Speaker 1"]
    assert close(record["centroid"], axis(0))
    assert record["reason"] is None


def test_show_prints_each_record_with_its_state_and_leaves_out_its_own_recordings_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0

    own = runner.invoke(app, ["voices", "show", str(first)])
    other = runner.invoke(app, ["voices", "show", str(second)])

    assert own.exit_code == 0, own.output
    own_lines = own.stdout.splitlines()
    assert own_lines[0].startswith("Speaker 1: 46.4 s, 16 segments, named Bob; top none; ")
    assert len(own_lines[0].split('"')[1].split()) == 3
    assert own_lines[1].startswith("Speaker 2: 46.4 s, 16 segments, unnamed; top none; ")
    lines = other.stdout.splitlines()
    assert lines[0].startswith("Speaker 1: 46.4 s, 16 segments, unnamed; top Bob 1.00; ")
    assert lines[1].startswith("Speaker 2: 46.4 s, 16 segments, unnamed; top Bob 0.00; ")


def test_show_scores_no_record_of_a_voices_file_made_by_another_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    path = voices_path(second)
    stored = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    path.write_text(json.dumps({**stored, "model": "pyannote/other@v9"}), encoding="utf-8")

    result = runner.invoke(app, ["voices", "show", str(second)])

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0].startswith("Speaker 1: 46.4 s, 16 segments, unnamed; top none; ")
    assert lines[1].startswith("Speaker 2: 46.4 s, 16 segments, unnamed; top none; ")


def test_list_and_show_leave_out_an_entry_of_another_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    (entry,) = entries(voices)
    zed = json.dumps({**entry, "name": "Zed", "model": "pyannote/other@v9"})
    (voices / "zed.0123456789abcdef.voice.json").write_text(zed, encoding="utf-8")

    listed = runner.invoke(app, ["voices", "list"])
    shown = runner.invoke(app, ["voices", "show", str(second)])

    assert listed.exit_code == 0, listed.output
    assert listed.stdout.splitlines() == ["Bob: 1 entry, 46.4 s of speech"]
    assert shown.exit_code == 0, shown.output
    assert "; top Bob 1.00; " in shown.stdout.splitlines()[0]


def test_show_prints_the_three_closest_names_of_four_in_score_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1), axis(2), axis(3)], monkeypatch)
    for number, person in enumerate(["Ann", "Ben", "Cy", "Di"], start=1):
        assert _name(first, f"Speaker {number}", person).exit_code == 0
    mixed = blend((0, 0.5), (1, 0.4), (2, 0.3), (3, 0.2), (7, 0.6))
    second = scanned(calls, "b", [mixed, axis(5)], monkeypatch)

    result = runner.invoke(app, ["voices", "show", str(second)])

    assert result.exit_code == 0, result.output
    assert "; top Ann 0.53, Ben 0.42, Cy 0.32; " in result.stdout.splitlines()[0]


def _calibrated(voices: Path) -> dict[str, object]:
    made = sorted(voices.glob("calibration.*.json"))
    assert len(made) == 1
    return cast("dict[str, object]", json.loads(made[0].read_text(encoding="utf-8")))


def test_calibrate_sets_the_threshold_above_every_certain_impostor_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    # Carol scores 0.70 against Bob: the one certain impostor pair.
    second = scanned(calls, "call2", [blend((0, 0.7), (1, math.sqrt(0.51))), axis(3)], monkeypatch)
    # Two unnamed voices of one call at 0.85: a proxy pair, left out once a certain pair exists.
    scanned(calls, "call3", [axis(4), blend((4, 0.85), (5, math.sqrt(1 - 0.85**2)))], monkeypatch)
    for turns, person in [(first, "Bob"), (second, "Carol")]:
        named = runner.invoke(app, ["voices", "name", str(turns), "Speaker 1", person])
        assert named.exit_code == 0, named.output

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    made = sorted(voices.glob("calibration.*.json"))
    assert len(made) == 1
    calibration = cast("dict[str, object]", json.loads(made[0].read_text(encoding="utf-8")))
    assert close(calibration["T"], 0.72)
    assert calibration["M"] == 0.05


def _name_each(turns: Path, people: list[str]) -> None:
    for number, person in enumerate(people, start=1):
        named = runner.invoke(app, ["voices", "name", str(turns), f"Speaker {number}", person])
        assert named.exit_code == 0, named.output


def _set_split_half(turns: Path, value: float) -> None:
    path = voices_path(turns)
    stored = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    for record in cast("list[dict[str, object]]", stored["speakers"]):
        record["split_half"] = value
    path.write_text(json.dumps(stored), encoding="utf-8")


def test_calibrate_with_no_certain_pair_drops_a_proxy_above_the_split_half_median(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    over = scanned(
        calls, "over", [axis(4), blend((4, 0.95), (5, math.sqrt(1 - 0.95**2)))], monkeypatch
    )
    under = scanned(
        calls, "under", [axis(6), blend((6, 0.8), (7, math.sqrt(1 - 0.8**2)))], monkeypatch
    )
    other = scanned(
        calls, "other", [axis(8), blend((8, 0.85), (9, math.sqrt(1 - 0.85**2)))], monkeypatch
    )
    for turns in (over, under, other):
        _set_split_half(turns, 0.9)
    # A centroid of another model and a sync copy are not read: T would be 0.87, 2 dropped.
    stored = cast("dict[str, object]", json.loads(voices_path(other).read_text(encoding="utf-8")))
    voices_path(other).write_text(json.dumps({**stored, "model": "another@1"}), encoding="utf-8")
    voices_path(over).with_name("over (1).voices.json").write_bytes(voices_path(over).read_bytes())

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    calibration = _calibrated(voices)
    assert close(calibration["T"], 0.82)
    assert calibration["proxy_dropped"] == 1
    assert "T 0.820 (rule)" in result.output


def test_calibrate_reads_a_folder_named_twice_or_through_a_link_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    near, far = tmp_path / "Near", tmp_path / "Far"
    close_pair = [axis(4), blend((4, 0.9), (5, math.sqrt(0.19)))]
    far_pair = [axis(6), blend((6, 0.2), (7, math.sqrt(0.96)))]
    _set_split_half(scanned(near, "near", close_pair, monkeypatch), 0.98)
    _set_split_half(scanned(far, "far", far_pair, monkeypatch), 0.5)
    (tmp_path / "link").symlink_to(near)
    # Read three times, Near's halves would lift the median to 0.98 and keep its 0.90: T 0.92.
    argv = ["voices", "calibrate", str(near), str(near), str(tmp_path / "link"), str(far)]

    result = runner.invoke(app, argv)

    assert result.exit_code == 0, result.output
    calibration = _calibrated(voices)
    assert close(calibration["T"], 0.60)
    assert calibration["proxy_dropped"] == 1
    assert calibration["inputs"] == {"voices_files": 2, "entries": 0}


def test_calibrate_reads_a_voices_file_named_again_by_a_hard_or_symbolic_link_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    near = scanned(calls, "near", [axis(4), blend((4, 0.9), (5, math.sqrt(0.19)))], monkeypatch)
    far = scanned(calls, "far", [axis(6), blend((6, 0.2), (7, math.sqrt(0.96)))], monkeypatch)
    _set_split_half(near, 0.98)
    _set_split_half(far, 0.5)
    (calls / "hard.voices.json").hardlink_to(voices_path(near))
    (calls / "soft.voices.json").symlink_to(voices_path(near))

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    calibration = _calibrated(voices)
    assert close(calibration["T"], 0.60)
    assert calibration["inputs"] == {"voices_files": 2, "entries": 0}


def test_calibrate_keeps_the_threshold_at_the_floor_when_the_rule_is_lower(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    second = scanned(calls, "call2", [blend((0, 0.3), (1, math.sqrt(0.91))), axis(3)], monkeypatch)
    _name_each(first, ["Bob"])
    _name_each(second, ["Carol"])

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    assert close(_calibrated(voices)["T"], 0.60)
    assert "T 0.600 (floor), M 0.050 (fixed), 1 certain pairs; wrote calibration." in result.output


def test_calibrate_takes_the_fifth_percentile_margin_from_twenty_certain_genuine_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    # Seven recordings of Bob and of Ann: 21 genuine pairs each.
    for number in range(7):
        both = [
            blend((0, 1.0), (10 + number, 0.3)),
            blend((1, 1.0), (20 + number, 0.3)),
        ]
        _name_each(scanned(calls, f"call{number}", both, monkeypatch), ["Bob", "Ann"])

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    calibration = _calibrated(voices)
    # Each entry scores 6 / sqrt(1.09 * 36.54) against the other six of its name, 0 against Ann.
    assert close(calibration["M"], 6 / math.sqrt(1.09 * 36.54))
    assert calibration["certain_pairs"] == 84
    assert "(5th percentile)" in result.output


def test_calibrate_of_margins_too_large_for_the_5th_percentile_exits_2_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    for number in range(7):
        both = [blend((0, 1.0), (10 + number, 0.3)), blend((1, 1.0), (20 + number, 0.3))]
        _name_each(scanned(calls, f"call{number}", both, monkeypatch), ["Bob", "Ann"])
    # Every score stays finite; the only two margins, near 1.7e308, overflow the percentile.
    for path in voices.glob("*.voice.json"):
        held = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
        if cast("dict[str, str]", held["source"])["transcript"].startswith("call0."):
            vector = [0.0] * 256
            vector[1 if held["name"] == "Ann" else 0] = 1.7e308
            path.write_text(json.dumps({**held, "vector": vector}), encoding="utf-8")

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 2, result.output
    assert "scribe: cannot calibrate from a stored vector: " in result.output
    assert not list(voices.glob("calibration.*"))


def test_calibration_in_use_is_the_file_with_the_most_certain_pairs_though_older(
    tmp_path: Path,
) -> None:
    # Names the base lacks: a top-level import would stop this module loading there.
    from scribe.voices import (  # noqa: PLC0415 - see above
        Calibration,
        calibration_in_use,
        calibration_name,
        model_key,
        stats,
    )

    def make(made_at: str, pairs: int, model: str | None = None) -> str:
        held = Calibration.model_validate(
            {
                "schema_version": 1,
                "model": model or model_key(),
                "rule_version": 1,
                "made_at": made_at,
                "host": "h",
                "T": 0.6,
                "M": 0.05,
                "certain_pairs": pairs,
                "kinds": dict.fromkeys(
                    ("certain_impostor", "proxy_impostor", "certain_genuine", "margin", "echo"),
                    stats([]).model_dump(),
                ),
                "proxy_dropped": 0,
                "cross_host_self": {},
                "inputs": {"voices_files": 0, "entries": 0},
            }
        )
        text = held.model_dump_json(indent=2) + "\n"
        name = calibration_name(made_at, text)
        (tmp_path / name).write_text(text, encoding="utf-8")
        return name

    older = make("2026-01-01T00:00:00Z", 50)
    make("2026-02-01T00:00:00Z", 10)
    copied = make("2026-03-01T00:00:00Z", 99)
    (tmp_path / copied).rename(tmp_path / copied.replace(".json", " (1).json"))
    make("2026-04-01T00:00:00Z", 99, "another@1")
    (tmp_path / "calibration.20260501T000000Z.0badf00d.json").write_text("{}", encoding="utf-8")
    warned: list[str] = []

    chosen = calibration_in_use(tmp_path, warned.append)

    assert chosen is not None
    assert chosen[0] == older
    assert len(warned) == 1


def test_calibration_in_use_warns_one_line_for_a_file_that_does_not_parse(tmp_path: Path) -> None:
    # A name the base lacks: a top-level import would stop this module loading there.
    from scribe.voices import calibration_in_use  # noqa: PLC0415 - see above

    (tmp_path / "calibration.20260501T000000Z.0badf00d.json").write_text("{}", encoding="utf-8")
    warned: list[str] = []

    assert calibration_in_use(tmp_path, warned.append) is None
    (line,) = warned
    assert line.startswith("voices: skipped calibration.20260501T000000Z.0badf00d.json: ")
    assert len(line.splitlines()) == 1


def test_calibrate_of_a_path_that_is_not_a_folder_exits_2_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    plain = tmp_path / "plain.txt"
    plain.write_text("x", encoding="utf-8")

    result = runner.invoke(app, ["voices", "calibrate", str(plain)])

    assert result.exit_code == 2
    assert f"{plain} is not a folder" in result.output
    assert not list(voices.glob("calibration.*"))


def test_calibrate_of_a_path_the_system_cannot_stat_exits_2_saying_it_is_not_a_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    # A name past every file system's 255 bytes: is_dir raises on it, as on EACCES.
    long = tmp_path / ("x" * 300)

    result = runner.invoke(app, ["voices", "calibrate", str(long)])

    assert result.exit_code == 2
    assert f"{long} is not a folder" in result.output
    assert not list(voices.glob("calibration.*"))


@pytest.mark.parametrize(
    "centroids",
    [[[1.0, 0.0], axis(5)], [[1e200] * len(axis(0))] * 2, [[1.0, 0.0], [0.8, 0.6]]],
    ids=["of-two-lengths", "too-large-to-score", "short-of-one-length"],
)
def test_calibrate_of_stored_centroids_it_cannot_score_exits_2_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, centroids: list[list[float]]
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    path = voices_path(scanned(calls, "call", [axis(4), axis(5)], monkeypatch))
    stored = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    records = cast("list[dict[str, object]]", stored["speakers"])
    for record, centroid in zip(records, centroids, strict=True):
        record["centroid"] = centroid
    path.write_text(json.dumps(stored), encoding="utf-8")

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 2, result.output
    assert "scribe: cannot calibrate from a stored vector: " in result.output
    assert not list(voices.glob("calibration.*"))


def test_calibrate_refuses_an_entry_pair_whose_score_overflows_where_no_statistic_shows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    for number, person in enumerate(["Bob", "Carol", "Dan"]):
        turns = scanned(calls, f"call{number}", [axis(number), axis(10 + number)], monkeypatch)
        _name_each(turns, [person])
    # Bob and Carol score -inf, the lowest of three scores, which no rank of three reports.
    for path, first in zip(sorted(voices.glob("[bc]*.voice.json")), [1e200, -1e200], strict=True):
        held = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
        path.write_text(json.dumps({**held, "vector": [first] + [0.0] * 255}), encoding="utf-8")

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 2, result.output
    assert "scribe: cannot calibrate from a stored vector: " in result.output
    assert not list(voices.glob("calibration.*"))


def test_calibrate_help_gives_the_floor_of_t_and_the_fixed_m_under_20_genuine_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)

    text = " ".join(runner.invoke(app, ["voices", "calibrate", "--help"]).stdout.split())

    assert "T is 0.02 above the highest impostor score used, never below 0.60 under 200" in text
    assert "with none, pairs of one voices file's centroids at or below the median" in text
    assert "M is 0.05 under 20 certain genuine pairs, then the 5th percentile" in text


def test_calibrate_help_and_readme_say_m_stays_fixed_under_2_margins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Name speakers from their voices", 1)[1].split("\n## ", 1)[0]
    shown = runner.invoke(app, ["voices", "calibrate", "--help"]).stdout

    for text in (shown, section):
        assert "M stays 0.05 while fewer than 2 entries have a margin" in " ".join(text.split())


def test_readme_and_calibrate_help_name_the_self_entry_holds_and_the_forget_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Name speakers from their voices", 1)[1].split("\n## ", 1)[0]
    flat = " ".join(section.split())
    shown = " ".join(runner.invoke(app, ["voices", "calibrate", "--help"]).stdout.split())

    assert "Self entries count as uncalibrated here." not in flat
    for phrase in (
        "`; K held: REASON`",
        "`uncalibrated`",
        "`seeding: N of 3`",
        "`the first 3 disagree (lowest pair X)`",
        "`below T against the self prototype (X)`",
        "`made on HOST, no cross-host measurement yet`",
        "`cross_host_self`",
        "`echo`",
        "or T when the calibration in use has a T below 0.60",
    ):
        assert phrase in flat, phrase
    assert "The self entries are counted with the new T" in shown


def test_readme_and_calibrate_help_say_counted_self_entries_make_genuine_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Name speakers from their voices", 1)[1].split("\n## ", 1)[0]
    flat = " ".join(section.split())
    shown = " ".join(runner.invoke(app, ["voices", "calibrate", "--help"]).stdout.split())

    assert "(named entries of one name from two recordings)" not in flat
    assert (
        "genuine pairs (two entries of one name from two recordings, each named or a counted "
        "self entry)" in flat
    )
    assert "from the library's named entries and the voices files" not in shown
    assert "Write the threshold T and margin M from the library's entries and the voices" in shown


def test_calibrate_leaves_a_self_entry_out_of_every_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Names the base lacks: a top-level import would stop this module loading there.
    from scribe.voices import (  # noqa: PLC0415 - see above
        certain_impostor_pairs,
        genuine_scores,
        read_entries,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    # Me, the mic side, scores 0.9 against Bob: counted, it would lift T to 0.92.
    turns = stage_call(calls, "call", 2)
    swap(monkeypatch, hearing([blend((0, 0.9), (6, math.sqrt(0.19))), axis(7), axis(8)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    second = scanned(calls, "call2", [blend((0, 0.7), (1, math.sqrt(0.51))), axis(3)], monkeypatch)
    _name_each(first, ["Bob"])
    _name_each(second, ["Carol"])

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    calibration = _calibrated(voices)
    assert close(calibration["T"], 0.72)
    assert calibration["certain_pairs"] == 1
    assert calibration["inputs"] == {"voices_files": 3, "entries": 2}
    warned: list[str] = []
    found = [entry for _, entry in read_entries(voices, warned.append)]
    (me,) = [entry for entry in found if entry.kind == "self"]
    elsewhere = me.source.model_copy(update={"audio_sha256": "0" * 64})
    # A named Me of another recording would make a genuine pair with the self entry.
    named_me = me.model_copy(update={"kind": "named", "source": elsewhere})
    assert [round(score, 6) for score in certain_impostor_pairs(found)] == [0.7]
    assert genuine_scores([*found, named_me]) == ([], [])


def test_each_new_command_without_the_setting_exits_2_with_the_scan_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SCRIBE_VOICES_DIR", raising=False)
    commands = [
        ["voices", "name", str(tmp_path / "a.md"), "Speaker 1", "Bob"],
        ["voices", "list"],
        ["voices", "forget", "Bob", "--in", str(tmp_path)],
        ["voices", "show", str(tmp_path / "a.md")],
    ]
    for argv in commands:
        result = runner.invoke(app, argv)
        assert result.exit_code == 2, argv
        assert _NOT_SET in result.stderr


def test_forget_leaves_a_voices_file_holding_a_number_json_cannot_hold_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    path = voices_path(scanned(calls, "a", [axis(0), axis(1)], monkeypatch))
    stored = cast("dict[str, list[dict[str, object]]]", json.loads(path.read_bytes()))
    stored["speakers"][0]["seconds"] = 7.25
    path.write_text(json.dumps(stored, indent=2).replace("7.25", "1e309"), encoding="utf-8")
    written = path.read_bytes()

    result = runner.invoke(app, ["voices", "forget", "--unnamed", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert path.read_bytes() == written


def test_name_and_show_refuse_a_voices_file_whose_transcript_was_relabeled_since_its_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "call", [axis(0), axis(1)], monkeypatch)
    data = cast("dict[str, list[dict[str, str]]]", json.loads(turns.read_bytes()))
    swapped = {"Speaker 1": "Speaker 2", "Speaker 2": "Speaker 1"}
    for turn in data["turns"]:
        turn["speaker"] = swapped[turn["speaker"]]
    turns.write_text(json.dumps(data), encoding="utf-8")
    kept = voices_path(turns).read_bytes()

    named = _name(turns, "Speaker 1", "Bob")
    shown = runner.invoke(app, ["voices", "show", str(turns)])

    assert (named.exit_code, shown.exit_code) == (2, 2), (named.output, shown.output)
    assert list(voices.iterdir()) == []
    assert voices_path(turns).read_bytes() == kept


def test_name_refuses_a_short_centroid_and_a_rerun_whose_entry_holds_another_vector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "call", [axis(0), axis(1)], monkeypatch)
    kept = voices_path(turns).read_bytes()
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    (entry,) = voices.glob("*.voice.json")
    damaged = cast("dict[str, object]", json.loads(entry.read_bytes()))
    entry.write_text(json.dumps({**damaged, "vector": []}), encoding="utf-8")
    voices_path(turns).write_bytes(kept)
    rerun = _name(turns, "Speaker 1", "Bob")
    stored = cast("dict[str, list[dict[str, object]]]", json.loads(kept))
    stored["speakers"][1]["centroid"] = [1.0]
    voices_path(turns).write_text(json.dumps(stored), encoding="utf-8")

    short = _name(turns, "Speaker 2", "Carol")

    assert (rerun.exit_code, short.exit_code) == (2, 2), (rerun.output, short.output)
    assert [path.name for path in voices.iterdir()] == [entry.name]
    assert close(speakers_of(turns)["Speaker 1"]["centroid"], axis(0))


def test_name_refuses_a_voice_an_interrupted_run_enrolled_under_another_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "call", [axis(0), axis(1)], monkeypatch)
    kept = voices_path(turns).read_bytes()
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    voices_path(turns).write_bytes(kept)

    result = _name(turns, "Speaker 1", "Robert")

    assert result.exit_code == 2, result.output
    assert [entry["name"] for entry in entries(voices)] == ["Bob"]
    assert close(speakers_of(turns)["Speaker 1"]["centroid"], axis(0))


def test_forget_clears_an_exact_copy_of_one_entry_that_the_mean_scores_below_the_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    for name, voice in [("a", axis(0)), ("b", axis(1)), ("c", axis(1))]:
        turns = scanned(calls, name, [voice, axis(5)], monkeypatch)
        assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    fourth = scanned(calls, "d", [axis(4), axis(0)], monkeypatch)

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    record = speakers_of(fourth)["Speaker 2"]
    assert (record["centroid"], record["reason"]) == (None, "forgotten")
    assert close(speakers_of(fourth)["Speaker 1"]["centroid"], axis(4))


def test_forget_counts_each_conflict_copied_entry_once_and_one_left_only_as_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    for name, voice in [("a", axis(0)), ("b", axis(1))]:
        turns = scanned(calls, name, [voice, axis(2)], monkeypatch)
        assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    # 0.64 against the mean of a and b; 0.40 were a's entry counted twice.
    near = blend((1, 0.9), (3, math.sqrt(1 - 0.9**2)))
    third = scanned(calls, "c", [axis(4), near], monkeypatch)
    for entry in voices.glob("*.voice.json"):
        copy = entry.with_name(entry.name.replace(".voice.json", " (1).voice.json"))
        held = cast("dict[str, dict[str, str]]", json.loads(entry.read_bytes()))
        if held["source"]["transcript"] == "b.voices.json":
            entry.rename(copy)
        else:
            copy.write_bytes(entry.read_bytes())

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert list(voices.iterdir()) == []
    record = speakers_of(third)["Speaker 2"]
    assert (record["centroid"], record["reason"]) == (None, "forgotten")
    assert close(speakers_of(third)["Speaker 1"]["centroid"], axis(4))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads through any mode bits")
def test_forget_deletes_nothing_while_an_entry_or_a_voices_file_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(2), axis(0)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    (entry,) = voices.glob("*.voice.json")
    forget = ["voices", "forget", "Bob", "--in", str(calls)]
    failed: list[int] = []
    for locked in (entry, voices_path(second)):
        locked.chmod(0)
        try:
            failed.append(runner.invoke(app, forget).exit_code)
        finally:
            locked.chmod(0o644)
    # No file to read, so no reason to stop.
    (voices / "kept.voice.json").mkdir()

    result = runner.invoke(app, forget)

    assert failed == [2, 2]
    assert result.exit_code == 0, result.output
    copies = [path for path in tmp_path.rglob("*.json") if path.is_file() and holds(path, axis(0))]
    assert copies == []


def test_forget_run_while_name_runs_is_refused_so_name_writes_back_no_forgotten_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    forget = ["voices", "forget", "Bob", "--in", str(calls)]
    during: list[int] = []

    def racing() -> str:
        # Name has read the voices file and has not written it back.
        during.append(runner.invoke(app, forget).exit_code)
        return "2026-12-13T00:00:00Z"

    monkeypatch.setattr("scribe.cli.now", racing)
    named = _name(second, "Speaker 2", "Carol")
    result = runner.invoke(app, forget)

    assert (named.exit_code, during, result.exit_code) == (0, [2], 0), named.output
    assert [path for path in tmp_path.rglob("*.json") if holds(path, axis(0))] == []


def test_forget_run_while_scan_embeds_is_refused_so_scan_writes_back_no_forgotten_self_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    fake = hearing([axis(5), axis(0), axis(1)])
    run = fake.run
    forget = ["voices", "forget", "Me", "--in", str(calls)]
    during: list[int] = []

    def racing(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # The scan has read the transcript and has not written its entry.
        if argv[0] != FFMPEG and not during:
            during.append(runner.invoke(app, forget).exit_code)
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", racing)
    swap(monkeypatch, fake)
    scan = runner.invoke(app, ["voices", "scan", str(turns)])
    result = runner.invoke(app, forget)

    assert (scan.exit_code, during, result.exit_code) == (0, [2], 0), scan.output
    assert entries(voices) == []


def test_forget_run_while_scan_embeds_into_a_replaced_library_writes_back_no_self_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    fake = hearing([axis(5), axis(0), axis(1)])
    run = fake.run
    forget = ["voices", "forget", "Me", "--in", str(calls)]
    during: list[int] = []

    def racing(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # A sync replaces the library folder the scan locked, then a forget runs.
        if argv[0] != FFMPEG and not during:
            voices.rename(tmp_path / "replaced")
            voices.mkdir()
            during.append(runner.invoke(app, forget).exit_code)
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", racing)
    swap(monkeypatch, fake)
    scan = runner.invoke(app, ["voices", "scan", str(turns)])

    assert (during, entries(voices)) == ([0], []), scan.output


def test_forget_run_while_call_finish_applies_into_a_replaced_library_writes_back_no_self_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    fake = hearing([axis(5), axis(0), axis(1)])
    run = fake.run
    forget = ["voices", "forget", "Me", "--in", str(calls)]
    during: list[int] = []

    def racing(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # A sync replaces the library folder call-finish locked, then a forget runs.
        if argv[0] != FFMPEG and not during:
            voices.rename(tmp_path / "replaced")
            voices.mkdir()
            during.append(runner.invoke(app, forget).exit_code)
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", racing)
    swap(monkeypatch, fake)
    cli._voices_after_turns(turns)  # pyright: ignore[reportPrivateUsage]  # call-finish's apply step

    assert (during, len(entries(voices)), len(entries(tmp_path / "replaced"))) == (
        [0],
        0,
        1,
    ), capsys.readouterr().err


def test_name_run_into_a_replaced_library_writes_its_entry_in_the_folder_it_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The base has no scribe.voices: imported at the top, it stops this file collecting there.
    from scribe.voices import write_entry  # noqa: PLC0415  # see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = scanned(calls, "call", [axis(0), axis(1)], monkeypatch)

    def replacing(folder: Path, entry: VoiceEntry, **held: int | None) -> tuple[str, bool]:
        # A sync replaces the library folder after the name locked it.
        voices.rename(tmp_path / "replaced")
        voices.mkdir()
        return write_entry(folder, entry, **held)

    monkeypatch.setattr("scribe.cli.write_entry", replacing)
    named = _name(turns, "Speaker 1", "Bob")

    assert (named.exit_code, len(entries(voices)), len(entries(tmp_path / "replaced"))) == (
        0,
        0,
        1,
    ), named.output


def test_forget_run_into_a_replaced_library_deletes_in_the_folder_it_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = scanned(calls, "call", [axis(0), axis(1)], monkeypatch)
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0

    real: Callable[..., int] = cli._clear_centroids  # pyright: ignore[reportPrivateUsage]  # test seam

    def replacing(*args: object) -> int:
        # A sync replaces the library folder with a copy after the forget read it.
        copy = tmp_path / "copy"
        shutil.copytree(voices, copy)
        voices.rename(tmp_path / "replaced")
        copy.rename(voices)
        return real(*args)

    monkeypatch.setattr("scribe.cli._clear_centroids", replacing)
    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert (forgot.exit_code, len(entries(voices)), len(entries(tmp_path / "replaced"))) == (
        0,
        1,
        0,
    ), forgot.output


def test_calibrate_run_into_a_replaced_library_writes_its_file_in_the_folder_it_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import write_once  # noqa: PLC0415  # see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0

    def replacing(folder: Path, name: str, text: str, **held: int | None) -> bool:
        # A sync replaces the library folder after the calibrate locked it.
        voices.rename(tmp_path / "replaced")
        voices.mkdir()
        return write_once(folder, name, text, **held)

    monkeypatch.setattr("scribe.cli.write_once", replacing)
    calibrated = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert (
        calibrated.exit_code,
        len(list(voices.glob("calibration.*.json"))),
        len(list((tmp_path / "replaced").glob("calibration.*.json"))),
    ) == (0, 0, 1), calibrated.output


@pytest.mark.parametrize("into", ["library", "replaced"])
def test_call_finish_apply_into_a_replaced_library_refuses_a_markdown_linked_to_the_self_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], into: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    turns = stage_call(calls, "call", 1)
    fake = hearing([axis(5), axis(0)])
    run = fake.run
    copied: list[Path] = []

    def replacing(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # A sync replaces the library folder call-finish locked with a copy of it.
        if argv[0] != FFMPEG and not copied:
            copied.append(Path(shutil.copytree(voices, tmp_path / "copy")))
            voices.rename(tmp_path / "replaced")
            copied[0].rename(voices)
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", replacing)
    swap(monkeypatch, fake)
    # The self entry's name in the library the path names, or in the folder the scan locked.
    linked = tmp_path / into / mic_entry_name(calls, "self")
    md = turns.with_name("call.md")
    md.unlink()
    md.symlink_to(linked)

    cli._voices_after_turns(turns)  # pyright: ignore[reportPrivateUsage]  # call-finish's apply step

    err = capsys.readouterr().err
    marked = [path for path in tmp_path.rglob("*.voice.json") if b"**Bob**" in path.read_bytes()]
    assert (f"the markdown {md} is the library file {linked}" in err, marked) == (True, []), err


def test_rescan_into_a_replaced_library_keeps_the_self_entry_the_locked_folder_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage_call(calls, "call", 2)
    fake = hearing([axis(5), axis(0), axis(1)])
    swap(monkeypatch, fake)
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    voices_path(turns).unlink()
    run = fake.run
    replaced: list[Path] = []

    def replacing(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # A sync replaces the library folder the scan locked, which holds the self entry.
        if argv[0] != FFMPEG and not replaced:
            replaced.append(voices.rename(tmp_path / "replaced"))
            voices.mkdir()
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", replacing)
    scan = runner.invoke(app, ["voices", "scan", str(turns)])

    assert (
        scan.stderr.splitlines(),
        entries(voices),
        len(entries(replaced[0])),
        voices_path(turns).exists(),
    ) == (["scribe: voices scan: 1 scanned, 0 current, 0 failed"], [], 1, True)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
def test_scan_name_calibrate_and_forget_name_the_library_folder_that_refuses_a_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    merged = stage_call(tmp_path / "Merged", "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0), axis(1)]))
    runs = {
        "scan": ["voices", "scan", str(merged)],
        "name": ["voices", "name", str(first), "Speaker 2", "Ann"],
        "calibrate": ["voices", "calibrate", str(calls)],
        "forget": ["voices", "forget", "Bob", "--in", str(calls)],
    }
    voices.chmod(0o555)
    try:
        outputs = {verb: runner.invoke(app, argv).output for verb, argv in runs.items()}
    finally:
        voices.chmod(0o755)

    denied = f"Permission denied: '{voices}{os.sep}"
    named = {verb: denied in text for verb, text in outputs.items()}
    assert named == dict.fromkeys(runs, True), outputs


def test_readme_says_a_scan_holds_the_library_with_name_and_forget() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    flat = " ".join(readme.split())

    assert "While a `name`, `forget` or `scan` holds the library, `calibrate` exits 2" in flat
    assert "A real scan holds the library's lock while it scans each transcript" in flat


def _scan_while_forget_holds_the_library(
    calls: Path, monkeypatch: pytest.MonkeyPatch, *flags: str
) -> Result:
    """Run `voices scan [FLAGS] CALLS` while a forget of a name with no entries holds the lock."""
    # This module loads without scribe.voices, as its red run at the base needs.
    from scribe.voices import calibration_in_use  # noqa: PLC0415 - see above

    during: list[Result] = []

    def racing(folder: Path, warn: Callable[[str], None] | None) -> tuple[str, Calibration] | None:
        if not during:
            during.append(runner.invoke(app, ["voices", "scan", *flags, str(calls)]))
        return calibration_in_use(folder, warn)

    monkeypatch.setattr("scribe.cli.calibration_in_use", racing)
    forgot = runner.invoke(app, ["voices", "forget", "Nobody", "--in", str(calls)])
    assert (forgot.exit_code, len(during)) == (0, 1), forgot.output
    return during[0]


def test_scan_dry_run_while_forget_holds_the_library_lists_each_transcript_and_takes_no_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = [stage(calls, name, 2) for name in ("a", "b")]
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    listed = _scan_while_forget_holds_the_library(calls, monkeypatch, "--dry-run")

    assert listed.exit_code == 0, listed.output
    assert listed.stdout.splitlines() == [str(path) for path in turns]
    assert listed.stderr.splitlines() == ["scribe: voices scan: 2 to scan, 0.05 hours of audio"]
    assert fake.calls == []


def test_scan_while_forget_holds_the_library_fails_each_transcript_only_and_a_rerun_scans_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = [stage(calls, name, 2) for name in ("a", "b")]
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    held = _scan_while_forget_holds_the_library(calls, monkeypatch)
    rerun = runner.invoke(app, ["voices", "scan", str(calls)])

    using = f"another voices name, forget, calibrate or scan is using {voices}"
    assert held.exit_code == 0, held.output
    assert held.stderr.splitlines() == [
        *(f"scribe: voices scan: {path}: {using}; run this again after it" for path in turns),
        "scribe: voices scan: 0 scanned, 0 current, 2 failed",
    ]
    assert rerun.stderr.splitlines() == ["scribe: voices scan: 2 scanned, 0 current, 0 failed"]
    # One embed per transcript, all of them the rerun's.
    assert len(fake.requests) == len(turns)


def test_calibrate_run_while_name_or_forget_holds_the_library_exits_2_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    during: list[tuple[int, str]] = []
    entered: list[bool] = []

    def racing() -> str:
        # Name has read the voices file and has not written it back.
        if not entered:
            entered.append(True)
            result = runner.invoke(app, ["voices", "calibrate", str(calls)])
            during.append((result.exit_code, result.output))
        return "2026-12-13T00:00:00Z"

    monkeypatch.setattr("scribe.cli.now", racing)
    named = _name(second, "Speaker 2", "Carol")

    assert named.exit_code == 0, named.output
    assert [code for code, _ in during] == [2], during
    assert "another voices name, forget, calibrate or scan is using" in during[0][1]
    assert not list(voices.glob("calibration.*"))


def test_name_and_forget_run_from_calibrate_read_to_its_write_exit_2_and_change_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This module loads without scribe.voices, as its red run at the base needs.
    from scribe.voices import read_entries, write_once  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    reached: list[str] = []
    during: list[tuple[str, int, str, int, str, bool]] = []

    def contents() -> dict[Path, bytes]:
        return {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    def race(at: str) -> None:
        if at in reached:
            return
        reached.append(at)
        before = contents()
        named = _name(second, "Speaker 2", "Carol")
        forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])
        unchanged = contents() == before
        during.append(
            (at, named.exit_code, named.output, forgot.exit_code, forgot.output, unchanged)
        )

    def reading(folder: Path, warn: Callable[[str], None]) -> list[tuple[str, VoiceEntry]]:
        held = read_entries(folder, warn)
        # Calibrate has read the entries and has measured nothing.
        race("read")
        return held

    def writing(folder: Path, name: str, text: str, *, dir_fd: int) -> bool:
        # Calibrate has measured and has not written its file.
        race("write")
        return write_once(folder, name, text, dir_fd=dir_fd)

    monkeypatch.setattr("scribe.cli.read_entries", reading)
    monkeypatch.setattr("scribe.cli.write_once", writing)
    calibrated = runner.invoke(app, ["voices", "calibrate", str(calls)])

    refused = (
        f"scribe: another voices name, forget, calibrate or scan is using {voices}; "
        "run this again after it\n"
    )
    assert calibrated.exit_code == 0, calibrated.output
    assert during == [
        ("read", 2, refused, 2, refused, True),
        ("write", 2, refused, 2, refused, True),
    ], during
    assert len(list(voices.glob("calibration.*.json"))) == 1


def test_calibrate_run_while_forget_holds_the_library_exits_2_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This module loads without scribe.voices, as its red run at the base needs.
    from scribe.voices import calibration_in_use  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    during: list[tuple[int, str]] = []
    entered: list[bool] = []

    def racing(folder: Path, warn: Callable[[str], None] | None) -> tuple[str, Calibration] | None:
        # Forget has read Bob's entries and has deleted none of them.
        if not entered:
            entered.append(True)
            result = runner.invoke(app, ["voices", "calibrate", str(calls)])
            during.append((result.exit_code, result.output))
        return calibration_in_use(folder, warn)

    monkeypatch.setattr("scribe.cli.calibration_in_use", racing)
    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    refused = (
        f"scribe: another voices name, forget, calibrate or scan is using {voices}; "
        "run this again after it\n"
    )
    assert forgot.exit_code == 0, forgot.output
    assert during == [(2, refused)], during
    assert not list(voices.glob("calibration.*"))


def test_forget_deletes_the_temporaries_killed_writes_left_holding_a_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    (entry,) = voices.glob("*.voice.json")
    published = calls / ".b.voices.json.3.tmp"
    published.write_bytes(voices_path(second).read_bytes())
    # Cut inside the vector, so it parses as nothing.
    partial = voices / f".99.{entry.name}"
    partial.write_bytes(entry.read_bytes()[:400])

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert (published.exists(), partial.exists()) == (False, False)


def test_forget_reads_the_voice_of_an_entry_holding_a_field_it_does_not_know_and_no_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(2), axis(0)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    (entry,) = voices.glob("*.voice.json")
    held = cast("dict[str, object]", json.loads(entry.read_bytes()))
    entry.write_text(json.dumps({**held, "sync_revision": 1}), encoding="utf-8")
    forget = ["voices", "forget", "Bob", "--in", str(calls)]

    result = runner.invoke(app, forget)
    voiceless = voices / "bob.0123456789abcdef.voice.json"
    voiceless.write_text('{"name": "Bob"}', encoding="utf-8")
    stopped = runner.invoke(app, forget)

    assert (result.exit_code, stopped.exit_code) == (0, 2), result.output
    record = speakers_of(second)["Speaker 2"]
    assert (record["centroid"], record["reason"]) == (None, "forgotten")
    assert voiceless.exists()


def test_forget_averages_an_intact_conflict_copy_of_an_entry_whose_vector_is_cut_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [blend((0, 0.8), (5, 0.6)), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    (entry,) = voices.glob("*.voice.json")
    entry.with_name(entry.name.replace(".voice.json", " (1).voice.json")).write_bytes(
        entry.read_bytes()
    )
    held = cast("dict[str, object]", json.loads(entry.read_bytes()))
    entry.write_text(json.dumps({**held, "vector": []}), encoding="utf-8")

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    record = speakers_of(second)["Speaker 1"]
    assert (record["centroid"], record["reason"]) == (None, "forgotten")


def test_name_refuses_a_voices_file_of_other_audio_with_the_same_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(2), axis(3)], monkeypatch)
    voices_path(second).write_bytes(voices_path(first).read_bytes())

    result = _name(second, "Speaker 1", "Bea")

    assert result.exit_code == 2, result.output
    assert list(voices.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads through any mode bits")
def test_name_checks_conflict_copies_and_refuses_while_a_library_file_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    second = scanned(calls, "b", [axis(2), axis(3)], monkeypatch)
    kept = voices_path(first).read_bytes()
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    voices_path(first).write_bytes(kept)
    (entry,) = voices.glob("*.voice.json")
    copy = entry.rename(entry.with_name(entry.name.replace(".voice.json", " (1).voice.json")))

    robert = _name(first, "Speaker 1", "Robert")
    copy.chmod(0)
    try:
        upper = _name(second, "Speaker 1", "BOB")
    finally:
        copy.chmod(0o644)

    assert (robert.exit_code, upper.exit_code) == (2, 2), (robert.output, upper.output)
    assert list(voices.iterdir()) == [copy]


def test_name_rerun_finishes_with_its_entry_after_a_rename_of_it_or_the_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "call", [axis(0), axis(1)], monkeypatch)
    kept = voices_path(turns).read_bytes()
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    (entry,) = voices.glob("*.voice.json")
    renamed = entry.rename(voices / "bob.0000000000000000.voice.json")
    moved = turns.rename(turns.with_name("moved.turns.json"))
    voices_path(moved).write_bytes(kept)

    result = _name(moved, "Speaker 1", "Bob")

    assert result.exit_code == 0, result.output
    assert list(voices.iterdir()) == [renamed]
    named = {"name": "Bob", "by": "enrolled", "entry": renamed.name}
    assert speakers_of(moved)["Speaker 1"]["named"] == named


def test_forget_in_the_library_folder_takes_no_voices_file_there_for_an_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(voices, "a", [axis(0), axis(1)], monkeypatch)
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(voices)])

    assert result.exit_code == 0, result.output
    assert result.stderr.count("\n") == 1, result.stderr


def test_forget_deletes_no_entry_while_a_voices_file_does_not_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    path = voices_path(scanned(calls, "b", [axis(2), axis(0)], monkeypatch))
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    path.write_bytes(path.read_bytes()[:-3])

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 2, result.output
    assert len(entries(voices)) == 1


def test_forget_marks_the_record_named_as_the_person_forgotten_and_names_nobody(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "a", [axis(0), axis(1)], monkeypatch)
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0

    result = runner.invoke(app, ["voices", "forget", "bob", "--in", str(turns.parent)])

    assert result.exit_code == 0, result.output
    assert "deleted 1 entries and cleared 0 centroids" in result.stderr
    record = speakers_of(turns)["Speaker 1"]
    assert (record["centroid"], record["reason"], record["named"]) == (None, "forgotten", None)


def test_scan_writes_each_unnamed_speakers_centroid_with_its_model_and_speech(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    request = cast("dict[str, object]", json.loads(fake.requests[0]))
    assert (len(fake.requests), request["timeline"]) == (1, False)
    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text(encoding="utf-8")))
    assert stored["model"] == f"{MODEL}@{REVISION}"
    speakers = speakers_of(turns)
    assert sorted(speakers) == ["Speaker 1", "Speaker 2"]
    for label, voice in [("Speaker 1", axis(0)), ("Speaker 2", axis(1))]:
        record = speakers[label]
        assert (record["segments"], record["reason"]) == (16, None)
        assert close(record["seconds"], 16 * 2.9)
        assert close(record["centroid"], voice)


def test_scan_of_a_folder_with_one_current_and_one_stale_transcript_runs_one_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = stage(calls, "a", 2)
    second = stage(calls, "b", 2)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(first)]).exit_code == 0
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(calls)])

    assert result.exit_code == 0, result.output
    assert len(fake.requests) == 1
    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 1 current, 0 failed"]
    assert voices_path(second).exists()


def test_scan_of_a_moved_folder_reads_the_audio_beside_each_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    # The transcript's recorded audio path is absolute, and no longer exists.
    moved = (tmp_path / "Calls").rename(tmp_path / "Moved")
    monkeypatch.chdir(tmp_path)
    swap(monkeypatch, hearing([axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", "Moved"])

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    assert voices_path(moved / turns.name).exists()


def test_scan_reruns_a_voices_file_of_another_model_or_relabeled_turns_and_stores_split_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2, turns_each=31)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    first = speakers_of(turns)["Speaker 1"]
    assert (first["segments"], close(first["split_half"], 1.0)) == (30, True)
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text("utf-8")))
    stored["model"] = "another/model@0"
    voices_path(turns).write_text(json.dumps(stored), encoding="utf-8")
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    assert len(fake.requests) == 1

    # The same boundaries under another label: the label is in the fingerprint.
    relabeled = turns.read_text("utf-8").replace('"Speaker 1"', '"Ann"')
    turns.write_text(relabeled, encoding="utf-8")
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    assert len(fake.requests) == 2
    assert sorted(speakers_of(turns)) == ["Speaker 2"]


def test_scan_reruns_a_voices_file_that_names_no_schema_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text("utf-8")))
    del stored["schema_version"]
    voices_path(turns).write_text(json.dumps(stored), encoding="utf-8")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    assert len(fake.requests) == 1
    assert json.loads(voices_path(turns).read_text("utf-8"))["schema_version"] == 1


@pytest.mark.parametrize("label", ["Alice", "Speaker ?", "Speaker 01"])
def test_scan_reruns_a_voices_file_holding_a_label_the_scan_never_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    stored = cast("dict[str, list[dict[str, object]]]", json.loads(voices_path(turns).read_text()))
    stored["speakers"][0]["label"] = label
    voices_path(turns).write_text(json.dumps(stored), encoding="utf-8")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    assert len(fake.requests) == 1
    assert sorted(speakers_of(turns)) == ["Speaker 1", "Speaker 2"]


@pytest.mark.parametrize(
    ("dimension", "length", "first"),
    [
        pytest.param(256, 1, 1.0, id="short-centroid"),
        pytest.param(256, 256, math.nan, id="non-finite-value"),
        pytest.param(128, 256, 1.0, id="another-dimension"),
    ],
)
def test_scan_reruns_a_voices_file_holding_a_centroid_the_worker_never_gives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dimension: int, length: int, first: float
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    stored = cast("dict[str, object]", json.loads(voices_path(turns).read_text("utf-8")))
    record = cast("list[dict[str, list[float]]]", stored["speakers"])[0]
    stored["dimension"] = dimension
    record["centroid"] = [first, *record["centroid"][1:]][:length]
    voices_path(turns).write_text(json.dumps(stored), encoding="utf-8")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    assert len(fake.requests) == 1
    assert close(speakers_of(turns)["Speaker 1"]["centroid"], axis(0))


def test_scan_of_a_merged_call_embeds_the_app_tracks_words_in_its_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    stored = cast("dict[str, object]", json.loads(turns.read_text("utf-8")))
    source = cast("dict[str, object]", stored["source"])
    # Only the app track's source is the recording its words were heard in.
    stored["source"] = {"kind": "other", "ref": "merged"}
    words = cast("list[dict[str, object]]", stored["words"])
    for word in words:
        word["track"] = 1
    mic_source = {"kind": "audio", "ref": "mic.mp3"}
    mic = {"role": "mic", "label": "Me", "source": mic_source, "transcript_sha256": "0" * 64}
    app_side = {"role": "app", "source": source, "transcript_sha256": "1" * 64}
    stored["tracks"] = [mic, app_side]
    turns.write_text(json.dumps(stored), encoding="utf-8")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert len(fake.requests) == 1
    read = cast("dict[str, str]", json.loads(voices_path(turns).read_text("utf-8"))["audio"])
    assert read["ref"] == source["ref"]
    assert sorted(speakers_of(turns)) == ["Speaker 1", "Speaker 2"]
    stored["tracks"] = [mic, app_side, app_side]
    turns.write_text(json.dumps(stored), encoding="utf-8")
    voices_path(turns).unlink()
    again = runner.invoke(app, ["voices", "scan", str(turns)])
    assert again.stderr.splitlines()[0] == (
        f"scribe: voices scan: {turns}: a merged transcript needs exactly one app track"
    )


def test_scan_stores_a_thin_label_with_its_reason_and_no_centroid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2, turns_each=5)
    swap(monkeypatch, hearing([axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    record = speakers_of(turns)["Speaker 1"]
    assert (record["segments"], record["centroid"], record["reason"]) == (5, None, "thin")
    assert record["split_half"] is None


def test_scan_of_audio_whose_sha_mismatches_is_one_line_and_no_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage(calls, "call", 2)
    (calls / "call.mp3").write_bytes(b"a partly downloaded file")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: {calls / 'call.mp3'} is not the audio the transcript "
        "was made from",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert fake.calls == []
    assert not voices_path(turns).exists()


@pytest.mark.parametrize(
    "target",
    [
        pytest.param("b.turns.json", id="next-transcript"),
        pytest.param("a.turns.json", id="own-transcript"),
        pytest.param("a.mp3", id="own-audio"),
        pytest.param("b.voices.json", id="another-voices-file"),
    ],
)
def test_scan_refuses_a_voices_file_that_links_to_another_file_before_any_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first, second = stage(calls, "a", 2), stage(calls, "b", 2)
    link = voices_path(first)
    link.symlink_to(calls / target)
    kept = {path.name: path.read_bytes() for path in calls.iterdir() if path != link}
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(calls)])

    assert result.exit_code == 0, result.output
    assert {name: (calls / name).read_bytes() for name in kept} == kept
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {first}: the voices file {link} is not a regular file",
        "scribe: voices scan: 1 scanned, 0 current, 1 failed",
    ]
    assert len(fake.requests) == 1
    assert speakers_of(second)["Speaker 1"]["segments"] == 16
    assert link.is_symlink()


def test_scan_replaces_a_voices_link_made_during_the_embed_and_never_writes_through_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first, second = stage(calls, "a", 2), stage(calls, "b", 2)
    link = voices_path(first)
    kept = {path.name: path.read_bytes() for path in calls.iterdir()}
    fake = hearing([axis(0), axis(1)])
    run = fake.run

    def linking(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # After the scan checked the voices path, before it writes the file.
        if argv[0] != FFMPEG:
            link.symlink_to(second)
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", linking)
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(first)])

    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    assert {name: (calls / name).read_bytes() for name in kept} == kept
    assert not link.is_symlink()
    assert sorted(speakers_of(first)) == ["Speaker 1", "Speaker 2"]


def test_scan_of_audio_replaced_after_its_hash_is_one_line_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage(calls, "call", 2)
    audio = calls / "call.mp3"
    fake = hearing([axis(0), axis(1)])

    def replacing(path: Path) -> str:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        # A sync client replaces the recording just after the scan hashed it.
        audio.write_bytes(b"another recording")
        return digest

    monkeypatch.setattr("scribe.cli._sha256", replacing)
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: {audio} changed while the scan read it",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert not voices_path(turns).exists()
    assert fake.calls == []


def test_scan_decodes_the_bytes_it_hashed_though_the_audio_is_replaced_and_put_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = stage(calls, "call", 2)
    audio = calls / "call.mp3"
    hashed = audio.read_bytes()
    fake = hearing([axis(0), axis(1)])
    run = fake.run
    decoded: list[str] = []

    def replacing(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # Another recording while the decode reads, the hashed one back before the worker.
        if argv[0] == FFMPEG:
            audio.write_bytes(b"another recording")
            read = Path(argv[argv.index("-i") + 1]).read_bytes()
            decoded.append(hashlib.sha256(read).hexdigest())
        else:
            audio.write_bytes(hashed)
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", replacing)
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    stored = cast("dict[str, str]", json.loads(voices_path(turns).read_text("utf-8"))["audio"])
    assert (stored["ref"], decoded) == (str(audio), [stored["sha256"]])


def test_scan_keeps_the_voices_file_of_turns_relabeled_while_it_embedded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    other = tmp_path / "other"
    turns = stage(tmp_path / "Calls", "call", 2)
    fake = hearing([axis(0), axis(1)])
    run = fake.run
    later: list[Result] = []

    def relabeling(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        # The operator names Speaker 1 and a second scan finishes while this one embeds.
        if argv[0] != FFMPEG:
            relabeled = turns.read_text("utf-8").replace('"Speaker 1"', '"Lee"')
            turns.write_text(relabeled, encoding="utf-8")
            swap(monkeypatch, hearing([axis(0), axis(1)]))
            # Of another library, so the second scan takes no lock this scan holds.
            other.mkdir(exist_ok=True)
            monkeypatch.setenv("SCRIBE_VOICES_DIR", str(other))
            later.append(runner.invoke(app, ["voices", "scan", str(turns)]))
            monkeypatch.setenv("SCRIBE_VOICES_DIR", str(voices))
        return run(argv, env=env, timeout=timeout)

    monkeypatch.setattr(fake, "run", relabeling)
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert later[0].stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: the transcript changed while the scan read it",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert sorted(speakers_of(turns)) == ["Speaker 2"]


def test_scan_of_a_voices_path_that_is_a_pipe_is_one_line_and_never_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    pipe = voices_path(turns)
    os.mkfifo(pipe)
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    def blocked(*_: object) -> NoReturn:
        raise AssertionError("the scan blocked on the pipe")

    # Repeating, so each run that opens the pipe and waits ends rather than hangs.
    previous = signal.signal(signal.SIGALRM, blocked)
    signal.setitimer(signal.ITIMER_REAL, 10, 10)
    try:
        listed = runner.invoke(app, ["voices", "scan", "--dry-run", str(turns)])
        result = runner.invoke(app, ["voices", "scan", str(turns)])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)

    assert listed.exit_code == 0, listed.output
    assert listed.stdout.splitlines() == [str(turns)]
    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: the voices file {pipe} is not a regular file",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert fake.calls == []
    assert stat.S_ISFIFO(pipe.stat().st_mode)


def test_scan_of_an_unparsable_transcript_is_one_line_and_the_next_is_still_scanned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    good = stage(calls, "b", 2)
    broken = calls / "a.turns.json"
    broken.write_text("{not json", encoding="utf-8")
    ignored = calls / "b (2).turns.json"
    ignored.write_text("{not json", encoding="utf-8")
    swap(monkeypatch, hearing([axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", str(calls)])

    assert result.exit_code == 0, result.output
    lines = result.stderr.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith(f"scribe: voices scan: {broken}: ")
    assert lines[1] == "scribe: voices scan: 1 scanned, 0 current, 1 failed"
    assert voices_path(good).exists()
    other = tmp_path / "notes.txt"
    other.write_text("x", encoding="utf-8")
    refused = runner.invoke(app, ["voices", "scan", str(calls), str(other)])
    assert refused.exit_code == 2
    assert refused.stderr.splitlines() == [
        f"scribe: {other} is neither a *.turns.json file nor a folder"
    ]


def test_scan_dry_run_lists_what_it_would_scan_and_writes_and_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", "--dry-run", str(turns)])

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [str(turns)]
    assert result.stderr.splitlines() == ["scribe: voices scan: 1 to scan, 0.03 hours of audio"]
    assert fake.calls == []
    assert not voices_path(turns).exists()


def test_scan_takes_a_transcript_named_two_ways_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    monkeypatch.chdir(tmp_path)
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)
    named = ["Calls/call.turns.json", str(turns), "Calls"]

    listed = runner.invoke(app, ["voices", "scan", "--dry-run", *named])
    result = runner.invoke(app, ["voices", "scan", *named])

    assert listed.stdout.splitlines() == ["Calls/call.turns.json"]
    assert listed.stderr.splitlines() == ["scribe: voices scan: 1 to scan, 0.03 hours of audio"]
    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    assert len(fake.requests) == 1


def test_scan_dry_run_counts_the_duration_else_the_last_words_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    for name, duration in [("a", 7200.0), ("b", None)]:
        turns = stage(calls, name, 2)
        stored = cast("dict[str, object]", json.loads(turns.read_text("utf-8")))
        turns.write_text(json.dumps({**stored, "duration": duration}), encoding="utf-8")
    swap(monkeypatch, hearing([axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", "--dry-run", str(calls)])

    assert result.exit_code == 0, result.output
    # 7200 s, then 95.9 s, where b's last word ends.
    assert result.stderr.splitlines() == ["scribe: voices scan: 2 to scan, 2.03 hours of audio"]


def test_scan_aligns_a_turn_of_one_empty_word_as_turns_writes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    staged = turns.with_name("call.json")
    stored = cast("dict[str, list[dict[str, object]]]", json.loads(staged.read_text("utf-8")))
    stored["words"].append({"text": "", "start": 96.0, "end": 96.9, "speaker": 2})
    staged.write_text(json.dumps(stored), encoding="utf-8")
    rendered = ["turns", str(staged), "--no-llm-speakers", "--no-audio-speakers"]
    assert runner.invoke(app, rendered).exit_code == 0
    last = cast("list[dict[str, object]]", json.loads(turns.read_text("utf-8"))["turns"])[-1]
    assert (last["speaker"], last["text"]) == ("Speaker 3", "")
    swap(monkeypatch, hearing([axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.stderr.splitlines() == ["scribe: voices scan: 1 scanned, 0 current, 0 failed"]
    assert sorted(speakers_of(turns)) == ["Speaker 1", "Speaker 2", "Speaker 3"]


def test_scan_of_a_misaligned_transcript_is_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    stored = cast("dict[str, list[dict[str, object]]]", json.loads(turns.read_text("utf-8")))
    stored["turns"][0]["text"] = "not the words"
    turns.write_text(json.dumps(stored), encoding="utf-8")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: turn 1 is not made of the words that follow",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert fake.calls == []


def test_scan_of_a_speaker_number_too_long_to_read_is_one_line_and_the_scan_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first, second = stage(calls, "a", 2), stage(calls, "b", 2)
    stored = cast("dict[str, list[dict[str, object]]]", json.loads(first.read_text("utf-8")))
    # More digits than Python reads as an int by default (4300).
    stored["turns"][0]["speaker"] = "Speaker " + "1" * 4301
    first.write_text(json.dumps(stored), encoding="utf-8")
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    # PYTHONINTMAXSTRDIGITS or -X int_max_str_digits can set another limit.
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        result = runner.invoke(app, ["voices", "scan", str(calls)])
    finally:
        sys.set_int_max_str_digits(limit)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {first}: a speaker number of 4301 digits is too large",
        "scribe: voices scan: 1 scanned, 0 current, 1 failed",
    ]
    assert voices_path(second).exists()


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS file names are always UTF-8")
def test_scan_of_audio_whose_path_utf8_cannot_carry_is_one_line_and_the_scan_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    first, second = stage(tmp_path / "A", "a", 2), stage(tmp_path / "B", "b", 2)
    # The byte decodes to a lone surrogate, which the voices file's audio path cannot carry.
    moved = (tmp_path / "A").rename(os.fsdecode(os.fsencode(tmp_path) + b"/\xff"))
    swap(monkeypatch, hearing([axis(0), axis(1)]))

    result = runner.invoke(app, ["voices", "scan", str(moved), str(second)])

    assert result.exit_code == 0, result.output
    lines = result.stderr.splitlines()
    # The stream writes the surrogate as an escape, so the line holds the name, not the path.
    assert f"/{first.name}: cannot write " in lines[0]
    assert lines[1:] == ["scribe: voices scan: 1 scanned, 0 current, 1 failed"]
    assert not [path for path in moved.iterdir() if path.name.endswith((".voices.json", ".tmp"))]
    assert voices_path(second).exists()


def test_scan_of_a_failing_worker_is_one_line_per_transcript_and_the_scan_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first, second = stage(calls, "a", 2), stage(calls, "b", 2)
    fake = FakeWorker(returncode=1, stderr="Traceback\nboom\nRuntimeError: out of memory\n")
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(calls)])

    assert result.exit_code == 0, result.output
    said = "the diarizer exited 1: Traceback boom RuntimeError: out of memory"
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {first}: {said}",
        f"scribe: voices scan: {second}: {said}",
        "scribe: voices scan: 0 scanned, 0 current, 2 failed",
    ]
    assert len(fake.requests) == 2


@pytest.mark.parametrize(
    ("change", "said"),
    [
        pytest.param(
            {"source": {"kind": "other", "ref": "call.mp3"}},
            "the transcript names no source audio",
            id="no-source-audio",
        ),
        pytest.param(
            {"source": {"kind": "audio", "ref": "call.mp3"}},
            "the source audio has no recorded sha256",
            id="no-sha256",
        ),
        pytest.param(
            {"source": {"kind": "audio", "ref": "TMP/gone/lost.mp3", "sha256": "0" * 64}},
            "the source audio lost.mp3 is not found",
            id="missing-audio",
        ),
        pytest.param({"words": []}, "the transcript has no words", id="turns-but-no-words"),
        pytest.param(
            {"words": [], "turns": []}, "the transcript has no words", id="no-turns-no-words"
        ),
    ],
)
def test_scan_of_a_transcript_it_cannot_embed_is_one_line_before_any_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, object], said: str
) -> None:
    library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "call", 2)
    stored = cast("dict[str, object]", json.loads(turns.read_text("utf-8")))
    # Under tmp_path: an absolute path elsewhere could name a file this host holds.
    changed = json.dumps({**stored, **change}).replace('"TMP/', f'"{tmp_path}/')
    turns.write_text(changed, encoding="utf-8")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(turns)])

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [
        f"scribe: voices scan: {turns}: {said}",
        "scribe: voices scan: 0 scanned, 0 current, 1 failed",
    ]
    assert fake.calls == []
    assert not voices_path(turns).exists()


def test_scan_with_the_setting_unset_exits_2_with_the_gate_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SCRIBE_VOICES_DIR", raising=False)

    result = runner.invoke(app, ["voices", "scan", str(tmp_path / "x.turns.json")])

    assert result.stderr.splitlines() == [f"scribe: {_NOT_SET}"]
    assert result.exit_code == 2


def test_voices_without_an_absolute_library_folder_exits_2_naming_the_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [
        (None, _NOT_SET),
        ("", _NOT_SET),
        ("voices", "SCRIBE_VOICES_DIR must be an absolute path, not voices"),
    ]
    for setting, said in cases:
        if setting is None:
            monkeypatch.delenv("SCRIBE_VOICES_DIR", raising=False)
        else:
            monkeypatch.setenv("SCRIBE_VOICES_DIR", setting)

        result = runner.invoke(app, ["voices"])

        assert result.stderr.splitlines() == [f"scribe: {said}"]
        assert result.exit_code == 2


def test_voices_with_a_library_that_is_no_folder_exits_2_naming_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    nowhere = tmp_path / "nowhere"
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(nowhere))

    result = runner.invoke(app, ["voices"])

    assert result.stderr.splitlines() == [
        f"scribe: SCRIBE_VOICES_DIR names {nowhere}, which is not a folder"
    ]
    assert result.exit_code == 2


def test_voices_with_a_library_path_the_system_cannot_stat_exits_2_naming_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A component longer than any file system allows: stat fails with ENAMETOOLONG.
    too_long = "/" + "a" * 300
    monkeypatch.setenv("SCRIBE_VOICES_DIR", too_long)

    result = runner.invoke(app, ["voices"])

    assert result.stderr.splitlines() == [
        f"scribe: SCRIBE_VOICES_DIR names {too_long}, which is not a folder"
    ]
    assert result.exit_code == 2


def test_voices_with_a_library_prints_the_group_help_and_exits_0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path))

    result = runner.invoke(app, ["voices"])

    assert result.exit_code == 0
    assert "Usage: " in result.stdout
    assert "voices" in result.stdout


def test_voices_help_without_a_library_prints_the_group_help_and_exits_0() -> None:
    result = runner.invoke(app, ["voices", "--help"])

    assert result.exit_code == 0
    assert result.stderr == ""
    assert "Usage: " in result.stdout
    assert "SCRIBE_VOICES_DIR" in result.stdout


def test_voices_help_describes_the_group_without_promising_a_command_it_lacks() -> None:
    result = runner.invoke(app, ["voices", "--help"])

    shown = " ".join(result.stdout.split())
    assert "The voice library's commands; off unless SCRIBE_VOICES_DIR names its folder." in shown
    assert "Name speakers" not in shown


def test_configured_is_none_unset_the_folder_set_and_refuses_a_bad_setting(
    tmp_path: Path,
) -> None:
    # The base has no scribe.voices: imported at the top, it stops this file collecting there.
    from scribe.voices import configured  # noqa: PLC0415  # see above

    assert configured({"SCRIBE_VOICES_DIR": str(tmp_path)}) == tmp_path
    assert configured({}) is None
    assert configured({"SCRIBE_VOICES_DIR": ""}) is None
    refused = [
        ("voices", "must be an absolute path, not voices"),
        (str(tmp_path / "nowhere"), "which is not a folder"),
    ]
    for setting, said in refused:
        with pytest.raises(InputValidationError, match=said):
            configured({"SCRIBE_VOICES_DIR": setting})


def test_this_file_loads_without_scribe_voices_as_its_red_run_at_the_base_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "scribe.voices", cast("ModuleType", None))
    spec = importlib.util.spec_from_file_location("voices_tests_at_the_base", __file__)
    assert spec is not None
    assert spec.loader is not None

    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_the_suite_runs_without_a_voice_library_setting() -> None:
    setting = os.environ.get("SCRIBE_VOICES_DIR")

    assert setting is None


def test_no_scan_here_hands_the_fake_worker_the_callers_hugging_face_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No token is set here: monkeypatch reads the caller's own to put it back.
    library(tmp_path, monkeypatch)
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = runner.invoke(app, ["voices", "scan", str(stage(tmp_path / "Calls", "call", 2))])

    assert result.exit_code == 0, result.output
    assert fake.envs
    assert all(env == {"PATH": "/opt/nowhere/bin"} for env in fake.envs)


class _Watched(MutableMapping[str, str]):
    """An environment that records each read of a name holding TOKEN."""

    def __init__(self, held: dict[str, str]) -> None:
        self.held = held
        self.read: list[str] = []

    @override
    def __getitem__(self, key: str) -> str:
        if "TOKEN" in key:
            self.read.append(key)
        return self.held[key]

    @override
    def __setitem__(self, key: str, value: str) -> None:
        self.held[key] = value

    @override
    def __delitem__(self, key: str) -> None:
        del self.held[key]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self.held)

    @override
    def __len__(self) -> int:
        return len(self.held)


def test_the_fake_worker_token_test_reads_no_token_of_the_caller(tmp_path: Path) -> None:
    caller = _Watched({"HF_TOKEN": "hf_of_the_caller", "HOME": str(tmp_path)})

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(os, "environ", caller)
        test_no_scan_here_hands_the_fake_worker_the_callers_hugging_face_token(tmp_path, patched)

    assert caller.read == []


def test_readme_names_the_voices_setting_and_its_exit_code() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    heading = "## Name speakers from their voices"
    assert heading in readme
    section = readme.split(heading, 1)[1].split("\n## ", 1)[0]

    assert "`SCRIBE_VOICES_DIR`" in section
    assert "exits 2" in section


def test_readme_describes_the_scan_its_file_and_its_fields() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Name speakers from their voices", 1)[1].split("\n## ", 1)[0]

    for text in ("voices scan PATH...", "NAME.voices.json", "turns_fingerprint", "--dry-run"):
        assert text in section


def test_readme_describes_the_four_library_commands_and_what_a_forget_leaves() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Name speakers from their voices", 1)[1].split("\n## ", 1)[0]

    for text in (
        "voices name TRANSCRIPT LABEL PERSON",
        "voices list",
        "voices show TRANSCRIPT",
        "voices forget NAME --in FOLDER...",
        "SLUG.ID.voice.json",
        "trash and version history",
    ):
        assert text in " ".join(section.split())


def test_readme_describes_what_calibrate_measures_and_its_floor() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Name speakers from their voices", 1)[1].split("\n## ", 1)[0]

    for text in (
        "voices calibrate FOLDER...",
        "calibration.STAMP.SHA8.json",
        "0.60",
        "most certain pairs",
    ):
        assert text in " ".join(section.split())


def test_calibrate_never_rewrites_a_calibration_file_that_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    calls.mkdir()
    monkeypatch.setattr("scribe.cli.now", lambda: "2026-03-01T00:00:00Z")
    assert runner.invoke(app, ["voices", "calibrate", str(calls)]).exit_code == 0
    (written,) = voices.glob("calibration.*.json")
    written.write_text("{}", encoding="utf-8")

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    assert written.read_text(encoding="utf-8") == "{}"


def test_the_threshold_is_the_rule_alone_from_200_certain_impostor_pairs() -> None:
    # A name the base lacks: a top-level import would stop this module loading there.
    from scribe.voices import threshold  # noqa: PLC0415 - see above

    low = [0.1] * 200

    assert threshold(low[:199], [0.1]) == (0.60, False)
    top, ruled = threshold(low, [0.1])
    assert close(top, 0.12)
    assert ruled


def test_the_margin_is_the_fifth_percentile_from_20_certain_genuine_pairs() -> None:
    # A name the base lacks: a top-level import would stop this module loading there.
    from scribe.voices import margin  # noqa: PLC0415 - see above

    margins = [0.3, 0.4]

    assert margin([0.9] * 19, margins) == (0.05, False)
    assert margin([0.9] * 20, margins[:1]) == (0.05, False)
    spread, percentile = margin([0.9] * 20, margins)
    assert close(spread, 0.305)
    assert percentile


def test_calibrate_refuses_an_entry_of_a_kind_it_does_not_know(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Names the base lacks: a top-level import would stop this module loading there.
    from scribe.voices import (  # noqa: PLC0415 - see above
        certain_impostor_pairs,
        genuine_scores,
        read_entries,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _name_each(scanned(calls, "call", [axis(0), axis(2)], monkeypatch), ["Bob"])
    warned: list[str] = []
    # Validation refuses a kind EntryKind lacks, so one gets here only as an unvalidated copy.
    odd = [
        (name, entry.model_copy(update={"kind": "guest"}))
        for name, entry in read_entries(voices, warned.append)
    ]

    def odd_entries(_folder: Path, _warn: Callable[[str], None]) -> list[tuple[str, VoiceEntry]]:
        return odd

    monkeypatch.setattr("scribe.cli.read_entries", odd_entries)

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert isinstance(result.exception, AssertionError), result.output
    for scored in (certain_impostor_pairs, genuine_scores):
        with pytest.raises(AssertionError, match="unreachable"):
            scored([entry for _, entry in odd])


def _self_entry(vector: list[float], host: str, enrolled_at: str, sha: str) -> VoiceEntry:
    # Names the base lacks: a top-level import would stop this module loading there.
    from scribe.voices import (  # noqa: PLC0415 - see above
        DIMENSION,
        VoiceEntry,
        VoiceSource,
        model_key,
    )

    return VoiceEntry(
        schema_version=1,
        name="Me",
        kind="self",
        model=model_key(),
        package="scribe",
        dimension=DIMENSION,
        vector=vector,
        seconds=10.0,
        segments=5,
        source=VoiceSource(
            transcript="call.md", audio_sha256=sha * 64, label="Me", intervals=[(0.0, 1.0)]
        ),
        enrolled_at=enrolled_at,
        host=host,
    )


def _seeds() -> list[VoiceEntry]:
    near = [blend((0, 1.0)), blend((0, 0.9), (1, math.sqrt(0.19))), blend((0, 0.9), (2, 0.4359))]
    return [
        _self_entry(vector, "mac", f"2026-01-0{at}T00:00:00Z", str(at))
        for at, vector in enumerate(near, start=1)
    ]


def test_count_self_counts_three_agreeing_seeds_and_holds_a_fourth_below_t() -> None:
    from scribe.voices import count_self, counted_self  # noqa: PLC0415 - see above

    seeds = _seeds()
    fourth = _self_entry(axis(3), "mac", "2026-01-04T00:00:00Z", "4")

    counted, held = count_self([*seeds, fourth], 0.60, ())

    assert [entry.source.audio_sha256[0] for entry in counted] == ["1", "2", "3"]
    assert [(entry.source.audio_sha256[0], why) for entry, why in held] == [
        ("4", "below T against the self prototype (0.00)")
    ]
    uncounted, everyone = counted_self(seeds, None)
    assert uncounted == []
    assert {why for _, why in everyone} == {"uncalibrated"}


def test_count_self_holds_every_entry_while_the_first_three_disagree_or_fewer_are_seeds() -> None:
    from scribe.voices import count_self  # noqa: PLC0415 - see above

    seeds = _seeds()
    apart = [
        seeds[0],
        seeds[1].model_copy(update={"vector": axis(1)}),
        seeds[2].model_copy(update={"vector": axis(2)}),
    ]

    counted, held = count_self(
        [*apart, _self_entry(axis(0), "mac", "2026-01-04T00:00:00Z", "4")], 0.6, ()
    )
    assert counted == []
    assert {why for _, why in held} == {"the first 3 disagree (lowest pair 0.00)"}
    assert len(held) == 4
    _, seeding = count_self(seeds[:2], 0.6, ())
    assert {why for _, why in seeding} == {"seeding: 2 of 3"}


def test_count_self_holds_another_hosts_entry_until_its_host_is_measured() -> None:
    from scribe.voices import count_self  # noqa: PLC0415 - see above

    other = _self_entry(
        blend((0, 0.95), (4, math.sqrt(1 - 0.95**2))), "akms25", "2026-02-01T00:00:00Z", "5"
    )
    entries = [*_seeds(), other]

    _, unmeasured = count_self(entries, 0.60, ())
    counted, measured = count_self(entries, 0.60, ["akms25"])

    assert [why for _, why in unmeasured] == ["made on akms25, no cross-host measurement yet"]
    assert other in counted
    assert measured == []


def test_count_self_holds_another_hosts_entry_as_seeding_under_three_home_entries() -> None:
    from scribe.voices import count_self  # noqa: PLC0415 - see above

    seeds = _seeds()
    other = _self_entry(seeds[0].vector, "pc", "2026-01-05T00:00:00Z", "9")

    counted, held = count_self([*seeds[:2], other], 0.60, ["pc"])

    assert counted == []
    assert [(entry.host, why) for entry, why in held] == [
        ("mac", "seeding: 2 of 3"),
        ("mac", "seeding: 2 of 3"),
        ("pc", "seeding: 2 of 3"),
    ]


def _clock(monkeypatch: pytest.MonkeyPatch, host: str, start: int = 1) -> None:
    """Make the next scans and calibrations come from `host`, a minute apart from `start`."""
    ticks = iter(range(start, 60))
    monkeypatch.setattr("scribe.cli.this_host", lambda: host)
    monkeypatch.setattr("scribe.cli.now", lambda: f"2026-03-01T00:{next(ticks):02d}:00Z")


def _enroll_me(
    calls: Path, name: str, vector: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = stage_call(calls, name, 2)
    swap(monkeypatch, hearing([vector, axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0


def test_list_holds_an_other_hosts_self_entry_until_a_calibration_records_its_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    mine = blend((0, 0.5), (5, math.sqrt(0.75)))
    _clock(monkeypatch, "mac")
    for name in ("c1", "c2", "c3"):
        _enroll_me(calls, name, mine, monkeypatch)
    assert runner.invoke(app, ["voices", "calibrate", str(calls)]).exit_code == 0
    _clock(monkeypatch, "akms25", 20)
    _enroll_me(calls, "c4", mine, monkeypatch)

    held = runner.invoke(app, ["voices", "list"])
    assert held.exit_code == 0, held.output
    assert held.stdout.splitlines() == [
        "Me (self): 4 entries, 185.6 s of speech; "
        "1 held: made on akms25, no cross-host measurement yet"
    ]
    assert runner.invoke(app, ["voices", "calibrate", str(calls)]).exit_code == 0
    listed = runner.invoke(app, ["voices", "list"])

    newest = cast(
        "dict[str, dict[str, dict[str, object]]]",
        json.loads(sorted(voices.glob("calibration.*.json"))[-1].read_text(encoding="utf-8")),
    )
    assert newest["cross_host_self"]["akms25"]["count"] == 1
    assert listed.stdout.splitlines() == ["Me (self): 4 entries, 185.6 s of speech"]


def test_calibrate_reports_echo_and_leaves_t_unchanged_by_the_self_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    mine = blend((0, 0.5), (5, math.sqrt(0.75)))
    _clock(monkeypatch, "mac")
    for name in ("c1", "c2", "c3"):
        _enroll_me(calls, name, mine, monkeypatch)

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    made = _calibrated(voices)
    echo = cast("dict[str, object]", cast("dict[str, object]", made["kinds"])["echo"])
    assert echo["count"] == 6
    assert close(echo["max"], 0.5)
    assert close(made["T"], 0.60)
    assert made["certain_pairs"] == 3
    assert made["cross_host_self"] == {}


def test_calibrate_counts_only_the_seed_hosts_self_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    mine = blend((0, 0.5), (5, math.sqrt(0.75)))
    _clock(monkeypatch, "mac")
    for name in ("c1", "c2", "c3"):
        _enroll_me(calls, name, mine, monkeypatch)
    _clock(monkeypatch, "akms25", 20)
    _enroll_me(calls, "c4", mine, monkeypatch)

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    made = _calibrated(voices)
    assert made["certain_pairs"] == 3
    assert cast("dict[str, dict[str, object]]", made["cross_host_self"])["akms25"]["count"] == 1


def test_calibrate_counts_the_self_entries_with_the_new_t(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _clock(monkeypatch, "mac")
    # Bob and Carol score 0.70, so T is 0.72; the self entries agree pairwise at 0.66.
    first = scanned(calls, "call1", [axis(10), axis(12)], monkeypatch)
    carol = blend((10, 0.7), (11, math.sqrt(0.51)))
    second = scanned(calls, "call2", [carol, axis(13)], monkeypatch)
    _name_each(first, ["Bob"])
    _name_each(second, ["Carol"])
    for at, name in enumerate(("c1", "c2", "c3")):
        near = blend((20, math.sqrt(0.66)), (21 + at, math.sqrt(0.34)))
        _enroll_me(calls, name, near, monkeypatch)

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])
    listed = runner.invoke(app, ["voices", "list"])

    assert result.exit_code == 0, result.output
    made = _calibrated(voices)
    assert close(made["T"], 0.72)
    assert made["certain_pairs"] == 1
    assert listed.stdout.splitlines()[-1].endswith(
        "; 3 held: the first 3 disagree (lowest pair 0.66)"
    )


def test_calibrate_leaves_a_voices_file_with_no_mic_record_out_of_the_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    mine = blend((0, 0.5), (5, math.sqrt(0.75)))
    _clock(monkeypatch, "mac")
    for name in ("c1", "c2", "c3"):
        _enroll_me(calls, name, mine, monkeypatch)
    # The operator's own voice in a recording with no mic side is no echo.
    scanned(calls, "plain", [mine, axis(8)], monkeypatch)

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    echo = cast("dict[str, dict[str, object]]", _calibrated(voices)["kinds"])["echo"]
    assert echo["count"] == 6
    assert close(echo["max"], 0.5)


def test_forget_cut_is_the_floor_or_a_lower_t() -> None:
    from scribe.voices import forget_cut  # noqa: PLC0415 - see above

    assert forget_cut(None) == 0.60
    assert forget_cut(_calibration(0.57)) == 0.57
    assert forget_cut(_calibration(0.72)) == 0.60


def _calibration(top: float) -> Calibration:
    from scribe.voices import Calibration, stats  # noqa: PLC0415 - see above

    return Calibration.model_validate(
        {
            "schema_version": 1,
            "model": "x",
            "rule_version": 1,
            "made_at": "2026-01-01T00:00:00Z",
            "host": "h",
            "T": top,
            "M": 0.05,
            "certain_pairs": 1,
            "kinds": dict.fromkeys(
                ("certain_impostor", "proxy_impostor", "certain_genuine", "margin", "echo"),
                stats([]).model_dump(),
            ),
            "proxy_dropped": 0,
            "cross_host_self": {},
            "inputs": {"voices_files": 0, "entries": 0},
        }
    )


def test_forget_clears_at_the_t_of_the_calibration_in_use_when_that_is_below_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import calibration_name, model_key  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    between = blend((0, 0.58), (5, math.sqrt(1 - 0.58**2)))
    second = scanned(calls, "b", [between, axis(7)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    low = _calibration(0.57).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / calibration_name(low.made_at, text)).write_text(text, encoding="utf-8")

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert speakers_of(second)["Speaker 1"]["reason"] == "forgotten"


def test_forget_clears_at_a_lower_t_only_in_voices_files_of_the_calibrations_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import (  # noqa: PLC0415 - see above
        calibration_name,
        entry_file_name,
        model_key,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    between = blend((0, 0.58), (5, math.sqrt(1 - 0.58**2)))
    second = scanned(calls, "b", [between, axis(7)], monkeypatch)
    other = scanned(calls, "c", [between, axis(8)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    # Bob under another model, whose voices file scores 0.58 against him there too.
    (path,) = voices.glob("bob.*.voice.json")
    held = cast("dict[str, dict[str, object]]", json.loads(path.read_text(encoding="utf-8")))
    archived = entry_file_name("Bob", str(held["source"]["audio_sha256"]), "pyannote/other@v9")
    (voices / archived).write_text(json.dumps({**held, "model": "pyannote/other@v9"}), "utf-8")
    stored = cast("dict[str, object]", json.loads(voices_path(other).read_text(encoding="utf-8")))
    voices_path(other).write_text(json.dumps({**stored, "model": "pyannote/other@v9"}), "utf-8")
    low = _calibration(0.57).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / calibration_name(low.made_at, text)).write_text(text, encoding="utf-8")

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert speakers_of(second)["Speaker 1"]["reason"] == "forgotten"
    kept = speakers_of(other)["Speaker 1"]
    assert close(kept["centroid"], between)
    assert kept["reason"] is None


def _counted_self_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Write Me's entries and a T of 0.60, scan a call, and return its folder and turns.

    Its Speaker 1 scores 0.70 against the counted self prototype and 0.58 against the mean
    of all seven entries; its Speaker 2 is nobody's.
    """
    from scribe.voices import (  # noqa: PLC0415 - see above
        calibration_name,
        entry_file_name,
        model_key,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    # Three seeds on axis 0 count; four orthogonal Me entries are held, and pull the mean of all.
    seeds = [_self_entry(axis(0), "mac", f"2026-01-0{at}T00:00:00Z", str(at)) for at in (1, 2, 3)]
    held = [
        _self_entry(axis(at), "mac", f"2026-01-0{at + 3}T00:00:00Z", str(at + 3))
        for at in range(1, 5)
    ]
    for entry in [*seeds, *held]:
        name = entry_file_name("Me", entry.source.audio_sha256, entry.model, "self")
        (voices / name).write_text(entry.model_dump_json(), encoding="utf-8")
    low = _calibration(0.60).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / calibration_name(low.made_at, text)).write_text(text, encoding="utf-8")
    near = blend((0, 0.7), (7, math.sqrt(0.51)))
    return calls, scanned(calls, "a", [near, axis(9)], monkeypatch)


def test_forget_of_a_self_name_clears_a_centroid_at_the_cut_against_the_counted_self_prototype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, turns = _counted_self_call(tmp_path, monkeypatch)

    result = runner.invoke(app, ["voices", "forget", "Me", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    speakers = speakers_of(turns)
    assert speakers["Speaker 1"]["reason"] == "forgotten"
    assert speakers["Speaker 2"]["reason"] is None


def test_forget_of_a_self_name_counts_its_seeds_from_the_one_read_it_deletes_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, turns = _counted_self_call(tmp_path, monkeypatch)
    read: set[Path] = set()

    # An entry a sync replaces after the forget read it may not read again.
    def once(path: Path, option: str) -> bytes:
        if path.name.endswith(".voice.json") and path in read:
            raise InputValidationError(f"cannot read {option} {path}: it changed")
        read.add(path)
        return read_regular_bytes(path, option)

    monkeypatch.setattr("scribe.cli.read_regular_bytes", once)
    monkeypatch.setattr("scribe.voices.read_regular_bytes", once)

    result = runner.invoke(app, ["voices", "forget", "Me", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert speakers_of(turns)["Speaker 1"]["reason"] == "forgotten"


def test_forget_of_a_named_name_lists_the_library_no_more_once_it_read_every_file_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import calibration_name, model_key  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    named = scanned(calls, "a", [axis(0), axis(9)], monkeypatch)
    assert _name(named, "Speaker 1", "Bob").exit_code == 0
    turns = scanned(calls, "b", [axis(0), axis(9)], monkeypatch)
    low = _calibration(0.60).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / calibration_name(low.made_at, text)).write_text(text, encoding="utf-8")
    (entry,) = voices.glob("*.voice.json")
    unread = set(voices.iterdir())
    listing = Path.iterdir

    def reading(path: Path, option: str) -> bytes:
        unread.discard(path)
        return read_regular_bytes(path, option)

    # A library a sync takes away once the forget has read all of it.
    def listed(folder: Path) -> Iterator[Path]:
        if folder == voices and not unread:
            raise OSError(f"cannot list {folder}")
        return listing(folder)

    monkeypatch.setattr("scribe.cli.read_regular_bytes", reading)
    monkeypatch.setattr("scribe.voices.read_regular_bytes", reading)
    monkeypatch.setattr(Path, "iterdir", listed)

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert not entry.exists()
    assert speakers_of(turns)["Speaker 1"]["reason"] == "forgotten"


def test_forget_of_a_self_name_deletes_its_entries_when_a_seed_pair_score_is_not_a_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import (  # noqa: PLC0415 - see above
        calibration_name,
        entry_file_name,
        model_key,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    # The first pair scores nan, so no self entry can be counted.
    vectors = [[1e200, 1e200] + [0.0] * 254, [1e200, -1e200] + [0.0] * 254, axis(2)]
    for entry, vector in zip(_seeds(), vectors, strict=True):
        name = entry_file_name(entry.name, entry.source.audio_sha256, entry.model, "self")
        (voices / name).write_text(entry.model_copy(update={"vector": vector}).model_dump_json())
    low = _calibration(0.6).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / calibration_name(low.made_at, text)).write_text(text, encoding="utf-8")
    turns = scanned(calls, "a", [axis(2), axis(9)], monkeypatch)

    result = runner.invoke(app, ["voices", "forget", "Me", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert not list(voices.glob("*.voice.json"))
    speakers = speakers_of(turns)
    assert speakers["Speaker 1"]["reason"] == "forgotten"
    assert speakers["Speaker 2"]["reason"] is None


def test_forget_of_a_self_name_clears_a_voices_file_before_a_link_to_it_that_sorts_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, turns = _counted_self_call(tmp_path, monkeypatch)
    copy = scanned(calls, "b", [axis(0), axis(9)], monkeypatch)
    # Only the counted self prototype clears the centroid the link reads, and a link is not
    # rewritten.
    link = calls / "0.voices.json"
    link.symlink_to(voices_path(turns))

    result = runner.invoke(app, ["voices", "forget", "Me", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert speakers_of(turns)["Speaker 1"]["reason"] == "forgotten"
    assert speakers_of(copy)["Speaker 1"]["reason"] == "forgotten"
    assert link.is_symlink()


def test_forget_stops_before_it_clears_or_deletes_on_an_entry_kind_it_does_not_know(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import (  # noqa: PLC0415 - see above
        current_entries,
        entry_file_name,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    entry = _self_entry(axis(0), "mac", "2026-01-01T00:00:00Z", "1")
    name = entry_file_name("Me", entry.source.audio_sha256, entry.model, "self")
    (voices / name).write_text(entry.model_dump_json(), encoding="utf-8")
    turns = scanned(calls, "a", [axis(0), axis(9)], monkeypatch)

    # No file carries a kind outside EntryKind past the load, so the read hands one in.
    def unknown(found: Sequence[tuple[str, VoiceEntry]]) -> list[VoiceEntry]:
        return [held.model_copy(update={"kind": "guest"}) for held in current_entries(found)]

    monkeypatch.setattr("scribe.cli.current_entries", unknown)

    result = runner.invoke(app, ["voices", "forget", "Me", "--in", str(calls)])

    assert isinstance(result.exception, AssertionError), result.output
    assert "'guest'" in str(result.exception)
    assert list(voices.glob("*.voice.json"))
    assert speakers_of(turns)["Speaker 1"]["reason"] is None


def test_list_warns_of_a_calibration_or_entry_it_skips_without_quoting_their_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import entry_file_name, model_key  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    marker = "marker-5a1d"
    held = _calibration(0.6).model_copy(update={"model": model_key()}).model_dump()
    calibration = voices / "calibration.20260501T000000Z.0badf00d.json"
    calibration.write_text(json.dumps({**held, "api_key": marker}), encoding="utf-8")
    entry = voices / entry_file_name("Ann", "a" * 64, model_key())
    entry.write_text(f'{{"name": "{marker}", "vector": [1e400', encoding="utf-8")

    result = runner.invoke(app, ["voices", "list"])

    assert result.exit_code == 0, result.output
    assert marker not in result.stderr
    assert [line.split(": ")[2] for line in result.stderr.splitlines()] == [
        f"skipped {entry.name}",
        f"skipped {calibration.name}",
    ]


def test_genuine_scores_count_a_recording_once_for_a_named_and_a_counted_self_entry_of_it() -> None:
    from scribe.voices import genuine_scores  # noqa: PLC0415 - see above

    selves = [_self_entry(axis(0), "mac", f"2026-01-0{at}T00:00:00Z", str(at)) for at in range(4)]
    named = [entry.model_copy(update={"kind": "named"}) for entry in selves]
    ann = _self_entry(axis(1), "mac", "2026-01-09T00:00:00Z", "9")
    ann = ann.model_copy(update={"kind": "named", "name": "Ann"})

    pairs, margins = genuine_scores([*named, ann], selves)

    assert (len(pairs), len(margins)) == (6, 4)


def test_calibrate_refuses_a_cross_host_score_that_overflows_where_no_statistic_shows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import entry_file_name  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    calls.mkdir()
    # Against the seeds' prototype the first pc entry scores -inf, the lowest of three.
    vectors = [[-1.7e308] * 3 + [0.0] * 253, axis(0), axis(0)]
    pc = [
        _self_entry(vector, "pc", f"2026-02-0{at}T00:00:00Z", str(at + 4))
        for at, vector in enumerate(vectors, start=1)
    ]
    for entry in [*_seeds(), *pc]:
        name = entry_file_name("Me", entry.source.audio_sha256, entry.model, "self")
        (voices / name).write_text(entry.model_dump_json(), encoding="utf-8")

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 2, result.output
    assert "scribe: cannot calibrate from a stored vector: " in result.output
    assert not list(voices.glob("calibration.*"))


def test_calibrate_counts_the_counted_self_entries_among_its_input_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import entry_file_name  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    calls.mkdir()
    for entry in _seeds():
        name = entry_file_name("Me", entry.source.audio_sha256, entry.model, "self")
        (voices / name).write_text(entry.model_dump_json(), encoding="utf-8")

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 0, result.output
    made = _calibrated(voices)
    assert made["certain_pairs"] == 3
    assert made["inputs"] == {"voices_files": 0, "entries": 3}


def test_forget_deletes_no_entry_while_a_calibration_file_does_not_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    between = blend((0, 0.58), (5, math.sqrt(1 - 0.58**2)))
    second = scanned(calls, "b", [between, axis(7)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    damaged = voices / "calibration.20260501T000000Z.0badf00d.json"
    damaged.write_text('{"T": 0.57', encoding="utf-8")

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 2, result.output
    assert f"cannot read {damaged}: " in result.output
    assert len(list(voices.glob("bob.*.voice.json"))) == 1
    assert speakers_of(second)["Speaker 1"]["reason"] is None


def test_calibrate_and_list_refuse_seeds_whose_pair_score_is_not_a_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import entry_file_name, model_key  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    calls.mkdir()
    # The first pair scores nan, which min() keeps; under two labels it is no genuine pair.
    vectors = [[1e200, 1e200] + [0.0] * 254, [1e200, -1e200] + [0.0] * 254, axis(2)]
    seeds = [
        entry.model_copy(update={"vector": vector})
        for entry, vector in zip(_seeds(), vectors, strict=True)
    ]
    seeds[1] = seeds[1].model_copy(update={"name": "Alex"})
    for entry in seeds:
        name = entry_file_name(entry.name, entry.source.audio_sha256, entry.model, "self")
        (voices / name).write_text(entry.model_dump_json(), encoding="utf-8")

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 2, result.output
    assert "scribe: cannot calibrate from a stored vector: " in result.output
    assert not list(voices.glob("calibration.*"))
    low = _calibration(0.6).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / "calibration.20260101T000000Z.0000abcd.json").write_text(text, encoding="utf-8")
    assert runner.invoke(app, ["voices", "list"]).exit_code == 2


def test_count_self_refuses_a_later_entry_whose_score_against_the_seeds_overflows() -> None:
    from scribe.voices import count_self  # noqa: PLC0415 - see above

    fourth = _self_entry([1.7e308] * 3 + [0.0] * 253, "mac", "2026-01-04T00:00:00Z", "4")

    with pytest.raises(InputValidationError, match="a score is not a finite number"):
        count_self([*_seeds(), fourth], 0.60, ())


def test_calibrate_refuses_counted_seeds_whose_mean_has_no_direction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import entry_file_name  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    calls.mkdir()
    # Every pair agrees and is finite, but the mean's length overflows.
    vectors = [[1e200] + [0.0] * 255, axis(0), axis(0)]
    for entry, vector in zip(_seeds(), vectors, strict=True):
        name = entry_file_name("Me", entry.source.audio_sha256, entry.model, "self")
        (voices / name).write_text(entry.model_copy(update={"vector": vector}).model_dump_json())

    result = runner.invoke(app, ["voices", "calibrate", str(calls)])

    assert result.exit_code == 2, result.output
    assert "the counted self entries have no mean direction" in result.output
    assert not list(voices.glob("calibration.*"))


def test_count_self_and_cross_host_scores_refuse_seeds_whose_mean_has_no_direction() -> None:
    from scribe.voices import count_self, cross_host_scores  # noqa: PLC0415 - see above

    # Pairwise -0.5, at or above a cut of -0.6, and summing to exactly zero.
    rest = [0.0] * (len(axis(0)) - 2)
    third = [[1.0, 0.0, *rest], [-0.5, 0.75**0.5, *rest], [-0.5, -(0.75**0.5), *rest]]
    seeds = [
        entry.model_copy(update={"vector": vector})
        for entry, vector in zip(_seeds(), third, strict=True)
    ]
    later = _self_entry(axis(3), "mac", "2026-01-04T00:00:00Z", "4")
    other = _self_entry(axis(3), "pc", "2026-01-05T00:00:00Z", "5")

    with pytest.raises(InputValidationError, match="have no mean direction"):
        count_self([*seeds, later], -0.6, ())
    with pytest.raises(InputValidationError, match="have no mean direction"):
        cross_host_scores([*seeds, other], seeds)


def test_genuine_scores_take_no_other_self_label_as_another_name_in_a_margin() -> None:
    from scribe.voices import genuine_scores  # noqa: PLC0415 - see above

    selves = [_self_entry(axis(0), "mac", f"2026-01-0{at}T00:00:00Z", str(at)) for at in range(4)]
    selves[2:] = [entry.model_copy(update={"name": "Alex"}) for entry in selves[2:]]
    bob = _self_entry(axis(1), "mac", "2026-01-09T00:00:00Z", "9")
    bob = bob.model_copy(update={"kind": "named", "name": "Bob"})

    assert genuine_scores([], selves) == ([1.0, 1.0], [])
    assert genuine_scores([bob], selves) == ([1.0, 1.0], [1.0, 1.0, 1.0, 1.0])


def test_counted_self_takes_no_cross_host_score_once_a_measured_host_is_the_seed_host() -> None:
    from scribe.voices import counted_self, stats  # noqa: PLC0415 - see above

    pc = [_self_entry(axis(1), "pc", f"2026-02-0{at}T00:00:00Z", str(at)) for at in range(1, 4)]
    phone = _self_entry(axis(1), "phone", "2026-02-05T00:00:00Z", "5")
    measured = {"pc": stats([0.0]), "phone": stats([0.0])}
    calibration = _calibration(0.6).model_copy(update={"cross_host_self": measured})

    counted, held = counted_self([*pc, phone], calibration)

    assert counted == pc
    assert held == [(phone, "made on phone, no cross-host measurement yet")]


def test_apply_names_only_above_threshold_and_margin_and_never_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    second = scanned(calls, "call2", [axis(1), axis(3)], monkeypatch)
    for turns, person in [(first, "Bob"), (second, "Carol")]:
        named = runner.invoke(app, ["voices", "name", str(turns), "Speaker 1", person])
        assert named.exit_code == 0, named.output
    # Bob and Carol score 0 against each other, so T is the 0.60 floor.
    calibrated = runner.invoke(app, ["voices", "calibrate", str(calls)])
    assert calibrated.exit_code == 0, calibrated.output
    target = stage(calls, "call4", 4)
    # Bob's voice; one near Bob's; one halfway between Bob and Carol; nobody's.
    near, between = blend((0, 1.0), (7, 0.3)), blend((0, 1.0), (1, 1.0))
    swap(monkeypatch, hearing([axis(0), near, between, axis(9)]))

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    md = target.with_name("call4.md").read_text(encoding="utf-8")
    shown = {line.split("**")[1] for line in md.splitlines() if line.startswith("**")}
    assert shown == {"Bob", "Speaker 2", "Speaker 3", "Speaker 4"}
    stored = speakers_of(target)
    decided = {
        label: cast("dict[str, object]", record["match"])["decision"]
        for label, record in stored.items()
    }
    assert decided == {
        "Speaker 1": "named",
        "Speaker 2": "taken",
        "Speaker 3": "within_margin",
        "Speaker 4": "below_threshold",
    }
    assert stored["Speaker 1"]["centroid"] is None


def test_show_prints_each_labels_decision_after_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    second = scanned(calls, "call2", [axis(1), axis(3)], monkeypatch)
    for turns, person in [(first, "Bob"), (second, "Carol")]:
        named = runner.invoke(app, ["voices", "name", str(turns), "Speaker 1", person])
        assert named.exit_code == 0, named.output
    calibrated = runner.invoke(app, ["voices", "calibrate", str(calls)])
    assert calibrated.exit_code == 0, calibrated.output
    target = stage(calls, "call4", 4)
    near, between = blend((0, 1.0), (7, 0.3)), blend((0, 1.0), (1, 1.0))
    swap(monkeypatch, hearing([axis(0), near, between, axis(9)]))
    applied = runner.invoke(app, ["voices", "apply", str(target)])
    assert applied.exit_code == 0, applied.output

    result = runner.invoke(app, ["voices", "show", str(target)])

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert len(lines) == 4
    assert ", named Bob, decision named; top " in lines[0]
    assert ", decision taken; top " in lines[1]
    assert ", decision within_margin; top " in lines[2]
    assert ", decision below_threshold; top " in lines[3]


def test_readme_says_show_adds_the_decision_apply_stored() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    flat = " ".join(readme.split())

    assert "its state, then `, decision D` when `apply` stored a decision for it," in flat


def test_apply_with_no_calibration_decides_uncalibrated_and_leaves_turns_and_md_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    named = runner.invoke(app, ["voices", "name", str(first), "Speaker 1", "Bob"])
    assert named.exit_code == 0, named.output
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    before = (target.read_bytes(), target.with_name("call4.md").read_bytes())

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    stored = speakers_of(target)
    match = cast("dict[str, object]", stored["Speaker 1"]["match"])
    assert (match["decision"], match["name"], match["calibration"]) == ("uncalibrated", None, None)
    assert match["scores"] == {"Bob": 1.0}
    assert (target.read_bytes(), target.with_name("call4.md").read_bytes()) == before
    renamed = runner.invoke(app, ["voices", "name", str(target), "Speaker 2", "Dan"])
    assert renamed.exit_code == 0, renamed.output
    assert "match" not in speakers_of(target)["Speaker 2"]


def test_apply_scores_a_centroid_against_no_entry_of_its_own_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    only = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    named = runner.invoke(app, ["voices", "name", str(only), "Speaker 1", "Bob"])
    assert named.exit_code == 0, named.output
    calibrated = runner.invoke(app, ["voices", "calibrate", str(calls)])
    assert calibrated.exit_code == 0, calibrated.output
    other = scanned(calls, "call3", [axis(0), axis(2)], monkeypatch)
    # Bob's only entry is of call1: the voices file of call1 holds nobody to name.
    result = runner.invoke(app, ["voices", "apply", str(only)])

    assert result.exit_code == 0, result.output
    match = cast("dict[str, object]", speakers_of(only)["Speaker 2"]["match"])
    assert (match["decision"], match["scores"]) == ("no_library", {})
    named_again = runner.invoke(app, ["voices", "apply", str(other)])
    assert named_again.exit_code == 0, named_again.output
    assert cast("dict[str, object]", speakers_of(other)["Speaker 1"]["match"])["name"] == "Bob"


def test_apply_again_on_its_rendered_turns_scans_nothing_and_rewrites_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    named = runner.invoke(app, ["voices", "name", str(first), "Speaker 1", "Bob"])
    assert named.exit_code == 0, named.output
    calibrated = runner.invoke(app, ["voices", "calibrate", str(calls)])
    assert calibrated.exit_code == 0, calibrated.output
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    rendered = target.read_bytes()
    stamps = [path.stat().st_mtime_ns for path in (target, target.with_name("call4.md"))]
    swap(monkeypatch, FakeWorker(lambda _intervals: pytest.fail("a worker ran")))

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    assert target.read_bytes() == rendered
    assert stamps == [path.stat().st_mtime_ns for path in (target, target.with_name("call4.md"))]
    assert b'"Bob"' in rendered
    assert b'"voices_named": 1' in rendered
    decision = cast("dict[str, object]", speakers_of(target)["Speaker 1"]["match"])["decision"]
    assert decision == "named"
    shown = runner.invoke(app, ["voices", "show", str(target)])
    assert shown.exit_code == 0, shown.output
    assert "Speaker 1:" in shown.output
    assert "named Bob" in shown.output
    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])
    assert forgot.exit_code == 0, forgot.output
    cleared = speakers_of(target)["Speaker 1"]
    assert "match" not in cleared
    assert cleared["reason"] == "forgotten"


def test_decide_never_assigns_a_self_name_on_a_merged_call_though_it_scores_best_against_it() -> (
    None
):
    from scribe.voices import (  # noqa: PLC0415 - see above
        DIMENSION,
        VoicesAudio,
        VoicesFile,
        VoicesMic,
        VoicesSpeaker,
        decide,
        model_key,
    )

    seeds = _seeds()
    record = VoicesSpeaker(
        label="Speaker 1",
        segments=15,
        seconds=20.0,
        split_half=None,
        centroid=seeds[0].vector,
        reason=None,
        intervals=[(0.0, 1.0)],
    )
    mic = VoicesMic(label="Me", segments=15, seconds=20.0, entry=None, reason=None)
    stored = VoicesFile(
        schema_version=1,
        model=model_key(),
        package="scribe",
        dimension=DIMENSION,
        device="none",
        audio=VoicesAudio(ref="a.mp3", sha256="f" * 64),
        turns_fingerprint="0" * 64,
        speakers=[record],
        mic=mic,
    )
    calibration = ("calibration.x.json", _calibration(0.6))

    merged = decide(stored, seeds, calibration, ["Speaker 1"])[0]
    solo = decide(stored.model_copy(update={"mic": None}), seeds, calibration, ["Speaker 1"])[0]

    assert merged.match is not None
    assert (merged.match.decision, merged.centroid is None) == ("excluded", False)
    assert merged.match.scores["Me"] > 0.9
    assert solo.match is not None
    assert (solo.match.decision, solo.match.name) == ("named", "Me")


def test_decide_names_no_label_with_a_name_this_file_or_its_turns_hold_and_says_why() -> None:
    from scribe.voices import (  # noqa: PLC0415 - see above
        DIMENSION,
        VoicesAudio,
        VoicesFile,
        VoicesNamed,
        VoicesSpeaker,
        decide,
        model_key,
    )

    people = [
        _self_entry(axis(i), "mac", "2026-01-01T00:00:00Z", str(i + 1)).model_copy(
            update={"kind": "named", "name": name}
        )
        for i, name in enumerate(["Bob", "Carol"])
    ]
    held = VoicesNamed(name="Bob", by="enrolled", entry="b.json")
    # Speaker 1 holds Bob; Speaker 2 is Bob's voice; Speaker 3 is Carol's, a turn label already.
    rows: list[tuple[list[float] | None, Literal["thin", "named", "forgotten"] | None]] = [
        (None, "named"),
        (axis(0), None),
        (axis(1), None),
        (None, "thin"),
        (None, "forgotten"),
    ]
    stored = VoicesFile(
        schema_version=1,
        model=model_key(),
        package="scribe",
        dimension=DIMENSION,
        device="none",
        audio=VoicesAudio(ref="a.mp3", sha256="f" * 64),
        turns_fingerprint="0" * 64,
        speakers=[
            VoicesSpeaker(
                label=f"Speaker {number}",
                segments=15,
                seconds=20.0,
                split_half=None,
                centroid=centroid,
                reason=reason,
                intervals=[(0.0, 1.0)],
                named=held if number == 1 else None,
            )
            for number, (centroid, reason) in enumerate(rows, start=1)
        ],
    )
    labels = ["Bob", "Speaker 2", "Speaker 3", "Carol", "Speaker 4", "Speaker 5"]

    decided = decide(stored, people, ("calibration.x.json", _calibration(0.6)), labels)

    assert [(each.match and each.match.decision, each.named) for each in decided] == [
        ("enrolled", held),
        ("taken", None),
        ("excluded", None),
        ("thin", None),
        ("cleared", None),
    ]


def test_apply_that_cannot_write_the_markdown_leaves_turns_for_a_rerun_to_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    named = runner.invoke(app, ["voices", "name", str(first), "Speaker 1", "Bob"])
    assert named.exit_code == 0, named.output
    calibrated = runner.invoke(app, ["voices", "calibrate", str(calls)])
    assert calibrated.exit_code == 0, calibrated.output
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    md = target.with_name("call4.md")
    md.unlink()
    md.mkdir()
    before = target.read_bytes()

    failed = runner.invoke(app, ["voices", "apply", str(target)])

    assert failed.exit_code == 2
    assert target.read_bytes() == before
    md.rmdir()
    again = runner.invoke(app, ["voices", "apply", str(target)])
    assert again.exit_code == 0, again.output
    assert "**Bob**" in md.read_text(encoding="utf-8")


def test_show_and_scan_accept_turns_that_held_the_enrolled_name_as_a_label_at_the_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    target = stage(tmp_path / "Calls", "call5", 3)
    data = cast("dict[str, list[dict[str, str]]]", json.loads(target.read_bytes()))
    for turn in data["turns"]:
        turn["speaker"] = {"Speaker 3": "Bob"}.get(turn["speaker"], turn["speaker"])
    target.write_text(json.dumps(data), encoding="utf-8")
    swap(monkeypatch, hearing([axis(0), axis(1), axis(2)]))
    assert runner.invoke(app, ["voices", "scan", str(target)]).exit_code == 0
    named = runner.invoke(app, ["voices", "name", str(target), "Speaker 1", "Bob"])
    assert named.exit_code == 0, named.output

    shown = runner.invoke(app, ["voices", "show", str(target)])
    rescan = runner.invoke(app, ["voices", "scan", str(target)])

    assert shown.exit_code == 0, shown.output
    assert "0 scanned, 1 current" in rescan.output
    assert speakers_of(target)["Speaker 1"]["centroid"] is None


def test_apply_refuses_a_path_that_is_not_a_turns_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    md = tmp_path / "call.md"
    md.write_text("**Speaker 1** [00:00:00]\nhello\n\n", encoding="utf-8")

    result = runner.invoke(app, ["voices", "apply", str(md)])

    assert result.exit_code == 2
    assert f"scribe: {md} is not a .turns.json file" in result.output
    assert not voices_path(md).exists()


def test_apply_with_no_calibration_writes_no_enrolled_name_into_turns_or_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    first = scanned(tmp_path / "Calls", "call1", [axis(0), axis(2)], monkeypatch)
    named = runner.invoke(app, ["voices", "name", str(first), "Speaker 1", "Bob"])
    assert named.exit_code == 0, named.output
    before = (first.read_bytes(), first.with_name("call1.md").read_bytes())

    result = runner.invoke(app, ["voices", "apply", str(first)])

    assert result.exit_code == 0, result.output
    assert (first.read_bytes(), first.with_name("call1.md").read_bytes()) == before
    match = cast("dict[str, object]", speakers_of(first)["Speaker 1"]["match"])
    assert (match["decision"], match["calibration"]) == ("enrolled", None)


def test_apply_renders_no_name_that_another_speakers_turns_already_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    assert runner.invoke(app, ["voices", "name", str(first), "Speaker 1", "Carol"]).exit_code == 0
    assert runner.invoke(app, ["voices", "calibrate", str(calls)]).exit_code == 0
    target = stage(calls, "call5", 3)
    data = cast("dict[str, list[dict[str, str]]]", json.loads(target.read_bytes()))
    for turn in data["turns"]:
        turn["speaker"] = {"Speaker 3": "Bob"}.get(turn["speaker"], turn["speaker"])
    target.write_text(json.dumps(data), encoding="utf-8")
    # Speaker 2 is Carol's voice; Speaker 1 is enrolled as Bob, already Speaker 3's label.
    swap(monkeypatch, hearing([axis(5), axis(0), axis(7)]))
    assert runner.invoke(app, ["voices", "scan", str(target)]).exit_code == 0
    named = runner.invoke(app, ["voices", "name", str(target), "Speaker 1", "Bob"])
    assert named.exit_code == 0, named.output
    bob = [turn["start"] for turn in data["turns"] if turn["speaker"] == "Bob"]

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    turns = cast("dict[str, list[dict[str, object]]]", json.loads(target.read_bytes()))["turns"]
    assert {turn["speaker"] for turn in turns} == {"Bob", "Speaker 1", "Carol"}
    assert [turn["start"] for turn in turns if turn["speaker"] == "Bob"] == bob
    kept = cast("dict[str, object]", speakers_of(target)["Speaker 1"]["match"])
    assert (kept["decision"], kept["name"]) == ("enrolled", "Bob")
    shown = runner.invoke(app, ["voices", "show", str(target)])
    assert shown.exit_code == 0, shown.output


def test_render_gives_neither_label_a_name_two_records_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import VoicesFile, VoicesNamed, render  # noqa: PLC0415 - see above

    library(tmp_path, monkeypatch)
    target = scanned(tmp_path / "Calls", "call1", [axis(0), axis(2)], monkeypatch)
    stored = VoicesFile.model_validate_json(voices_path(target).read_text(encoding="utf-8"))
    bob = VoicesNamed(name="Bob", by="enrolled", entry="b.json")
    both = [each.model_copy(update={"named": bob}) for each in stored.speakers]

    rendered = render(Transcript.load(target), stored.model_copy(update={"speakers": both}))

    assert rendered is None


# With two, the call's own mic entry is the third seed: it still seeds the self gate.
@pytest.mark.parametrize("seeds", [3, 2])
def test_apply_on_a_merged_call_scores_no_self_entry_of_its_own_mic_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seeds: int
) -> None:
    from scribe.voices import (  # noqa: PLC0415 - see above
        calibration_name,
        entry_file_name,
        model_key,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _clock(monkeypatch, "mac")
    for entry in _seeds()[:seeds]:
        name = entry_file_name("Me", entry.source.audio_sha256, entry.model, "self")
        (voices / name).write_text(entry.model_dump_json(), encoding="utf-8")
    low = _calibration(0.60).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / calibration_name(low.made_at, text)).write_text(text, encoding="utf-8")
    first = scanned(calls, "call1", [axis(4), axis(9)], monkeypatch)
    assert runner.invoke(app, ["voices", "name", str(first), "Speaker 1", "Bob"]).exit_code == 0
    target = stage_call(calls, "call", 1)
    # The mic side also hears Bob, the far side: its self entry would pull Me toward him.
    swap(monkeypatch, hearing([blend((0, 0.8), (4, 0.6)), blend((4, 1.0), (0, 0.85))]))

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    assert [each["kind"] for each in entries(voices)].count("self") == seeds + 1
    match = cast("dict[str, object]", speakers_of(target)["Speaker 1"]["match"])
    assert (match["decision"], match["name"]) == ("named", "Bob")
    assert sorted(cast("dict[str, float]", match["scores"])) == ["Bob", "Me"]


def test_readme_says_what_apply_decides_and_leaves_with_no_calibration() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Name speakers from their voices", 1)[1].split("\n## ", 1)[0]
    flat = " ".join(section.split())

    assert "every decision is `uncalibrated`" not in flat
    for text in (
        "With no calibration a stored centroid's decision is `uncalibrated` (`no_library`",
        "nobody is newly named, and `turns.json` and the markdown are not rewritten",
        "a label keeps its own while another label of the turns already reads as its name",
    ):
        assert text in flat


def test_apply_rescans_a_voices_file_its_turns_changed_since(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    assert runner.invoke(app, ["voices", "name", str(first), "Speaker 1", "Bob"]).exit_code == 0
    assert runner.invoke(app, ["voices", "calibrate", str(calls)]).exit_code == 0
    target = scanned(calls, "call4", [axis(9), axis(8)], monkeypatch)
    data = cast("dict[str, list[dict[str, object]]]", json.loads(target.read_bytes()))
    data["turns"][0]["end"] = cast("float", data["turns"][0]["end"]) - 0.01
    target.write_text(json.dumps(data), encoding="utf-8")
    # The voices file holds the old voices; only a rescan hears Bob as Speaker 1.
    swap(monkeypatch, hearing([axis(0), axis(9)]))

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    match = cast("dict[str, object]", speakers_of(target)["Speaker 1"]["match"])
    assert (match["decision"], match["name"]) == ("named", "Bob")
    assert runner.invoke(app, ["voices", "show", str(target)]).exit_code == 0


def _bob_calibrated(calls: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Scan call1 with Bob on axis 0 as its Speaker 1, enroll him, calibrate; return its turns."""
    first = scanned(calls, "call1", [axis(0), axis(2)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    assert runner.invoke(app, ["voices", "calibrate", str(calls)]).exit_code == 0
    return first


@pytest.mark.parametrize("merged", [False, True])
def test_apply_refuses_a_markdown_that_links_to_a_recording_and_leaves_the_recording_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, merged: bool
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage_call(calls, "call", 1) if merged else stage(calls, "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0)] if merged else [axis(0), axis(9)]))
    audio = calls / ("call mic.mp3" if merged else "call.mp3")
    recording = audio.read_bytes()
    md = target.with_name("call.md")
    md.unlink()
    md.symlink_to(audio.name)

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert audio.read_bytes() == recording
    assert result.exit_code == 2
    assert f"scribe: the markdown {md} is the recording {audio}" in result.output


def test_apply_on_a_merged_call_scores_no_self_entry_of_its_mic_side_after_a_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import (  # noqa: PLC0415 - see above
        calibration_name,
        entry_file_name,
        model_key,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _clock(monkeypatch, "mac")
    for entry in _seeds():
        name = entry_file_name("Me", entry.source.audio_sha256, entry.model, "self")
        (voices / name).write_text(entry.model_dump_json(), encoding="utf-8")
    low = _calibration(0.60).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / calibration_name(low.made_at, text)).write_text(text, encoding="utf-8")
    first = scanned(calls, "call1", [axis(4), axis(9)], monkeypatch)
    assert _name(first, "Speaker 1", "Bob").exit_code == 0
    target = stage_call(calls, "call", 1)
    swap(monkeypatch, hearing([blend((0, 0.8), (4, 0.6)), blend((4, 1.0), (0, 0.85))]))
    assert runner.invoke(app, ["voices", "scan", str(target)]).exit_code == 0
    made = voices / mic_entry_name(calls, "self")
    made.rename(voices / f"operator{made.name.removeprefix('me')}")

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    match = cast("dict[str, object]", speakers_of(target)["Speaker 1"]["match"])
    assert (match["decision"], match["name"]) == ("named", "Bob")


def test_apply_rescans_a_voices_file_of_other_audio_with_the_same_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = _bob_calibrated(calls, monkeypatch)
    # Staged alike, so its turns are call1's; Speaker 2 is Bob's voice.
    second = scanned(calls, "call2", [axis(9), axis(0)], monkeypatch)
    voices_path(first).write_bytes(voices_path(second).read_bytes())
    before = first.read_bytes()
    swap(monkeypatch, hearing([axis(0), axis(2)]))

    result = runner.invoke(app, ["voices", "apply", str(first)])

    # The rescan stores the voice Bob was enrolled from again: only a rerun of name clears it.
    assert result.exit_code == 2
    assert f"scribe: Speaker 1 of {voices_path(first)} is enrolled as Bob" in result.output
    assert first.read_bytes() == before
    stored = cast("dict[str, dict[str, object]]", json.loads(voices_path(first).read_bytes()))
    audio = hashlib.sha256((calls / "call1.mp3").read_bytes()).hexdigest()
    assert stored["audio"]["sha256"] == audio


def test_name_refuses_a_person_another_record_of_the_file_holds_by_a_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    held = sorted(path.name for path in voices.iterdir())

    result = _name(target, "Speaker 2", "Bob")

    assert result.exit_code == 2
    assert f"scribe: Speaker 1 of {voices_path(target)} is already named Bob" in result.output
    assert sorted(path.name for path in voices.iterdir()) == held
    assert close(speakers_of(target)["Speaker 2"]["centroid"], axis(9))


def test_name_on_a_matched_label_reembeds_it_and_corrects_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    fake = hearing([axis(0), axis(9)])
    swap(monkeypatch, fake)

    result = _name(target, "Speaker 1", "Dan")

    # At the base: exit 2, Speaker 1 has no stored voice.
    assert result.exit_code == 0, result.output
    # One embed-only worker run, after its ffmpeg decode.
    assert [Path(call[0]).name for call in fake.calls] == ["ffmpeg", "uvx"]
    stored = speakers_of(target)["Speaker 1"]
    named = cast("dict[str, object]", stored["named"])
    assert (named["name"], named["by"]) == ("Dan", "enrolled")
    assert stored["centroid"] is None
    dans = [made for made in entries(voices) if made["name"] == "Dan"]
    assert len(dans) == 1
    assert close(dans[0]["vector"], axis(0))
    md = target.with_name("call4.md").read_text(encoding="utf-8")
    shown = {line.split("**")[1] for line in md.splitlines() if line.startswith("**")}
    assert shown == {"Dan", "Speaker 2"}
    rendered = Transcript.load(target)
    assert {turn.speaker for turn in rendered.turns} == {"Dan", "Speaker 2"}
    decision = cast("dict[str, object]", stored["match"])
    assert (decision["decision"], decision["name"]) == ("enrolled", "Dan")
    assert runner.invoke(app, ["voices", "show", str(target)]).exit_code == 0


def test_name_on_a_forgotten_label_reembeds_its_stored_intervals_and_enrolls_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "a", [axis(0), axis(1)], monkeypatch)
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    forget = runner.invoke(app, ["voices", "forget", "bob", "--in", str(turns.parent)])
    assert forget.exit_code == 0, forget.output
    record = speakers_of(turns)["Speaker 1"]
    assert (record["centroid"], record["reason"]) == (None, "forgotten")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = _name(turns, "Speaker 1", "Dan")

    # At the base: exit 2, Speaker 1 has no stored voice.
    assert result.exit_code == 0, result.output
    # One embed-only worker run, after its ffmpeg decode.
    assert [Path(call[0]).name for call in fake.calls] == ["ffmpeg", "uvx"]
    stored = speakers_of(turns)["Speaker 1"]
    named = cast("dict[str, object]", stored["named"])
    assert (named["name"], named["by"]) == ("Dan", "enrolled")
    assert (stored["centroid"], stored["reason"]) == (None, "named")
    dans = [made for made in entries(voices) if made["name"] == "Dan"]
    assert len(dans) == 1
    assert close(dans[0]["vector"], axis(0))
    assert named["entry"] in {path.name for path in voices.glob("*.voice.json")}
    assert runner.invoke(app, ["voices", "show", str(turns)]).exit_code == 0


def test_name_on_a_purged_label_reembeds_its_stored_intervals_and_enrolls_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "a", [axis(0), axis(1)], monkeypatch)
    purged = runner.invoke(app, ["voices", "forget", "--unnamed", "--in", str(turns.parent)])
    assert purged.exit_code == 0, purged.output
    record = speakers_of(turns)["Speaker 1"]
    assert (record["centroid"], record["reason"]) == (None, "purged")
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = _name(turns, "Speaker 1", "Dan")

    # At the base: exit 2, Speaker 1 has no stored voice.
    assert result.exit_code == 0, result.output
    assert [Path(call[0]).name for call in fake.calls] == ["ffmpeg", "uvx"]
    stored = speakers_of(turns)["Speaker 1"]
    named = cast("dict[str, object]", stored["named"])
    assert (named["name"], named["by"]) == ("Dan", "enrolled")
    assert (stored["centroid"], stored["reason"]) == (None, "named")
    dans = [made for made in entries(voices) if made["name"] == "Dan"]
    assert len(dans) == 1
    assert close(dans[0]["vector"], axis(0))


def test_name_refuses_a_label_scanned_thin_with_no_worker_run_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = stage(tmp_path / "Calls", "a", 2, turns_each=5)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    assert runner.invoke(app, ["voices", "scan", str(turns)]).exit_code == 0
    assert speakers_of(turns)["Speaker 1"]["reason"] == "thin"
    kept = voices_path(turns).read_bytes()
    fake = hearing([axis(0), axis(1)])
    swap(monkeypatch, fake)

    result = _name(turns, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert f"scribe: Speaker 1 has no stored voice in {voices_path(turns)}" in result.output
    assert fake.calls == []
    assert entries(voices) == []
    assert voices_path(turns).read_bytes() == kept


def test_name_takes_the_name_a_label_renders_as_for_that_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    assert {turn.speaker for turn in Transcript.load(target).turns} == {"Bob", "Speaker 2"}
    swap(monkeypatch, hearing([axis(0), axis(9)]))

    result = _name(target, "Bob", "Dan")

    # At the base: exit 2, Bob has no stored voice.
    assert result.exit_code == 0, result.output
    stored = speakers_of(target)["Speaker 1"]
    named = cast("dict[str, object]", stored["named"])
    assert (named["name"], named["by"]) == ("Dan", "enrolled")
    assert "Bob" not in speakers_of(target)
    assert [made["name"] for made in entries(voices) if made["name"] == "Dan"] == ["Dan"]
    md = target.with_name("call4.md").read_text(encoding="utf-8")
    shown = {line.split("**")[1] for line in md.splitlines() if line.startswith("**")}
    assert shown == {"Dan", "Speaker 2"}


def test_readme_says_name_takes_the_name_a_label_renders_as() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        "LABEL is the record's label or the name a label renders as, such as `Bob` for "
        "`Speaker 1` after `voices apply`; the record is the same."
    ) in " ".join(readme.split())


def test_readme_says_name_takes_a_label_a_forget_cleared() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        'A label a forget or purge cleared (`reason` `"forgotten"` or `"purged"`) is named the '
        "same way: its stored intervals are embedded again in one worker run, and a voice that "
        "embeds thin is refused."
    ) in " ".join(readme.split())


def test_name_on_a_matched_label_refuses_a_voice_that_embeds_thin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    held = sorted(path.name for path in voices.iterdir())
    before = (voices_path(target).read_bytes(), target.read_bytes())
    silent = FakeWorker(lambda intervals: answer(intervals, embeddings=[None] * len(intervals)))
    swap(monkeypatch, silent)

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 2
    assert "scribe: Speaker 1 is thin" in result.output
    assert sorted(path.name for path in voices.iterdir()) == held
    assert (voices_path(target).read_bytes(), target.read_bytes()) == before


@pytest.mark.parametrize(
    "linked", ["recording", "mic", "entry", "conflict", "calibration", "voices", "new"]
)
def test_name_on_a_matched_label_refuses_a_markdown_that_links_to_a_file_it_must_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: str
) -> None:
    from scribe.voices import entry_file_name, model_key  # noqa: PLC0415 - see above

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    merged = linked == "mic"
    target = stage_call(calls, "call", 1) if merged else stage(calls, "call", 2)
    heard = [axis(5), axis(0)] if merged else [axis(0), axis(9)]
    swap(monkeypatch, hearing(heard))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    stored = cast("dict[str, dict[str, str]]", json.loads(voices_path(target).read_bytes()))
    sha = stored["audio"]["sha256"]
    bob = next(voices.glob("bob.*.voice.json"))
    if linked == "conflict":
        # A sync client's copy, the only file left of Bob's entry.
        bob = bob.rename(bob.with_name(bob.name.replace(".voice.json", " (1).voice.json")))
    found = {
        "recording": (calls / "call.mp3", "the recording"),
        "mic": (calls / "call mic.mp3", "the recording"),
        "entry": (bob, "the library file"),
        "conflict": (bob, "the library file"),
        "calibration": (next(voices.glob("calibration.*.json")), "the library file"),
        "voices": (voices_path(target), "the same file as the voices file"),
        # The entry this run would write: the link dangles till then.
        "new": (voices / entry_file_name("Dan", sha, model_key()), "the library file"),
    }
    held, described = found[linked]
    before = held.read_bytes() if held.exists() else None
    listed = sorted(path.name for path in voices.iterdir())
    md = target.with_name("call.md")
    md.unlink()
    md.symlink_to(held)
    swap(monkeypatch, hearing(heard))

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert f"scribe: the markdown {md} is {described} {held}" in result.output
    assert (held.read_bytes() if held.exists() else None) == before
    assert sorted(path.name for path in voices.iterdir()) == listed


@pytest.mark.parametrize("edited", ["turns", "voices"])
def test_name_on_a_matched_label_refuses_a_file_changed_while_it_embeds_and_keeps_the_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    listed = sorted(path.name for path in voices.iterdir())
    changing = target if edited == "turns" else voices_path(target)
    data = cast("dict[str, list[dict[str, object]]]", json.loads(changing.read_bytes()))
    if edited == "turns":
        data["turns"][0]["text"] = f"{data['turns'][0]['text']} edited"
    else:
        data["speakers"][1]["split_half"] = 0.123
    changed = (json.dumps(data, indent=2) + "\n").encode()
    heard = hearing([axis(0), axis(9)])

    def reply(intervals: list[list[float]]) -> dict[str, object] | str | None:
        # Another writer, while the worker runs.
        changing.write_bytes(changed)
        return heard.reply(intervals)

    swap(monkeypatch, FakeWorker(reply))

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert f"scribe: {changing} changed while name read it; run it again" in result.output
    assert changing.read_bytes() == changed
    assert sorted(path.name for path in voices.iterdir()) == listed


def _bob_forgotten(calls: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Scan a with Bob on axis 0 as its Speaker 1, enroll him, forget him; return its turns."""
    turns = scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    assert _name(turns, "Speaker 1", "Bob").exit_code == 0
    forget = runner.invoke(app, ["voices", "forget", "bob", "--in", str(calls)])
    assert forget.exit_code == 0, forget.output
    assert speakers_of(turns)["Speaker 1"]["reason"] == "forgotten"
    return turns


@pytest.mark.parametrize("edited", ["turns", "voices"])
def test_name_on_a_forgotten_label_refuses_a_file_changed_while_it_embeds_and_keeps_the_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = _bob_forgotten(tmp_path / "Calls", monkeypatch)
    listed = sorted(path.name for path in voices.iterdir())
    changing = turns if edited == "turns" else voices_path(turns)
    data = cast("dict[str, list[dict[str, object]]]", json.loads(changing.read_bytes()))
    if edited == "turns":
        data["turns"][0]["text"] = f"{data['turns'][0]['text']} edited"
    else:
        data["speakers"][1]["split_half"] = 0.123
    changed = (json.dumps(data, indent=2) + "\n").encode()
    heard = hearing([axis(0), axis(1)])

    def reply(intervals: list[list[float]]) -> dict[str, object] | str | None:
        # Another writer, while the worker runs.
        changing.write_bytes(changed)
        return heard.reply(intervals)

    swap(monkeypatch, FakeWorker(reply))

    result = _name(turns, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert f"scribe: {changing} changed while name read it; run it again" in result.output
    assert changing.read_bytes() == changed
    assert sorted(path.name for path in voices.iterdir()) == listed


@pytest.mark.parametrize("state", ["forgotten", "unmatched", "matched"])
def test_name_refuses_a_voices_file_that_is_a_link_before_it_writes_an_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    heard = [axis(0), axis(1)]
    if state == "forgotten":
        turns = _bob_forgotten(calls, monkeypatch)
    elif state == "unmatched":
        turns = scanned(calls, "a", heard, monkeypatch)
    else:
        _bob_calibrated(calls, monkeypatch)
        turns = stage(calls, "a", 2)
        heard = [axis(0), axis(9)]
        swap(monkeypatch, hearing(heard))
        assert runner.invoke(app, ["voices", "apply", str(turns)]).exit_code == 0
    target = voices_path(turns)
    copy = tmp_path / "copy.voices.json"
    copy.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(copy)
    kept = copy.read_bytes()
    listed = sorted(path.name for path in voices.iterdir())
    swap(monkeypatch, hearing(heard))

    result = _name(turns, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert f"scribe: the voices file {target} is not a regular file" in result.output
    # An entry written before the refusal would be named by no voices file.
    assert sorted(path.name for path in voices.iterdir()) == listed
    assert copy.read_bytes() == kept


@pytest.mark.parametrize("state", ["forgotten", "unmatched"])
def test_name_keeps_a_purge_synced_into_the_voices_file_while_it_writes_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    from scribe.voices import write_entry  # noqa: PLC0415 - see above

    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = (
        _bob_forgotten(calls, monkeypatch)
        if state == "forgotten"
        else scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    )
    target = voices_path(turns)
    data = cast("dict[str, list[dict[str, object]]]", json.loads(target.read_bytes()))
    for each in data["speakers"]:
        if each["label"] == "Speaker 2":
            each.update({"centroid": None, "reason": "purged"})
    synced = (json.dumps(data, indent=2) + "\n").encode()

    def entry_written(
        folder: Path, entry: VoiceEntry, *, dir_fd: int | None = None
    ) -> tuple[str, bool]:
        written = write_entry(folder, entry, dir_fd=dir_fd)
        # A sync client brings in Speaker 2's purge, made on another machine.
        target.write_bytes(synced)
        return written

    monkeypatch.setattr("scribe.cli.write_entry", entry_written)
    swap(monkeypatch, hearing([axis(0), axis(1)]))

    result = _name(turns, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert f"scribe: {target} changed while name read it; run it again" in result.output
    assert target.read_bytes() == synced
    # The rerun the refusal asks for keeps the entry written and the purge.
    monkeypatch.setattr("scribe.cli.write_entry", write_entry)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    assert _name(turns, "Speaker 1", "Dan").exit_code == 0
    assert speakers_of(turns)["Speaker 2"]["reason"] == "purged"


@pytest.mark.parametrize(
    ("state", "run", "during"),
    [
        ("forgotten", "rerun", "entry read"),
        ("unmatched", "rerun", "entry read"),
        ("forgotten", "fresh", "turns reread"),
        ("unmatched", "fresh", "turns reread"),
        ("unmatched", "rerun", "turns reread"),
    ],
)
def test_name_refuses_an_entry_a_sync_replaced_naming_the_label_it_now_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, run: str, during: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    turns = (
        _bob_forgotten(calls, monkeypatch)
        if state == "forgotten"
        else scanned(calls, "a", [axis(0), axis(1)], monkeypatch)
    )
    target = voices_path(turns)
    kept = target.read_bytes()
    if run == "rerun":
        swap(monkeypatch, hearing([axis(0), axis(1)]))
        assert _name(turns, "Speaker 1", "Dan").exit_code == 0
        # A stop after the entry write leaves the voices file as it was.
        target.write_bytes(kept)
    replaced: list[bytes] = []

    def racing(path: Path, option: str) -> bytes:
        read = read_regular_bytes(path, option)
        dans = list(voices.glob("dan.*.voice.json"))
        # The sync lands once name has read Dan's entry, or holds it and reads the turns again.
        if dans and not replaced and path == (dans[0] if during == "entry read" else turns):
            data = cast("dict[str, object]", json.loads(dans[0].read_bytes()))
            source = cast("dict[str, object]", data["source"])
            # Another machine named Speaker 2 Dan: its entry has the same file name.
            data.update({"vector": axis(1), "source": {**source, "label": "Speaker 2"}})
            replaced.append((json.dumps(data, indent=2) + "\n").encode())
            dans[0].write_bytes(replaced[0])
        return read

    monkeypatch.setattr("scribe.cli.read_regular_bytes", racing)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    result = _name(turns, "Speaker 1", "Dan")
    monkeypatch.setattr("scribe.cli.read_regular_bytes", read_regular_bytes)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    rerun = _name(turns, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    (dan,) = voices.glob("dan.*.voice.json")
    message = f"scribe: Dan already has an entry from Speaker 2 of this recording in {dan}"
    assert message in result.output
    # A rerun is refused too, so the first run must not ask for one.
    assert rerun.exit_code == 2, rerun.output
    assert "scribe: Dan already has an entry from this recording" in rerun.output
    assert target.read_bytes() == kept
    assert replaced == [dan.read_bytes()]


@pytest.mark.parametrize("run", ["fresh", "rerun"])
def test_name_takes_an_entry_a_sync_replaced_with_one_a_rerun_would_keep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = scanned(tmp_path / "Calls", "a", [axis(0), axis(1)], monkeypatch)
    target = voices_path(turns)
    if run == "rerun":
        kept = target.read_bytes()
        assert _name(turns, "Speaker 1", "Dan").exit_code == 0
        # A stop after the entry write leaves the voices file as it was.
        target.write_bytes(kept)
    replaced: list[bytes] = []

    def racing(path: Path, option: str) -> bytes:
        read = read_regular_bytes(path, option)
        dans = list(voices.glob("dan.*.voice.json"))
        # Another machine's run of the same name syncs in as name reads the turns again.
        if dans and not replaced and path == turns:
            data = cast("dict[str, object]", json.loads(dans[0].read_bytes()))
            data["host"] = "elsewhere"
            replaced.append((json.dumps(data, indent=2) + "\n").encode())
            dans[0].write_bytes(replaced[0])
        return read

    monkeypatch.setattr("scribe.cli.read_regular_bytes", racing)

    result = _name(turns, "Speaker 1", "Dan")

    assert result.exit_code == 0, result.output
    (dan,) = voices.glob("dan.*.voice.json")
    assert replaced == [dan.read_bytes()]
    named = cast("dict[str, object]", speakers_of(turns)["Speaker 1"]["named"])
    assert (named["name"], named["entry"]) == ("Dan", dan.name)


def test_name_on_a_matched_label_rerun_writes_no_second_entry_beside_its_renamed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    outputs = (target, voices_path(target), target.with_name("call4.md"))
    kept = [path.read_bytes() for path in outputs]
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert _name(target, "Speaker 1", "Dan").exit_code == 0
    # As a run stopped after its entry write leaves them, the entry renamed since.
    for path, data in zip(outputs, kept, strict=True):
        path.write_bytes(data)
    (entry,) = voices.glob("dan.*.voice.json")
    renamed = entry.rename(voices / "dan.0000000000000000.voice.json")

    # One interval embeds no voice this time, so the entry it makes is another.
    def reply(intervals: list[list[float]]) -> dict[str, object]:
        return answer(intervals, embeddings=[None, *[axis(0)] * (len(intervals) - 1)])

    swap(monkeypatch, FakeWorker(reply))

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    message = f"Dan already has an entry from Speaker 1 of this recording in {renamed}"
    assert f"scribe: {message}; nothing was changed" in result.output
    assert list(voices.glob("dan.*.voice.json")) == [renamed]
    assert [path.read_bytes() for path in outputs] == kept


def test_name_on_a_matched_label_refuses_a_library_replaced_while_it_embeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    bob = next(voices.glob("bob.*.voice.json"))
    before = bob.read_bytes()
    # Bob's entry in the folder name locks, once a sync moves that folder aside.
    linked = tmp_path / "replaced" / bob.name
    md = target.with_name("call4.md")
    md.unlink()
    md.symlink_to(linked)
    heard = hearing([axis(0), axis(9)])

    def reply(intervals: list[list[float]]) -> dict[str, object] | str | None:
        # A sync replaces the library folder with a copy of it while the worker runs.
        copy = Path(shutil.copytree(voices, tmp_path / "copy"))
        voices.rename(linked.parent)
        copy.rename(voices)
        return heard.reply(intervals)

    swap(monkeypatch, FakeWorker(reply))

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert f"scribe: the library {voices} was replaced while name read it" in result.output
    assert linked.read_bytes() == before
    assert not list(tmp_path.rglob("dan.*.voice.json"))


@pytest.mark.parametrize("changed", ["markdown", "turns", "voices"])
def test_name_on_a_matched_label_refuses_a_file_changed_while_it_reads_the_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    bob = next(voices.glob("bob.*.voice.json"))
    entry = bob.read_bytes()
    md = target.with_name("call4.md")
    edited = target if changed == "turns" else voices_path(target)
    data = cast("dict[str, list[dict[str, object]]]", json.loads(edited.read_bytes()))
    for each in data["turns" if changed == "turns" else "speakers"]:
        if changed == "turns" and each["speaker"] == "Speaker 2":
            each["speaker"] = "Carol"
        elif changed == "voices" and each["label"] == "Speaker 2":
            each.update({"centroid": None, "reason": "purged"})
    text = json.dumps(data, indent=2) + "\n"

    def racing(path: Path, option: str) -> bytes:
        # Another writer, while name reads Bob's entry.
        if path == bob and changed == "markdown":
            md.unlink()
            md.symlink_to(bob)
        elif path == bob:
            edited.write_text(text, encoding="utf-8")
        return read_regular_bytes(path, option)

    monkeypatch.setattr("scribe.cli.read_regular_bytes", racing)
    swap(monkeypatch, hearing([axis(0), axis(9)]))

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert bob.read_bytes() == entry
    if changed == "markdown":
        assert f"scribe: the markdown {md} is the library file {bob}" in result.output
    else:
        assert f"scribe: {edited} changed while name read it; run it again" in result.output
        assert edited.read_text(encoding="utf-8") == text


def test_name_on_a_matched_label_another_speaker_already_reads_as_keeps_no_render_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    data = cast("dict[str, list[dict[str, str]]]", json.loads(target.read_bytes()))
    for turn in data["turns"]:
        turn["speaker"] = {"Speaker 2": "Dan"}.get(turn["speaker"], turn["speaker"])
    target.write_text(json.dumps(data), encoding="utf-8")
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    assert Transcript.load(target).engine.params["voices_named"] == 1
    swap(monkeypatch, hearing([axis(0), axis(9)]))

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 0, result.output
    shown = Transcript.load(target)
    assert {turn.speaker for turn in shown.turns} == {"Speaker 1", "Dan"}
    # No name of the voice library is rendered in these turns any more.
    assert not {"voices", "voices_named"} & set(shown.engine.params)


def test_name_on_a_matched_label_refuses_a_markdown_made_a_pipe_while_it_embeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    listed = sorted(path.name for path in voices.iterdir())
    kept = (target.read_bytes(), voices_path(target).read_bytes())
    md = target.with_name("call4.md")
    heard = hearing([axis(0), axis(9)])
    readers: list[int] = []

    def reply(intervals: list[list[float]]) -> dict[str, object] | str | None:
        # Another program makes the markdown a pipe while the worker runs. Its reader,
        # open here, keeps a write to the pipe from waiting.
        md.unlink()
        os.mkfifo(md)
        readers.append(os.open(md, os.O_RDONLY | os.O_NONBLOCK))
        return heard.reply(intervals)

    swap(monkeypatch, FakeWorker(reply))
    try:
        result = _name(target, "Speaker 1", "Dan")
    finally:
        for each in readers:
            os.close(each)

    assert result.exit_code == 2, result.output
    assert f"scribe: cannot write the markdown {md}: not a regular file" in result.output
    assert sorted(path.name for path in voices.iterdir()) == listed
    assert (target.read_bytes(), voices_path(target).read_bytes()) == kept


def _matched_call4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Return the library and call4's turns, whose Speaker 1 apply matched to Bob."""
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    return voices, target


def _stopped_after_the_entry(target: Path) -> tuple[tuple[Path, ...], list[bytes]]:
    """Name Speaker 1 Dan; restore the outputs, as a stop after the entry write leaves them."""
    outputs = (target, voices_path(target), target.with_name("call4.md"))
    kept = [path.read_bytes() for path in outputs]
    assert _name(target, "Speaker 1", "Dan").exit_code == 0
    for path, data in zip(outputs, kept, strict=True):
        path.write_bytes(data)
    return outputs, kept


@pytest.mark.parametrize("synced", ["arrived", "left"])
def test_name_on_a_matched_label_refuses_an_entry_synced_in_or_out_while_it_reads_the_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synced: str
) -> None:
    voices, target = _matched_call4(tmp_path, monkeypatch)
    outputs, kept = _stopped_after_the_entry(target)
    (dan,) = voices.glob("dan.*.voice.json")
    away = tmp_path / "away"
    away.mkdir()
    if synced == "arrived":
        dan = dan.rename(away / "dan.0000000000000000.voice.json")
    moved = (voices if synced == "arrived" else away) / dan.name
    trigger = next(voices.glob("bob.*.voice.json")) if synced == "arrived" else dan

    def racing(path: Path, option: str) -> bytes:
        data = read_regular_bytes(path, option)
        # A sync client moves Dan's entry once name has listed the library.
        if path == trigger and dan.exists():
            dan.rename(moved)
        return data

    monkeypatch.setattr("scribe.cli.read_regular_bytes", racing)

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert f"scribe: the library {voices} changed while name read it; run it again" in result.output
    assert list(voices.glob("dan.*.voice.json")) == ([moved] if synced == "arrived" else [])
    assert [path.read_bytes() for path in outputs] == kept


@pytest.mark.parametrize("during", ["entry", "voices", "markdown"])
def test_name_on_a_matched_label_refuses_an_output_linked_to_an_entry_while_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during: str
) -> None:
    from scribe.voices import write_entry  # noqa: PLC0415 - see above

    voices, target = _matched_call4(tmp_path, monkeypatch)
    bob = next(voices.glob("bob.*.voice.json"))
    md = target.with_name("call4.md")
    before = voices_path(target).read_bytes()
    # Another program, once a write is done, links the output a later write takes to an entry.
    linked = target if during == "markdown" else md
    held: list[Path] = []

    def link(entry: Path) -> None:
        if not held:
            held.append(entry)
            linked.unlink()
            linked.symlink_to(entry)

    def entry_written(
        folder: Path, entry: VoiceEntry, *, dir_fd: int | None = None
    ) -> tuple[str, bool]:
        written = write_entry(folder, entry, dir_fd=dir_fd)
        link(folder / written[0])
        return written

    real_voices: Callable[..., None] = cli._rewrite_voices  # pyright: ignore[reportPrivateUsage]  # test seam
    real_write: Callable[..., None] = cli._write_artifact  # pyright: ignore[reportPrivateUsage]  # test seam

    def voices_written(*args: object) -> None:
        real_voices(*args)
        link(bob)

    def artifact_written(path: Path, text: str) -> None:
        real_write(path, text)
        if path == md:
            link(bob)

    seams = {
        "entry": ("write_entry", entry_written),
        "voices": ("_rewrite_voices", voices_written),
        "markdown": ("_write_artifact", artifact_written),
    }
    seam, wrapper = seams[during]
    monkeypatch.setattr(f"scribe.cli.{seam}", wrapper)

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    (entry,) = held
    described = "turns.json" if during == "markdown" else "the markdown"
    assert f"scribe: {described} {linked} is the library file {entry}" in result.output
    assert json.loads(entry.read_bytes())["kind"] == "named"
    if during == "entry":
        # Refused before the voices file write, so a rerun finishes it.
        assert voices_path(target).read_bytes() == before


def test_name_on_a_matched_label_corrects_a_transcript_in_the_library_named_like_an_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    _bob_calibrated(tmp_path / "Calls", monkeypatch)
    target = stage(voices, "call.voice", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    swap(monkeypatch, hearing([axis(0), axis(9)]))

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 0, result.output
    assert {turn.speaker for turn in Transcript.load(target).turns} == {"Dan", "Speaker 2"}


@pytest.mark.parametrize("during", ["listing", "markdown", "listing-after-markdown"])
def test_name_on_a_matched_label_keeps_a_turns_edit_made_while_it_checks_or_writes_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during: str
) -> None:
    _, target = _matched_call4(tmp_path, monkeypatch)
    md = target.with_name("call4.md")
    data = cast("dict[str, list[dict[str, object]]]", json.loads(target.read_bytes()))
    data["turns"][0]["text"] = f"{data['turns'][0]['text']} edited"
    changed = (json.dumps(data, indent=2) + "\n").encode()
    real_list = cli.library_files
    real_write: Callable[..., None] = cli._write_artifact  # pyright: ignore[reportPrivateUsage]  # test seam
    wrote: list[Path] = []

    # An editor saves turns.json while name lists the library, or once it wrote the markdown.
    def listing(folder: Path) -> list[Path]:
        if during == "listing" or (during == "listing-after-markdown" and md in wrote):
            target.write_bytes(changed)
        return real_list(folder)

    def artifact_written(path: Path, text: str) -> None:
        real_write(path, text)
        wrote.append(path)
        if path == md and during == "markdown":
            target.write_bytes(changed)

    monkeypatch.setattr("scribe.cli.library_files", listing)
    monkeypatch.setattr("scribe.cli._write_artifact", artifact_written)

    result = _name(target, "Speaker 1", "Dan")

    assert result.exit_code == 2, result.output
    assert f"scribe: {target} changed while name read it; run it again" in result.output
    assert target.read_bytes() == changed


def test_name_on_a_matched_label_refuses_another_name_beside_a_stopped_runs_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices, target = _matched_call4(tmp_path, monkeypatch)
    outputs, kept = _stopped_after_the_entry(target)
    listed = sorted(path.name for path in voices.iterdir())

    # The re-embed differs a little from the voice the stopped run enrolled as Dan.
    def reply(intervals: list[list[float]]) -> dict[str, object]:
        near = blend((0, 1.0), (1, 0.01))
        return answer(intervals, embeddings=[near, *[axis(0)] * (len(intervals) - 1)])

    swap(monkeypatch, FakeWorker(reply))

    result = _name(target, "Speaker 1", "Eve")

    assert result.exit_code == 2, result.output
    assert "scribe: Speaker 1 is already enrolled as Dan" in result.output
    assert sorted(path.name for path in voices.iterdir()) == listed
    assert [path.read_bytes() for path in outputs] == kept


def test_name_on_a_forgotten_label_refuses_another_name_beside_a_stopped_runs_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    turns = _bob_forgotten(tmp_path / "Calls", monkeypatch)
    swap(monkeypatch, hearing([axis(0), axis(1)]))
    outputs = (turns, voices_path(turns), turns.with_name("a.md"))
    kept = [path.read_bytes() for path in outputs]
    assert _name(turns, "Speaker 1", "Dan").exit_code == 0
    # A stop after the entry write leaves Dan's entry and the outputs as they were.
    for path, data in zip(outputs, kept, strict=True):
        path.write_bytes(data)
    listed = sorted(path.name for path in voices.iterdir())

    # The re-embed differs a little from the voice the stopped run enrolled as Dan.
    def reply(intervals: list[list[float]]) -> dict[str, object]:
        near = blend((0, 1.0), (1, 0.01))
        return answer(intervals, embeddings=[near, *[axis(0)] * (len(intervals) - 1)])

    swap(monkeypatch, FakeWorker(reply))

    result = _name(turns, "Speaker 1", "Eve")

    assert result.exit_code == 2, result.output
    assert "scribe: Speaker 1 is already enrolled as Dan" in result.output
    assert sorted(path.name for path in voices.iterdir()) == listed
    assert [path.read_bytes() for path in outputs] == kept


@pytest.mark.parametrize("purged", [False, True])
def test_forget_of_a_rendered_name_keeps_the_turns_current_so_apply_restores_no_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, purged: bool
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 3)
    voices = [axis(0), blend((0, 1.0), (7, 0.3)), axis(9)]
    swap(monkeypatch, hearing(voices))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    if purged:
        cleared = runner.invoke(app, ["voices", "forget", "--unnamed", "--in", str(calls)])
        assert cleared.exit_code == 0, cleared.output
    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])
    assert forgot.exit_code == 0, forgot.output
    fake = hearing(voices)
    swap(monkeypatch, fake)

    shown = runner.invoke(app, ["voices", "show", str(target)])
    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert shown.exit_code == 0, shown.output
    assert result.exit_code == 0, result.output
    assert fake.calls == []
    stored = speakers_of(target)
    assert [stored[label]["centroid"] for label in ("Speaker 1", "Speaker 2")] == [None, None]


def test_forget_of_a_rendered_name_writes_the_turns_and_markdown_back_to_the_scanned_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 3)
    voices = [axis(0), blend((0, 1.0), (7, 0.3)), axis(9)]
    swap(monkeypatch, hearing(voices))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    assert "Bob" in {turn.speaker for turn in Transcript.load(target).turns}

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 0, forgot.output
    written = Transcript.load(target)
    assert {turn.speaker for turn in written.turns} == {"Speaker 1", "Speaker 2", "Speaker 3"}
    markdown = target.with_name("call4.md").read_text(encoding="utf-8")
    assert "Bob" not in markdown
    assert "Speaker 1" in markdown
    assert [key for key in written.engine.params if key.startswith("voices")] == []
    fake = hearing(voices)
    swap(monkeypatch, fake)
    shown = runner.invoke(app, ["voices", "show", str(target)])
    assert shown.exit_code == 0, shown.output
    assert fake.calls == []


def test_forget_refuses_a_markdown_that_links_to_a_recording_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 3)
    swap(monkeypatch, hearing([axis(0), blend((0, 1.0), (7, 0.3)), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    audio = calls / "call4.mp3"
    recording = audio.read_bytes()
    markdown = target.with_name("call4.md")
    markdown.unlink()
    markdown.symlink_to(audio.name)
    kept = [path.read_bytes() for path in (voices_path(target), target)]

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert f"scribe: the markdown {markdown} is the recording {audio}" in forgot.output
    assert audio.read_bytes() == recording
    assert [path.read_bytes() for path in (voices_path(target), target)] == kept


def test_forget_refuses_a_markdown_that_links_to_a_library_file_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 3)
    swap(monkeypatch, hearing([axis(0), blend((0, 1.0), (7, 0.3)), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    held = next(voices.glob("calibration.*.json"))
    calibration = held.read_bytes()
    markdown = target.with_name("call4.md")
    markdown.unlink()
    markdown.symlink_to(held)
    kept = [path.read_bytes() for path in (voices_path(target), target)]

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert f"scribe: the markdown {markdown} is the library file {held}" in forgot.output
    assert held.read_bytes() == calibration
    assert [path.read_bytes() for path in (voices_path(target), target)] == kept


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
@pytest.mark.parametrize("output", ["call4.md", "call4.turns.json"])
def test_forget_that_fails_writing_an_output_leaves_the_call_current_for_a_rerun_to_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 3)
    voices = [axis(0), blend((0, 1.0), (7, 0.3)), axis(9)]
    swap(monkeypatch, hearing(voices))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    locked = target.with_name(output)
    locked.chmod(0o444)
    try:
        failed = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])
    finally:
        locked.chmod(0o644)
    fake = hearing(voices)
    swap(monkeypatch, fake)
    between = runner.invoke(app, ["voices", "show", str(target)])

    again = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert failed.exit_code == 2, failed.output
    assert between.exit_code == 0, between.output
    assert again.exit_code == 0, again.output
    written = Transcript.load(target)
    assert {turn.speaker for turn in written.turns} == {"Speaker 1", "Speaker 2", "Speaker 3"}
    assert "Bob" not in target.with_name("call4.md").read_text(encoding="utf-8")
    shown = runner.invoke(app, ["voices", "show", str(target)])
    assert shown.exit_code == 0, shown.output
    assert fake.calls == []


def test_forget_leaves_a_voices_file_stale_for_turns_changed_since_its_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    target = scanned(calls, "call4", [axis(0), axis(9)], monkeypatch)
    data = cast("dict[str, list[dict[str, object]]]", json.loads(target.read_bytes()))
    data["turns"][0]["end"] = cast("float", data["turns"][0]["end"]) - 0.01
    target.write_text(json.dumps(data), encoding="utf-8")
    cleared = runner.invoke(app, ["voices", "forget", "--unnamed", "--in", str(calls)])
    assert cleared.exit_code == 0, cleared.output

    shown = runner.invoke(app, ["voices", "show", str(target)])

    assert shown.exit_code == 2
    assert f"scribe: {target} changed since its scan" in shown.output


@pytest.mark.parametrize("changed", ["turns", "voices"])
def test_apply_refuses_turns_or_a_voices_file_changed_while_it_read_the_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    from scribe.voices import read_entries  # noqa: PLC0415 - see above

    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = scanned(calls, "call4", [axis(0), axis(9)], monkeypatch)
    edited = target if changed == "turns" else voices_path(target)
    data = cast("dict[str, list[dict[str, object]]]", json.loads(edited.read_bytes()))
    if changed == "turns":
        for turn in data["turns"]:
            if turn["speaker"] == "Speaker 2":
                turn["speaker"] = "Carol"
    else:
        for record in data["speakers"]:
            record.update({"centroid": None, "reason": "purged"})
    text = json.dumps(data, indent=2) + "\n"

    def racing(folder: Path, warn: Callable[[str], None]) -> list[tuple[str, VoiceEntry]]:
        edited.write_text(text, encoding="utf-8")
        return read_entries(folder, warn)

    monkeypatch.setattr("scribe.cli.read_entries", racing)

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert edited.read_text(encoding="utf-8") == text
    assert result.exit_code == 2
    assert "changed while apply read it; run it again" in result.output


def test_apply_holds_the_library_lock_so_a_forget_during_it_names_nobody_forgotten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.cli import decide  # noqa: PLC0415  # see above

    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = scanned(calls, "call4", [axis(0), axis(9)], monkeypatch)
    during: list[Result] = []
    real = cast("Callable[..., object]", decide)

    def racing(*args: object, **kwargs: object) -> object:
        # Apply has read the library and has not written the voices file.
        if not during:
            during.append(runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)]))
        return real(*args, **kwargs)

    monkeypatch.setattr("scribe.cli.decide", racing)

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert [forget.exit_code for forget in during] == [2], [forget.output for forget in during]
    assert "another voices name, forget, calibrate or scan is using" in during[0].output
    assert result.exit_code == 0, result.output
    match = cast("dict[str, object]", speakers_of(target)["Speaker 1"]["match"])
    assert (match["decision"], match["name"]) == ("named", "Bob")


@pytest.mark.parametrize(
    "step", ["_refuse_respelled_numbers", "_rewrite_voices", "_write_artifact"]
)
def test_apply_refuses_a_forget_run_at_each_step_from_its_first_read_to_its_last_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = scanned(calls, "call4", [axis(0), axis(9)], monkeypatch)
    real = cast("Callable[..., object]", getattr(sys.modules["scribe.cli"], step))
    during: list[int] = []
    busy: list[bool] = []

    def racing(*args: object, **kwargs: object) -> object:
        # Set before the forget runs: a forget that takes the lock calls these steps too.
        if not busy:
            busy.append(True)
            forget = ["voices", "forget", "Bob", "--in", str(calls)]
            during.append(runner.invoke(app, forget).exit_code)
            busy.clear()
        return real(*args, **kwargs)

    monkeypatch.setattr(f"scribe.cli.{step}", racing)

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert (result.exit_code, set(during)) == (0, {2}), result.output
    assert "Bob" in [entry["name"] for entry in entries(voices)]


def test_forget_lists_voices_files_under_the_lock_so_an_apply_meanwhile_writes_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    real = cast("Callable[..., object]", vars(sys.modules["scribe.cli"])["_voices_files"])
    during: list[Result] = []

    def racing(*args: object, **kwargs: object) -> object:
        listed = real(*args, **kwargs)
        # An apply that scans call4 runs after the listing and before the forget's writes.
        during.append(runner.invoke(app, ["voices", "apply", str(target)]))
        return listed

    monkeypatch.setattr("scribe.cli._voices_files", racing)

    result = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert result.exit_code == 0, result.output
    assert [apply.exit_code for apply in during] == [2], [apply.output for apply in during]
    assert "another voices name, forget, calibrate or scan is using" in during[0].output
    assert not voices_path(target).exists()


def _unblocked(*args: str) -> Result:
    """Run scribe with `args`; a wait of 10 s on a pipe fails the test."""

    def blocked(*_: object) -> NoReturn:
        raise AssertionError(f"{' '.join(args[:2])} blocked on the pipe")

    previous = signal.signal(signal.SIGALRM, blocked)
    signal.setitimer(signal.ITIMER_REAL, 10)
    try:
        return runner.invoke(app, list(args))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize(
    "step",
    ["library_dir", "decide", "_embed_private"],
    ids=["first-read", "read-again", "scan-read-again"],
)
def test_apply_refuses_turns_that_are_a_pipe_rather_than_wait_on_it_holding_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    library(tmp_path, monkeypatch)
    # Not scanned: apply scans it, and the scan reads the turns again after the embed.
    target = stage(tmp_path / "Calls", "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    real = cast("Callable[..., object]", getattr(sys.modules["scribe.cli"], step))
    writers: list[int] = []

    def piping(*args: object, **kwargs: object) -> object:
        if not writers:
            target.unlink()
            os.mkfifo(target)
            # A writer that never writes: a read of the pipe waits on it.
            writers.append(os.open(target, os.O_RDWR))
        return real(*args, **kwargs)

    monkeypatch.setattr(f"scribe.cli.{step}", piping)

    result = _unblocked("voices", "apply", str(target))
    for writer in writers:
        os.close(writer)

    assert result.exit_code == 2, result.output
    assert f"scribe: cannot read the transcript {target}: not a regular file" in result.output


def test_apply_refuses_a_markdown_that_is_a_pipe_before_it_writes_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = scanned(calls, "call4", [axis(0), axis(9)], monkeypatch)
    md = target.with_name("call4.md")
    md.unlink()
    # Nobody reads it: a write to it waits.
    os.mkfifo(md)
    before = (voices_path(target).read_bytes(), target.read_bytes())

    result = _unblocked("voices", "apply", str(target))

    assert result.exit_code == 2, result.output
    assert f"scribe: cannot write the markdown {md}: not a regular file" in result.output
    assert (voices_path(target).read_bytes(), target.read_bytes()) == before


def test_forget_refuses_a_markdown_that_is_a_pipe_and_leaves_its_call_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 3)
    swap(monkeypatch, hearing([axis(0), blend((0, 1.0), (7, 0.3)), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    md = target.with_name("call4.md")
    md.unlink()
    # Nobody reads it: a write to it waits.
    os.mkfifo(md)
    kept = [path.read_bytes() for path in (voices_path(target), target)]

    forgot = _unblocked("voices", "forget", "Bob", "--in", str(calls))

    assert forgot.exit_code == 2, forgot.output
    assert f"scribe: cannot write the markdown {md}: not a regular file" in forgot.output
    assert [path.read_bytes() for path in (voices_path(target), target)] == kept


def _rendered_call4(calls: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return call4's turns, three speakers, its Speaker 1 rendered as Bob by apply."""
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 3)
    swap(monkeypatch, hearing([axis(0), blend((0, 1.0), (7, 0.3)), axis(9)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    return target


@pytest.mark.parametrize("linked", ["call2.voices.json", "call2.turns.json", "call2.mp3"])
def test_forget_refuses_a_markdown_that_links_to_another_calls_file_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: str
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    # No voice of Bob's: the forget leaves call2's files as they are.
    scanned(calls, "call2", [axis(9), axis(8)], monkeypatch)
    target = _rendered_call4(calls, monkeypatch)
    other = calls / linked
    held = other.read_bytes()
    markdown = target.with_name("call4.md")
    markdown.unlink()
    markdown.symlink_to(other.name)
    kept = [path.read_bytes() for path in (voices_path(target), target)]

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert f"scribe: the markdown {markdown} links into the library or a folder" in forgot.output
    assert other.read_bytes() == held
    assert [path.read_bytes() for path in (voices_path(target), target)] == kept


def test_forget_refuses_a_markdown_that_links_to_a_library_conflict_copy_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    target = _rendered_call4(calls, monkeypatch)
    # A sync client's copy can be the only file left of Carol's entry.
    copy = voices / "carol.0123456789abcdef.voice (1).json"
    copy.write_text('{"name": "Carol"}\n', encoding="utf-8")
    markdown = target.with_name("call4.md")
    markdown.unlink()
    markdown.symlink_to(copy)
    kept = [path.read_bytes() for path in (voices_path(target), target)]

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert f"scribe: the markdown {markdown} links into the library or a folder" in forgot.output
    assert copy.read_text(encoding="utf-8") == '{"name": "Carol"}\n'
    assert [path.read_bytes() for path in (voices_path(target), target)] == kept


def test_forget_refuses_a_markdown_that_links_to_a_missing_self_entry_and_creates_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage_call(calls, "call", 1)
    swap(monkeypatch, hearing([axis(5), axis(0)]))
    assert runner.invoke(app, ["voices", "apply", str(target)]).exit_code == 0
    assert "Bob" in {turn.speaker for turn in Transcript.load(target).turns}
    # Gone from the library, its name is still the voices file's self entry.
    entry = voices / mic_entry_name(calls, "self")
    entry.unlink()
    markdown = target.with_name("call.md")
    markdown.unlink()
    markdown.symlink_to(entry)

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert f"scribe: the markdown {markdown} links into the library or a folder" in forgot.output
    assert not entry.exists()


def test_forget_refuses_a_voices_file_that_is_a_link_before_it_writes_the_turns_or_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    target = _rendered_call4(calls, monkeypatch)
    path = voices_path(target)
    away = tmp_path / "away"
    away.mkdir()
    moved = away / path.name
    path.rename(moved)
    path.symlink_to(moved)
    outputs = (moved, target, target.with_name("call4.md"))
    kept = [each.read_bytes() for each in outputs]

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert f"the voices file {path} is not a regular file" in forgot.output
    assert [each.read_bytes() for each in outputs] == kept


@pytest.mark.parametrize("change", ["linked", "edited"])
def test_forget_refuses_turns_changed_after_it_wrote_the_markdown_and_leaves_the_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    target = _rendered_call4(calls, monkeypatch)
    audio = calls / "call4.mp3"
    recording = audio.read_bytes()
    markdown = target.with_name("call4.md")
    data = cast("dict[str, list[dict[str, object]]]", json.loads(target.read_bytes()))
    data["turns"][0]["text"] = f"{data['turns'][0]['text']} edited"
    edited = (json.dumps(data, indent=2) + "\n").encode()
    real_write: Callable[..., None] = cli._write_artifact  # pyright: ignore[reportPrivateUsage]  # test seam

    # A sync client or an editor replaces turns.json once the markdown is written.
    def artifact_written(path: Path, text: str) -> None:
        real_write(path, text)
        if path == markdown and change == "linked":
            target.unlink()
            target.symlink_to(audio.name)
        elif path == markdown:
            target.write_bytes(edited)

    monkeypatch.setattr("scribe.cli._write_artifact", artifact_written)

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert audio.read_bytes() == recording
    if change == "edited":
        assert f"scribe: cannot rewrite {voices_path(target)}: {target} changed" in forgot.output
        assert target.read_bytes() == edited


@pytest.mark.parametrize("route", ["unscanned folder", "linked recording"])
def test_forget_refuses_a_markdown_that_reaches_another_calls_recording_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    other = tmp_path / "Other"
    folders = ["--in", str(calls)]
    if route == "unscanned folder":
        stage(other, "call2", 2)
        folders += ["--in", str(other)]
    else:
        scanned(calls, "call2", [axis(9), axis(8)], monkeypatch)
    target = _rendered_call4(calls, monkeypatch)
    recording = other / "call2.mp3"
    link = recording
    if route == "linked recording":
        # call2's own link leads out of the folder to its recording.
        other.mkdir()
        link = calls / "call2.mp3"
        link.rename(recording)
        link.symlink_to(recording)
    held = recording.read_bytes()
    markdown = target.with_name("call4.md")
    markdown.unlink()
    markdown.symlink_to(link)
    kept = [path.read_bytes() for path in (voices_path(target), target)]

    forgot = runner.invoke(app, ["voices", "forget", "Bob", *folders])

    assert forgot.exit_code == 2, forgot.output
    assert f"scribe: the markdown {markdown} links into the library or a folder" in forgot.output
    assert recording.read_bytes() == held
    assert [path.read_bytes() for path in (voices_path(target), target)] == kept


def test_forget_refuses_a_markdown_linked_to_the_recording_while_its_check_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    target = _rendered_call4(calls, monkeypatch)
    audio = calls / "call4.mp3"
    recording = audio.read_bytes()
    markdown = target.with_name("call4.md")
    real_read: Callable[[Path], object] = cli._read_voices  # pyright: ignore[reportPrivateUsage]  # test seam
    reads: list[Path] = []

    # A sync client links the markdown to the recording during the check before its write.
    def voices_read(path: Path) -> object:
        reads.append(path)
        if len(reads) == 2:
            markdown.unlink()
            markdown.symlink_to(audio.name)
        return real_read(path)

    monkeypatch.setattr("scribe.cli._read_voices", voices_read)

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert len(reads) >= 2
    assert forgot.exit_code == 2, forgot.output
    assert audio.read_bytes() == recording


def test_forget_refuses_a_voices_file_link_whose_own_turns_show_the_name_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    target = _rendered_call4(calls, monkeypatch)
    copy = calls / "copy.turns.json"
    copy.write_bytes(target.read_bytes())
    calls.joinpath("copy.md").write_bytes(target.with_name("call4.md").read_bytes())
    calls.joinpath("copy.voices.json").symlink_to(voices_path(target).name)
    outputs = [voices_path(target), target, target.with_name("call4.md"), copy, calls / "copy.md"]
    kept = [each.read_bytes() for each in outputs]

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert f"the voices file {calls / 'copy.voices.json'} is not a regular file" in forgot.output
    assert [each.read_bytes() for each in outputs] == kept
    assert runner.invoke(app, ["voices", "show", str(copy)]).exit_code == 0


@pytest.mark.parametrize("change", ["turns put back", "voices edited"])
def test_forget_refuses_a_change_made_while_it_wrote_the_turns_and_keeps_the_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    target = _rendered_call4(calls, monkeypatch)
    path = voices_path(target)
    rendered = target.read_bytes()
    data = cast("dict[str, list[dict[str, int]]]", json.loads(path.read_bytes()))
    data["speakers"][2]["segments"] += 1
    edited = (json.dumps(data, indent=2) + "\n").encode()
    kept = path.read_bytes() if change == "turns put back" else edited
    real_write: Callable[..., None] = cli._write_artifact  # pyright: ignore[reportPrivateUsage]  # test seam

    # A sync client puts back the turns, or edits the voices file, once the turns are written.
    def artifact_written(written: Path, text: str) -> None:
        real_write(written, text)
        if written == target and change == "turns put back":
            target.write_bytes(rendered)
        elif written == target:
            path.write_bytes(edited)

    monkeypatch.setattr("scribe.cli._write_artifact", artifact_written)

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert f"scribe: cannot rewrite {path}: " in forgot.output
    assert path.read_bytes() == kept


@pytest.mark.parametrize("stop", ["turns edited", "turns unwritable", "new md", "voices edited"])
def test_forget_that_stops_after_it_wrote_an_output_puts_its_own_writes_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    target = _rendered_call4(calls, monkeypatch)
    markdown = target.with_name("call4.md")
    path = voices_path(target)
    if stop == "new md":
        markdown.unlink()
    shown = [markdown.read_bytes() if markdown.exists() else None, target.read_bytes()]
    data = cast("dict[str, list[dict[str, int]]]", json.loads(path.read_bytes()))
    data["speakers"][2]["segments"] += 1
    real_write: Callable[..., None] = cli._write_artifact  # pyright: ignore[reportPrivateUsage]  # test seam

    # The turns change after the markdown is written, or cannot be written, or the voices
    # file changes after both are.
    def artifact_written(written: Path, text: str) -> None:
        if written == target and stop in {"turns unwritable", "new md"}:
            raise PermissionError(f"{written}: Permission denied")
        real_write(written, text)
        if written == markdown and stop == "turns edited":
            target.write_bytes(target.read_bytes().replace(b"Bob", b"Dana"))
        elif written == target and stop == "voices edited":
            path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    monkeypatch.setattr("scribe.cli._write_artifact", artifact_written)

    forgot = runner.invoke(app, ["voices", "forget", "Bob", "--in", str(calls)])

    assert forgot.exit_code == 2, forgot.output
    assert (markdown.read_bytes() if markdown.exists() else None) == shown[0]
    if stop != "turns edited":
        assert target.read_bytes() == shown[1]


def test_forget_unnamed_with_no_calibration_writes_no_enrolled_name_into_turns_or_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    target = scanned(calls, "call4", [axis(0), axis(2), axis(4)], monkeypatch)
    assert _name(target, "Speaker 1", "Alice").exit_code == 0
    outputs = (target, target.with_name("call4.md"))
    kept = [path.read_bytes() for path in outputs]
    assert "Alice" not in {turn.speaker for turn in Transcript.load(target).turns}

    forgot = runner.invoke(app, ["voices", "forget", "--unnamed", "--in", str(calls)])

    assert forgot.exit_code == 0, forgot.output
    assert [path.read_bytes() for path in outputs] == kept


def test_readme_says_apply_holds_the_library_lock() -> None:
    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = " ".join(readme.read_text(encoding="utf-8").split())

    assert (
        "`apply` holds the same lock from its first read to its last write, so a `name`,"
        " `forget` or `calibrate` run then exits 2; an `apply` that finds it held exits 2"
        " and writes nothing."
    ) in text


def test_apply_refuses_a_label_that_numbers_a_speaker_other_than_as_speaker_n(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    data = cast("dict[str, list[dict[str, str]]]", json.loads(target.read_bytes()))
    for turn in data["turns"]:
        turn["speaker"] = {"Speaker 1": "Speaker 01"}.get(turn["speaker"], turn["speaker"])
    target.write_text(json.dumps(data), encoding="utf-8")
    before = target.read_bytes()
    swap(monkeypatch, hearing([axis(0), axis(8)]))

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 2
    assert f"scribe: {target} labels a speaker Speaker 01, not Speaker 1" in result.output
    assert target.read_bytes() == before
    assert not voices_path(target).exists()


def test_show_quotes_the_longest_turn_of_a_speaker_whose_label_a_render_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    first = _bob_calibrated(tmp_path / "Calls", monkeypatch)
    before = runner.invoke(app, ["voices", "show", str(first)])
    assert before.exit_code == 0, before.output
    assert runner.invoke(app, ["voices", "apply", str(first)]).exit_code == 0
    assert b'"Bob"' in first.read_bytes()

    after = runner.invoke(app, ["voices", "show", str(first)])

    assert after.exit_code == 0, after.output
    assert after.output.splitlines()[0].startswith("Speaker 1: ")
    assert not after.output.splitlines()[0].endswith('""')
    # apply stored a decision for each record: show adds it and changes nothing else.
    lines = after.output.splitlines()
    assert ", named Bob, decision enrolled; top " in lines[0]
    assert ", unnamed, decision no_library; top " in lines[1]
    decided = after.output.replace(", decision enrolled;", ";").replace(
        ", decision no_library;", ";"
    )
    assert decided == before.output


@pytest.mark.parametrize("linked", ["entry", "calibration", "self"])
def test_apply_refuses_a_markdown_that_links_to_a_library_file_and_leaves_the_file_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    merged = linked == "self"
    target = stage_call(calls, "call", 1) if merged else stage(calls, "call", 2)
    swap(monkeypatch, hearing([axis(5), axis(0)] if merged else [axis(0), axis(9)]))
    # A merged call's self entry is written by the scan apply runs: the link dangles till then.
    found = {
        "entry": lambda: next(voices.glob("bob.*.voice.json")),
        "calibration": lambda: next(voices.glob("calibration.*.json")),
        "self": lambda: voices / mic_entry_name(calls, "self"),
    }
    held = found[linked]()
    md = target.with_name("call.md")
    md.unlink()
    md.symlink_to(held)

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 2
    assert f"scribe: the markdown {md} is the library file {held}" in result.output
    assert b"**Bob**" not in held.read_bytes()


def test_apply_refuses_a_markdown_that_links_to_a_library_conflict_copy_and_leaves_it_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    # A sync client's copy can be the only file left of Carol's entry.
    copy = voices / "carol.0123456789abcdef.voice (1).json"
    copy.write_text('{"name": "Carol"}\n', encoding="utf-8")
    md = target.with_name("call.md")
    md.unlink()
    md.symlink_to(copy)

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 2
    assert f"scribe: the markdown {md} is the library file {copy}" in result.output
    assert copy.read_text(encoding="utf-8") == '{"name": "Carol"}\n'


def test_apply_refuses_a_turns_json_that_links_to_a_library_conflict_copy_and_leaves_it_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    # The link must read as this call's turns, so the copy holds them.
    copy = voices / "carol.0123456789abcdef.voice (1).json"
    target.rename(copy)
    target.symlink_to(copy)
    before = copy.read_bytes()

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 2
    assert f"scribe: turns.json {target} is the library file {copy}" in result.output
    assert copy.read_bytes() == before


@pytest.mark.parametrize("during", ["voices", "markdown"])
def test_apply_refuses_an_output_linked_to_a_library_conflict_copy_while_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during: str
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    copy = voices / "carol.0123456789abcdef.voice (1).json"
    copy.write_text('{"name": "Carol"}\n', encoding="utf-8")
    md = target.with_name("call.md")
    # Another program, once a write is done, links the output a later write takes to the copy.
    linked = md if during == "voices" else target
    real_voices: Callable[..., None] = cli._rewrite_voices  # pyright: ignore[reportPrivateUsage]  # test seam
    real_write: Callable[..., None] = cli._write_artifact  # pyright: ignore[reportPrivateUsage]  # test seam

    def link() -> None:
        linked.unlink()
        linked.symlink_to(copy)

    def voices_written(*args: object) -> None:
        real_voices(*args)
        link()

    def artifact_written(path: Path, text: str) -> None:
        real_write(path, text)
        if path == md:
            link()

    seams = {
        "voices": ("_rewrite_voices", voices_written),
        "markdown": ("_write_artifact", artifact_written),
    }
    seam, wrapper = seams[during]
    monkeypatch.setattr(f"scribe.cli.{seam}", wrapper)

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 2, result.output
    described = "the markdown" if during == "voices" else "turns.json"
    assert f"scribe: {described} {linked} is the library file {copy}" in result.output
    assert copy.read_text(encoding="utf-8") == '{"name": "Carol"}\n'


def test_apply_refuses_a_library_replaced_while_it_embeds_and_leaves_its_conflict_copy_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call", 2)
    copy = voices / "carol.0123456789abcdef.voice (1).json"
    copy.write_text('{"name": "Carol"}\n', encoding="utf-8")
    # The copy in the folder apply locks, once a sync moves that folder aside.
    linked = tmp_path / "replaced" / copy.name
    md = target.with_name("call.md")
    md.unlink()
    md.symlink_to(linked)
    heard = hearing([axis(0), axis(9)])

    def reply(intervals: list[list[float]]) -> dict[str, object] | str | None:
        # A sync replaces the library folder with a copy of it, the conflict copy resolved.
        replica = Path(shutil.copytree(voices, tmp_path / "replica"))
        (replica / copy.name).unlink()
        voices.rename(linked.parent)
        replica.rename(voices)
        return heard.reply(intervals)

    swap(monkeypatch, FakeWorker(reply))

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 2, result.output
    assert f"scribe: the library {voices} was replaced while apply read it" in result.output
    assert linked.read_text(encoding="utf-8") == '{"name": "Carol"}\n'


def test_apply_refuses_a_markdown_that_links_to_a_calibration_conflict_copy_and_leaves_it_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    # A sync client's copy of a calibration holds no ".voice" in its name.
    calibration = next(voices.glob("calibration.*.json"))
    copy = calibration.with_name(calibration.stem + " (1).json")
    shutil.copyfile(calibration, copy)
    before = copy.read_bytes()
    md = target.with_name("call.md")
    md.unlink()
    md.symlink_to(copy)

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 2, result.output
    assert f"scribe: the markdown {md} is the library file {copy}" in result.output
    assert copy.read_bytes() == before


def test_apply_renders_a_transcript_kept_in_the_library_folder_named_like_a_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = library(tmp_path, monkeypatch)
    _bob_calibrated(tmp_path / "Calls", monkeypatch)
    # The library folder is a folder of transcripts too: none of this call's files is held.
    target = stage(voices, "calibration", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    assert "**Bob**" in target.with_name("calibration.md").read_text(encoding="utf-8")


def test_apply_decides_on_the_voices_file_it_checked_though_another_replaces_it_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import VoicesFile  # noqa: PLC0415 - see above

    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    first = _bob_calibrated(calls, monkeypatch)
    # Staged alike, so its turns are call1's; Speaker 2 is Bob's voice.
    second = scanned(calls, "call2", [axis(9), axis(0)], monkeypatch)
    other = voices_path(second).read_bytes()
    before = first.read_bytes()
    swap(monkeypatch, hearing([axis(0), axis(2)]))

    def replaced(path: Path) -> VoicesFile:
        stored = VoicesFile.model_validate_json(path.read_bytes())
        voices_path(first).write_bytes(other)
        return stored

    monkeypatch.setattr("scribe.cli._read_voices", replaced)

    result = runner.invoke(app, ["voices", "apply", str(first)])

    assert result.exit_code == 2
    assert "changed while apply read it; run it again" in result.output
    assert first.read_bytes() == before


@pytest.mark.parametrize("me", ["", "  "])
def test_apply_on_a_merged_call_with_a_blank_mic_label_names_no_far_speaker_a_self_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, me: str
) -> None:
    from scribe.voices import (  # noqa: PLC0415 - see above
        calibration_name,
        entry_file_name,
        model_key,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _clock(monkeypatch, "mac")
    for entry in _seeds():
        name = entry_file_name("Me", entry.source.audio_sha256, entry.model, "self")
        (voices / name).write_text(entry.model_dump_json(), encoding="utf-8")
    low = _calibration(0.60).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / calibration_name(low.made_at, text)).write_text(text, encoding="utf-8")
    target = stage_call(calls, "call", 1, me=me)
    before = target.read_bytes()
    # The far side is an echo of the operator's voice.
    swap(monkeypatch, hearing([axis(5), axis(0)]))

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    match = cast("dict[str, object]", speakers_of(target)["Speaker 1"]["match"])
    assert (match["decision"], match["name"]) == ("excluded", None)
    assert target.read_bytes() == before


@pytest.mark.parametrize("by", ["matched", "enrolled"])
def test_apply_gives_no_speaker_the_name_a_mic_label_holds_with_spaces_around_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage_call(calls, "call", 1, me=" Bob ")

    def reply(intervals: list[list[float]]) -> dict[str, object]:
        # No vector for the mic side: it is thin and enrolls no self entry.
        heard = [
            None if int((start + end) / 2) // TURN_WORDS % 2 == 0 else axis(0)
            for start, end in intervals
        ]
        return answer(intervals, exclusive=[], embeddings=heard)

    swap(monkeypatch, FakeWorker(reply))
    if by == "enrolled":
        assert runner.invoke(app, ["voices", "scan", str(target)]).exit_code == 0
        assert _name(target, "Speaker 1", "Bob").exit_code == 0
    before = target.read_bytes()

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    assert target.read_bytes() == before
    match = cast("dict[str, object]", speakers_of(target)["Speaker 1"]["match"])
    assert match["decision"] == ("excluded" if by == "matched" else "enrolled")


def test_apply_refuses_a_speaker_whose_enrollment_stopped_before_its_voices_file_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    # Speaker 1 scores 0.8 against Bob.
    target = scanned(calls, "call2", [blend((0, 0.8), (1, 0.6)), axis(9)], monkeypatch)

    def full(*_: object) -> NoReturn:
        raise OSError("No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr("scribe.cli._rewrite_voices", full)
        assert _name(target, "Speaker 1", "Carol").exit_code == 2
    before = voices_path(target).read_bytes()

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 2
    assert f"scribe: Speaker 1 of {voices_path(target)} is enrolled as Carol" in result.output
    assert voices_path(target).read_bytes() == before
    finished = _name(target, "Speaker 1", "Carol")
    assert finished.exit_code == 0, finished.output


def test_apply_names_no_speaker_a_self_name_that_holds_a_line_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scribe.voices import (  # noqa: PLC0415 - see above
        calibration_name,
        entry_file_name,
        model_key,
    )

    voices = library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _clock(monkeypatch, "mac")
    # Self entries whose name holds a line break.
    for entry in _seeds():
        held = entry.model_copy(update={"name": "Bob\nLee"})
        name = entry_file_name(held.name, held.source.audio_sha256, held.model, "self")
        (voices / name).write_text(held.model_dump_json(), encoding="utf-8")
    low = _calibration(0.60).model_copy(update={"model": model_key()})
    text = low.model_dump_json(indent=2) + "\n"
    (voices / calibration_name(low.made_at, text)).write_text(text, encoding="utf-8")
    target = scanned(calls, "call4", [axis(0), axis(9)], monkeypatch)
    before = target.read_bytes()

    result = runner.invoke(app, ["voices", "apply", str(target)])

    assert result.exit_code == 0, result.output
    assert target.read_bytes() == before
    match = cast("dict[str, object]", speakers_of(target)["Speaker 1"]["match"])
    assert (match["decision"], match["name"]) == ("excluded", None)


def test_apply_that_fails_writing_the_markdown_leaves_turns_for_a_rerun_to_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch)
    calls = tmp_path / "Calls"
    _bob_calibrated(calls, monkeypatch)
    target = stage(calls, "call4", 2)
    swap(monkeypatch, hearing([axis(0), axis(9)]))
    md = target.with_name("call4.md")
    md.chmod(0o444)
    before = target.read_bytes()

    failed = runner.invoke(app, ["voices", "apply", str(target)])

    assert failed.exit_code == 2
    assert target.read_bytes() == before
    assert cast("dict[str, object]", speakers_of(target)["Speaker 1"]["named"])["name"] == "Bob"
    md.chmod(0o644)
    fake = hearing([axis(0), axis(9)])
    swap(monkeypatch, fake)
    again = runner.invoke(app, ["voices", "apply", str(target)])
    assert again.exit_code == 0, again.output
    assert fake.calls == []
    assert "**Bob**" in md.read_text(encoding="utf-8")
    assert '"Bob"' in target.read_text(encoding="utf-8")
