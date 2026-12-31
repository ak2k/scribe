from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import inspect
import io
import json
import os
import re
import resource
import socket
import subprocess
import sys
import tempfile
import threading
import time
import typing
from collections.abc import Mapping
from datetime import datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, assert_never, cast, override

import pytest
import structlog
import typer
from structlog.testing import capture_logs
from typer.models import ParameterInfo
from typer.testing import CliRunner

from scribe import call_publish, call_sweep
from scribe import cli as scribe_cli
from scribe.call_publish import pair_name, publish
from scribe.call_watch import marker_path
from scribe.cli import app
from scribe.errors import (
    AppError,
    ExternalServiceError,
    InputValidationError,
    PublishBusyError,
)
from scribe.log import configure
from scribe.pick import ChunkPick, Picking
from scribe.schema import Engine, Source, Transcript, Word
from scribe.writers import to_markdown, to_srt, to_vtt

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence

    from structlog.typing import EventDict
    from typer.testing import Result

cli = CliRunner()
# A file's device and inode.
type _Id = tuple[int, int]


@pytest.fixture(autouse=True)
def own_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every run's publish lock under the test's own folder."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


MIC = "Call 20261118 0958 mic.mp4"
APP = "Call 20261118 0958 app.mp4"
RECEIPT = "Call 20261118 0958.published.json"
SECONDS = 12.3456
# Fixed and well apart, so the sidecar's start and end can be told apart.
BIRTH = 1_795_000_000
# A sub-second part, as a real recording's birth time has.
BIRTH_NS = BIRTH * 10**9 + 987_654_321
MIC_MTIME_NS = 1_795_003_600_123_456_789
APP_MTIME_NS = 1_795_003_601_500_000_000


def ffprobe(seconds: float = SECONDS) -> Callable[..., subprocess.CompletedProcess[str]]:
    def run(argv: list[str], **_settings: object) -> subprocess.CompletedProcess[str]:
        assert argv[0] == "ffprobe"
        return subprocess.CompletedProcess(argv, 0, stdout=f"{seconds}\n", stderr="")

    return run


def broken_ffprobe(argv: list[str], **_settings: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(argv, 1, stdout="", stderr="moov atom not found")


def _stem(folder: Path, name: str, body: bytes, mtime_ns: int) -> Path:
    path = folder / name
    path.write_bytes(body)
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def recorded(
    folder: Path, mic: str = MIC, far: str = APP, *, call: bytes = b"mic side "
) -> tuple[Path, Path]:
    # `call` tells two recordings of the same sizes apart.
    folder.mkdir(parents=True, exist_ok=True)
    return (
        _stem(folder, mic, call * 1000, MIC_MTIME_NS),
        _stem(folder, far, call.replace(b"mic", b"app") * 1500, APP_MTIME_NS),
    )


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def sidecar(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))


def listing(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def stamp(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch).astimezone()


@pytest.mark.parametrize(
    ("mic", "far", "name"),
    [
        (MIC, APP, "Call 20261118 0958"),
        ("Call 20261118 0958 mic 2.mp4", "Call 20261118 0958 app 2.mp4", "Call 20261118 0958 2"),
        ("Call 20261118 0958 mic 12.mp4", "Call 20261118 0958 app 12.mp4", "Call 20261118 0958 12"),
    ],
)
def test_the_pair_is_named_by_its_shared_part(mic: str, far: str, name: str) -> None:
    assert pair_name(Path(mic), Path(far)) == name


@pytest.mark.parametrize(
    ("mic", "far"),
    [
        (APP, MIC),
        (MIC, MIC),
        (MIC, "Call 20261118 0959 app.mp4"),
        (MIC, "Call 20261118 0958 app 2.mp4"),
        ("Call 20261118 0958 mic 2.mp4", APP),
        ("Call 20261118 0958 mic.m4a", "Call 20261118 0958 app.m4a"),
        ("call-mic.mp4", "call-app.mp4"),
        ("Call 2026111 0958 mic.mp4", "Call 2026111 0958 app.mp4"),
    ],
)
def test_a_mismatched_pair_is_refused_before_anything_moves(
    tmp_path: Path, mic: str, far: str
) -> None:
    folder = tmp_path / "rec"
    folder.mkdir()
    (folder / mic).write_bytes(b"m")
    if far != mic:
        (folder / far).write_bytes(b"a")
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(InputValidationError, match="pair"):
        publish(folder / mic, folder / far, out, run=ffprobe())

    assert listing(out) == []
    assert (folder / mic).exists()


def test_without_a_folder_the_stems_stay_and_the_sidecar_lands_beside_them(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")

    paths = publish(mic, far, None, run=ffprobe())

    assert paths == (mic.resolve(), far.resolve())
    assert listing(tmp_path / "rec") == sorted([MIC, APP, "Call 20261118 0958.json"])
    car = sidecar(tmp_path / "rec" / "Call 20261118 0958.json")
    assert car["schema"] == "scribe.call/1"
    assert car["host"] == socket.gethostname().split(".")[0]
    assert car["stems"] == {
        "mic": {"name": MIC, "size": 9000, "md5": md5(mic), "duration_ms": 12346},
        "app": {"name": APP, "size": 13500, "md5": md5(far), "duration_ms": 12346},
    }
    assert datetime.fromisoformat(str(car["end"])) == stamp(APP_MTIME_NS // 10**9)
    assert datetime.fromisoformat(str(car["end"])).utcoffset() is not None


def test_the_sidecar_log_line_names_a_numbered_call_with_its_number(tmp_path: Path) -> None:
    # Two recordings of one minute differ only by the number, so the log names that one.
    mic, far = recorded(
        tmp_path / "rec", "Call 20261118 0958 mic 2.mp4", "Call 20261118 0958 app 2.mp4"
    )

    with capture_logs() as logs:
        publish(mic, far, None, run=ffprobe())

    written = [e for e in logs if e["event"] == "call sidecar written"]
    assert [e["call"] for e in written] == ["Call 20261118 0958 2"]


def test_a_folder_naming_the_stems_own_moves_nothing(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")

    paths = publish(mic, far, tmp_path / "rec" / ".." / "rec", run=ffprobe())

    assert paths == (mic.resolve(), far.resolve())
    assert listing(tmp_path / "rec") == sorted([MIC, APP, "Call 20261118 0958.json"])


def test_the_stems_move_whole_with_their_sidecar(tmp_path: Path) -> None:
    mic_name, far_name = "Call 20261118 0958 mic 2.mp4", "Call 20261118 0958 app 2.mp4"
    mic, far = recorded(tmp_path / "rec", mic_name, far_name)
    want = {"mic": (mic.read_bytes(), md5(mic)), "app": (far.read_bytes(), md5(far))}
    out = tmp_path / "out"
    out.mkdir()

    paths = publish(mic, far, out, run=ffprobe())

    assert paths == (out.resolve() / mic_name, out.resolve() / far_name)
    assert listing(tmp_path / "rec") == sorted(["published", "Call 20261118 0958 2.published.json"])
    assert listing(out) == sorted([mic_name, far_name, "Call 20261118 0958 2.json"])
    assert paths[0].read_bytes() == want["mic"][0]
    assert paths[1].read_bytes() == want["app"][0]
    assert paths[0].stat().st_mtime_ns == MIC_MTIME_NS
    assert paths[1].stat().st_mtime_ns == APP_MTIME_NS
    stems = sidecar(out / "Call 20261118 0958 2.json")["stems"]
    assert stems == {
        "mic": {"name": mic_name, "size": 9000, "md5": want["mic"][1], "duration_ms": 12346},
        "app": {"name": far_name, "size": 13500, "md5": want["app"][1], "duration_ms": 12346},
    }


def _watch_folders(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Record each folder opened, synced and listed while a publish runs."""
    opened: list[Path] = []
    synced: list[Path] = []
    listed: list[Path] = []
    folders: dict[int, Path] = {}
    real_open, real_fsync, real_close = os.open, os.fsync, os.close
    real_scandir, real_listdir = os.scandir, os.listdir

    def watched_open(path: str | os.PathLike[str], flags: int, *rest: int) -> int:
        descriptor = real_open(path, flags, *rest)
        if Path(path).is_dir():
            opened.append(Path(path).resolve())
            folders[descriptor] = Path(path).resolve()
        return descriptor

    def watched_fsync(descriptor: int) -> None:
        if descriptor in folders:
            synced.append(folders[descriptor])
        real_fsync(descriptor)

    def watched_close(descriptor: int) -> None:
        # A closed descriptor's number is reused, often for a file's own fsync.
        folders.pop(descriptor, None)
        real_close(descriptor)

    def watched_scandir(path: str | os.PathLike[str] = ".") -> Iterator[os.DirEntry[str]]:
        listed.append(Path(path).resolve())
        return real_scandir(path)

    def watched_listdir(path: str | os.PathLike[str] = ".") -> list[str]:
        listed.append(Path(path).resolve())
        return real_listdir(path)

    monkeypatch.setattr(os, "open", watched_open)
    monkeypatch.setattr(os, "fsync", watched_fsync)
    monkeypatch.setattr(os, "close", watched_close)
    monkeypatch.setattr(os, "scandir", watched_scandir)
    monkeypatch.setattr(os, "listdir", watched_listdir)
    return opened, synced, listed


def test_on_macos_a_publish_opens_and_lists_no_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish._SYNCS_FOLDERS", False, raising=False)

    with monkeypatch.context() as patched:
        opened, _synced, listed = _watch_folders(patched)
        publish(mic, far, out, run=ffprobe())

    assert opened == []
    assert out.resolve() not in listed
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])
    assert listing(out) == sorted([MIC, APP, "Call 20261118 0958.json"])


def test_elsewhere_a_publish_syncs_both_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish._SYNCS_FOLDERS", True, raising=False)

    with monkeypatch.context() as patched:
        opened, synced, _listed = _watch_folders(patched)
        publish(mic, far, out, run=ffprobe())

    assert out.resolve() in opened
    assert (tmp_path / "rec").resolve() in opened
    assert out.resolve() in synced
    assert (tmp_path / "rec").resolve() in synced


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS records a settable birth time")
def test_the_moved_stems_keep_their_birth_time(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    # A birth time follows an mtime set earlier than it, so this puts it in the past.
    for path in (mic, far):
        os.utime(path, ns=(BIRTH_NS, BIRTH_NS))
    os.utime(mic, ns=(MIC_MTIME_NS, MIC_MTIME_NS))
    os.utime(far, ns=(APP_MTIME_NS, APP_MTIME_NS))
    births = (mic.stat().st_birthtime, far.stat().st_birthtime)
    assert all(abs(birth - BIRTH_NS / 1e9) < 1e-6 for birth in births)
    out = tmp_path / "out"
    out.mkdir()

    paths = publish(mic, far, out, run=ffprobe())

    for path, birth, mtime_ns in zip(paths, births, (MIC_MTIME_NS, APP_MTIME_NS), strict=True):
        # Python reads a birth time only as a float, which holds it to about 0.2 µs here.
        assert abs(path.stat().st_birthtime - birth) < 1e-6
        assert path.stat().st_mtime_ns == mtime_ns
    car = sidecar(out / "Call 20261118 0958.json")
    assert datetime.fromisoformat(str(car["start"])) == stamp(BIRTH)


def test_without_a_birth_time_the_start_is_the_mic_mtime_less_its_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unrecorded(_info: os.stat_result) -> None:
        return None

    monkeypatch.setattr("scribe.call_publish.birth_time", unrecorded)
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()

    publish(mic, far, out, run=ffprobe(600.0))

    car = sidecar(out / "Call 20261118 0958.json")
    assert datetime.fromisoformat(str(car["start"])) == stamp(MIC_MTIME_NS // 10**9 - 600)


def _refused_whole(tmp_path: Path, sources: tuple[Path, Path], out: Path) -> None:
    assert listing(tmp_path / "rec") == sorted(path.name for path in sources)
    assert listing(out) == []


def test_a_failed_second_copy_leaves_nothing_in_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    real = call_publish.copy_stem

    def copy(source: Path, part: Path) -> None:
        if source.name == APP:
            part.write_bytes(b"half")
            raise OSError(28, "No space left on device")
        real(source, part)

    monkeypatch.setattr("scribe.call_publish.copy_stem", copy)

    with pytest.raises(AppError, match="No space left"):
        publish(mic, far, out, run=ffprobe())

    _refused_whole(tmp_path, (mic, far), out)


def test_a_failed_second_install_takes_the_first_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    real = call_publish.install_final

    def install(part: Path, final: Path) -> None:
        if final.name == APP:
            raise OSError(5, "Input/output error")
        real(part, final)

    monkeypatch.setattr("scribe.call_publish.install_final", install)

    with pytest.raises(AppError, match="Input/output error"):
        publish(mic, far, out, run=ffprobe())

    _refused_whole(tmp_path, (mic, far), out)


def test_a_failed_probe_moves_nothing(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(ExternalServiceError, match="ffprobe exited 1"):
        publish(mic, far, out, run=broken_ffprobe)

    _refused_whole(tmp_path, (mic, far), out)


def _other_call(out: Path, *names: str, size: int | None = None) -> dict[str, bytes]:
    # Another recording under a pair's names: the given size, else its own.
    body = b"another call" if size is None else b"x" * size
    for name in names:
        (out / name).write_bytes(body)
    return {name: body for name in names}


def _published_as(out: Path, suffix: str) -> tuple[Path, Path]:
    return (
        out.resolve() / f"Call 20261118 0958 mic{suffix}.mp4",
        out.resolve() / f"Call 20261118 0958 app{suffix}.mp4",
    )


def test_a_different_file_at_a_final_name_sends_the_pair_to_the_next_number(
    tmp_path: Path,
) -> None:
    mic, far = recorded(tmp_path / "rec")
    want = (mic.read_bytes(), far.read_bytes())
    out = tmp_path / "out"
    out.mkdir()
    others = _other_call(out, APP)

    paths = publish(mic, far, out, run=ffprobe())

    assert paths == _published_as(out, " 2")
    assert (paths[0].read_bytes(), paths[1].read_bytes()) == want
    assert (out / APP).read_bytes() == others[APP]
    assert not (out / MIC).exists()
    assert listing(out) == sorted([APP, paths[0].name, paths[1].name, "Call 20261118 0958 2.json"])
    stems = sidecar(out / "Call 20261118 0958 2.json")["stems"]
    assert isinstance(stems, dict)
    assert stems["mic"] == {
        "name": paths[0].name,
        "size": 9000,
        "md5": md5(paths[0]),
        "duration_ms": 12346,
    }
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])


def test_a_same_size_file_of_other_content_is_not_taken_for_the_published_stem(
    tmp_path: Path,
) -> None:
    mic, far = recorded(tmp_path / "rec")
    want = (mic.read_bytes(), far.read_bytes())
    out = tmp_path / "out"
    out.mkdir()
    # Each side's name holds other bytes of exactly that side's size.
    others = {
        **_other_call(out, MIC, size=len(want[0])),
        **_other_call(out, APP, size=len(want[1])),
    }
    assert (others[MIC], others[APP]) != want

    paths = publish(mic, far, out, run=ffprobe())

    assert paths == _published_as(out, " 2")
    assert (paths[0].read_bytes(), paths[1].read_bytes()) == want
    assert (out / MIC).read_bytes() == others[MIC]
    assert (out / APP).read_bytes() == others[APP]


def test_taken_numbers_are_skipped(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    _other_call(out, MIC, APP, "Call 20261118 0958 mic 2.mp4", "Call 20261118 0958 app 3.mp4")

    paths = publish(mic, far, out, run=ffprobe())

    assert paths == _published_as(out, " 4")
    assert (out / "Call 20261118 0958 4.json").exists()


def test_a_numbered_source_counts_from_its_own_number(tmp_path: Path) -> None:
    mic_name, far_name = "Call 20261118 0958 mic 2.mp4", "Call 20261118 0958 app 2.mp4"
    mic, far = recorded(tmp_path / "rec", mic_name, far_name)
    out = tmp_path / "out"
    out.mkdir()
    _other_call(out, far_name)

    paths = publish(mic, far, out, run=ffprobe())

    assert paths == _published_as(out, " 3")
    assert not (out / MIC).exists()
    assert (out / "Call 20261118 0958 3.json").exists()


def test_a_rerun_after_a_numbered_publish_recovers_onto_its_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    _other_call(out, MIC, APP)
    real = Path.unlink

    def stuck(self: Path, *, missing_ok: bool = False) -> None:
        if self.parent.name == "rec" and self.suffix == ".mp4":
            raise PermissionError(1, "Operation not permitted")
        real(self, missing_ok=missing_ok)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "unlink", stuck)
        first = publish(mic, far, out, run=ffprobe())
    assert listing(tmp_path / "rec") == sorted([MIC, APP, RECEIPT, "published"])
    (out / "Call 20261118 0958 2.json").unlink()

    again = publish(mic, far, out, run=ffprobe())

    assert again == first == _published_as(out, " 2")
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])
    assert (out / "Call 20261118 0958 2.json").exists()
    assert not (out / "Call 20261118 0958 mic 3.mp4").exists()


def test_a_published_pair_is_left_as_it_is_and_gets_a_missing_sidecar(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    first = publish(mic, far, out, run=ffprobe())
    car = out / "Call 20261118 0958.json"
    written = car.read_bytes()
    car.unlink()

    again = publish(mic, far, out, run=ffprobe())

    assert again == first
    assert car.read_bytes() == written
    assert listing(out) == sorted([MIC, APP, car.name])
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])


def test_a_published_pair_keeps_the_sidecar_it_has(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    publish(mic, far, out, run=ffprobe())
    car = out / "Call 20261118 0958.json"
    car.write_text("{}", encoding="utf-8")

    publish(mic, far, out, run=broken_ffprobe)

    assert car.read_text(encoding="utf-8") == "{}"


def test_a_source_already_copied_whole_is_deleted_and_the_sidecar_written(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    for path in (mic, far):
        (out / path.name).write_bytes(path.read_bytes())

    paths = publish(mic, far, out, run=ffprobe())

    assert paths == (out.resolve() / MIC, out.resolve() / APP)
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])
    assert listing(out) == sorted([MIC, APP, "Call 20261118 0958.json"])
    stems = sidecar(out / "Call 20261118 0958.json")["stems"]
    assert isinstance(stems, dict)
    assert stems["app"] == {"name": APP, "size": 13500, "md5": md5(out / APP), "duration_ms": 12346}


def test_a_missing_stem_is_refused(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    far.unlink()
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(AppError, match="published copy not found"):
        publish(mic, far, out, run=ffprobe())

    assert listing(out) == []
    assert mic.exists()


def test_cli_expands_the_folder_and_prints_the_two_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()

    result = cli.invoke(app, ["call-publish", str(mic), str(far), "--to", "~/Calls"])

    assert result.exit_code == 0, result.output
    out = (tmp_path / "Calls").resolve()
    assert result.stdout == f"{out / MIC}\n{out / APP}\n"
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])


def test_cli_exits_2_on_a_failure_and_prints_no_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", broken_ffprobe)
    mic, far = recorded(tmp_path / "rec")

    result = cli.invoke(app, ["call-publish", str(mic), str(far)])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "ffprobe exited 1" in result.stderr


def test_a_copy_that_does_not_match_its_source_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()

    def truncated(source: Path, part: Path) -> None:
        part.write_bytes(source.read_bytes()[:-1])

    monkeypatch.setattr("scribe.call_publish.copy_stem", truncated)

    with pytest.raises(AppError, match="does not match"):
        publish(mic, far, out, run=ffprobe())

    _refused_whole(tmp_path, (mic, far), out)


def test_stems_in_two_folders_are_refused(tmp_path: Path) -> None:
    mic, _ = recorded(tmp_path / "rec")
    _, far = recorded(tmp_path / "elsewhere")

    with pytest.raises(InputValidationError, match="different folders"):
        publish(mic, far, None, run=ffprobe())

    assert listing(tmp_path / "rec") == sorted([MIC, APP])


def test_a_missing_publish_folder_is_refused(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")

    with pytest.raises(AppError, match="no folder"):
        publish(mic, far, tmp_path / "absent", run=ffprobe())

    assert listing(tmp_path / "rec") == sorted([MIC, APP])
    assert not (tmp_path / "absent").exists()


def test_a_source_that_cannot_be_deleted_still_publishes_and_a_rerun_removes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    real = Path.unlink

    def stuck(self: Path, *, missing_ok: bool = False) -> None:
        if self == far:
            raise PermissionError(1, "Operation not permitted")
        real(self, missing_ok=missing_ok)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "unlink", stuck)
        result = cli.invoke(app, ["call-publish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out.resolve() / MIC}\n{out.resolve() / APP}\n"
    assert "cannot hold a published source" in result.stderr
    assert listing(tmp_path / "rec") == sorted([APP, RECEIPT, "published"])
    assert listing(out) == sorted([MIC, APP, "Call 20261118 0958.json"])

    again = cli.invoke(app, ["call-publish", str(mic), str(far), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert again.stdout == result.stdout
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])


def test_a_copy_of_the_right_size_but_other_bytes_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()

    def flipped(source: Path, part: Path) -> None:
        body = bytearray(source.read_bytes())
        body[len(body) // 2] ^= 0xFF
        part.write_bytes(bytes(body))

    monkeypatch.setattr("scribe.call_publish.copy_stem", flipped)

    with pytest.raises(AppError, match="does not match"):
        publish(mic, far, out, run=ffprobe())

    _refused_whole(tmp_path, (mic, far), out)


def _failing_sidecar_write(monkeypatch: pytest.MonkeyPatch) -> None:
    real = Path.replace

    def replace(self: Path, target: Path) -> Path:
        if Path(target).suffix == ".json":
            raise OSError(28, "No space left on device")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)


def test_a_failed_sidecar_write_keeps_both_sources_and_a_rerun_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()

    with monkeypatch.context() as patched:
        _failing_sidecar_write(patched)
        with pytest.raises(AppError, match="No space left"):
            publish(mic, far, out, run=ffprobe())

    assert listing(tmp_path / "rec") == sorted([MIC, APP])
    assert listing(out) == sorted([MIC, APP])

    publish(mic, far, out, run=ffprobe())

    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])
    assert listing(out) == sorted([MIC, APP, "Call 20261118 0958.json"])


def test_a_final_that_changes_before_the_delete_keeps_both_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    real = Path.replace

    def replace(self: Path, target: Path) -> Path:
        done = real(self, target)
        if Path(target).suffix == ".json":
            with (out / APP).open("r+b") as handle:
                handle.truncate(10)
        return done

    monkeypatch.setattr(Path, "replace", replace)

    with pytest.raises(AppError, match="not this call's"):
        publish(mic, far, out, run=ffprobe())

    assert listing(tmp_path / "rec") == sorted([MIC, APP])


def test_a_pair_stopped_between_its_renames_is_finished(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    (out / MIC).write_bytes(mic.read_bytes())

    paths = publish(mic, far, out, run=ffprobe())

    assert paths == _published_as(out, "")
    assert paths[1].read_bytes() == b"app side " * 1500
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])
    assert listing(out) == sorted([MIC, APP, "Call 20261118 0958.json"])


def _hold_lock(tmp_path: Path) -> int:
    lock = tmp_path / "state" / "scribe" / "call-publish.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return descriptor


def test_a_publish_that_waits_out_the_lock_does_nothing(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    held = _hold_lock(tmp_path)
    try:
        with pytest.raises(PublishBusyError, match="another publish held"):
            publish(mic, far, out, run=ffprobe(), lock_timeout=0.2)
    finally:
        os.close(held)

    assert listing(tmp_path / "rec") == sorted([MIC, APP])
    assert listing(out) == []


def test_cli_exits_3_when_the_lock_stays_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    monkeypatch.setattr("scribe.call_publish.LOCK_SECONDS", 0.2)
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    held = _hold_lock(tmp_path)
    try:
        result = cli.invoke(app, ["call-publish", str(mic), str(far), "--to", str(out)])
    finally:
        os.close(held)

    assert result.exit_code == 3
    assert result.stdout == ""
    assert listing(tmp_path / "rec") == sorted([MIC, APP])
    assert listing(out) == []


def test_a_duration_under_a_millisecond_is_refused_before_anything_moves(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(AppError, match="under a millisecond"):
        publish(mic, far, out, run=ffprobe(0.0004))

    _refused_whole(tmp_path, (mic, far), out)


def test_two_publishers_of_one_name_install_one_pair_and_the_loser_keeps_its_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = recorded(tmp_path / "a")
    second = recorded(tmp_path / "b", call=b"MIC SIDE ")
    assert [path.stat().st_size for path in first] == [path.stat().st_size for path in second]
    bodies = {
        "a": tuple(path.read_bytes() for path in first),
        "b": tuple(path.read_bytes() for path in second),
    }
    out = tmp_path / "out"
    out.mkdir()
    a_verified, b_verified, a_done = threading.Event(), threading.Event(), threading.Event()
    real = os.utime

    # The first time stamp a run makes falls after it verified its copies and
    # before its renames: A waits there while B stages and verifies, and B
    # waits there until A has finished.
    def utime(path: Path, *, ns: tuple[int, int]) -> None:
        name = threading.current_thread().name
        if name == "a" and not a_verified.is_set():
            a_verified.set()
            assert b_verified.wait(5)
        elif name == "b" and not b_verified.is_set():
            b_verified.set()
            assert a_done.wait(5)
        real(path, ns=ns)

    monkeypatch.setattr(os, "utime", utime)
    outcome: dict[str, tuple[Path, Path] | BaseException] = {}

    def run(name: str, stems: tuple[Path, Path]) -> None:
        try:
            # Two users' runs: each holds only its own lock.
            outcome[name] = publish(*stems, out, run=ffprobe(), state=tmp_path / f"state-{name}")
        except BaseException as exc:  # noqa: BLE001  # handed to the test thread to assert on
            outcome[name] = exc
        finally:
            if name == "a":
                a_done.set()

    a = threading.Thread(target=run, args=("a", first), name="a")
    b = threading.Thread(target=run, args=("b", second), name="b")
    a.start()
    assert a_verified.wait(5)
    b.start()
    a.join(10)
    b.join(10)

    assert outcome["a"] == _published_as(out, "")
    assert ((out / MIC).read_bytes(), (out / APP).read_bytes()) == bodies["a"]
    assert isinstance(outcome["b"], AppError)
    assert "appeared while publishing" in str(outcome["b"])
    assert listing(out) == sorted([MIC, APP, "Call 20261118 0958.json"])
    assert listing(tmp_path / "a") == sorted(["published", RECEIPT])
    assert listing(tmp_path / "b") == sorted([MIC, APP])

    monkeypatch.setattr(os, "utime", real)
    again = publish(*second, out, run=ffprobe())

    assert again == _published_as(out, " 2")
    assert (again[0].read_bytes(), again[1].read_bytes()) == bodies["b"]
    assert listing(tmp_path / "b") == sorted(["published", RECEIPT])


def test_a_repeat_after_a_renumbered_publish_returns_the_renumbered_pair(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    older = publish(*recorded(tmp_path / "rec"), out, run=ffprobe())
    newer = recorded(tmp_path / "rec", call=b"MIC SIDE ")
    bodies = tuple(path.read_bytes() for path in newer)

    published = publish(*newer, out, run=ffprobe())
    again = publish(*newer, out, run=ffprobe())

    assert older == _published_as(out, "")
    assert published == again == _published_as(out, " 2")
    assert (again[0].read_bytes(), again[1].read_bytes()) == bodies
    receipt = sidecar(tmp_path / "rec" / RECEIPT)
    assert receipt == {
        "mic": {"path": str(published[0]), "md5": md5(published[0])},
        "app": {"path": str(published[1]), "md5": md5(published[1])},
    }


def test_published_copies_without_a_receipt_are_not_taken_for_the_sources(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    for path in (mic, far):
        (out / path.name).write_bytes(path.read_bytes())
        path.unlink()

    with pytest.raises(AppError, match="published copy not found"):
        publish(mic, far, out, run=ffprobe())

    assert listing(out) == sorted([MIC, APP])


def test_a_published_copy_that_changed_since_its_receipt_is_not_taken(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    publish(mic, far, out, run=ffprobe())
    (out / APP).write_bytes(b"app side " * 1499 + b"APP SIDE ")

    with pytest.raises(AppError, match="published copy not found"):
        publish(mic, far, out, run=ffprobe())


def test_an_unreadable_receipt_is_not_taken(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    publish(mic, far, out, run=ffprobe())
    (tmp_path / "rec" / RECEIPT).write_text('{"mic": {}}', encoding="utf-8")

    with pytest.raises(AppError, match="published copy not found: unreadable"):
        publish(mic, far, out, run=ffprobe())


def test_a_run_paused_before_its_install_never_replaces_the_winners_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    winner = recorded(tmp_path / "a")
    loser = recorded(tmp_path / "b", call=b"MIC SIDE ")
    bodies = tuple(path.read_bytes() for path in winner)
    out = tmp_path / "out"
    out.mkdir()
    paused, finished = threading.Event(), threading.Event()
    real = call_publish.install_final

    # The loser has checked that its finals are free and stops before its
    # first install until the winner has published and deleted its sources.
    def install(part: Path, final: Path) -> None:
        if threading.current_thread().name == "b" and not paused.is_set():
            paused.set()
            assert finished.wait(5)
        real(part, final)

    monkeypatch.setattr("scribe.call_publish.install_final", install)
    outcome: dict[str, tuple[Path, Path] | BaseException] = {}

    def run() -> None:
        try:
            outcome["b"] = publish(*loser, out, run=ffprobe(), state=tmp_path / "state-b")
        except BaseException as exc:  # noqa: BLE001  # handed to the test thread to assert on
            outcome["b"] = exc

    b = threading.Thread(target=run, name="b")
    b.start()
    assert paused.wait(5)
    won = publish(*winner, out, run=ffprobe(), state=tmp_path / "state-a")
    finished.set()
    b.join(10)

    assert won == _published_as(out, "")
    assert listing(tmp_path / "a") == sorted(["published", RECEIPT])
    assert (won[0].read_bytes(), won[1].read_bytes()) == bodies
    assert isinstance(outcome["b"], AppError)
    assert listing(tmp_path / "b") == sorted([MIC, APP])
    assert listing(out) == sorted([MIC, APP, "Call 20261118 0958.json"])


@pytest.mark.parametrize(
    "platform",
    [
        pytest.param(
            "darwin",
            marks=pytest.mark.skipif(sys.platform != "darwin", reason="renamex_np is macOS's"),
        ),
        "linux",
    ],
)
def test_an_install_never_replaces_a_final(tmp_path: Path, platform: str) -> None:
    part, final, taken = tmp_path / "a.part", tmp_path / "a.mp4", tmp_path / "b.mp4"
    part.write_bytes(b"ours")
    taken.write_bytes(b"theirs")

    with pytest.raises(FileExistsError):
        call_publish.install_final(part, taken, platform)
    assert (part.read_bytes(), taken.read_bytes()) == (b"ours", b"theirs")

    call_publish.install_final(part, final, platform)
    assert final.read_bytes() == b"ours"
    assert not part.exists()


def test_a_final_swapped_for_same_size_bytes_before_the_delete_keeps_both_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    real = Path.replace

    def replace(self: Path, target: Path) -> Path:
        done = real(self, target)
        if Path(target).name == "Call 20261118 0958.json":
            swapped = bytearray((out / APP).read_bytes())
            swapped[0] ^= 0xFF
            (out / APP).write_bytes(bytes(swapped))
        return done

    monkeypatch.setattr(Path, "replace", replace)

    with pytest.raises(AppError, match="not this call's"):
        publish(mic, far, out, run=ffprobe())

    assert listing(tmp_path / "rec") == sorted([MIC, APP])


_STEP_KEYS = ("audio_path", "diarize", "mic_path", "app_path", "input_path")


def _steps(monkeypatch: pytest.MonkeyPatch, *names: str) -> list[tuple[str, dict[str, object]]]:
    """Stand in for the named scribe.cli commands; return each call's arguments, bound."""
    calls: list[tuple[str, dict[str, object]]] = []
    for name in names:
        signature = inspect.signature(cast("Callable[..., object]", getattr(scribe_cli, name)))

        def step(
            *args: object, _name: str = name, _sig: inspect.Signature = signature, **kwargs: object
        ) -> None:
            bound = _sig.bind(*args, **kwargs)
            bound.apply_defaults()
            # A typer placeholder here would reach the real command as a value.
            arguments: dict[str, object] = dict(bound.arguments)
            unset = [k for k, v in arguments.items() if isinstance(v, ParameterInfo)]
            assert unset == [], f"{_name} called with {unset} unset"
            calls.append((_name, arguments))

        # Seen as the real command, so a caller that reads its parameters still can.
        setattr(step, "__signature__", signature)  # noqa: B010  # see above
        monkeypatch.setattr(scribe_cli, name, step)
    return calls


def test_call_finish_publishes_then_transcribes_merges_and_renders_the_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    out = (tmp_path / "Calls").resolve()
    base = MIC.removesuffix(" mic.mp4")
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])
    assert [(name, {k: args[k] for k in _STEP_KEYS if k in args}) for name, args in calls] == [
        ("transcribe", {"audio_path": out / MIC, "diarize": False}),
        ("transcribe", {"audio_path": out / APP, "diarize": True}),
        (
            "merge",
            {
                "mic_path": out / f"{base} mic.transcript.json",
                "app_path": out / f"{base} app.transcript.json",
            },
        ),
        ("turns", {"input_path": out / f"{base} mic.merged.json"}),
    ]


def test_call_finish_runs_voices_after_turns_when_a_library_is_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    out = (tmp_path / "Calls").resolve()
    base = MIC.removesuffix(" mic.mp4")
    calls = _steps(monkeypatch, "transcribe", "merge", "turns", "voices_apply")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [(name, args.get("turns_path")) for name, args in calls][-2:] == [
        ("turns", None),
        ("voices_apply", out / f"{base} mic.merged.turns.json"),
    ]


def test_call_finish_runs_no_voices_step_while_the_library_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    calls = _steps(monkeypatch, "transcribe", "merge", "turns", "voices_apply")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(tmp_path / "Calls")])

    assert result.exit_code == 0, result.output
    assert [name for name, _args in calls] == ["transcribe", "transcribe", "merge", "turns"]


def _voices_lines(stderr: str) -> list[str]:
    """The lines the voices step writes; another line may hold a path that says voices."""
    return [line for line in stderr.splitlines() if line.startswith("scribe: voices:")]


def test_call_finish_exits_0_with_one_stderr_line_when_the_voices_step_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    _steps(monkeypatch, "transcribe", "merge", "turns")

    def voices_apply(turns_path: Path) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr("scribe.cli.voices_apply", voices_apply)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(tmp_path / "Calls")])

    assert result.exit_code == 0, result.output
    assert _voices_lines(result.stderr) == ["scribe: voices: boom"]


class _GoneStderr(io.TextIOBase):
    """A stderr whose reader has gone: every write fails as a broken pipe's does."""

    @override
    def write(self, s: str, /) -> int:
        raise BrokenPipeError(errno.EPIPE, os.strerror(errno.EPIPE))


def _closed_stderr() -> io.TextIOBase:
    stream = io.StringIO()
    stream.close()
    return stream


@pytest.mark.parametrize("gone", [_GoneStderr, _closed_stderr], ids=["broken-pipe", "closed"])
def test_call_finish_exits_0_when_the_voices_step_raises_and_stderr_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: Callable[[], io.TextIOBase]
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    _steps(monkeypatch, "transcribe", "merge", "turns")

    def voices_apply(turns_path: Path) -> None:
        # The runner puts its own stderr back when the command returns.
        sys.stderr = gone()
        raise RuntimeError("boom")

    monkeypatch.setattr("scribe.cli.voices_apply", voices_apply)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(tmp_path / "Calls")])

    assert result.exception is None, repr(result.exception)
    assert result.exit_code == 0


_VOICES_CHILD = """
import sys
from pathlib import Path
from scribe import cli
def voices_apply(turns_path):
    raise RuntimeError("boom")
if sys.argv[2] != "reports":
    cli.voices_apply = voices_apply
if sys.argv[2] == "no-stderr":
    sys.stderr = None
cli._voices_after_turns(Path(sys.argv[1]))
"""


# no-stderr: a process started with no stderr at all has None there.
@pytest.mark.parametrize("failure", ["raises", "reports", "no-stderr"])
def test_the_voices_step_leaves_exit_0_in_a_process_whose_stderr_is_gone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Literal["raises", "reports", "no-stderr"],
) -> None:
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    argv = [sys.executable, "-c", _VOICES_CHILD, str(tmp_path / "x mic.merged.turns.json"), failure]
    reader, writer = os.pipe()
    os.close(reader)
    try:
        # A real process: its shutdown flushes stderr again, which the runner's stream never does.
        # S603: this interpreter, a constant program and test-chosen arguments.
        child = subprocess.run(argv, stderr=writer, check=False, timeout=60)  # noqa: S603
    finally:
        os.close(writer)

    assert child.returncode == 0


def end_fifo_reads(fifo: Path, worker: threading.Thread) -> None:
    """Give each read `worker` waits for on `fifo` an end of file, so that the run can end.

    The FIFO is replaced after 60 s, and the run then has 60 s more.
    """
    for _ in range(600):
        if not worker.is_alive():
            return
        # A writer that comes and goes ends the read; the open fails while no read waits.
        with contextlib.suppress(OSError):
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        worker.join(timeout=0.1)
    # A read that comes later finds an empty file; the close ends one that waits by now.
    empty = fifo.with_name("empty")
    empty.touch()
    with contextlib.suppress(FileNotFoundError):
        writer = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
        empty.replace(fifo)
        os.close(writer)
    worker.join(timeout=60)


def test_call_finish_runs_no_voices_step_on_turns_written_to_a_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    out = (tmp_path / "Calls").resolve()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    # turns wrote its stream to this FIFO and its reader took it; nothing writes it again.
    fifo = out / MIC.replace(".mp4", ".merged.turns.json")
    os.mkfifo(fifo)
    _steps(monkeypatch, "transcribe", "merge", "turns")
    results: list[Result] = []
    args = ["call-finish", str(mic), str(far), "--to", str(out)]
    runner = threading.Thread(target=lambda: results.append(cli.invoke(app, args)), daemon=True)

    runner.start()
    runner.join(timeout=60)
    waited = runner.is_alive()
    # The run restores stderr when it ends.
    end_fifo_reads(fifo, runner)

    assert not waited, "call-finish waited for a writer on its turns FIFO"
    assert results[0].exit_code == 0, results[0].output
    assert f"scribe: voices: {fifo} is not a regular file" in results[0].stderr.splitlines()


def test_call_finish_runs_no_voices_step_when_its_markdown_is_a_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    out = (tmp_path / "Calls").resolve()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    (out / MIC.replace(".mp4", ".merged.turns.json")).write_text("{}\n", encoding="utf-8")
    # turns streamed its markdown here and the reader is gone: a named rewrite would wait.
    fifo = out / MIC.replace(".mp4", ".merged.md")
    os.mkfifo(fifo)
    calls = _steps(monkeypatch, "transcribe", "merge", "turns", "voices_apply")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [name for name, _args in calls][-1] == "turns"
    assert _voices_lines(result.stderr) == [f"scribe: voices: {fifo} is not a regular file"]


def test_call_finish_refuses_a_voices_forget_run_while_its_voices_step_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    _steps(monkeypatch, "transcribe", "merge", "turns")
    forget = ["voices", "forget", "--unnamed", "--in", str(tmp_path / "Calls")]
    during: list[int] = []
    real = scribe_cli._read_turns  # pyright: ignore[reportPrivateUsage]  # test seam

    def read_turns(path: Path) -> Transcript:
        # Apply's rewrite of the voices file would put back a centroid this forget clears.
        during.append(cli.invoke(app, forget).exit_code)
        return real(path)

    # The real voices apply, which reads the turns first under the lock.
    monkeypatch.setattr("scribe.cli._read_turns", read_turns)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(tmp_path / "Calls")])

    assert (result.exit_code, during) == (0, [2]), result.output


def test_call_finish_adds_no_line_when_the_voices_step_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    _steps(monkeypatch, "transcribe", "merge", "turns")

    def voices_apply(turns_path: Path) -> None:
        raise typer.Exit(2)

    monkeypatch.setattr("scribe.cli.voices_apply", voices_apply)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(tmp_path / "Calls")])

    assert result.exit_code == 0, result.output
    assert _voices_lines(result.stderr) == []


def test_call_finish_runs_no_voices_step_for_a_relative_library_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", "library")
    calls = _steps(monkeypatch, "transcribe", "merge", "turns", "voices_apply")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(tmp_path / "Calls")])

    assert result.exit_code == 0, result.output
    assert _voices_lines(result.stderr) == [
        "scribe: voices: SCRIBE_VOICES_DIR must be an absolute path, not library"
    ]
    assert [name for name, _args in calls][-1] == "turns"


def test_the_readme_says_the_call_steps_run_voices_apply_when_the_library_is_set() -> None:
    text = " ".join((Path(__file__).parent.parent / "README.md").read_text().split())

    assert "runs voices apply on them when `SCRIBE_VOICES_DIR` is set" in text
    assert "then voices apply on its turns when `SCRIBE_VOICES_DIR` is set" in text
    assert "Only `call-finish` and `call-sweep` read the setting besides" in text
    assert (
        "The step holds the library's lock as a scan does, so a `name`, `forget` or"
        " `calibrate` run then exits 2."
    ) in text
    finish = " ".join((scribe_cli.call_finish_command.__doc__ or "").split())
    sweep = " ".join((scribe_cli.call_sweep_command.__doc__ or "").split())
    assert "With SCRIBE_VOICES_DIR set, voices apply then runs on the turns" in finish
    assert "then voices apply on its turns when SCRIBE_VOICES_DIR is set" in sweep


def test_call_finish_help_and_readme_say_voices_apply_prints_its_own_line_for_an_error_it_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    # The real voices apply, on turns the stand-in never wrote: an error it reports itself.
    _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(tmp_path / "Calls")])

    assert result.exit_code == 0, result.output
    lines = result.stderr.splitlines()
    assert [line for line in lines if line.startswith("scribe: cannot read the transcript ")] != []
    assert [line for line in lines if line.startswith("scribe: voices:")] == []
    text = " ".join((Path(__file__).parent.parent / "README.md").read_text().split())
    finish = " ".join((scribe_cli.call_finish_command.__doc__ or "").split())
    assert "one stderr line, `scribe: voices: <cause>`" not in text
    assert (
        "a failure of that step never changes the exit code: an error voices apply reports"
        " prints its own `scribe: <cause>` line to stderr, and any other failure, a bad"
        " setting included, prints one line, `scribe: voices: <cause>`."
    ) in text
    assert (
        'its failure does not change the exit code: an error it reports prints its own "scribe:'
        ' <cause>" line to stderr, and any other failure, a bad setting included, prints one'
        ' "scribe: voices: <cause>" line.'
    ) in finish


def test_call_finish_exits_3_on_a_busy_publish_and_runs_no_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    monkeypatch.setattr("scribe.call_publish.LOCK_SECONDS", 0.2)
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "out"
    out.mkdir()
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    held = _hold_lock(tmp_path)
    try:
        result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])
    finally:
        os.close(held)

    assert result.exit_code == 3
    assert calls == []
    assert listing(tmp_path / "rec") == sorted([MIC, APP])


@pytest.mark.parametrize(
    "failure",
    [
        InputValidationError("no such pair"),
        PermissionError(13, "Permission denied", "/Volumes/Calls"),
        # What `--to ~name/...` raises for a user the system does not know.
        RuntimeError("Could not determine home directory."),
    ],
    ids=["app-error", "os-error", "runtime-error"],
)
def test_call_finish_goes_on_with_the_stems_in_place_after_another_publish_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> tuple[Path, Path]:
        raise failure

    monkeypatch.setattr(call_publish, "publish", refuse)
    mic, far = recorded(tmp_path / "rec")
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert f"scribe: publish failed: {failure}" in result.output
    assert [(name, args.get("audio_path")) for name, args in calls[:2]] == [
        ("transcribe", mic),
        ("transcribe", far),
    ]
    assert [name for name, _ in calls] == ["transcribe", "transcribe", "merge", "turns"]


@pytest.mark.parametrize("dot", [False, True], ids=["mic-gone-merged-left", "mic-is-dot"])
def test_call_finish_without_a_mic_stem_exits_2_from_the_mic_transcribe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dot: bool
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    # Set, so the real transcribe gets as far as its input check.
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.chdir(tmp_path)
    mic, far = recorded(tmp_path / "rec")
    mic.with_suffix(".merged.json").write_text("{}")
    mic.unlink()
    calls = _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", "." if dot else str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert "scribe: publish failed: " in result.output
    assert ("not an audio file: ." if dot else f"cannot read audio file {mic}") in result.output
    assert calls == []


def test_call_finish_refuses_stems_with_one_transcript_path_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec", "meeting.wav", "meeting.m4a")
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert "is the same file as the mic transcript" in result.output
    assert calls == []


def test_call_finish_refuses_a_directory_at_the_merged_path_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    merged = mic.with_suffix(".merged.json")
    merged.mkdir()
    os.utime(merged, ns=(MIC_MTIME_NS + 10**9, MIC_MTIME_NS + 10**9))
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert f"the merged transcript {merged} is a directory" in result.output
    assert calls == []


def test_call_finish_refuses_an_app_stem_at_a_turns_output_path_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    for suffix in (".merged.md", ".merged.turns.json"):
        folder = tmp_path / suffix[1:]
        mic, far = recorded(folder, "meeting.wav", "meeting" + suffix)
        before = far.read_bytes()

        result = cli.invoke(app, ["call-finish", str(mic), str(far)])

        assert result.exit_code == 2, result.output
        assert "APP" in result.output
        assert calls == []
        assert far.read_bytes() == before


def test_call_finish_refuses_a_link_to_the_held_original_at_the_turns_file_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    # The publish holds the source under rec/published/ once both copies are in Calls, so the
    # link dangles until then and names a recording after it.
    held = mic.parent / "published" / mic.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    before = mic.read_bytes()

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {out / alias.name} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == before


def test_call_finish_retry_with_the_receipt_refuses_a_link_to_the_receipt_folder_held_mic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    published = publish(mic, far, out, run=ffprobe())
    # A retry is run on the published stems, as call-sweep runs it, so the originals the
    # publish held are under the recorder folder, not beside the stems.
    held = mic.parent / "published" / mic.name
    alias = out / published[1].with_suffix(".transcript.json").name
    alias.symlink_to(held)
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    before = held.read_bytes()

    result = cli.invoke(
        app,
        [
            "call-finish",
            str(published[0]),
            str(published[1]),
            "--receipt",
            str(mic.parent / RECEIPT),
        ],
    )

    assert result.exit_code == 2, result.output
    assert "is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == before


def test_call_finish_retry_with_the_receipt_holds_the_mic_when_the_held_app_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    published = publish(mic, far, out, run=ffprobe())
    held = mic.parent / "published" / mic.name
    alias = out / published[1].with_suffix(".transcript.json").name
    alias.symlink_to(held)
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    before = held.read_bytes()
    unreadable = far.parent / "published" / far.name
    unreadable.chmod(0o000)
    try:
        result = cli.invoke(
            app,
            [
                "call-finish",
                str(published[0]),
                str(published[1]),
                "--receipt",
                str(mic.parent / RECEIPT),
            ],
        )
    finally:
        unreadable.chmod(0o600)

    assert result.exit_code == 2, result.output
    assert "is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == before


@pytest.mark.parametrize("receipt", ["missing", "malformed", "folder", "no-call"])
def test_call_finish_retry_runs_every_step_with_a_receipt_unreadable_or_naming_no_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    receipt: Literal["missing", "malformed", "folder", "no-call"],
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    published = publish(mic, far, out, run=ffprobe())
    given = mic.parent / RECEIPT
    match receipt:
        case "missing":
            given.unlink()
        case "malformed":
            given.write_text("{")
        case "folder":
            given.unlink()
            given.mkdir()
        case "no-call":
            given = given.rename(given.with_name("receipt.json"))
        case _:
            assert_never(receipt)
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(
        app, ["call-finish", str(published[0]), str(published[1]), "--receipt", str(given)]
    )

    assert result.exit_code == 0, result.output
    assert [name for name, _ in calls] == ["transcribe", "transcribe", "merge", "turns"]


def test_call_finish_retry_with_the_receipt_refuses_a_link_to_its_held_mic_past_a_leftover_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    published = publish(mic, far, out, run=ffprobe())
    # A publish of the stems that stopped after its link leaves their own file at the held name.
    (out / "published").mkdir()
    os.link(published[0], out / "published" / published[0].name)
    held = mic.parent / "published" / mic.name
    (out / published[1].with_suffix(".transcript.json").name).symlink_to(held)
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    before = held.read_bytes()
    receipt = str(mic.parent / RECEIPT)

    result = cli.invoke(
        app, ["call-finish", str(published[0]), str(published[1]), "--receipt", receipt]
    )

    assert result.exit_code == 2, result.output
    assert f"is the held MIC {held}" in result.output
    assert calls == []
    assert held.read_bytes() == before


def test_call_finish_retry_with_the_receipt_refuses_a_link_to_a_zero_padded_mic_past_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    padded = ("Call 20261118 0958 mic 01.mp4", "Call 20261118 0958 app 01.mp4")
    published = publish(*recorded(rec, *padded), out, run=ffprobe())
    # A copy of the same recording with its sidecar takes the receipt's spelling beside it.
    publish(*recorded(tmp_path / "other"), run=ffprobe())
    for name in (MIC, APP, "Call 20261118 0958.json"):
        (rec / "published" / name).write_bytes((tmp_path / "other" / name).read_bytes())
    held = rec / "published" / padded[0]
    (out / published[1].with_suffix(".transcript.json").name).symlink_to(held)
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    before = held.read_bytes()

    result = cli.invoke(
        app, ["call-finish", str(published[0]), str(published[1]), "--receipt", str(rec / RECEIPT)]
    )

    assert result.exit_code == 2, result.output
    assert f"is the held MIC {held}" in result.output
    assert calls == []
    assert held.read_bytes() == before


@pytest.mark.parametrize(
    "locked",
    [MIC, "Call 20261118 0958 mic 001.mp4", "Call 20261118 0958 mic 01.mp4"],
    ids=["a-copy-at-the-receipt-spelling", "a-copy-listed-first", "the-original"],
)
def test_call_finish_retry_with_the_receipt_refuses_a_link_to_a_padded_mic_with_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locked: str
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    padded = ("Call 20261118 0958 mic 01.mp4", "Call 20261118 0958 app 01.mp4")
    published = publish(*recorded(rec, *padded), out, run=ffprobe())
    held = rec / "published" / padded[0]
    (out / published[1].with_suffix(".transcript.json").name).symlink_to(held)
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    before = held.read_bytes()
    # A file under a spelling of the call that cannot be read, the original's own included.
    unread = rec / "published" / locked
    if not unread.exists():
        unread.write_bytes(b"another recording")
    unread.chmod(0o000)

    result = cli.invoke(
        app, ["call-finish", str(published[0]), str(published[1]), "--receipt", str(rec / RECEIPT)]
    )

    unread.chmod(0o600)
    assert result.exit_code == 2, result.output
    assert "transcript.json is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == before


# Private to cli: the writer under test, the refusal a real command ends with, and the call
# call-finish makes of each step.
_write_whole = scribe_cli._write_whole  # pyright: ignore[reportPrivateUsage]  # see above
_fail = scribe_cli._fail  # pyright: ignore[reportPrivateUsage]  # see above
_with_defaults = scribe_cli._call_with_defaults  # pyright: ignore[reportPrivateUsage]  # see above


def _ends_as_a_command_does(write: Callable[[], object]) -> None:
    """Run a step's write, which a real command ends with its message and exit 2 on a refusal."""
    try:
        write()
    except AppError as exc:
        _fail(exc)


def test_call_finish_transcript_writer_keeps_the_held_mic_linked_during_a_transcribe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    before = mic.read_bytes()
    wrote: list[Path] = []

    def transcribe(audio_path: Path, diarize: bool = True) -> None:
        # The link is made during the MIC step, after the plan, at the APP transcript's path.
        alias = (out / far.name).with_suffix(".transcript.json")
        if audio_path.name == mic.name:
            alias.symlink_to(held)
            return
        wrote.append(alias)
        _ends_as_a_command_does(lambda: _write_whole("replaced\n", alias))

    monkeypatch.setattr(scribe_cli, "transcribe", transcribe)
    _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert len(wrote) == 1
    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{wrote[0]} is the held MIC" in result.output


def test_call_finish_turns_writer_keeps_the_held_app_linked_during_the_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = far.parent / "published" / far.name
    before = far.read_bytes()
    alias = (out / mic.name).with_suffix(".merged.turns.json")
    _transcribes(monkeypatch, {mic.name: "hello there", far.name: "good morning"})
    real_merge = scribe_cli.merge

    def merge(mic_path: Path, app_path: Path) -> None:
        # The real merge; the link is made after it, past the plan that precedes the merge.
        _with_defaults(real_merge, mic_path=mic_path, app_path=app_path)
        alias.symlink_to(held)

    monkeypatch.setattr(scribe_cli, "merge", merge)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{alias} is the held APP" in result.output


class _Xai:
    """xAI, answering every upload with the same two words."""

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def transcribe(self, _path: Path, **_options: object) -> dict[str, object]:
        words = [
            {"text": "hello", "start": 0.0, "end": 0.4},
            {"text": "there", "start": 0.5, "end": 0.9},
        ]
        return {"text": "hello there", "duration": SECONDS, "words": words}


class _Ear:
    """A local Parakeet hearing the words xAI did, which runs `during` before it answers."""

    pace = "at once"

    def __init__(self, during: Callable[[Path], None]) -> None:
        self.during = during

    def inputs(self) -> dict[str, Path]:
        return {}

    def resolve(self) -> str:
        return "parakeet"

    def transcribe(self, audio: Path, *, source: Source) -> Transcript:
        self.during(audio)
        said = [Word(text="hello", start=0.0, end=0.4), Word(text="there", start=0.5, end=0.9)]
        return Transcript(
            source=source, engine=Engine(name="parakeet"), duration=SECONDS, text="", words=said
        )


class _Claude:
    """The pick's backend, which pick_readings, stood in for, never calls."""

    def __init__(self, *, model: str, disable_tools: bool) -> None:
        self.model = model
        self.disable_tools = disable_tools

    def resolve(self) -> str:
        return "claude"


def _cross_checked(monkeypatch: pytest.MonkeyPatch, during: Callable[[Path], None]) -> None:
    """Have the real transcribe upload to `_Xai` and cross-check against `_Ear(during)`."""
    monkeypatch.setattr("scribe.cli.XaiStt", _Xai)
    monkeypatch.setattr("scribe.cli.parakeet_backend", lambda: _Ear(during))
    monkeypatch.setenv("XAI_API_KEY", "xai-key")


def test_call_finish_cross_check_fill_keeps_the_held_mic_linked_during_the_parakeet_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    before = mic.read_bytes()
    alias = (out / mic.name).with_suffix(".transcript.json")

    def during(_audio: Path) -> None:
        # Made after xAI's words were written, before the fill writes its own over them.
        alias.unlink()
        alias.symlink_to(held)

    _cross_checked(monkeypatch, during)
    _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{alias} is the held MIC" in result.output


def test_call_finish_parakeet_transcript_keeps_the_held_mic_linked_during_the_parakeet_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    before = mic.read_bytes()
    alias = (out / mic.name).with_suffix(".parakeet.json")

    def during(audio: Path) -> None:
        # Made after the plans, before the cross-check keeps Parakeet's transcript.
        if audio.name == mic.name:
            alias.symlink_to(held)

    _cross_checked(monkeypatch, during)
    _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{alias} is the held MIC" in result.output


def test_call_finish_pick_keeps_the_held_app_linked_during_the_pick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = far.parent / "published" / far.name
    before = far.read_bytes()
    alias = (out / far.name).with_suffix(".transcript.json")

    def spots(*_words: object) -> list[object]:
        return [object()]

    def pick_readings(filled: Transcript, *_args: object, **_kwargs: object) -> Picking:
        # The MIC's pick fails; the APP's link is made after the fill wrote its transcript.
        if Path(filled.source.ref).name != far.name:
            return Picking(filled, (), (), (ChunkPick(0, (0,), "failed"),), {})
        alias.unlink()
        alias.symlink_to(held)
        return Picking(filled, (), (), (ChunkPick(0, (0,)),), {})

    _cross_checked(monkeypatch, lambda _audio: None)
    monkeypatch.setattr("scribe.cli.find_spots", spots)
    monkeypatch.setattr("scribe.cli.ClaudeCliBackend", _Claude)
    monkeypatch.setattr("scribe.cli.pick_readings", pick_readings)
    _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{alias} is the held APP" in result.output


def _disputes_list_linked_to_the_held_mic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gone: Callable[[], io.TextIOBase] | None = None,
    link: Callable[[Path, Path], None] = Path.symlink_to,
) -> tuple[Result, Path]:
    """Run call-finish with the MIC's disputes list linked to the held MIC during its pick.

    With `gone`, the MIC's list step meets that stderr in place of the runner's. With `link`,
    the MIC's pick calls it with the list and the held MIC in place of linking them.

    Returns:
        The run and the link, once the held MIC is found to keep its bytes.

    """
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    before = mic.read_bytes()
    alias = (out / mic.name).with_suffix(".disputes.md")

    def spots(*_words: object) -> list[object]:
        return [object()]

    def pick_readings(filled: Transcript, *_args: object, **_kwargs: object) -> Picking:
        # Made after the plans and before the list is written: the MIC's pick links the list.
        if Path(filled.source.ref).name == mic.name:
            link(alias, held)
        # A pick_record, which the disputes list is made from.
        params = {**filled.engine.params, "pick_record": "[]", "pick_reference": "parakeet"}
        engine = filled.engine.model_copy(update={"params": params})
        picked = filled.model_copy(update={"engine": engine})
        return Picking(picked, (), (), (ChunkPick(0, (0,)),), {})

    _cross_checked(monkeypatch, lambda _audio: None)
    monkeypatch.setattr("scribe.cli.find_spots", spots)
    monkeypatch.setattr("scribe.cli.ClaudeCliBackend", _Claude)
    monkeypatch.setattr("scribe.cli.pick_readings", pick_readings)
    _steps(monkeypatch, "merge", "turns")
    real = scribe_cli._list_disputes  # pyright: ignore[reportPrivateUsage]  # the hook before it

    def list_disputes(picked: Transcript | None, written: Path, inputs: dict[str, Path]) -> None:
        if gone is not None and picked is not None and Path(picked.source.ref).name == mic.name:
            # The runner puts its own stderr back when the command returns.
            sys.stderr = gone()
        real(picked, written, inputs)

    monkeypatch.setattr("scribe.cli._list_disputes", list_disputes)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert held.read_bytes() == before
    return result, alias


def test_call_finish_disputes_list_keeps_the_held_mic_linked_during_the_pick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, alias = _disputes_list_linked_to_the_held_mic(tmp_path, monkeypatch)

    assert result.exit_code == 2, result.output
    # The MIC's list step refuses it, not the check before the merge, whose line names the list.
    assert f"scribe: {alias} is the held MIC" in result.output.splitlines()


def test_call_finish_disputes_list_refused_leaves_its_link_to_the_held_mic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, alias = _disputes_list_linked_to_the_held_mic(tmp_path, monkeypatch)

    assert result.exit_code == 2, result.output
    assert alias.is_symlink(), result.output


@pytest.mark.parametrize("gone", [_GoneStderr, _closed_stderr], ids=["broken-pipe", "closed"])
def test_call_finish_disputes_list_refused_with_stderr_gone_exits_2_and_leaves_its_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: Callable[[], io.TextIOBase]
) -> None:
    result, alias = _disputes_list_linked_to_the_held_mic(tmp_path, monkeypatch, gone)

    assert result.exit_code == 2, repr(result.exception)
    assert alias.is_symlink()


def test_call_finish_disputes_list_refused_exits_2_when_its_temporary_cannot_be_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = scribe_cli._new_sibling  # pyright: ignore[reportPrivateUsage]  # the hook after it

    def link(alias: Path, held: Path) -> None:
        def new_sibling(target: Path, mode: int) -> tuple[int, Path]:
            descriptor, temporary = real(target, mode)
            if target.name == alias.name:
                # Another writer, during the write: a folder at the temporary's name, and the link.
                temporary.unlink()
                temporary.mkdir()
                alias.symlink_to(held)
            return descriptor, temporary

        monkeypatch.setattr("scribe.cli._new_sibling", new_sibling)

    result, alias = _disputes_list_linked_to_the_held_mic(tmp_path, monkeypatch, link=link)

    assert result.exit_code == 2, result.output
    assert alias.is_symlink()


def test_call_finish_disputes_list_whose_folder_link_loops_during_the_write_only_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = scribe_cli._destination  # pyright: ignore[reportPrivateUsage]  # the hook before it

    def link(alias: Path, held: Path) -> None:
        folder = alias.parent / "current"
        folder.symlink_to(held.parent)
        alias.symlink_to(Path(folder.name) / held.name)

        def destination(path: Path) -> Path:
            # After the writer's first look at the list, its folder link turns into a loop.
            if path == alias:
                folder.unlink()
                folder.symlink_to(folder.name)
            return real(path)

        monkeypatch.setattr("scribe.cli._destination", destination)

    result, _alias = _disputes_list_linked_to_the_held_mic(tmp_path, monkeypatch, link=link)

    assert result.exit_code == 0, repr(result.exception)
    assert "scribe: not listing the disputes: cannot write" in result.output


_LIST_CHILD = """
import os
import sys
from pathlib import Path
import typer
from scribe import cli
from scribe.errors import InputValidationError
def refuse(path, text):
    raise InputValidationError(f"{path} is the held MIC")
cli.find_disputes = lambda picked, out: None
cli.render_disputes = lambda found: ""
cli._write_artifact = refuse
if sys.argv[2:] == ["closed"]:
    os.close(2)
try:
    cli._list_disputes(object(), Path(sys.argv[1]), {})
except typer.Exit as exc:
    sys.exit(exc.exit_code)
"""


# A descriptor closed in the process is the lowest free one, the one /dev/null then opens at.
@pytest.mark.parametrize("closed", [[], ["closed"]], ids=["pipe-with-no-reader", "fd-2-closed"])
def test_the_disputes_list_refusal_exits_2_in_a_process_whose_stderr_is_gone(
    tmp_path: Path, closed: list[str]
) -> None:
    argv = [sys.executable, "-c", _LIST_CHILD, str(tmp_path / "x mic.transcript.json"), *closed]
    reader, writer = os.pipe()
    os.close(reader)
    try:
        # A real process: its shutdown flushes stderr again, which the runner's stream never does.
        # S603: this interpreter, a constant program and test-chosen arguments.
        child = subprocess.run(argv, stderr=writer, check=False, timeout=60)  # noqa: S603
    finally:
        os.close(writer)

    assert child.returncode == 2


def test_call_finish_cross_check_fill_keeps_the_held_mic_put_back_while_the_fill_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    aside = held.with_name(f"{held.name}.aside")
    before = mic.read_bytes()
    alias = (out / mic.name).with_suffix(".transcript.json")
    real_mkstemp = tempfile.mkstemp

    def during(audio: Path) -> None:
        # Aside, as a release has it while it reads; the fill's first look finds no file.
        if audio.name == mic.name:
            held.rename(aside)
            alias.unlink()
            alias.symlink_to(held)

    def mkstemp(prefix: str, dir: Path) -> tuple[int, str]:
        # Put back before the fill renames its temporary file over the name.
        if aside.exists():
            aside.rename(held)
        return real_mkstemp(prefix=prefix, dir=dir)

    _cross_checked(monkeypatch, during)
    monkeypatch.setattr(tempfile, "mkstemp", mkstemp)
    _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])
    # Still aside when the fill was refused at its first look.
    if aside.exists():
        aside.rename(held)

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{alias} is the held MIC" in result.output


def test_call_finish_refuses_a_held_mic_gone_from_its_name_just_after_the_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    aside = held.with_name(f"{held.name}.aside")
    before = mic.read_bytes()
    alias = (out / far.name).with_suffix(".transcript.json")
    real = scribe_cli._held_by_publish  # pyright: ignore[reportPrivateUsage]  # the hook after it

    def held_by_publish(
        held_paths: Mapping[str, Path], before: Mapping[str, tuple[_Id | None, _Id | None]]
    ) -> tuple[dict[str, Path], dict[str, Path], dict[_Id, str]]:
        kept = real(held_paths, before)
        # Aside, as a release has it while it reads, from the publish's look to the steps.
        held.rename(aside)
        return kept

    def transcribe(audio_path: Path, diarize: bool = True) -> None:
        if audio_path.name == mic.name:
            aside.rename(held)
            alias.symlink_to(held)
            return
        _ends_as_a_command_does(lambda: _write_whole("replaced\n", alias))

    monkeypatch.setattr(scribe_cli, "_held_by_publish", held_by_publish)
    monkeypatch.setattr(scribe_cli, "transcribe", transcribe)
    _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])
    if aside.exists():
        aside.rename(held)

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"cannot look up the held MIC {held}" in result.output


def test_call_finish_turns_in_place_write_keeps_the_held_app_linked_as_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = far.parent / "published" / far.name
    before = far.read_bytes()
    alias = (out / mic.name).with_suffix(".merged.turns.json")
    alias.write_text("{}\n", encoding="utf-8")
    _transcribes(monkeypatch, {mic.name: "hello there", far.name: "good morning"})
    real = scribe_cli._rewrite  # pyright: ignore[reportPrivateUsage]  # the hook before it

    def rewrite(path: Path, text: str, existing: os.stat_result | None) -> None:
        # Made once every look before the in-place write has passed.
        if path == alias:
            alias.unlink()
            alias.symlink_to(held)
        real(path, text, existing)

    def same_access(*_given: object) -> bool:
        # A new file that could not take the old one's owner, so the output is written in place.
        return False

    monkeypatch.setattr(scribe_cli, "_same_access", same_access)
    monkeypatch.setattr(scribe_cli, "_rewrite", rewrite)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{alias} is the held APP" in result.output


def test_call_finish_cross_check_fill_keeps_the_held_mic_put_back_behind_an_output_made_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    aside = held.with_name(f"{held.name}.aside")
    before = mic.read_bytes()
    alias = (out / mic.name).with_suffix(".transcript.json")
    saved: list[bytes] = []
    real_mkstemp = tempfile.mkstemp

    def during(audio: Path) -> None:
        # Aside, as a release has it while it reads; the link names its vacant name.
        if audio.name == mic.name:
            saved.append(alias.read_bytes())
            held.rename(aside)
            alias.unlink()
            alias.symlink_to(held)

    def mkstemp(prefix: str, dir: Path) -> tuple[int, str]:
        # Put back, and the output a file again, before the fill's last look and its rename.
        if aside.exists():
            aside.rename(held)
            alias.unlink()
            alias.write_bytes(saved[0])
        return real_mkstemp(prefix=prefix, dir=dir)

    _cross_checked(monkeypatch, during)
    monkeypatch.setattr(tempfile, "mkstemp", mkstemp)
    _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])
    if aside.exists():
        aside.rename(held)

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{alias} is the held MIC" in result.output


def test_call_finish_turns_writer_keeps_the_held_app_put_back_just_before_its_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = far.parent / "published" / far.name
    aside = held.with_name(f"{held.name}.aside")
    before = far.read_bytes()
    alias = (out / mic.name).with_suffix(".merged.turns.json")
    _transcribes(monkeypatch, {mic.name: "hello there", far.name: "good morning"})
    real_merge = scribe_cli.merge
    real_replace = os.replace

    def merge(mic_path: Path, app_path: Path) -> None:
        _with_defaults(real_merge, mic_path=mic_path, app_path=app_path)
        # Aside, as a release has it while it reads; the link names its vacant name.
        held.rename(aside)
        alias.symlink_to(held)

    def replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        # Put back as a release puts it back, once the writer has made its last look.
        if Path(dst) == held and aside.exists():
            os.link(aside, held)
            aside.unlink()
        real_replace(src, dst)

    monkeypatch.setattr(scribe_cli, "merge", merge)
    monkeypatch.setattr(os, "replace", replace)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])
    if aside.exists():
        aside.rename(held)

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{alias} is the held APP" in result.output


def test_call_finish_transcript_writer_fills_no_vacant_name_of_a_held_mic_set_aside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    aside = held.with_name(f"{held.name}.aside")
    before = mic.read_bytes()
    alias = (out / far.name).with_suffix(".transcript.json")

    def transcribe(audio_path: Path, diarize: bool = True) -> None:
        # Aside, as a release has it while it reads; the link names its vacant name.
        if audio_path.name == mic.name:
            held.rename(aside)
            alias.symlink_to(held)
            return
        _ends_as_a_command_does(lambda: _write_whole("replaced\n", alias))

    monkeypatch.setattr(scribe_cli, "transcribe", transcribe)
    _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])
    # Put back as a release puts it back: a file made at the name meanwhile keeps it out.
    with contextlib.suppress(FileExistsError):
        os.link(aside, held)
        aside.unlink()

    assert held.read_bytes() == before
    assert result.exit_code == 2, result.output
    assert f"{alias} is the held MIC" in result.output


@pytest.mark.parametrize("now", ["the held APP", "a longer file"])
def test_call_finish_turns_stream_write_keeps_the_held_app_linked_after_its_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, now: str
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = far.parent / "published" / far.name
    before = far.read_bytes()
    longer = out / "longer.json"
    longer.write_text("x" * 100_000, encoding="utf-8")
    swapped = held if now == "the held APP" else longer
    alias = (out / mic.name).with_suffix(".merged.turns.json")
    _transcribes(monkeypatch, {mic.name: "hello there", far.name: "good morning"})
    real_merge = scribe_cli.merge
    real_write = scribe_cli._write_artifact  # pyright: ignore[reportPrivateUsage]  # the hook
    real_stat = Path.stat

    def merge(mic_path: Path, app_path: Path) -> None:
        _with_defaults(real_merge, mic_path=mic_path, app_path=app_path)
        alias.symlink_to(os.devnull)

    def looked(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        found = real_stat(self, follow_symlinks=follow_symlinks)
        # The writer's look finds the device; the link is changed just after it.
        if self == alias and alias.readlink() == Path(os.devnull):
            alias.unlink()
            alias.symlink_to(swapped)
        return found

    def write_artifact(path: Path, text: str) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "stat", looked)
            real_write(path, text)

    monkeypatch.setattr(scribe_cli, "merge", merge)
    monkeypatch.setattr(scribe_cli, "_write_artifact", write_artifact)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert held.read_bytes() == before
    if swapped == held:
        assert result.exit_code == 2, result.output
        assert f"{alias} is the held APP" in result.output
    else:
        assert result.exit_code == 0, result.output
        assert longer.read_text(encoding="utf-8").endswith("}\n")
        assert json.loads(longer.read_text(encoding="utf-8"))["turns"]


def test_turns_outside_call_finish_writes_an_output_made_a_link_loop_during_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Path(__file__).parent / "fixtures" / "transcript_two_speakers.json"
    staged = tmp_path / fixture.name
    staged.write_bytes(fixture.read_bytes())
    output = staged.with_suffix(".turns.json")
    output.write_text("{}\n", encoding="utf-8")
    real = scribe_cli._same_access  # pyright: ignore[reportPrivateUsage]  # the hook in the write

    def same_access(descriptor: int, existing: os.stat_result, target: Path) -> bool:
        answer = real(descriptor, existing, target)
        # Once the text is written, before the rename.
        if not output.is_symlink():
            output.unlink()
            output.symlink_to(output.name)
        return answer

    monkeypatch.setattr(scribe_cli, "_same_access", same_access)

    result = cli.invoke(app, ["turns", "--no-llm-speakers", "--no-audio-speakers", str(staged)])

    assert result.exit_code == 0, result.output
    assert not output.is_symlink()
    assert json.loads(output.read_text(encoding="utf-8"))["turns"]


def test_transcribe_outside_call_finish_writes_out_made_a_link_loop_during_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"pretend this is audio")
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("old\n", encoding="utf-8")
    out = tmp_path / "out.json"
    out.symlink_to(elsewhere)
    real = scribe_cli._open_special  # pyright: ignore[reportPrivateUsage]  # the hook in the write

    def open_special(path: Path) -> int | None:
        # Looked at once the text is written, before the rename.
        if path == elsewhere and out.readlink() == elsewhere:
            out.unlink()
            out.symlink_to(out.name)
        return real(path)

    monkeypatch.setattr(scribe_cli, "_open_special", open_special)
    _cross_checked(monkeypatch, lambda _audio: None)

    result = cli.invoke(app, ["transcribe", str(audio), "--out", str(out), "--no-cross-check"])

    assert result.exit_code == 0, result.output
    assert json.loads(elsewhere.read_text(encoding="utf-8"))["text"] == "hello there"


def test_turns_outside_call_finish_writes_in_place_by_name_with_the_output_moved_aside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Path(__file__).parent / "fixtures" / "transcript_two_speakers.json"
    staged = tmp_path / fixture.name
    staged.write_bytes(fixture.read_bytes())
    output = staged.with_suffix(".turns.json")
    output.write_text("{}\n", encoding="utf-8")
    backup = output.with_name("backup.json")
    first = output.stat()
    real_open = io.open

    def opened(
        file: int | str | os.PathLike[str],
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
        closefd: bool = True,
    ) -> typing.IO[bytes] | typing.IO[str]:
        handle = real_open(file, mode, buffering, encoding, errors, newline, closefd)
        found = os.fstat(handle.fileno())
        # Moved aside once the in-place write has opened it to keep its bytes.
        moved = (found.st_dev, found.st_ino) == (first.st_dev, first.st_ino)
        if "rb" in mode and moved and not backup.exists():
            output.rename(backup)
        return handle

    def same_access(*_given: object) -> bool:
        # A new file that could not take the old one's owner, so the output is written in place.
        return False

    monkeypatch.setattr(scribe_cli, "_same_access", same_access)
    monkeypatch.setattr(io, "open", opened)

    result = cli.invoke(app, ["turns", "--no-llm-speakers", "--no-audio-speakers", str(staged)])

    assert result.exit_code == 0, result.output
    assert backup.read_text(encoding="utf-8") == "{}\n"
    assert json.loads(output.read_text(encoding="utf-8"))["turns"]


@pytest.mark.parametrize("side", ["MIC", "APP"])
@pytest.mark.parametrize("output", [".merged.json", ".merged.md"])
def test_call_finish_refuses_a_link_to_either_held_original_at_a_merge_output_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str, side: Literal["MIC", "APP"]
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    source = {"MIC": mic, "APP": far}[side]
    held = source.parent / "published" / source.name
    alias = out / mic.with_suffix(output).name
    alias.symlink_to(held)
    before = source.read_bytes()

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"{out / alias.name} is the held {side}" in result.output
    assert calls == []
    assert held.read_bytes() == before


@pytest.mark.parametrize(
    ("stem", "output", "merged"),
    [
        (MIC, ".parakeet.json", False),
        (APP, ".parakeet.json", False),
        (MIC, ".disputes.md", False),
        (APP, ".disputes.md", False),
        (MIC, ".merged.speakers.json", False),
        (MIC, ".merged.speakers.json", True),
    ],
)
def test_call_finish_refuses_a_link_to_the_held_original_at_a_step_sidecar_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stem: str, output: str, merged: bool
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    alias = out / Path(stem).with_suffix(output).name
    alias.symlink_to(held)
    before = mic.read_bytes()
    if merged:
        # Newer than the mic, so the call is skipped; the sweep's turns run writes after it.
        done = out / Path(MIC).with_suffix(".merged.json").name
        done.write_text("{}")
        os.utime(done, ns=(MIC_MTIME_NS + 1, MIC_MTIME_NS + 1))

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"{out / alias.name} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == before


@pytest.mark.parametrize("held", ["looped", "folder-looped", "unsearchable"])
def test_call_finish_runs_a_call_whose_held_path_cannot_be_looked_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    held: Literal["looped", "folder-looped", "unsearchable"],
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    # The publish cannot hold a source here, so it keeps both and the plan looks each up.
    published = mic.parent / "published"
    match held:
        case "looped":
            published.mkdir()
            (published / mic.name).symlink_to(mic.name)
        case "folder-looped":
            published.symlink_to(published.name)
        case "unsearchable":
            published.mkdir(mode=0o600)
        case _:
            assert_never(held)
    try:
        result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])
    finally:
        if not published.is_symlink():
            published.chmod(0o700)

    assert result.exit_code == 0, result.output
    assert [name for name, _ in calls] == ["transcribe", "transcribe", "merge", "turns"]


@pytest.mark.parametrize("link", ["hard", "sym"])
def test_call_finish_runs_a_call_whose_publish_kept_the_source_beside_a_link_at_its_held_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link: Literal["hard", "sym"]
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    turns = out / mic.with_suffix(".merged.turns.json").name
    taken = mic.parent / "published" / mic.name
    taken.parent.mkdir()
    # Another file at the held name has the publish keep the source, so nothing was held.
    match link:
        case "hard":
            turns.write_text("{}")
            taken.hardlink_to(turns)
        case "sym":
            taken.symlink_to(turns)
        case _:
            assert_never(link)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [name for name, _ in calls] == ["transcribe", "transcribe", "merge", "turns"]
    assert mic.exists()


@pytest.mark.parametrize("unlink", ["failed", "recreated"])
def test_call_finish_refuses_a_link_to_a_held_original_whose_source_name_still_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unlink: Literal["failed", "recreated"]
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = far.parent / "published" / far.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    before = far.read_bytes()
    real = Path.unlink

    # The publish links the source at its held name, then removes the source.
    def unlink_far(self: Path, *, missing_ok: bool = False) -> None:
        if self != far:
            real(self, missing_ok=missing_ok)
            return
        match unlink:
            case "failed":
                raise PermissionError(1, "Operation not permitted")
            case "recreated":
                real(self)
                self.write_bytes(b"the next recording")
            case _:
                assert_never(unlink)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "unlink", unlink_far)
        result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {out / alias.name} is the held APP" in result.output
    assert calls == []
    assert held.read_bytes() == before


@pytest.mark.parametrize("change", ["replaced", "arrived"])
def test_call_finish_refuses_a_link_to_a_mic_that_took_its_name_while_the_publish_waited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Literal["replaced", "arrived"]
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    body = mic.read_bytes()
    # Made while the MIC is still there, so it is another file.
    spare = _stem(tmp_path, "spare", body, MIC_MTIME_NS)
    match change:
        case "replaced":
            pass
        case "arrived":
            mic.unlink()
        case _:
            assert_never(change)
    real = call_publish._locked  # pyright: ignore[reportPrivateUsage]  # test seam

    @contextlib.contextmanager
    def waited(path: Path, timeout: float) -> Generator[None]:
        spare.replace(mic)
        with real(path, timeout):
            yield

    monkeypatch.setattr("scribe.call_publish._locked", waited)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {out / alias.name} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == body


def test_call_finish_refuses_a_link_to_a_held_original_an_earlier_publish_linked_already(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    held.parent.mkdir()
    # A publish that stopped between its link and its unlink leaves both names on one file.
    held.hardlink_to(mic)
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    before = mic.read_bytes()

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {out / alias.name} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == before


def test_call_finish_refuses_a_link_to_the_held_mic_whose_lookup_after_the_publish_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    before = mic.read_bytes()
    published = False
    publish = call_publish.publish

    def publish_then_flag(*args: Path, **kwargs: Path | None) -> tuple[Path, Path]:
        nonlocal published
        try:
            return publish(*args, **kwargs)
        finally:
            published = True

    stat = Path.stat

    def stat_failing_at_held(self: Path, *args: bool, **kwargs: bool) -> os.stat_result:
        # Every lookup cli makes of the held path fails once the publish is done; the plan's
        # own reads of it, through the link at the output, still work.
        if (
            published
            and self == held
            and inspect.stack()[1].frame.f_globals["__name__"] == "scribe.cli"
        ):
            raise OSError(errno.EIO, "Input/output error")
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(call_publish, "publish", publish_then_flag)
    monkeypatch.setattr(Path, "stat", stat_failing_at_held)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {out / alias.name} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == before


def test_call_finish_runs_a_call_whose_held_mic_is_gone_after_the_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    # The source's file stays at the turns file once its held name is gone: absent, not unreadable.
    (out / mic.with_suffix(".merged.turns.json").name).hardlink_to(mic)
    publish = call_publish.publish

    def publish_then_drop_held(*args: Path, **kwargs: Path | None) -> tuple[Path, Path]:
        found = publish(*args, **kwargs)
        held.unlink()
        return found

    monkeypatch.setattr(call_publish, "publish", publish_then_drop_held)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [name for name, _ in calls] == ["transcribe", "transcribe", "merge", "turns"]


def test_call_finish_refuses_a_link_made_while_it_transcribes_to_a_held_mic_it_cannot_look_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    before = mic.read_bytes()
    transcribed: list[tuple[str, bool]] = []

    def transcribe_then_link(audio_path: Path, diarize: bool = True) -> None:
        transcribed.append((audio_path.name, diarize))
        if not alias.is_symlink():
            alias.symlink_to(held)

    stat = Path.stat

    def stat_failing_at_held(self: Path, *args: bool, **kwargs: bool) -> os.stat_result:
        # Only cli's own lookups of the held path fail; the publish's and the plan's read of
        # the link at the output still work.
        if self == held and inspect.stack()[1].frame.f_globals["__name__"] == "scribe.cli":
            raise OSError(errno.EIO, "Input/output error")
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(scribe_cli, "transcribe", transcribe_then_link)
    monkeypatch.setattr(Path, "stat", stat_failing_at_held)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {alias} is the held MIC" in result.output
    assert transcribed == [(mic.name, False), (far.name, True)]
    assert calls == []
    assert held.read_bytes() == before


@pytest.mark.parametrize("taken", ["source", "replacement"])
def test_call_finish_refuses_a_link_to_the_held_mic_whose_first_lookup_after_the_publish_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taken: Literal["source", "replacement"]
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    body = mic.read_bytes()
    # Made while the MIC is still there, so it is another file.
    spare = _stem(tmp_path, "spare", body, MIC_MTIME_NS)
    failing: list[Path] = []
    publish = call_publish.publish

    def replace_then_publish(*args: Path, **kwargs: Path | None) -> tuple[Path, Path]:
        match taken:
            case "source":
                pass
            case "replacement":
                # Another MIC takes the name after call-finish read the source; it is held.
                spare.replace(mic)
            case _:
                assert_never(taken)
        found = publish(*args, **kwargs)
        failing.append(held)
        return found

    stat = Path.stat

    def stat_failing_once(self: Path, *args: bool, **kwargs: bool) -> os.stat_result:
        # Only the first lookup of the held path after the publish fails.
        if self in failing:
            failing.remove(self)
            raise OSError(errno.EIO, "Input/output error")
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(call_publish, "publish", replace_then_publish)
    monkeypatch.setattr(Path, "stat", stat_failing_once)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {alias} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == body


def test_call_finish_refuses_a_link_to_the_held_mic_whose_name_no_lookup_reaches_after_the_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    body = mic.read_bytes()
    failing: list[Path] = []
    publish = call_publish.publish

    def publish_then_fail(*args: Path, **kwargs: Path | None) -> tuple[Path, Path]:
        found = publish(*args, **kwargs)
        failing.append(held)
        return found

    stat = Path.stat

    def stat_failing_at_held(self: Path, *args: bool, **kwargs: bool) -> os.stat_result:
        # Every lookup by the held name fails, the output plan's included; one through the
        # link at the output still reaches the file.
        if self in failing:
            raise OSError(errno.EIO, "Input/output error")
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(call_publish, "publish", publish_then_fail)
    monkeypatch.setattr(Path, "stat", stat_failing_at_held)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {alias} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == body


@pytest.mark.parametrize("merged", [False, True], ids=["unmerged", "merged"])
def test_call_finish_refuses_a_speakers_file_linked_to_the_held_mic_whose_plan_lookup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, merged: bool
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    speakers = out / mic.with_suffix(".merged.speakers.json").name
    # The publish holds the source's own file, so a link to the source is one to the held MIC.
    speakers.hardlink_to(mic)
    if merged:
        newer = out / mic.with_suffix(".merged.json").name
        newer.write_text("{}")
        os.utime(newer, ns=(MIC_MTIME_NS + 1, MIC_MTIME_NS + 1))
    body = mic.read_bytes()
    lookups: list[Path] = []
    publish = call_publish.publish

    def publish_then_count(*args: Path, **kwargs: Path | None) -> tuple[Path, Path]:
        found = publish(*args, **kwargs)
        lookups.append(held)
        return found

    stat = Path.stat

    def stat_failing_at_the_plan(self: Path, *args: bool, **kwargs: bool) -> os.stat_result:
        # Of cli's lookups of the held path after the publish, only the output plan's fails:
        # the two before it find the file.
        if (
            lookups
            and self == held
            and inspect.stack()[1].frame.f_globals["__name__"] == "scribe.cli"
        ):
            lookups.append(self)
            if len(lookups) == 4:
                raise OSError(errno.EIO, "Input/output error")
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(call_publish, "publish", publish_then_count)
    monkeypatch.setattr(Path, "stat", stat_failing_at_the_plan)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the speakers file {speakers} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == body


def test_call_finish_refuses_a_link_by_name_to_a_replaced_held_mic_whose_lookup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    body = mic.read_bytes()
    # Made while the MIC is still there, so it is another file.
    spare = _stem(tmp_path, "spare", body, MIC_MTIME_NS)
    failing: list[Path] = []
    publish = call_publish.publish

    def replace_then_publish(*args: Path, **kwargs: Path | None) -> tuple[Path, Path]:
        # Another MIC takes the name after call-finish read the source; it is held.
        spare.replace(mic)
        found = publish(*args, **kwargs)
        failing.append(held)
        return found

    stat = Path.stat

    def stat_failing_at_held(self: Path, *args: bool, **kwargs: bool) -> os.stat_result:
        # Every lookup cli makes of the held path fails once the publish is done.
        if self in failing and inspect.stack()[1].frame.f_globals["__name__"] == "scribe.cli":
            raise OSError(errno.EIO, "Input/output error")
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(call_publish, "publish", replace_then_publish)
    monkeypatch.setattr(Path, "stat", stat_failing_at_held)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {alias} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == body


@pytest.mark.parametrize("merged", [False, True], ids=["unmerged", "merged"])
def test_call_finish_refuses_a_link_into_a_held_folder_it_cannot_search_after_the_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, merged: bool
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    if merged:
        newer = out / mic.with_suffix(".merged.json").name
        newer.write_text("{}")
        os.utime(newer, ns=(MIC_MTIME_NS + 1, MIC_MTIME_NS + 1))
    body = mic.read_bytes()
    publish = call_publish.publish

    def publish_then_lock(*args: Path, **kwargs: Path | None) -> tuple[Path, Path]:
        found = publish(*args, **kwargs)
        # Neither the held name nor the link at the turns file can be followed now.
        held.parent.chmod(0o000)
        return found

    monkeypatch.setattr(call_publish, "publish", publish_then_lock)
    try:
        result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])
    finally:
        held.parent.chmod(0o700)

    assert result.exit_code == 2, result.output
    assert f"the turns file {alias} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == body


def test_call_finish_refuses_a_hard_link_to_a_replaced_held_mic_in_a_held_folder_it_cannot_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    body = mic.read_bytes()
    # Made while the MIC is still there, so it is another file.
    spare = _stem(tmp_path, "spare", body, MIC_MTIME_NS)
    alias = out / mic.with_suffix(".merged.turns.json").name
    os.link(spare, alias)
    spare_id = (spare.stat().st_dev, spare.stat().st_ino)
    # What the writers are told to refuse, as call-finish sets it.
    refused: list[Mapping[object, str]] = []
    held_originals = scribe_cli._HELD_ORIGINALS  # pyright: ignore[reportPrivateUsage]

    def record(ids: Mapping[object, str]) -> object:
        refused.append(ids)
        return held_originals.set(cast("Mapping[scribe_cli._FileId | Path, str]", ids))  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(
        scribe_cli,
        "_HELD_ORIGINALS",
        SimpleNamespace(set=record, get=held_originals.get, reset=held_originals.reset),
    )
    publish = call_publish.publish

    def replace_publish_then_lock(*args: Path, **kwargs: Path | None) -> tuple[Path, Path]:
        # Another MIC takes the name after call-finish read the source; the publish holds it.
        spare.replace(mic)
        found = publish(*args, **kwargs)
        # The held name cannot be looked up now, so no path leads to the file held there.
        held.parent.chmod(0o000)
        return found

    monkeypatch.setattr(call_publish, "publish", replace_publish_then_lock)
    try:
        result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])
    finally:
        held.parent.chmod(0o700)

    assert result.exit_code == 2, result.output
    assert f"the turns file {alias} is the held MIC" in result.output
    assert calls == []
    assert held.read_bytes() == body
    assert [ids.get(spare_id) for ids in refused] == ["the held MIC"]


class _ReadOnly[K, V](Mapping[K, V]):
    """A mapping that is not a dict, which the output plan's signature accepts."""

    def __init__(self, items: Mapping[K, V]) -> None:
        self._items = dict(items)

    @override
    def __getitem__(self, key: K) -> V:
        return self._items[key]

    @override
    def __iter__(self) -> Iterator[K]:
        return iter(self._items)

    @override
    def __len__(self) -> int:
        return len(self._items)


def test_call_finish_plans_against_held_paths_given_as_mappings_that_are_not_dicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    held = mic.parent / "published" / mic.name
    alias = out / mic.with_suffix(".merged.turns.json").name
    alias.symlink_to(held)
    failing: list[Path] = []
    publish = call_publish.publish

    def publish_then_fail(*args: Path, **kwargs: Path | None) -> tuple[Path, Path]:
        found = publish(*args, **kwargs)
        failing.append(held)
        return found

    stat = Path.stat

    def stat_failing_at_held(self: Path, *args: bool, **kwargs: bool) -> os.stat_result:
        # The held MIC is unreadable and the held APP is kept, so each map holds a path.
        if self in failing:
            raise OSError(errno.EIO, "Input/output error")
        return stat(self, *args, **kwargs)

    plan = scribe_cli._plan_call_outputs  # pyright: ignore[reportPrivateUsage]  # test seam

    def plan_read_only(
        mic_path: Path,
        app_path: Path,
        *,
        merged: bool,
        held: Mapping[str, Path],
        unreadable: Mapping[str, Path],
        files: Mapping[tuple[int, int], str],
    ) -> None:
        plan(
            mic_path,
            app_path,
            merged=merged,
            held=_ReadOnly(held),
            unreadable=_ReadOnly(unreadable),
            files=_ReadOnly(files),
        )

    monkeypatch.setattr(call_publish, "publish", publish_then_fail)
    monkeypatch.setattr(Path, "stat", stat_failing_at_held)
    monkeypatch.setattr(scribe_cli, "_plan_call_outputs", plan_read_only)

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {alias} is the held MIC" in result.output
    assert calls == []


@pytest.mark.parametrize("turns_file", [True, False], ids=["link", "dangling-link"])
def test_call_finish_skips_a_merged_call_whose_gone_app_has_another_file_at_its_held_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns_file: bool
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    merged = mic.with_suffix(".merged.json")
    merged.write_text("{}")
    os.utime(merged, ns=(MIC_MTIME_NS + 1, MIC_MTIME_NS + 1))
    turns = mic.with_suffix(".merged.turns.json")
    if turns_file:
        turns.write_text("{}")
    taken = far.parent / "published" / far.name
    taken.parent.mkdir()
    taken.symlink_to(turns)
    # A source gone before the call is held by no publish of it.
    far.unlink()

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert f"scribe: skip: {mic} is already merged" in result.output
    assert calls == []


@pytest.mark.parametrize("link", ["hard", "sym"])
def test_call_finish_refuses_a_mic_stem_linked_at_the_turns_file_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link: str
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    alias = mic.with_suffix(".merged.turns.json")
    if link == "hard":
        os.link(mic, alias)
    else:
        alias.symlink_to(mic.name)
    before = mic.read_bytes()

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {alias} is MIC" in result.output
    assert calls == []
    assert mic.read_bytes() == before


@pytest.mark.parametrize("suffix", [".merged.md", ".merged.turns.json"])
def test_call_finish_refuses_a_mic_stem_at_a_turns_output_path_when_the_app_has_no_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    monkeypatch.chdir(tmp_path)
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, _ = recorded(tmp_path / "rec")
    alias = mic.with_suffix(suffix)
    os.link(mic, alias)

    result = cli.invoke(app, ["call-finish", str(mic), "."])

    assert result.exit_code == 2, result.output
    assert f"{alias} is MIC" in result.output
    assert calls == []


def test_call_finish_documents_the_turns_outputs_it_refuses_a_stem_at() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    docstring = " ".join((scribe_cli.call_finish_command.__doc__ or "").split())

    assert "the merged markdown and turns file" in docstring
    assert " ".join(readme.split()).count("`.merged.md` or `.merged.turns.json` path exits 2") == 1


def test_call_finish_documents_the_held_original_it_refuses_a_link_to() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    docstring = " ".join((scribe_cli.call_finish_command.__doc__ or "").split())

    assert 'the original this publish held under "published/"' in docstring
    assert "link to the original its own publish just moved into `published/`" in " ".join(
        readme.split()
    )


def test_call_finish_documents_the_held_original_a_step_finds_linked_during_it() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    docstring = " ".join((scribe_cli.call_finish_command.__doc__ or "").split())

    assert "is not written: the step exits 2 and the original is as it was" in docstring
    assert (
        "A held original that cannot be looked up again just after the publish makes the command"
        " exit 2 before any step."
    ) in docstring
    assert (
        "A transcript, a Parakeet transcript, disputes list, merged file, markdown or turns file"
        " that a step finds linked to that original"
    ) in docstring
    # Named one by one: a sidecar such as the clean file is still written through.
    assert (
        "made at a transcript, `.parakeet.json`, `.disputes.md`, `.merged.json`, `.merged.md` or"
        " `.merged.turns.json` while a step runs makes the step that would write through it exit 2"
    ) in " ".join(readme.split())


def test_call_finish_documents_the_merge_it_cannot_look_at() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    docstring = " ".join((scribe_cli.call_finish_command.__doc__ or "").split())
    sentence = (
        'A ".merged.json" that is there but cannot be looked at, an I/O error say, makes the'
        " command exit 2 before any step"
    )

    assert sentence in docstring
    assert (
        "A `.merged.json` that is there but cannot be looked at (an I/O error, say) makes"
        " `call-finish` exit 2 before any step"
    ) in " ".join(readme.split())


def test_call_finish_documents_the_held_originals_of_the_receipts_folder() -> None:
    docstring = " ".join((scribe_cli.call_finish_command.__doc__ or "").split())

    assert (
        'With --receipt, the originals under the receipt\'s folder "published/" whose md5 is the'
        " receipt's are held as well, so a retry on the published stems refuses an output linked"
        " to one. A file there under the call's name whose md5 cannot be read is held too."
    ) in docstring


def test_call_finish_skips_a_pair_whose_merged_file_is_newer_than_the_mic_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    merged = mic.with_suffix(".merged.json")
    merged.write_text("{}")
    # Newer by 1 ns, which two float st_mtime values cannot tell apart.
    os.utime(merged, ns=(MIC_MTIME_NS + 1, MIC_MTIME_NS + 1))
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert calls == []

    # A merged file only as new as the stem may be an earlier call's under a reused name.
    os.utime(merged, ns=(MIC_MTIME_NS, MIC_MTIME_NS))

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert [name for name, _ in calls] == ["transcribe", "transcribe", "merge", "turns"]


def test_call_finish_does_not_transcribe_a_call_whose_merge_cannot_be_looked_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    merged = mic.with_suffix(".merged.json")
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    real_stat = Path.stat
    real_held = scribe_cli._held_by_publish  # pyright: ignore[reportPrivateUsage]  # the hook after it
    armed: list[bool] = []
    failures: list[Path] = []

    def stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        # One transient fault, the first look at the merge once the publish is done.
        if armed and self == merged:
            armed.clear()
            failures.append(self)
            raise OSError(errno.EIO, "Input/output error")
        return real_stat(self, follow_symlinks=follow_symlinks)

    def held_by_publish(
        held_paths: Mapping[str, Path], before: Mapping[str, tuple[_Id | None, _Id | None]]
    ) -> tuple[dict[str, Path], dict[str, Path], dict[_Id, str]]:
        kept = real_held(held_paths, before)
        armed.append(True)
        return kept

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(scribe_cli, "_held_by_publish", held_by_publish)

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    # The merge may be there and finished: a paid transcribe of it is the cost to avoid.
    assert calls == []
    assert failures == [merged]
    assert result.exit_code == 2, result.output
    assert f"cannot look up {merged}" in result.output


@pytest.mark.parametrize("suffix", [".merged.md", ".merged.turns.json"])
def test_call_finish_refuses_an_app_stem_at_a_turns_output_path_of_a_call_already_merged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    alias = mic.with_suffix(suffix)
    os.link(far, alias)
    merged = mic.with_suffix(".merged.json")
    merged.write_text("{}")
    os.utime(merged, ns=(MIC_MTIME_NS + 1, MIC_MTIME_NS + 1))

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert f"{alias} is APP" in result.output
    assert calls == []


def test_call_finish_skips_a_merged_call_whose_markdown_links_into_an_unsearchable_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    mic, far = recorded(tmp_path / "rec")
    locked = tmp_path / "rec" / "locked"
    locked.mkdir()
    mic.with_suffix(".merged.md").symlink_to(locked / "note")
    merged = mic.with_suffix(".merged.json")
    merged.write_text("{}")
    os.utime(merged, ns=(MIC_MTIME_NS + 1, MIC_MTIME_NS + 1))
    locked.chmod(0o000)
    try:
        result = cli.invoke(app, ["call-finish", str(mic), str(far)])
    finally:
        locked.chmod(0o755)

    assert result.exit_code == 0, result.output
    assert f"scribe: skip: {mic} is already merged" in result.output
    assert calls == []


@pytest.mark.parametrize("suffix", [".merged.json", ".merged.md", ".merged.turns.json"])
def test_call_finish_writes_nothing_over_an_app_stem_linked_at_an_output_while_it_transcribes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    said = far.read_bytes()
    alias = mic.with_suffix(suffix)
    transcribed = _transcribes(monkeypatch, {mic.name: "hello there", far.name: "good morning"})
    transcribe = scribe_cli.transcribe

    def linked_during_the_app(audio_path: Path, diarize: bool = True) -> None:
        transcribe(audio_path=audio_path, diarize=diarize)
        if audio_path == far:
            alias.symlink_to(far.name)

    monkeypatch.setattr(scribe_cli, "transcribe", linked_during_the_app)
    _real_turns(monkeypatch)

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert f"{alias} is APP" in result.output
    assert len(transcribed) == 2
    assert far.read_bytes() == said


@pytest.mark.parametrize("merged", [False, True])
def test_call_finish_refuses_an_app_stem_at_the_turns_file_whose_transcript_name_is_too_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, merged: bool
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")
    folder = tmp_path / "rec"
    folder.mkdir()
    # The app's transcript name is one byte too long; the app's own name fits.
    base = "m" * (os.pathconf(folder, "PC_NAME_MAX") + 1 - len(".merged.turns.transcript.json"))
    mic, far = recorded(folder, f"{base}.wav", f"{base}.merged.turns.json")
    said = far.read_bytes()
    if merged:
        done = mic.with_suffix(".merged.json")
        done.write_text("{}")
        os.utime(done, ns=(MIC_MTIME_NS + 1, MIC_MTIME_NS + 1))

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert f"the turns file {far} is APP" in result.output
    assert calls == []
    assert far.read_bytes() == said


def test_call_finish_after_a_move_skips_on_the_published_mic_stems_merged_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    (tmp_path / "Calls").mkdir()
    out = (tmp_path / "Calls").resolve()
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert listing(tmp_path / "rec") == sorted(["published", RECEIPT])
    assert len(calls) == 4

    # After the move only the published stem has a merged file beside it.
    merged = (out / MIC).with_suffix(".merged.json")
    merged.write_text("{}")
    os.utime(merged, ns=(MIC_MTIME_NS + 10**9, MIC_MTIME_NS + 10**9))

    result = cli.invoke(app, ["call-finish", str(mic), str(far), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert f"scribe: skip: {out / MIC} is already merged" in result.output
    assert len(calls) == 4


def test_call_finish_stops_the_chain_and_exits_with_the_failing_steps_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    calls = _steps(monkeypatch, "merge", "turns")
    seen: list[Path] = []

    def transcribe_fails(audio_path: Path) -> None:
        seen.append(audio_path)
        raise typer.Exit(4)

    monkeypatch.setattr(scribe_cli, "transcribe", transcribe_fails)

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 4
    assert seen == [mic]
    assert calls == []


def test_call_sweep_finishes_each_call_the_recorder_folder_left_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec"
    (tmp_path / "Calls").mkdir()
    out = (tmp_path / "Calls").resolve()

    def pair(base: str) -> tuple[Path, Path]:
        return recorded(rec, f"{base} mic.mp4", f"{base} app.mp4", call=base.encode())

    unmerged = publish(*pair("Call 20261116 0900"), out, run=ffprobe())
    merged = publish(*pair("Call 20261117 0900"), out, run=ffprobe())
    turns = out / "Call 20261117 0900 mic.merged.md"
    turns.write_text("turns\n")
    # A coarse file clock can date the turns the same tick as the receipt just written.
    stamp = (rec / "Call 20261117 0900.published.json").stat().st_mtime_ns + 10**9
    os.utime(turns, ns=(stamp, stamp))
    stranded = pair("Call 20261118 0958")
    live = pair("Call 20261202 1700")
    for path in live:
        os.utime(path)
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    finished: list[tuple[Path, Path]] = []

    def call_finish_command(mic_path: Path, app_path: Path, to: Path | None = None) -> None:
        finished.append((mic_path.absolute(), app_path.absolute()))

    monkeypatch.setattr("scribe.cli.call_finish_command", call_finish_command)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert sorted(finished) == sorted([unmerged, stranded])
    assert merged not in finished
    assert live not in finished


def _sweep_fake(
    monkeypatch: pytest.MonkeyPatch,
    seen: list[tuple[Path, Path, Path | None]],
    effect: Callable[[Path, Path], None] | None = None,
) -> None:
    def call_finish_command(mic_path: Path, app_path: Path, to: Path | None = None) -> None:
        seen.append((mic_path, app_path, to))
        if effect is not None:
            effect(mic_path, app_path)

    monkeypatch.setattr("scribe.cli.call_finish_command", call_finish_command)


@pytest.mark.parametrize(
    ("marker", "skipped"),
    [("sent", True), ("confirmed", True), ("stopping", False), ("sending", False)],
)
def test_call_sweep_leaves_a_stranded_pair_while_the_call_watch_marker_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: str, skipped: bool
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    stranded = recorded(rec)
    published = publish(
        *recorded(rec, "Call 20261116 0900 mic.mp4", "Call 20261116 0900 app.mp4", call=b"x"),
        out,
        run=ffprobe(),
    )
    directory = tmp_path / "state" / "scribe" / "call-watch"
    directory.mkdir(parents=True)
    marker_path(directory, "Call").write_text(marker)
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [(m, a) for m, a, _ in seen if (m, a) == stranded] == ([] if skipped else [stranded])
    assert [to for m, a, to in seen if (m, a) == published] == [None]
    assert ("not a call-watch marker" in result.stderr) is (marker == "sending")


def test_call_sweep_goes_on_after_one_call_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec"
    pairs = [
        recorded(
            rec, f"Call 2026111{n} 0900 mic.mp4", f"Call 2026111{n} 0900 app.mp4", call=b"%d" % n
        )
        for n in (1, 2, 3)
    ]
    seen: list[tuple[Path, Path, Path | None]] = []

    def effect(mic: Path, _app: Path) -> None:
        if "20261111" in mic.name:
            raise typer.Exit(5)
        if "20261112" in mic.name:
            raise ExternalServiceError("xAI down")

    _sweep_fake(monkeypatch, seen, effect)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert sorted((m, a) for m, a, _ in seen) == sorted(pairs)
    assert "exited 5" in result.stderr
    assert "xAI down" in result.stderr
    assert {to for _, _, to in seen} == {tmp_path}


@pytest.mark.parametrize("published", [True, False])
def test_call_sweep_removes_the_in_place_leftovers_of_a_pair_that_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: bool
) -> None:
    rec = tmp_path / "rec"
    mic, far = recorded(rec)
    mine = [
        rec / "Call 20261118 0958 mic.transcript.json",
        rec / "Call 20261118 0958 app.transcript.json",
        rec / "Call 20261118 0958 mic.merged.json",
        rec / "Call 20261118 0958 mic.merged.md",
    ]
    other = rec / "Call 20261119 0958 mic.merged.md"
    for path in [*mine, other]:
        path.write_text("x")

    def effect(mic_path: Path, app_path: Path) -> None:
        if published:
            mic_path.unlink()
            app_path.unlink()

    _sweep_fake(monkeypatch, [], effect)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert [path.exists() for path in mine] == [not published] * 4
    assert other.exists()
    assert mic.exists() is not published
    assert far.exists() is not published


def test_call_sweep_leaves_a_receipt_older_than_seven_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    paths = {}
    for day, age in (("20261101", 8), ("20261102", 6)):
        mic, far = recorded(
            rec, f"Call {day} 0900 mic.mp4", f"Call {day} 0900 app.mp4", call=day.encode()
        )
        paths[day] = publish(mic, far, out, run=ffprobe())
        receipt = rec / f"Call {day} 0900.published.json"
        stamp_ns = time.time_ns() - age * 86400 * 10**9
        os.utime(receipt, ns=(stamp_ns, stamp_ns))
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [(m, a) for m, a, _ in seen] == [paths["20261102"]]


def test_the_stop_script_and_readme_run_the_sweep() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (root / "contrib/audio-hijack/scribe-call.ahscript").read_text(encoding="utf-8")
    readme = (root / "README.md").read_text(encoding="utf-8")

    assert "scribe call-sweep" in script
    assert script.index("scribe call-sweep") > script.index("scribe call-finish")
    assert '(PUBLISH_TO\n        ? "; scribe call-sweep \\"$3\\" --to " + q(PUBLISH_TO)' in script
    assert "scribe call-sweep FOLDER --to DIR" in readme


def test_call_sweep_leaves_what_call_finish_could_not_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()

    def pair(day: str) -> tuple[Path, Path]:
        return recorded(
            rec, f"Call {day} 0900 mic.mp4", f"Call {day} 0900 app.mp4", call=day.encode()
        )

    pair("20261111")[1].unlink()
    publish(*pair("20261112"), out, run=ffprobe())[0].unlink()
    (rec / "Call 20261113 0900.published.json").write_text("{}")
    done = publish(*pair("20261114"), out, run=ffprobe())
    stranded = recorded(rec)
    receipt = (rec / "Call 20261114 0900.published.json").read_text()
    (rec / RECEIPT).write_text(receipt)
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    missing = cli.invoke(app, ["call-sweep", str(tmp_path / "none"), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert len(seen) == 2
    assert set(seen) == {(*done, None), (*stranded, out)}
    assert missing.exit_code == 2, missing.output


def test_call_sweep_goes_on_after_a_leftover_it_cannot_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec"
    pairs = [
        recorded(
            rec, f"Call 2026111{n} 0900 mic.mp4", f"Call 2026111{n} 0900 app.mp4", call=b"%d" % n
        )
        for n in (1, 2)
    ]
    (rec / "Call 20261111 0900 mic.transcript.json").mkdir()
    seen: list[tuple[Path, Path, Path | None]] = []

    def effect(mic: Path, far: Path) -> None:
        mic.unlink()
        far.unlink()

    _sweep_fake(monkeypatch, seen, effect)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert [(m, a) for m, a, _ in seen] == pairs
    assert "cannot remove" in result.stderr


def test_the_stop_script_gives_the_sweep_the_mic_files_folder_as_its_third_argument() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (root / "contrib/audio-hijack/scribe-call.ahscript").read_text(encoding="utf-8")
    script = " ".join(script.split())
    # In `sh -c WORK sh MIC APP FOLDER` the first "sh" is $0, so FOLDER is the "$3" WORK reads.
    head = '/bin/sh -c " + q(work) + " sh " + '
    start = script.index(head) + len(head)
    words = script[start : script.index(' + " < /dev/null', start)].split(' + " " + ')
    folder = re.fullmatch(r'q\(mic\.filePath\.replace\(/(.+)/, ""\)\)', words[-1])

    assert 'scribe call-sweep \\"$3\\"' in script
    assert words[:2] == ["q(mic.filePath)", "q(far.filePath)"]
    assert len(words) == 3, words
    assert folder is not None, words
    mic = "/Users/x/Audio Hijack's/Call 20261118 0958 mic.mp4"
    assert re.sub(folder[1], "", mic, count=1) == "/Users/x/Audio Hijack's"


def test_call_sweep_finishes_a_stranded_pair_once_its_mic_stem_is_10_min_old(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec"
    now = 1_795_100_000
    pairs: dict[int, tuple[Path, Path]] = {}
    for n, age in enumerate((599, 600, 660), start=1):
        mic, far = recorded(
            rec, f"Call 2026111{n} 0900 mic.mp4", f"Call 2026111{n} 0900 app.mp4", call=b"%d" % n
        )
        os.utime(mic, ns=((now - age) * 10**9, (now - age) * 10**9))
        pairs[age] = (mic, far)
    monkeypatch.setattr(time, "time_ns", lambda: now * 10**9)
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert [(m, a) for m, a, _ in seen] == [pairs[600], pairs[660]]


def test_call_sweep_finishes_a_receipt_whose_mic_source_is_gone_as_the_readme_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    body = far.read_bytes()
    published = publish(mic, far, out, run=ffprobe())
    # Only the mic source's absence marks the pair as published; an app source back in FOLDER
    # does not hold the receipt back.
    far.write_bytes(body)
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert seen == [(*published, None)]
    assert (
        "receipt at most 7 days old (by its own modification time) whose mic source is gone "
        "from FOLDER and whose published mic file has no `.merged.md` that counts as done is "
        "finished"
    ) in " ".join(readme.split())
    assert (
        "with a receipt an output counts as done only when it is newer than the receipt"
    ) in " ".join(readme.split())


def test_call_sweep_installs_a_cancelled_drive_stem_again_from_its_held_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    want = md5(far)
    published = publish(mic, far, out, run=ffprobe())
    held = rec / "published"
    # Drive cancelled the app stem's upload and deleted its copy.
    published[1].unlink()
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert published[1].is_file(), "call-sweep left the cancelled Drive stem missing"
    assert md5(published[1]) == want
    assert md5(published[0]) == md5(held / MIC)
    assert listing(held) == sorted([MIC, APP])
    assert md5(held / APP) == want
    assert not [name for name in listing(out) if name.endswith(".part")]


def test_call_sweep_installs_a_cancelled_drive_stem_again_whatever_the_receipts_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    want = md5(far)
    published = publish(mic, far, out, run=ffprobe())
    published[1].unlink()
    stamp_ns = time.time_ns() - 30 * 86400 * 10**9
    os.utime(rec / RECEIPT, ns=(stamp_ns, stamp_ns))
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert published[1].is_file(), "call-sweep left the stem of a 30-day-old receipt missing"
    assert md5(published[1]) == want
    assert seen == []


def test_call_sweep_installs_no_stem_again_from_a_held_original_that_is_not_the_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    published = publish(mic, far, out, run=ffprobe())
    published[1].unlink()
    (rec / "published" / APP).write_bytes(b"another recording")
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    # The held pair is named on stderr; no other sweep line is written.
    others = [line for line in result.stderr.splitlines() if ": held " not in line]
    assert "scribe: call-sweep:" not in "\n".join(others)
    assert not published[1].exists()
    assert (rec / "published" / APP).read_bytes() == b"another recording"


def test_call_sweep_leaves_a_drive_stem_that_is_there_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    published = publish(mic, far, out, run=ffprobe())
    published[1].write_bytes(b"still uploading")
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert published[1].read_bytes() == b"still uploading"
    assert not [name for name in listing(out) if name.endswith(".part")]


def test_call_sweep_says_in_its_help_and_the_readme_it_installs_a_cancelled_stem_again() -> None:
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8").split()
    )
    doc = " ".join((inspect.getdoc(scribe_cli.call_sweep_command) or "").split())

    assert (
        "A published stem missing from its folder is copied back from its held original in "
        "`FOLDER/published/` when that file's md5 is the receipt's, whatever the receipt's age; "
        "the held originals stay."
    ) in readme
    assert (
        "A published stem missing from its folder is copied back from its held original in "
        "FOLDER/published/ when that file's md5 is the receipt's, whatever the receipt's age; "
        "the held originals stay."
    ) in doc


def test_call_sweep_installs_no_copy_that_is_not_the_receipts_and_leaves_no_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    published = publish(mic, far, out, run=ffprobe())
    published[1].unlink()
    held = md5(rec / "published" / APP)

    def torn_copy(source: Path, part: Path) -> None:
        part.write_bytes(source.read_bytes()[:-1])

    monkeypatch.setattr("scribe.call_publish.copy_stem", torn_copy)
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert f"scribe: call-sweep: {rec / RECEIPT}: " in result.output
    assert not published[1].exists()
    assert not [name for name in listing(out) if name.endswith(".part")]
    assert md5(rec / "published" / APP) == held


def test_reinstall_held_counts_no_stem_another_writer_put_there_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    published = publish(*recorded(rec), out, run=ffprobe())
    published[1].unlink()

    def taken(_part: Path, final: Path) -> None:
        final.write_bytes(b"synced back")
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(final))

    monkeypatch.setattr("scribe.call_publish.install_final", taken)

    with capture_logs() as logs:
        assert call_publish.reinstall_held(rec / RECEIPT) == []
    assert not [e for e in logs if e["event"] == "call stem installed again"]
    assert published[1].read_bytes() == b"synced back"
    assert not [name for name in listing(out) if name.endswith(".part")]


def test_call_sweep_says_so_of_a_receipt_path_that_names_no_file_and_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    published = publish(*recorded(rec), out, run=ffprobe())
    published[1].unlink()
    text = (rec / RECEIPT).read_text(encoding="utf-8")
    (rec / RECEIPT).write_text(text.replace('app.mp4"', 'app.mp4\\u0000"'), encoding="utf-8")
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert f"scribe: call-sweep: {rec / RECEIPT}: " in result.output
    assert "\x00" not in result.output
    assert listing(out) == sorted([MIC, "Call 20261118 0958.json"])


def test_call_sweep_installs_no_stem_into_a_slot_another_recording_took(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second, out = tmp_path / "rec", tmp_path / "rec2", tmp_path / "Calls"
    out.mkdir()
    for path in publish(*recorded(first), out, run=ffprobe()):
        path.unlink()
    mic, far = recorded(second, call=b"other call ")
    want = (md5(mic), md5(far))
    taken = publish(mic, far, out, run=ffprobe())
    taken[1].unlink()
    _sweep_fake(monkeypatch, [])

    results = [cli.invoke(app, ["call-sweep", str(f), "--to", str(out)]) for f in (first, second)]

    assert [result.exit_code for result in results] == [0, 0], results[0].output
    assert (md5(taken[0]), md5(taken[1])) == want, "call-sweep paired two calls' stems"
    assert f"scribe: call-sweep: {first / RECEIPT}: " in results[0].output


def test_call_sweep_installs_no_stem_beside_another_recordings_stem_when_the_sidecar_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second, out = tmp_path / "rec", tmp_path / "rec2", tmp_path / "Calls"
    out.mkdir()
    for path in publish(*recorded(first), out, run=ffprobe()):
        path.unlink()
    mic, far = recorded(second, call=b"other call ")
    want = (md5(mic), md5(far))
    taken = publish(mic, far, out, run=ffprobe())
    taken[1].unlink()
    (out / "Call 20261118 0958.json").unlink()
    _sweep_fake(monkeypatch, [])

    results = [cli.invoke(app, ["call-sweep", str(f), "--to", str(out)]) for f in (first, second)]

    assert [result.exit_code for result in results] == [0, 0], results[0].output
    assert (md5(taken[0]), md5(taken[1])) == want, "call-sweep paired two calls' stems"
    assert f"scribe: call-sweep: {first / RECEIPT}: " in results[0].output


def test_call_sweep_goes_on_past_a_fifo_under_a_receipts_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    published = publish(*recorded(rec), out, run=ffprobe())
    published[1].unlink()
    fifo = rec / "Call 20261117 0900.published.json"
    os.mkfifo(fifo)
    _sweep_fake(monkeypatch, [])
    results: list[tuple[int, str]] = []

    def sweep() -> None:
        result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
        results.append((result.exit_code, result.output))

    worker = threading.Thread(target=sweep, daemon=True)
    worker.start()
    worker.join(timeout=60)
    stuck = worker.is_alive()
    end_fifo_reads(fifo, worker)

    assert not stuck, "call-sweep waited on a FIFO under a receipt's name"
    assert results[0][0] == 0, results[0][1]
    assert f"scribe: call-sweep: {fifo}: " in results[0][1]
    assert published[1].is_file()


def test_call_sweep_leaks_no_descriptor_on_a_receipt_that_is_a_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    published = publish(*recorded(rec), out, run=ffprobe())
    _sweep_fake(monkeypatch, [])
    # Also makes every import the run needs before descriptors run short.
    assert cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)]).exit_code == 0
    published[1].unlink()
    for number in range(2, 66):
        (rec / f"Call 20261117 0900 {number}.published.json").mkdir()
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    free = os.open(os.devnull, os.O_RDONLY)
    os.close(free)
    resource.setrlimit(resource.RLIMIT_NOFILE, (free + 16, hard))
    try:
        result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

    assert result.exit_code == 0, result.output
    assert published[1].is_file(), "receipts that are folders used up the sweep's descriptors"


def test_reinstall_held_obeys_the_receipt_a_publish_wrote_while_it_waited_on_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out, later = tmp_path / "rec", tmp_path / "Calls", tmp_path / "Later"
    out.mkdir()
    later.mkdir()
    published = publish(*recorded(rec), out, run=ffprobe())
    published[1].unlink()
    publish(*recorded(tmp_path / "rec2", call=b"other call "), later, run=ffprobe())
    real = call_publish._locked  # pyright: ignore[reportPrivateUsage]  # test seam

    @contextlib.contextmanager
    def waited(path: Path, timeout: float) -> Generator[None]:
        # Another publish replaces the receipt while this run waits for the lock.
        with real(path, timeout):
            (rec / RECEIPT).write_bytes((tmp_path / "rec2" / RECEIPT).read_bytes())
        with real(path, timeout):
            yield

    monkeypatch.setattr("scribe.call_publish._locked", waited)

    assert call_publish.reinstall_held(rec / RECEIPT) == []
    assert not published[1].exists()


def test_call_sweep_says_so_when_it_cannot_list_the_folder_for_its_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    publish(*recorded(rec), out, run=ffprobe())
    seen: list[tuple[Path, Path, Path | None]] = []
    # The folder stops being listable after the finishes' own listing.
    _sweep_fake(monkeypatch, seen, lambda _mic, _app: rec.chmod(0o300))

    try:
        result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    finally:
        rec.chmod(0o755)

    assert result.exit_code == 0, result.output
    assert seen == [(out / MIC, out / APP, None)]
    assert f"scribe: call-sweep: cannot list {rec}: " in result.output


def test_call_sweep_installs_again_a_stem_held_with_a_zero_padded_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec, "Call 20261118 0958 mic 02.mp4", "Call 20261118 0958 app 02.mp4")
    want = md5(far)
    published = publish(mic, far, out, run=ffprobe())
    published[1].unlink()
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert published[1].is_file(), "call-sweep left the stem held as app 02 missing"
    assert md5(published[1]) == want


def test_call_sweep_installs_a_stem_again_from_a_held_folder_it_cannot_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    want = md5(far)
    published = publish(mic, far, out, run=ffprobe())
    published[1].unlink()
    _sweep_fake(monkeypatch, [])
    (rec / "published").chmod(0o100)
    try:
        result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    finally:
        (rec / "published").chmod(0o755)

    assert result.exit_code == 0, result.output
    assert published[1].is_file(), "call-sweep needed a listing of published/ to find its stem"
    assert md5(published[1]) == want


def test_call_sweep_goes_on_past_a_path_it_cannot_look_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    hidden = publish(
        *recorded(rec, "Call 20261110 0900 mic.mp4", "Call 20261110 0900 app.mp4", call=b"0"),
        out,
        run=ffprobe(),
    )
    pairs = [
        recorded(
            rec, f"Call 2026111{n} 0900 mic.mp4", f"Call 2026111{n} 0900 app.mp4", call=b"%d" % n
        )
        for n in (1, 2, 3)
    ]
    stem = {"path": "Call 20261109 0900 mic\0.mp4", "md5": "0" * 32}
    (rec / "Call 20261109 0900.published.json").write_text(json.dumps({"mic": stem, "app": stem}))
    kept = rec / "Call 20261112 0900 mic.merged.json"
    kept.write_text("x")
    denied = {hidden[0], rec / "Call 20261110 0900 mic.mp4", pairs[2][1]}
    real_stat = Path.stat

    def stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self in denied:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_stat(self, follow_symlinks=follow_symlinks)

    def effect(mic: Path, _app: Path) -> None:
        if mic == pairs[0][0]:
            raise PermissionError(errno.EACCES, "Permission denied", str(mic))
        # Whether this mic stem is gone can no longer be told, so its leftovers stay.
        denied.add(mic)

    monkeypatch.setattr(Path, "stat", stat)
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen, effect)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert seen == [(*pairs[0], out), (*pairs[1], out)]
    assert f"call-sweep: {pairs[0][0]}: [Errno 13] Permission denied" in result.stderr
    assert kept.exists()


@pytest.mark.parametrize("change", ["marker", "touch", "merged"])
def test_call_sweep_checks_each_call_again_just_before_it_finishes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Literal["marker", "touch", "merged"]
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    published = publish(
        *recorded(rec, "Call 20261110 0900 mic.mp4", "Call 20261110 0900 app.mp4", call=b"0"),
        out,
        run=ffprobe(),
    )
    first, second = (
        recorded(
            rec, f"Call 2026111{n} 0900 mic.mp4", f"Call 2026111{n} 0900 app.mp4", call=b"%d" % n
        )
        for n in (1, 2)
    )
    directory = tmp_path / "state" / "scribe" / "call-watch"
    directory.mkdir(parents=True)

    # While the first call-finish runs, a call starts, the second pair's mic stem is written, or
    # another Stop's call-finish renders the published pair's turns.
    def effect(mic: Path, _app: Path) -> None:
        if mic != first[0]:
            return
        match change:
            case "marker":
                marker_path(directory, "Call").write_text("confirmed")
            case "touch":
                os.utime(second[0])
            case "merged":
                turns = published[0].with_suffix(".merged.md")
                turns.write_text("turns\n")
                stamp = (rec / "Call 20261110 0900.published.json").stat().st_mtime_ns + 1
                os.utime(turns, ns=(stamp, stamp))
            case _:
                assert_never(change)

    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen, effect)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    left = {"marker": second, "touch": second, "merged": published}[change]
    assert [(m, a) for m, a, _ in seen] == [p for p in (first, second, published) if p != left]


def test_call_sweep_finishes_a_published_pair_whose_merged_md_is_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    published = publish(*recorded(rec), out, run=ffprobe())
    # Only a file is the turns a finished call wrote; a newer directory there is not.
    turns = published[0].with_suffix(".merged.md")
    turns.mkdir()
    stamp = published[0].stat().st_mtime_ns + 10**9
    os.utime(turns, ns=(stamp, stamp))
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert seen == [(*published, None)]


def test_call_sweep_finishes_a_receipt_up_to_7_days_old_and_no_older(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    now = 1_796_000_000
    pairs: dict[int, tuple[Path, Path]] = {}
    for n, age in enumerate((604_799, 604_800, 604_801), start=1):
        mic, far = recorded(
            rec, f"Call 2026111{n} 0900 mic.mp4", f"Call 2026111{n} 0900 app.mp4", call=b"%d" % n
        )
        pairs[age] = publish(mic, far, out, run=ffprobe())
        stamp_ns = (now - age) * 10**9
        os.utime(rec / f"Call 2026111{n} 0900.published.json", ns=(stamp_ns, stamp_ns))
    monkeypatch.setattr(time, "time_ns", lambda: now * 10**9)
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [(m, a) for m, a, _ in seen] == [pairs[604_799], pairs[604_800]]


@pytest.mark.parametrize("failure", ["exit", "error"])
def test_call_sweep_keeps_the_in_place_leftovers_when_a_published_pair_fails_to_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Literal["exit", "error"]
) -> None:
    rec = tmp_path / "rec"
    recorded(rec)
    mine = [
        rec / "Call 20261118 0958 mic.transcript.json",
        rec / "Call 20261118 0958 app.transcript.json",
        rec / "Call 20261118 0958 mic.merged.json",
        rec / "Call 20261118 0958 mic.merged.md",
    ]
    for path in mine:
        path.write_text("corrected turns\n")

    # The pair publishes, so its sources are gone, and then its transcribe fails.
    def effect(mic: Path, far: Path) -> None:
        mic.unlink()
        far.unlink()
        match failure:
            case "exit":
                raise typer.Exit(4)
            case "error":
                raise ExternalServiceError("xAI down")
            case _:
                assert_never(failure)

    _sweep_fake(monkeypatch, [], effect)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert [path.read_text() for path in mine if path.exists()] == ["corrected turns\n"] * 4


def test_the_stop_script_runs_each_stops_finish_and_sweep_under_one_lock() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (root / "contrib/audio-hijack/scribe-call.ahscript").read_text(encoding="utf-8")
    script = " ".join(script.split())
    # Overlapping Stops then work one after another, so no sweep starts a second call-finish of a
    # call another Stop's call-finish is still working on.
    detached = '"nohup /usr/bin/nice -n 19 /usr/bin/lockf -k " + lock + " /bin/sh -c " + q(work) + '

    assert script.count('/bin/sh -c " + q(work)') == 1
    assert detached in script
    assert "const lock = '\"$HOME/Library/Caches/scribe-call.lock\"';" in script


def test_call_sweep_runs_turns_on_a_published_pair_whose_merge_is_done_and_turns_are_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    # The merge of an earlier call-finish ran and its turns step failed.
    merged = mic.with_suffix(".merged.json")
    merged.write_text("{}")
    stamp = (rec / RECEIPT).stat().st_mtime_ns + 10**9
    os.utime(merged, ns=(stamp, stamp))
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [(name, args["input_path"]) for name, args in calls] == [("turns", merged)]


def test_call_sweep_finds_again_a_published_call_whose_speaker_pass_failed_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    stamp = (rec / RECEIPT).stat().st_mtime_ns + 10**9
    outputs = {
        ".merged.json": "{}",
        ".merged.md": "turns\n",
        ".merged.speakers.json": json.dumps({"chunks_failed": []}),
    }
    for suffix, text in outputs.items():
        mic.with_suffix(suffix).write_text(text)
        os.utime(mic.with_suffix(suffix), ns=(stamp, stamp))
    now = time.time_ns()

    # Every chunk of the speaker pass worked: the call is finished.
    assert call_sweep.find(rec, now_ns=now, recording=False) == []

    # The pass fell back to the diarizer's speakers on every chunk, as with claude logged out.
    mic.with_suffix(".merged.speakers.json").write_text(
        json.dumps({"chunks_failed": list(range(7))})
    )
    os.utime(mic.with_suffix(".merged.speakers.json"), ns=(stamp, stamp))

    found = call_sweep.find(rec, now_ns=now, recording=False)

    assert [job.mic for job in found] == [mic]


@pytest.mark.parametrize("opening", [b"[", b'{"a": '], ids=["array", "object"])
def test_call_sweep_finds_no_call_in_a_speakers_file_nested_too_deep_to_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opening: bytes
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    stamp = (rec / RECEIPT).stat().st_mtime_ns + 10**9
    outputs = {
        ".merged.json": b"{}",
        ".merged.md": b"turns\n",
        ".merged.speakers.json": opening * 100_000,
    }
    for suffix, data in outputs.items():
        mic.with_suffix(suffix).write_bytes(data)
        os.utime(mic.with_suffix(suffix), ns=(stamp, stamp))

    assert call_sweep.find(rec, now_ns=time.time_ns(), recording=False) == []


def test_call_sweep_runs_no_turns_again_on_a_stranded_pair_whose_speaker_pass_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> tuple[Path, Path]:
        raise PermissionError(13, "Permission denied", "/Volumes/Calls")

    # A pair whose publish keeps failing has no 7-day bound, so it would be retried forever.
    monkeypatch.setattr(call_publish, "publish", refuse)
    rec = tmp_path / "rec"
    mic, _far = recorded(rec)
    mic.with_suffix(".merged.json").write_text("{}")
    mic.with_suffix(".merged.md").write_text("turns\n")
    mic.with_suffix(".merged.speakers.json").write_text(json.dumps({"chunks_failed": [0, 1]}))
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(tmp_path / "Calls")])

    assert result.exit_code == 0, result.output
    assert calls == []


def test_call_sweep_runs_a_failed_speaker_pass_again_once_a_sweep_from_the_next_sweep_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    _steps(monkeypatch, "transcribe", "merge")
    signature = inspect.signature(scribe_cli.turns)
    runs: list[Path] = []

    # Every turns run fails one chunk of the speaker pass.
    def turns(*args: object, **kwargs: object) -> None:
        runs.append(cast("Path", signature.bind(*args, **kwargs).arguments["input_path"]))
        stamp = time.time_ns() + 10**9
        for suffix, text in (
            (".merged.json", "{}"),
            (".merged.md", "turns\n"),
            (".merged.speakers.json", json.dumps({"chunks_failed": [1]})),
        ):
            mic.with_suffix(suffix).write_text(text)
            os.utime(mic.with_suffix(suffix), ns=(stamp, stamp))

    setattr(turns, "__signature__", signature)  # noqa: B010  # seen as the real command
    monkeypatch.setattr(scribe_cli, "turns", turns)
    merged = mic.with_suffix(".merged.json")

    first = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert first.exit_code == 0, first.output
    assert runs == [merged]

    second = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert second.exit_code == 0, second.output
    assert runs == [merged, merged]


def test_call_sweep_transcribes_no_call_whose_speaker_pass_failed_and_whose_merge_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    stamp = (rec / RECEIPT).stat().st_mtime_ns + 10**9
    for suffix, text in (
        (".merged.md", "turns\n"),
        (".merged.speakers.json", json.dumps({"chunks_failed": [0, 1]})),
    ):
        mic.with_suffix(suffix).write_text(text)
        os.utime(mic.with_suffix(suffix), ns=(stamp, stamp))
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert calls == []


def _write_failed_pass(merged: Path, stamp: int) -> None:
    """Write `merged`, and the markdown and speakers file of a speaker pass that failed a chunk."""
    for path, text in (
        (merged, "{}"),
        (merged.with_suffix(".md"), "turns\n"),
        (merged.with_suffix(".speakers.json"), json.dumps({"chunks_failed": [1]})),
    ):
        path.write_text(text)
        os.utime(path, ns=(stamp, stamp))


def _merge_and_turns_failing_a_chunk(
    monkeypatch: pytest.MonkeyPatch,
    then: Callable[[], object] = lambda: None,
    *,
    speakers: bool = True,
) -> list[Path]:
    """Stand in for merge, and for turns whose speaker pass fails a chunk and then runs `then`.

    Return each turns run's input. With `speakers` false the pass writes no speakers file, as
    one with no speaker to name does.
    """
    merging, rendering = inspect.signature(scribe_cli.merge), inspect.signature(scribe_cli.turns)
    runs: list[Path] = []

    def write(path: Path, text: str) -> None:
        path.write_text(text)
        stamp = time.time_ns() + 10**9
        os.utime(path, ns=(stamp, stamp))

    def merge(*args: object, **kwargs: object) -> None:
        transcript = cast("Path", merging.bind(*args, **kwargs).arguments["mic_path"])
        write(transcript.with_suffix("").with_suffix(".merged.json"), "{}")

    def turns(*args: object, **kwargs: object) -> None:
        runs.append(cast("Path", rendering.bind(*args, **kwargs).arguments["input_path"]))
        write(runs[-1].with_suffix(".md"), "turns\n")
        if speakers:
            write(runs[-1].with_suffix(".speakers.json"), json.dumps({"chunks_failed": [1]}))
        then()

    for name, step, signature in (("merge", merge, merging), ("turns", turns, rendering)):
        setattr(step, "__signature__", signature)  # noqa: B010  # seen as the real command
        monkeypatch.setattr(scribe_cli, name, step)
    return runs


def test_call_sweep_runs_no_voices_apply_after_a_speaker_pass_that_recovers_no_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    _write_failed_pass(mic.with_suffix(".merged.json"), time.time_ns() + 10**9)
    calls = _steps(monkeypatch, "transcribe", "voices_apply")
    recovered = False

    def recover() -> None:
        if recovered:
            speakers = mic.with_suffix(".merged.speakers.json")
            speakers.write_text(json.dumps({"chunks_failed": []}))

    runs = _merge_and_turns_failing_a_chunk(monkeypatch, recover)

    for _ in range(3):
        swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
        assert swept.exit_code == 0, swept.output
    # Each sweep retries the failed chunk, which fails again: the turns are the same.
    assert len(runs) == 3
    assert [name for name, _args in calls if name == "voices_apply"] == []
    recovered = True

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert len(runs) == 4
    assert [(name, args.get("turns_path")) for name, args in calls] == [
        ("voices_apply", mic.with_suffix(".merged.turns.json"))
    ]


def test_call_sweep_runs_voices_apply_on_a_call_merged_again_whose_pass_fails_the_same_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    # Left by a failed pass on a merge since removed: its chunks are not this merge's.
    speakers = mic.with_suffix(".merged.speakers.json")
    speakers.write_text(json.dumps({"chunks_failed": [1]}))
    calls = _steps(monkeypatch, "transcribe", "voices_apply")
    runs = _merge_and_turns_failing_a_chunk(monkeypatch)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert runs == [mic.with_suffix(".merged.json")]
    assert [args["turns_path"] for name, args in calls if name == "voices_apply"] == [
        mic.with_suffix(".merged.turns.json")
    ]


def test_call_sweep_runs_voices_apply_after_a_speaker_pass_that_recovers_one_of_two_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    stamp = time.time_ns() + 10**9
    _write_failed_pass(mic.with_suffix(".merged.json"), stamp)
    speakers = mic.with_suffix(".merged.speakers.json")
    speakers.write_text(json.dumps({"chunks_failed": [0, 1]}))
    os.utime(speakers, ns=(stamp, stamp))
    calls = _steps(monkeypatch, "transcribe", "voices_apply")
    # The retry fails chunk 1 alone.
    runs = _merge_and_turns_failing_a_chunk(monkeypatch)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert len(runs) == 1
    assert [args["turns_path"] for _name, args in calls] == [mic.with_suffix(".merged.turns.json")]


def test_call_sweep_runs_voices_apply_after_a_speaker_pass_that_fails_another_chunk_as_well(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    stamp = time.time_ns() + 10**9
    _write_failed_pass(mic.with_suffix(".merged.json"), stamp)
    speakers = mic.with_suffix(".merged.speakers.json")

    # Dated no older than the merge, or its list would count as one of an earlier merge.
    def fail_another() -> None:
        speakers.write_text(json.dumps({"chunks_failed": [1, 2]}))
        os.utime(speakers, ns=(stamp, stamp))

    calls = _steps(monkeypatch, "transcribe", "voices_apply")
    runs = _merge_and_turns_failing_a_chunk(monkeypatch, fail_another)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert len(runs) == 1
    assert [args["turns_path"] for _name, args in calls] == [mic.with_suffix(".merged.turns.json")]


@pytest.mark.parametrize("ahead_ns", [0, 60 * 10**9])
def test_call_sweep_runs_voices_apply_on_a_new_merge_no_newer_than_a_speakers_file_left_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ahead_ns: int
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    # With the clock stopped, the stubs date the new merge and speakers file 1 s from now.
    now = time.time_ns()
    monkeypatch.setattr(time, "time_ns", lambda: now)
    speakers = mic.with_suffix(".merged.speakers.json")
    speakers.write_text(json.dumps({"chunks_failed": [1]}))
    os.utime(speakers, ns=(now, now + 10**9 + ahead_ns))
    calls = _steps(monkeypatch, "transcribe", "voices_apply")
    runs = _merge_and_turns_failing_a_chunk(monkeypatch)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert runs == [mic.with_suffix(".merged.json")]
    assert [args["turns_path"] for name, args in calls if name == "voices_apply"] == [
        mic.with_suffix(".merged.turns.json")
    ]


def _steps_of_a_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: str,
    after: str,
    *,
    older_ns: int = 0,
    turns_exit: int = 0,
) -> list[str]:
    """Sweep a merged call whose speakers file lists `before`, and whose retry lists `after`.

    Both are JSON. The file with `before` is `older_ns` older than the merge, and the retry
    exits `turns_exit`. Return the steps the sweep ran besides turns.
    """
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    stamp = time.time_ns() + 10**9
    _write_failed_pass(mic.with_suffix(".merged.json"), stamp)
    speakers = mic.with_suffix(".merged.speakers.json")

    def write(chunks: str, mtime_ns: int) -> None:
        speakers.write_text(f'{{"chunks_failed": {chunks}}}')
        os.utime(speakers, ns=(mtime_ns, mtime_ns))

    def end_retry() -> None:
        write(after, stamp)
        if turns_exit:
            raise typer.Exit(turns_exit)

    write(before, stamp - older_ns)
    calls = _steps(monkeypatch, "transcribe", "voices_apply")
    runs = _merge_and_turns_failing_a_chunk(monkeypatch, end_retry)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert runs == [mic.with_suffix(".merged.json")]
    return [name for name, _args in calls]


def test_call_sweep_runs_voices_apply_on_a_done_merge_newer_than_its_speakers_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A call-finish that ended between its merge and its turns leaves the file of the merge before.
    steps = _steps_of_a_retry(tmp_path, monkeypatch, "[1]", "[1]", older_ns=1)

    assert steps == ["voices_apply"]


@pytest.mark.parametrize("before", ["[true]", "[1.0]"])
def test_call_sweep_runs_voices_apply_after_a_speakers_file_whose_chunk_only_equals_a_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: str
) -> None:
    assert _steps_of_a_retry(tmp_path, monkeypatch, before, "[1]") == ["voices_apply"]


def test_call_sweep_runs_voices_apply_after_a_current_speakers_file_that_lists_no_failed_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _steps_of_a_retry(tmp_path, monkeypatch, "[1]", "[]") == ["voices_apply"]


def test_call_sweep_runs_no_voices_apply_after_a_speaker_pass_that_fails_every_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # turns exits 4 when no chunk of the pass succeeded.
    assert _steps_of_a_retry(tmp_path, monkeypatch, "[1]", "[0, 1, 2]", turns_exit=4) == []


def test_call_sweep_runs_a_failed_speaker_pass_once_a_sweep_on_a_call_two_receipts_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    # Another call holds the first slot, so this one goes under number 2, where the same
    # recording found again under that number is published too, with a receipt of its own.
    publish(*recorded(tmp_path / "other", call=b"other call "), out, run=ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    again = (MIC.replace("mic", "mic 2"), APP.replace("app", "app 2"))
    assert publish(*recorded(rec, *again), out, run=ffprobe())[0] == mic
    _write_failed_pass(mic.with_suffix(".merged.json"), time.time_ns() + 10**9)
    _steps(monkeypatch, "transcribe")
    runs = _merge_and_turns_failing_a_chunk(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert runs == [mic.with_suffix(".merged.json")]


def test_call_sweep_runs_the_speaker_pass_once_on_a_call_whose_mic_is_replaced_in_the_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    first, _far = publish(*recorded(rec), out, run=ffprobe())
    later = (MIC.replace("0958", "1012"), APP.replace("0958", "1012"))
    second, _far = publish(*recorded(rec, *later, call=b"next call "), out, run=ffprobe())
    stamp = time.time_ns() + 10**9
    for mic in (first, second):
        _write_failed_pass(mic.with_suffix(".merged.json"), stamp)

    # The second call's mic is recorded over while the first call's speaker pass runs.
    def record_over() -> None:
        second.write_bytes(b"recorded over " * 1000)
        os.utime(second, ns=(stamp + 1, stamp + 1))

    _steps(monkeypatch, "transcribe")
    runs = _merge_and_turns_failing_a_chunk(monkeypatch, record_over)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert runs == [first.with_suffix(".merged.json"), second.with_suffix(".merged.json")]


def test_call_sweep_runs_turns_once_on_a_call_merged_again_whose_pass_writes_no_speakers_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    # Left by a failed pass on a merge since removed, so the sweep merges the call again.
    mic.with_suffix(".merged.speakers.json").write_text(json.dumps({"chunks_failed": [1]}))
    _steps(monkeypatch, "transcribe")
    runs = _merge_and_turns_failing_a_chunk(monkeypatch, speakers=False)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert runs == [mic.with_suffix(".merged.json")]


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_call_sweep_finds_no_call_by_a_speakers_file_that_lists_a_number_json_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, constant: str
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    _write_failed_pass(mic.with_suffix(".merged.json"), (rec / RECEIPT).stat().st_mtime_ns + 10**9)
    mic.with_suffix(".merged.speakers.json").write_text(f'{{"chunks_failed": [{constant}]}}')

    assert call_sweep.find(rec, now_ns=time.time_ns(), recording=False) == []


def test_the_readme_says_a_speakers_file_with_failed_chunks_makes_call_sweep_run_turns_again() -> (
    None
):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        "A published call whose `.merged.speakers.json` lists failed chunks in `chunks_failed`"
    ) in " ".join(readme.split())


def test_the_readme_says_a_sweep_that_recovers_no_chunk_runs_no_voices_apply() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    text = " ".join(readme.split())

    assert "after its turns step, except after a retry that recovers no chunk (below)," in text
    assert (
        "When the speaker pass had listed failed chunks on this `.merged.json` and the new run "
        "lists the same `chunks_failed`, the run recovered no chunk and no voices apply follows "
        "it: `turns` still writes the names the call's `.voices.json` holds when that file fits "
        "the new turns."
    ) in text
    help_text = " ".join((scribe_cli.call_sweep_command.__doc__ or "").split())
    assert "A retry of the speaker pass that recovers no chunk runs no voices apply." in help_text


def test_the_readme_and_help_say_a_retry_that_fails_another_chunk_as_well_runs_voices_apply() -> (
    None
):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    text = " ".join(readme.split())

    assert "after a retry that recovers no chunk (below), if it fails no other chunk, and" in text
    assert (
        "When the two lists differ and `turns` exits 0, voices apply follows the run, even one "
        "that recovers no chunk and fails another. `turns` exits 4 when every chunk failed."
    ) in text
    help_text = " ".join((scribe_cli.call_sweep_command.__doc__ or "").split())
    assert (
        "recovers no chunk runs no voices apply. One that fails another chunk as well runs it, "
        "unless every chunk failed: turns then exits 4."
    ) in help_text


def test_call_sweep_runs_voices_after_turns_on_a_call_whose_merge_is_done_and_turns_are_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, _far = publish(*recorded(rec), out, run=ffprobe())
    merged = mic.with_suffix(".merged.json")
    merged.write_text("{}")
    stamp = (rec / RECEIPT).stat().st_mtime_ns + 10**9
    os.utime(merged, ns=(stamp, stamp))
    calls = _steps(monkeypatch, "transcribe", "merge", "turns", "voices_apply")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [(name, args.get("turns_path")) for name, args in calls] == [
        ("turns", None),
        ("voices_apply", mic.with_suffix(".merged.turns.json")),
    ]


@pytest.mark.parametrize("change", ["none", "source", "expired"])
def test_call_sweep_checks_a_receipt_again_just_before_it_finishes_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Literal["none", "source", "expired"],
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    source = rec / "Call 20261116 0900 mic.mp4"
    published = publish(
        *recorded(rec, source.name, "Call 20261116 0900 app.mp4", call=b"x"), out, run=ffprobe()
    )
    stranded = recorded(rec)
    clock = [1_796_000_000 * 10**9]
    stamp = clock[0] - (7 * 86400 - 60) * 10**9
    os.utime(rec / "Call 20261116 0900.published.json", ns=(stamp, stamp))
    monkeypatch.setattr(time, "time", lambda: clock[0] / 10**9)
    monkeypatch.setattr(time, "time_ns", lambda: clock[0])

    # While the stranded pair's call-finish runs, the receipt's mic source comes back, or the
    # receipt's 7 days run out.
    def effect(mic: Path, _app: Path) -> None:
        if mic != stranded[0]:
            return
        match change:
            case "none":
                pass
            case "source":
                source.write_bytes(b"x")
            case "expired":
                clock[0] += 120 * 10**9
            case _:
                assert_never(change)

    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen, effect)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert seen == [(*stranded, out), *([(*published, None)] if change == "none" else [])]


def test_call_sweep_tells_the_10_min_and_7_day_bounds_apart_to_the_nanosecond(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    now = 1_796_000_000 * 10**9
    week = 7 * 86400 * 10**9
    stems: dict[int, tuple[Path, Path]] = {}
    for n, age in enumerate((week, week + 1), start=1):
        mic, far = recorded(
            rec, f"Call 2026110{n} 0900 mic.mp4", f"Call 2026110{n} 0900 app.mp4", call=b"%d" % n
        )
        stems[age] = publish(mic, far, out, run=ffprobe())
        os.utime(rec / f"Call 2026110{n} 0900.published.json", ns=(now - age, now - age))
    for n, age in enumerate((600 * 10**9 - 1, 600 * 10**9), start=1):
        mic, far = recorded(
            rec, f"Call 2026111{n} 0900 mic.mp4", f"Call 2026111{n} 0900 app.mp4", call=b"%d" % n
        )
        os.utime(mic, ns=(now - age, now - age))
        stems[age] = (mic, far)
    monkeypatch.setattr(time, "time", lambda: now / 10**9)
    monkeypatch.setattr(time, "time_ns", lambda: now)
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [(m, a) for m, a, _ in seen] == [stems[600 * 10**9], stems[week]]


def test_call_sweep_exits_2_on_a_folder_under_an_unknown_user(tmp_path: Path) -> None:
    folder = "~scribe-no-such-local-user/rec"

    result = cli.invoke(app, ["call-sweep", folder, "--to", str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert f"cannot list {folder}" in result.stderr


def test_a_publish_holds_the_recorder_originals_beside_the_receipt_instead_of_deleting_them(
    tmp_path: Path,
) -> None:
    rec = tmp_path / "rec"
    mic, far = recorded(rec)
    said = {MIC: mic.read_bytes(), APP: far.read_bytes()}
    out = tmp_path / "out"
    out.mkdir()

    publish(mic, far, out, run=ffprobe())

    kept = {path.relative_to(rec).as_posix(): path.read_bytes() for path in rec.rglob("*.mp4")}
    assert kept == {f"published/{name}": body for name, body in said.items()}
    assert listing(out) == sorted([MIC, APP, "Call 20261118 0958.json"])


def test_the_readme_says_a_publish_holds_the_originals_in_published() -> None:
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text("utf-8").split()
    )

    assert (
        "the sources are moved last into `published/` in the recorder folder, kept as they are "
        "and never deleted"
    ) in readme


def test_the_publish_docstrings_say_a_source_is_held_in_published_not_deleted() -> None:
    for doc in (publish.__doc__, scribe_cli.call_publish_command.__doc__):
        said = " ".join((doc or "").split())

        assert "published/" in said
        assert "source is deleted" not in said


def test_a_name_held_by_another_file_keeps_the_source_where_it_is(tmp_path: Path) -> None:
    rec = tmp_path / "rec"
    mic, far = recorded(rec)
    said = mic.read_bytes()
    (rec / "published").mkdir()
    (rec / "published" / MIC).write_bytes(b"another call")
    out = tmp_path / "out"
    out.mkdir()

    publish(mic, far, out, run=ffprobe())

    assert listing(rec) == sorted([MIC, RECEIPT, "published"])
    assert mic.read_bytes() == said
    assert listing(rec / "published") == sorted([MIC, APP])
    assert (rec / "published" / MIC).read_bytes() == b"another call"


def test_a_symlink_held_under_the_name_keeps_the_source_where_it_is(tmp_path: Path) -> None:
    rec = tmp_path / "rec"
    mic, far = recorded(rec)
    said = mic.read_bytes()
    (rec / "published").mkdir()
    (rec / "published" / MIC).symlink_to(Path("..") / MIC)
    out = tmp_path / "out"
    out.mkdir()

    publish(mic, far, out, run=ffprobe())

    assert {path.name: path.read_bytes() for path in rec.glob("*.mp4")} == {MIC: said}
    assert (rec / "published" / MIC).is_symlink()
    assert listing(rec / "published") == sorted([MIC, APP])


def test_a_published_folder_that_leads_back_to_the_recorder_folder_keeps_the_sources(
    tmp_path: Path,
) -> None:
    rec = tmp_path / "rec"
    mic, far = recorded(rec)
    said = {MIC: mic.read_bytes(), APP: far.read_bytes()}
    (rec / "published").symlink_to(".")
    out = tmp_path / "out"
    out.mkdir()

    publish(mic, far, out, run=ffprobe())

    assert {path.name: path.read_bytes() for path in rec.glob("*.mp4")} == said


def test_a_published_link_into_the_synced_folder_keeps_the_sources_where_they_are(
    tmp_path: Path,
) -> None:
    rec = tmp_path / "rec"
    mic, far = recorded(rec)
    said = {MIC: mic.read_bytes(), APP: far.read_bytes()}
    out = tmp_path / "out"
    (out / "held").mkdir(parents=True)
    (rec / "published").symlink_to(out / "held")

    publish(mic, far, out, run=ffprobe())

    assert {path.name: path.read_bytes() for path in rec.glob("*.mp4")} == said
    assert listing(out / "held") == []


def test_a_stem_that_is_a_relative_symlink_is_held_as_the_file_it_names(tmp_path: Path) -> None:
    rec = tmp_path / "rec"
    raw, far = recorded(rec, mic="recording.mp4")
    said = {MIC: raw.read_bytes(), APP: far.read_bytes()}
    mic = rec / MIC
    mic.symlink_to(raw.name)
    out = tmp_path / "out"
    out.mkdir()

    publish(mic, far, out, run=ffprobe())

    held = rec / "published"
    assert {path.name: path.read_bytes() for path in held.iterdir() if path.is_file()} == said
    assert not (held / MIC).is_symlink()
    assert listing(rec) == sorted([raw.name, RECEIPT, "published"])
    assert raw.read_bytes() == said[MIC]


def test_call_sweep_does_not_finish_again_a_call_neither_of_whose_transcripts_has_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec"
    recorded(rec)
    (tmp_path / "Calls").mkdir()
    out = (tmp_path / "Calls").resolve()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    transcribed: list[Path] = []

    def transcribe(audio_path: Path, diarize: bool = True) -> None:
        transcribed.append(audio_path)
        Transcript(
            source=Source(kind="audio", ref=audio_path.name),
            engine=Engine(name="xai-stt", params={"diarize": diarize}),
            duration=20.0,
            text="",
            words=[],
        ).dump(audio_path.with_suffix(".transcript.json"))

    monkeypatch.setattr(scribe_cli, "transcribe", transcribe)
    _steps(monkeypatch, "turns")

    first = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert "neither has words" in first.output
    assert transcribed == [out / MIC, out / APP]

    second = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert second.exit_code == 0, second.output
    assert transcribed == [out / MIC, out / APP]


def test_call_finish_says_in_its_help_and_the_readme_that_a_wordless_call_leaves_a_merged_md() -> (
    None
):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    doc = inspect.getdoc(scribe_cli.call_finish_command) or ""

    assert (
        "call whose two transcripts both have no words exits 2 at its merge, but `call-finish` "
        "first writes a one-line `.merged.md` saying so"
    ) in " ".join(readme.split())
    assert (
        'When neither transcript has words, "<mic stem>.merged.md" is written first, holding one '
        "line that says so, and merge then refuses with exit 2 as before"
    ) in " ".join(doc.split())
    assert (
        "Before it writes that line, `call-finish` removes an earlier recording's `.merged.json` "
        "and the `turns` files it wrote from it; an `.srt` or `.vtt` file, which a call with no "
        "words never renders, stays."
    ) in " ".join(readme.split())
    assert (
        "Before that line is written, an earlier recording's merged.json and the turns files "
        "call-finish wrote from it are removed."
    ) in " ".join(doc.split())


def test_call_finish_asks_turns_for_a_caption_only_when_it_is_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    absent = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert absent.exit_code == 0, absent.output
    mic.with_suffix(".merged.srt").mkdir()
    mic.with_suffix(".merged.vtt").write_text("ORIGINAL")

    present = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert present.exit_code == 0, present.output
    asked = [args["formats"] for name, args in calls if name == "turns"]
    assert asked == [["json", "md"], ["json", "md", "vtt"]]
    assert mic.with_suffix(".merged.srt").is_dir()


# Taken at import, before a test stands in for it.
_TURNS = scribe_cli.turns


def _real_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real turns, with its speaker passes off: they would call a model."""
    monkeypatch.setattr(
        scribe_cli, "turns", partial(_TURNS, llm_speakers=False, audio_speakers=False)
    )


@pytest.mark.parametrize("taken", ["mic-linked", "app-named"])
def test_call_finish_renders_no_caption_that_is_a_stem_or_a_link_to_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taken: Literal["mic-linked", "app-named"]
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    match taken:
        case "mic-linked":
            mic, far = recorded(tmp_path / "rec")
            mic.with_suffix(".merged.vtt").symlink_to(mic.name)
        case "app-named":
            mic, far = recorded(tmp_path / "rec", far=MIC.replace(".mp4", ".merged.srt"))
        case _:
            assert_never(taken)
    kept = {path: path.read_bytes() for path in (mic, far)}
    _transcribes(monkeypatch, {mic.name: "hello there", far.name: "good morning"})
    _real_turns(monkeypatch)

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert {path: path.read_bytes() for path in (mic, far)} == kept
    assert "hello there" in mic.with_suffix(".merged.md").read_text()


@pytest.mark.parametrize("caption", ["read-only", "linked-to-the-merge", "linked-to-the-md"])
def test_call_finish_renders_its_turns_past_a_caption_turns_would_refuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caption: Literal["read-only", "linked-to-the-merge", "linked-to-the-md"],
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    srt, md = mic.with_suffix(".merged.srt"), mic.with_suffix(".merged.md")
    md.write_text("ORIGINAL")
    match caption:
        case "read-only":
            srt.write_text("ORIGINAL")
            srt.chmod(0o444)
        case "linked-to-the-merge":
            srt.symlink_to(mic.with_suffix(".merged.json").name)
        case "linked-to-the-md":
            srt.symlink_to(md.name)
        case _:
            assert_never(caption)
    _transcribes(monkeypatch, {mic.name: "CORRECTED", far.name: "good morning"})
    _real_turns(monkeypatch)

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert "CORRECTED" in md.read_text()


def test_call_finish_renders_the_captions_past_a_speakers_sidecar_linked_to_its_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    md = mic.with_suffix(".merged.md")
    md.write_text("ORIGINAL")
    mic.with_suffix(".merged.speakers.json").symlink_to(md.name)
    captions = [mic.with_suffix(".merged.srt"), mic.with_suffix(".merged.vtt")]
    for caption in captions:
        caption.write_text("ORIGINAL")
    _transcribes(monkeypatch, {mic.name: "CORRECTED", far.name: "good morning"})
    _real_turns(monkeypatch)

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert ["CORRECTED" in caption.read_text() for caption in captions] == [True, True]


@pytest.mark.parametrize("sidecar", ["a-link-loop", "linked-to-the-srt"])
def test_call_finish_renders_the_captions_past_a_stale_speakers_sidecar_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sidecar: Literal["a-link-loop", "linked-to-the-srt"],
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    captions = [mic.with_suffix(".merged.srt"), mic.with_suffix(".merged.vtt")]
    for caption in captions:
        caption.write_text("ORIGINAL")
    speakers = mic.with_suffix(".merged.speakers.json")
    match sidecar:
        case "a-link-loop":
            speakers.symlink_to(speakers.name)
        case "linked-to-the-srt":
            speakers.symlink_to(captions[0].name)
        case _:
            assert_never(sidecar)
    _transcribes(monkeypatch, {mic.name: "CORRECTED", far.name: "good morning"})
    _real_turns(monkeypatch)

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert ["CORRECTED" in caption.read_text() for caption in captions] == [True, True]


def test_call_finish_says_in_its_help_and_the_readme_that_a_redo_renders_again_the_captions() -> (
    None
):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    doc = inspect.getdoc(scribe_cli.call_finish_command) or ""

    assert (
        'A redo renders again the ".merged.srt" and ".merged.vtt" files that already exist.'
    ) in " ".join(doc.split())
    assert (
        "A redo renders again the `.merged.srt` and `.merged.vtt` files that already exist."
    ) in " ".join(readme.split())
    assert (
        "A caption that is a symlink or has a second hard link is rendered only when the file it "
        "names already begins as a caption of its format. One that it cannot write, or that is a "
        "stem, a transcript or another file the call writes, is left as it is."
    ) in " ".join(doc.split())
    assert (
        "A caption that is a symlink or has a second hard link is rendered only when the file it "
        "names already begins as a caption of its format. One that it cannot write, or that is a "
        "recording, a transcript or another file the call writes, is left as it is."
    ) in " ".join(readme.split())


def test_call_finish_help_and_readme_say_only_a_published_wordless_call_stops_being_retried() -> (
    None
):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    doc = inspect.getdoc(scribe_cli.call_finish_command) or ""

    assert (
        "A published call whose two transcripts both have no words exits 2 at its merge, but "
        "`call-finish` first writes a one-line `.merged.md` saying so, which ends its retries; "
        "a wordless pair whose publish failed is still tried again at every sweep."
    ) in " ".join(readme.split())
    assert (
        "call-sweep reads that file as a published call finished, and still retries a wordless "
        "pair whose publish failed."
    ) in " ".join(doc.split())


def _transcribes(monkeypatch: pytest.MonkeyPatch, said: dict[str, str]) -> list[Path]:
    """Stand in for transcribe: each stem's transcript holds the words `said` gives its name."""
    transcribed: list[Path] = []

    def transcribe(audio_path: Path, diarize: bool = True) -> None:
        transcribed.append(audio_path)
        text = said.get(audio_path.name, "")
        Transcript(
            source=Source(
                kind="audio",
                ref=audio_path.name,
                sha256=hashlib.sha256(audio_path.read_bytes()).hexdigest(),
            ),
            engine=Engine(name="xai-stt", params={"diarize": diarize}),
            duration=20.0,
            text=text,
            words=[Word(text=word, start=1.0, end=1.5) for word in text.split()],
        ).dump(audio_path.with_suffix(".transcript.json"))

    monkeypatch.setattr(scribe_cli, "transcribe", transcribe)
    return transcribed


@pytest.mark.parametrize("taken", ["mic-linked", "app-named"])
def test_call_finish_writes_no_wordless_note_over_a_stem_at_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taken: str
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    rec = tmp_path / "rec"
    if taken == "mic-linked":
        mic, far = recorded(rec)
        os.link(mic, mic.with_suffix(".merged.md"))
    else:
        mic, far = recorded(rec, far=MIC.replace(".mp4", ".merged.md"))
    kept = {path: path.read_bytes() for path in (mic, far)}
    transcribed = _transcribes(monkeypatch, {})
    _steps(monkeypatch, "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert ("MIC" if taken == "mic-linked" else "APP") in result.output
    assert transcribed == []
    assert {path: path.read_bytes() for path in (mic, far)} == kept


def test_call_sweep_runs_turns_on_a_call_a_rerun_heard_words_in_after_its_wordless_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = publish(*recorded(rec), out, run=ffprobe())
    said: dict[str, str] = {}
    _transcribes(monkeypatch, said)
    _steps(monkeypatch, "turns")

    wordless = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert wordless.exit_code == 2, wordless.output
    assert mic.with_suffix(".merged.md").exists()

    said[MIC] = "hello"

    def turns_fails(input_path: Path) -> None:
        raise typer.Exit(2)

    monkeypatch.setattr(scribe_cli, "turns", turns_fails)

    heard = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert heard.exit_code == 2, heard.output
    calls = _steps(monkeypatch, "turns")

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert [(name, args["input_path"]) for name, args in calls] == [
        ("turns", mic.with_suffix(".merged.json"))
    ]


def test_call_sweep_finishes_again_a_wordless_call_whose_note_a_full_disk_cut_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec"
    recorded(rec)
    (tmp_path / "Calls").mkdir()
    out = (tmp_path / "Calls").resolve()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    transcribed = _transcribes(monkeypatch, {})
    _steps(monkeypatch, "turns")
    real_open = Path.open

    def opened(
        self: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> object:
        # The disk fills once the first sweep has written the app transcript: a file is still
        # created after it, and no byte goes in.
        filled = len(transcribed) == 2 and (out / APP).with_suffix(".transcript.json").exists()
        if filled and set(mode) & set("wax+"):
            real_open(self, "w").close()
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(self))
        return real_open(self, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", opened)

    first = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert "neither has words" in first.output
    assert transcribed == [out / MIC, out / APP]

    second = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert second.exit_code == 0, second.output
    assert transcribed == [out / MIC, out / APP] * 2
    assert (out / MIC).with_suffix(".merged.md").read_text(encoding="utf-8") == (
        "Neither side of this call has words, so there is nothing to merge.\n"
    )


def test_call_finish_refuses_a_merged_markdown_that_is_a_symlink_loop_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    # A link to itself loops.
    mic.with_suffix(".merged.md").symlink_to(MIC.replace(".mp4", ".merged.md"))
    transcribed = _transcribes(monkeypatch, {})
    calls = _steps(monkeypatch, "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, f"{result.exception!r} {result.output}"
    assert "is a symlink loop" in result.output
    assert transcribed == []
    assert calls == []


def test_call_sweep_finishes_again_a_wordless_call_whose_rerun_failed_after_its_mic_heard_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec"
    (tmp_path / "Calls").mkdir()
    out = (tmp_path / "Calls").resolve()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = publish(*recorded(rec), out, run=ffprobe())
    said: dict[str, str] = {}
    transcribed = _transcribes(monkeypatch, said)
    heard = scribe_cli.transcribe
    _steps(monkeypatch, "turns")

    wordless = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert wordless.exit_code == 2, wordless.output
    assert mic.with_suffix(".merged.md").exists()

    said[MIC] = "hello"

    def app_fails(audio_path: Path, diarize: bool = True) -> None:
        if audio_path == far:
            raise typer.Exit(1)
        heard(audio_path=audio_path, diarize=diarize)

    monkeypatch.setattr(scribe_cli, "transcribe", app_fails)

    failed = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert failed.exit_code == 1, failed.output
    monkeypatch.setattr(scribe_cli, "transcribe", heard)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert transcribed == [mic, far, mic, mic, far]


def test_call_sweep_does_not_transcribe_again_a_finished_call_whose_mic_is_dated_ahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    _steps(monkeypatch, "turns")
    # A wordless call and one with words: each is judged done by a different output.
    for index, words in enumerate(["", "hello"]):
        rec, out = tmp_path / f"rec{index}", tmp_path / f"Calls{index}"
        out.mkdir()
        mic, far = recorded(rec)
        # A recorder clock 2 h fast: publish keeps the stem's mtime, so every output is older.
        ahead = time.time_ns() + 2 * 3600 * 10**9
        os.utime(mic, ns=(ahead, ahead))
        # The previous pass's invokes closed the stderr the logger still writes to.
        with capture_logs():
            mic, far = publish(mic, far, out, run=ffprobe())
        # The steps run well after the publish, so no output can share the receipt's mtime.
        published = time.time_ns() - 60 * 10**9
        os.utime(rec / RECEIPT, ns=(published, published))
        transcribed = _transcribes(monkeypatch, {MIC: words})

        cli.invoke(app, ["call-finish", str(mic), str(far)])

        assert transcribed == [mic, far]

        swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

        assert swept.exit_code == 0, swept.output
        assert transcribed == [mic, far], words


def test_call_sweep_runs_turns_on_a_merge_newer_than_the_receipt_of_a_call_whose_mic_is_dated_ahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(rec)
    ahead = time.time_ns() + 2 * 3600 * 10**9
    os.utime(mic, ns=(ahead, ahead))
    mic, _far = publish(mic, far, out, run=ffprobe())
    published = time.time_ns() - 60 * 10**9
    os.utime(rec / RECEIPT, ns=(published, published))
    # An earlier call-finish merged after the publish, and its turns step failed.
    merged = mic.with_suffix(".merged.json")
    merged.write_text("{}")
    stamp = published + 10**9
    os.utime(merged, ns=(stamp, stamp))
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [(name, args["input_path"]) for name, args in calls] == [("turns", merged)]


def test_call_sweep_finishes_again_a_call_republished_after_its_outputs_whose_mic_is_dated_ahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(rec)
    ahead = time.time_ns() + 2 * 3600 * 10**9
    os.utime(mic, ns=(ahead, ahead))
    mic, far = publish(mic, far, out, run=ffprobe())
    published = time.time_ns() - 60 * 10**9
    os.utime(rec / RECEIPT, ns=(published, published))
    transcribed = _transcribes(monkeypatch, {MIC: "hello"})

    def turns(input_path: Path) -> None:
        input_path.with_suffix(".md").write_text("hello\n")

    monkeypatch.setattr(scribe_cli, "turns", turns)

    first = cli.invoke(app, ["call-finish", str(mic), str(far)])
    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert (first.exit_code, swept.exit_code) == (0, 0), first.output + swept.output
    assert transcribed == [mic, far]

    # The same recording lands in the recorder folder again, and its publish writes a new receipt.
    # It is moved back from published/: a copy would find its name held there and stay put.
    for name in (MIC, APP):
        (rec / "published" / name).rename(rec / name)
    # The previous pass's invokes closed the stderr the logger still writes to.
    with capture_logs():
        publish(rec / MIC, rec / APP, out, run=ffprobe())

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert transcribed == [mic, far, mic, far]


def test_call_sweep_finishes_again_a_republished_call_whose_mic_is_older_than_its_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(rec)
    # The recorder clock caught up: the mic is dated after the first receipt, before the outputs.
    at = time.time_ns() - 30 * 10**9
    os.utime(mic, ns=(at, at))
    mic, far = publish(mic, far, out, run=ffprobe())
    first = time.time_ns() - 60 * 10**9
    os.utime(rec / RECEIPT, ns=(first, first))
    transcribed = _transcribes(monkeypatch, {MIC: "hello"})

    def turns(input_path: Path) -> None:
        input_path.with_suffix(".md").write_text("hello\n")

    monkeypatch.setattr(scribe_cli, "turns", turns)

    done = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert done.exit_code == 0, done.output
    assert transcribed == [mic, far]

    merged = [mic.with_suffix(suffix) for suffix in (".merged.json", ".merged.md")]
    # Dated back so a coarse file clock cannot tie them with the receipt the next publish writes.
    written = time.time_ns() - 10 * 10**9
    for path in merged:
        os.utime(path, ns=(written, written))
    for name in (MIC, APP):
        (rec / "published" / name).rename(rec / name)
    # The previous pass's invokes closed the stderr the logger still writes to.
    with capture_logs():
        publish(rec / MIC, rec / APP, out, run=ffprobe())
    assert [path.stat().st_mtime_ns for path in merged] == [written, written]
    assert (rec / RECEIPT).stat().st_mtime_ns > written > mic.stat().st_mtime_ns > first

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert transcribed == [mic, far, mic, far]


def test_call_sweep_finishes_again_a_call_whose_published_mic_was_replaced_after_its_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(rec)
    before = time.time_ns() - 3600 * 10**9
    os.utime(mic, ns=(before, before))
    mic, _far = publish(mic, far, out, run=ffprobe())
    published = time.time_ns() - 60 * 10**9
    os.utime(rec / RECEIPT, ns=(published, published))
    stamp = published + 10**9
    for suffix in (".merged.json", ".merged.md"):
        output = mic.with_suffix(suffix)
        output.write_text("{}")
        os.utime(output, ns=(stamp, stamp))
    # New bytes over the published mic: its md5 is no longer the receipt's.
    mic.write_bytes(b"corrected recording")
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [name for name, _ in calls] == ["transcribe", "transcribe", "merge", "turns"]

    # The rerun's steps write both outputs again after the corrected mic, so it is finished now.
    for suffix in (".merged.json", ".merged.md"):
        mic.with_suffix(suffix).write_text("{}")

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert len(calls) == 4


def test_the_readme_and_sweep_help_count_a_merged_output_done_by_the_md5_rule() -> None:
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text("utf-8").split()
    )
    doc = " ".join((inspect.getdoc(scribe_cli.call_sweep_command) or "").split())

    # An output newer than the receipt is not done when the mic was replaced after it.
    for stale in (
        "`.merged.json` is newer than its receipt",
        "`.merged.md` newer than the receipt",
    ):
        assert stale not in readme
    for stale in ("merged.json newer than the receipt", 'merged.md" newer than the'):
        assert stale not in doc
    assert (
        "`call-finish` skips a call whose `.merged.json` counts as done by that rule (with no "
        "receipt, when it is newer than its mic file), so when the mic file it leaves has such "
        "a `.merged.json` and no `.merged.md` that counts as done, the sweep runs `turns`"
    ) in readme
    assert (
        "an output counts as done when it is newer than the receipt and, when the mic stem is "
        "newer than the output, the mic stem is still the one the merged.json was built from "
        "(its sha256 is the one in that file's mic track, the merged.turns.json beside a "
        "merged.md names no other mic sha256, and the output is the markdown of a "
        "merged.turns.json that names this sha256 or is not older than the merged.json; or, when "
        "that file has none, its md5 is the receipt's)"
    ) in doc
    rule = " ".join((inspect.getdoc(call_sweep.finished) or "").split())
    assert (
        "a markdown whose `.merged.turns.json` was built from other mic bytes was not rendered "
        "from it and does not count, one that is the markdown of a `.merged.turns.json` built "
        "from the mic counts whatever its mtime, and no other output older than that "
        "`.merged.json` counts."
    ) in rule
    assert "it must still be the one the `.merged.json` was built from" in readme
    assert "the mic file is still the one the `.merged.json` was built from" in readme
    finish = " ".join((inspect.getdoc(scribe_cli.call_finish_command) or "").split())
    assert "it must still be the one the file was built from" in finish


def test_the_readme_and_sweep_help_finish_a_call_whose_merged_json_is_not_done() -> None:
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text("utf-8").split()
    )
    doc = " ".join((inspect.getdoc(scribe_cli.call_sweep_command) or "").split())

    assert (
        "A published mic file with a `.merged.json` that does not count as done has no "
        "`.merged.md` that counts as done, whatever the `.merged.md` says"
    ) in readme
    assert 'has no done "<mic stem>.merged.md", or has a merged.json that is not done' in doc


def _merged_then_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: dict[str, str]
) -> tuple[Path, Path, Path, list[Path]]:
    """Finish a call whose mic says ORIGINAL, outputs after its receipt, then replace its mic.

    Merge runs as it is, and turns writes the merged words to each file the real one writes.
    """
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(rec)
    before = time.time_ns() - 3600 * 10**9
    os.utime(mic, ns=(before, before))
    mic, far = publish(mic, far, out, run=ffprobe())
    published = time.time_ns() - 60 * 10**9
    os.utime(rec / RECEIPT, ns=(published, published))
    said[MIC] = "ORIGINAL"
    transcribed = _transcribes(monkeypatch, said)

    def turns(input_path: Path) -> None:
        words = " ".join(word.text for word in Transcript.load(input_path).words)
        for suffix in (".turns.json", ".md", ".speakers.json"):
            input_path.with_name(f"{input_path.stem}{suffix}").write_text(words)

    monkeypatch.setattr(scribe_cli, "turns", turns)

    first = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert first.exit_code == 0, first.output
    stamp = published + 10**9
    for suffix in (".merged.json", ".merged.turns.json", ".merged.md", ".merged.speakers.json"):
        os.utime(mic.with_suffix(suffix), ns=(stamp, stamp))
    mic.write_bytes(b"corrected recording")
    return rec, out, mic, transcribed


def test_call_finish_removes_no_stem_at_the_path_of_an_earlier_turns_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec", far=MIC.replace(".mp4", ".merged.turns.json"))
    kept = far.read_bytes()
    transcribed = _transcribes(monkeypatch, {})
    _steps(monkeypatch, "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert "APP" in result.output
    assert transcribed == []
    assert far.is_file()
    assert far.read_bytes() == kept


@pytest.mark.parametrize("merged_before", [False, True])
def test_call_finish_keeps_the_captions_it_never_writes_beside_a_wordless_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, merged_before: bool
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    if merged_before:
        merged = mic.with_suffix(".merged.json")
        merged.write_text("{}")
        os.utime(merged, ns=(MIC_MTIME_NS - 10**9, MIC_MTIME_NS - 10**9))
    # Hand-written: call-finish runs turns with its default formats, which are neither.
    captions = sorted(mic.with_suffix(f".merged{end}").name for end in (".srt", ".vtt"))
    for name in captions:
        (mic.parent / name).write_text("[Door closes]")
    _transcribes(monkeypatch, {})
    _steps(monkeypatch, "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 2, result.output
    assert "neither has words" in result.output
    assert _holding(mic.parent, b"[Door closes]") == captions
    assert not mic.with_suffix(".merged.json").exists()


def _holding(folder: Path, words: bytes) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if words in path.read_bytes())


def test_call_sweep_leaves_no_earlier_words_beside_the_note_of_a_mic_replaced_with_silence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said.clear()

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert len(transcribed) == 4
    assert _holding(out, b"ORIGINAL") == []
    assert _holding(out, b"Neither side") == [mic.with_suffix(".merged.md").name]

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert len(transcribed) == 4


def test_call_sweep_renders_the_words_of_a_replaced_mic_once_with_the_real_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert mic.with_suffix(".merged.md").read_text() == "CORRECTED"
    assert _holding(out, b"ORIGINAL") == []

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert len(transcribed) == 4


def test_call_sweep_redoes_a_replaced_mic_whose_old_merge_was_rendered_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    # The old `.merged.json` stays; its turns are rendered again after the mic was replaced.
    later = mic.stat().st_mtime_ns + 10**9
    rendered = mic.with_suffix(".merged.md")
    rendered.write_text("ORIGINAL")
    os.utime(rendered, ns=(later, later))

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert rendered.read_text() == "CORRECTED"
    assert _holding(out, b"ORIGINAL") == []

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert len(transcribed) == 4


def test_call_sweep_leaves_a_redone_mic_whose_mtime_moved_ahead_of_its_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert len(transcribed) == 4
    # The corrected mic's bytes stay; only its mtime moves ahead of the outputs built from them.
    ahead = mic.with_suffix(".merged.json").stat().st_mtime_ns + 5 * 10**9
    os.utime(mic, ns=(ahead, ahead))

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert len(transcribed) == 4


def test_call_sweep_redoes_a_redone_mic_whose_published_bytes_were_put_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert len(transcribed) == 4
    # The receipt's bytes come back over the corrected mic the outputs were built from.
    mic.write_bytes(b"mic side " * 1000)
    ahead = mic.with_suffix(".merged.json").stat().st_mtime_ns + 5 * 10**9
    os.utime(mic, ns=(ahead, ahead))

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert len(transcribed) == 6


def test_call_sweep_renders_the_redone_merge_of_a_replaced_mic_whose_turns_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    renders = scribe_cli.turns
    rendered = mic.with_suffix(".merged.md")

    def fails(input_path: Path) -> None:
        raise typer.Exit(1)

    monkeypatch.setattr(scribe_cli, "turns", fails)

    cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert len(transcribed) == 4
    # The merge was built from the corrected mic; the markdown is still the old merge's.
    assert rendered.read_text() == "ORIGINAL"
    monkeypatch.setattr(scribe_cli, "turns", renders)

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert rendered.read_text() == "CORRECTED"
    assert len(transcribed) == 4


@pytest.mark.parametrize("writer", [False, True])
def test_call_sweep_waits_on_no_fifo_at_the_merged_json_of_a_replaced_mic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: bool
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, _ = _merged_then_replaced(tmp_path, monkeypatch, said)
    merged = mic.with_suffix(".merged.json")
    merged.unlink()
    os.mkfifo(merged)
    held: list[int] = []
    if writer:
        # With a writer the open does not wait, and a read waits for its words.
        reader = os.open(merged, os.O_RDONLY | os.O_NONBLOCK)
        held.append(os.open(merged, os.O_WRONLY | os.O_NONBLOCK))
        os.close(reader)
    results: list[tuple[int, str]] = []

    def sweep() -> None:
        result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
        results.append((result.exit_code, result.output))

    worker = threading.Thread(target=sweep, daemon=True)
    worker.start()
    worker.join(timeout=60)
    stuck = worker.is_alive()
    for descriptor in held:
        os.close(descriptor)
    end_fifo_reads(merged, worker)

    assert not stuck, "call-sweep waited on a FIFO at a merged.json"
    assert results[0][0] == 0, results[0][1]


def test_finished_reads_no_receipt_when_the_merge_says_what_a_newer_mic_was_built_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, _ = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    assert swept.exit_code == 0, swept.output
    receipt, merged = rec / RECEIPT, mic.with_suffix(".merged.json")
    kept = receipt.stat().st_mtime_ns
    receipt.write_text("not json")
    os.utime(receipt, ns=(kept, kept))
    ahead = merged.stat().st_mtime_ns + 5 * 10**9
    os.utime(mic, ns=(ahead, ahead))
    doc = " ".join((inspect.getdoc(call_sweep.finished) or "").split())

    assert call_sweep.finished(merged, mic, receipt)
    assert "An unreadable receipt or mic is not finished" not in doc
    assert (
        "An output whose mic cannot be read is not finished, and neither is one whose receipt "
        "cannot be read when the receipt's md5 decides."
    ) in doc


def test_call_sweep_renders_again_a_redone_mic_whose_old_merge_was_rendered_after_the_redo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    merged, rendered = mic.with_suffix(".merged.json"), mic.with_suffix(".merged.md")
    old = merged.read_bytes()
    _real_turns(monkeypatch)
    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    assert swept.exit_code == 0, swept.output
    # A render of the old merge, started before the redo, writes its outputs after it.
    redone, stamp = merged.read_bytes(), merged.stat().st_mtime_ns
    merged.write_bytes(old)
    late = cli.invoke(app, ["turns", str(merged), "--no-llm-speakers", "--no-audio-speakers"])
    assert late.exit_code == 0, late.output
    merged.write_bytes(redone)
    os.utime(merged, ns=(stamp, stamp))
    assert "ORIGINAL" in rendered.read_text()
    ahead = rendered.stat().st_mtime_ns + 5 * 10**9
    os.utime(mic, ns=(ahead, ahead))

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert "CORRECTED" in rendered.read_text()
    assert len(transcribed) == 4


@pytest.mark.parametrize("old_mic", ["another", "same"])
def test_call_sweep_runs_voices_apply_on_a_new_merge_after_a_late_failed_pass_of_the_old_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old_mic: Literal["another", "same"]
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, _ = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    merged = mic.with_suffix(".merged.json")
    old = merged.read_bytes()
    applied = _steps(monkeypatch, "voices_apply")

    def refuses(input_path: Path) -> None:
        raise typer.Exit(2)

    def fails_a_chunk(input_path: Path) -> None:
        flags = ["--no-llm-speakers", "--no-audio-speakers"]
        rendered = CliRunner().invoke(app, ["turns", str(input_path), *flags])
        assert rendered.exit_code == 0, rendered.output
        input_path.with_suffix(".speakers.json").write_text('{"chunks_failed": [1]}')

    def applied_after_a_sweep() -> int:
        swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
        assert swept.exit_code == 0, swept.output
        return len(applied)

    monkeypatch.setattr(scribe_cli, "turns", refuses)
    assert applied_after_a_sweep() == 0
    # A render of the old merge, started before the new merge, writes its outputs after it.
    new, stamp = merged.read_bytes(), merged.stat().st_mtime_ns
    merged.write_bytes(old if old_mic == "another" else new.replace(b"CORRECTED", b"ORIGINAL"))
    fails_a_chunk(merged)
    merged.write_bytes(new)
    os.utime(merged, ns=(stamp, stamp))
    monkeypatch.setattr(scribe_cli, "turns", fails_a_chunk)

    assert applied_after_a_sweep() == 1
    assert "CORRECTED" in mic.with_suffix(".merged.md").read_text()
    # The list is now of a pass over the new merge, and the next one is the same.
    assert applied_after_a_sweep() == 1


def test_call_sweep_runs_voices_apply_after_a_late_markdown_only_failed_pass_of_an_old_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, _ = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    (tmp_path / "library").mkdir()
    monkeypatch.setenv("SCRIBE_VOICES_DIR", str(tmp_path / "library"))
    merged = mic.with_suffix(".merged.json")
    old = merged.read_bytes()
    applied = _steps(monkeypatch, "voices_apply")

    def render(input_path: Path, failed: str, *formats: str) -> None:
        flags = ["--no-llm-speakers", "--no-audio-speakers", *formats]
        rendered = CliRunner().invoke(app, ["turns", str(input_path), *flags])
        assert rendered.exit_code == 0, rendered.output
        input_path.with_suffix(".speakers.json").write_text(f'{{"chunks_failed": {failed}}}')

    def passes(input_path: Path) -> None:
        render(input_path, "[]")

    def fails_a_chunk(input_path: Path) -> None:
        render(input_path, "[1]")

    def applied_after_a_sweep() -> int:
        swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
        assert swept.exit_code == 0, swept.output
        return len(applied)

    monkeypatch.setattr(scribe_cli, "turns", passes)
    assert applied_after_a_sweep() == 1
    # A render of the old merge that writes no turns JSON ends after the new merge's pass.
    new, stamp = merged.read_bytes(), merged.stat().st_mtime_ns
    merged.write_bytes(old)
    render(merged, "[1]", "--format", "md")
    merged.write_bytes(new)
    os.utime(merged, ns=(stamp, stamp))
    monkeypatch.setattr(scribe_cli, "turns", fails_a_chunk)

    assert applied_after_a_sweep() == 2
    assert "CORRECTED" in mic.with_suffix(".merged.md").read_text()
    # The list is now of a pass over the new merge, and the next one is the same.
    assert applied_after_a_sweep() == 2


@pytest.mark.parametrize("after", ["merge-dated-ahead", "turns-json-renamed", "markdown-unwritten"])
def test_call_sweep_judges_the_markdown_of_a_redone_mic_by_the_turns_json_written_with_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    after: Literal["merge-dated-ahead", "turns-json-renamed", "markdown-unwritten"],
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    merged, rendered = mic.with_suffix(".merged.json"), mic.with_suffix(".merged.md")
    _real_turns(monkeypatch)
    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    assert swept.exit_code == 0, swept.output
    hour, now = 3600 * 10**9, time.time_ns()
    match after:
        case "merge-dated-ahead":
            # The redo merged while this machine's clock ran an hour ahead, set back since.
            os.utime(merged, ns=(now + hour, now + hour))
            rendered.unlink()
        case "turns-json-renamed":
            # A rename writes the markdown, then the turns JSON.
            rendered.write_text(rendered.read_text().replace("Me", "Ann"))
            record = mic.with_suffix(".merged.turns.json")
            os.utime(record, ns=(now + 10**9, now + 10**9))
        case "markdown-unwritten":
            # The redo wrote its turns JSON, then failed to replace the old merge's markdown.
            rendered.write_text("ORIGINAL")
            old = merged.stat().st_mtime_ns - 10**9
            os.utime(rendered, ns=(old, old))
    os.utime(mic, ns=(now + 2 * hour, now + 2 * hour))

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert "CORRECTED" in rendered.read_text()
    assert ("Ann" in rendered.read_text()) == (after == "turns-json-renamed")
    assert call_sweep.find(rec, now_ns=time.time_ns(), recording=False) == []
    assert len(transcribed) == 4


def test_call_sweep_keeps_a_named_markdown_that_renders_its_turns_json_older_than_the_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    merged, rendered = mic.with_suffix(".merged.json"), mic.with_suffix(".merged.md")
    record = mic.with_suffix(".merged.turns.json")
    _real_turns(monkeypatch)
    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    assert swept.exit_code == 0, swept.output
    hour, now = 3600 * 10**9, time.time_ns()
    # The redo merged while this machine's clock ran an hour ahead, set back since.
    os.utime(merged, ns=(now + hour, now + hour))
    turns = Transcript.load(record)
    named = turns.model_copy(
        update={"turns": [turn.model_copy(update={"speaker": "Ann"}) for turn in turns.turns]}
    )
    # As voices apply names a speaker: the markdown first, then the turns JSON.
    rendered.write_text(to_markdown(named))
    os.utime(rendered, ns=(now, now))
    record.write_text(named.model_dump_json(indent=2) + "\n")
    os.utime(record, ns=(now + 10**9, now + 10**9))
    os.utime(mic, ns=(now + 2 * hour, now + 2 * hour))

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert "**Ann**" in rendered.read_text()
    assert "CORRECTED" in rendered.read_text()
    assert call_sweep.find(rec, now_ns=time.time_ns(), recording=False) == []
    assert len(transcribed) == 4


def test_call_sweep_renders_again_a_markdown_of_another_merge_beside_an_older_turns_json_of_this(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    merged, rendered = mic.with_suffix(".merged.json"), mic.with_suffix(".merged.md")
    record = mic.with_suffix(".merged.turns.json")
    plain = ["turns", str(merged), "--no-llm-speakers", "--no-audio-speakers"]
    # The original merge rendered by the real turns: a turns JSON naming the original bytes.
    assert cli.invoke(app, plain).exit_code == 0
    said[MIC] = "CORRECTED"

    def fails(input_path: Path) -> None:
        raise typer.Exit(1)

    monkeypatch.setattr(scribe_cli, "turns", fails)
    cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    # The corrected merge rendered to the markdown alone.
    assert cli.invoke(app, [*plain, "--format", "md"]).exit_code == 0
    assert "CORRECTED" in rendered.read_text()
    mic.write_bytes(b"mic side " * 1000)
    said[MIC] = "ORIGINAL"
    cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    assert len(transcribed) == 6
    now = time.time_ns()
    for step, path in enumerate((record, rendered, merged, mic)):
        os.utime(path, ns=(now + step * 10**9, now + step * 10**9))
    _real_turns(monkeypatch)

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert "ORIGINAL" in rendered.read_text()
    assert len(transcribed) == 6


def test_call_sweep_renders_again_a_markdown_of_the_old_merge_written_after_the_redo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    merged, rendered = mic.with_suffix(".merged.json"), mic.with_suffix(".merged.md")
    record = mic.with_suffix(".merged.turns.json")
    plain = ["turns", str(merged), "--no-llm-speakers", "--no-audio-speakers"]
    assert cli.invoke(app, plain).exit_code == 0
    stale = rendered.read_bytes()
    assert b"ORIGINAL" in stale
    said[MIC] = "CORRECTED"
    _real_turns(monkeypatch)
    redone = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    assert redone.exit_code == 0, redone.output
    assert "CORRECTED" in rendered.read_text()
    assert len(transcribed) == 4
    # A render of the old merge that started before the redo writes its markdown last.
    rendered.write_bytes(stale)
    now = time.time_ns()
    for step, path in enumerate((mic, merged, record, rendered)):
        os.utime(path, ns=(now + step * 10**9, now + step * 10**9))

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert "CORRECTED" in rendered.read_text()
    assert "ORIGINAL" not in rendered.read_text()
    assert len(transcribed) == 4


def _merge_stamp(merged: bytes) -> str:
    return f"<!-- scribe merge sha256:{hashlib.sha256(merged).hexdigest()} -->\n"


def test_turns_stamps_only_a_merged_calls_markdown_with_the_bytes_it_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    _, _, mic, _ = _merged_then_replaced(tmp_path, monkeypatch, said)
    merged = mic.with_suffix(".merged.json")
    read = merged.read_bytes()
    speak = scribe_cli.word_speakers

    def replaced_meanwhile(*args: object, **kwargs: object) -> object:
        # Another run writes the merge again after this one has read it.
        merged.write_bytes(read + b"\n")
        return speak(*args, **kwargs)  # pyright: ignore[reportArgumentType]  # forwards as is

    monkeypatch.setattr(scribe_cli, "word_speakers", replaced_meanwhile)
    monkeypatch.setattr(scribe_cli, "turns", _TURNS)
    plain = ["--no-llm-speakers", "--no-audio-speakers"]

    result = cli.invoke(app, ["turns", str(merged), *plain])

    assert result.exit_code == 0, result.output
    built = Transcript.load(mic.with_suffix(".merged.turns.json"))
    markdown = mic.with_suffix(".merged.md").read_text(encoding="utf-8")
    assert markdown == _merge_stamp(read) + to_markdown(built)

    printed = cli.invoke(app, ["turns", str(merged), "--stdout", *plain])

    assert printed.exit_code == 0, printed.output
    assert "<!--" not in printed.stdout

    # A merge under another name, and a transcript with no tracks, are not a call's merge.
    renamed = tmp_path / "talk.json"
    renamed.write_bytes(read)
    single = tmp_path / "talk.merged.json"
    loaded = Transcript.load(merged)
    words = [word.model_copy(update={"track": None}) for word in loaded.words]
    loaded.model_copy(update={"tracks": None, "words": words}).dump(single)
    for source in (renamed, single):
        other = cli.invoke(app, ["turns", str(source), *plain])

        assert other.exit_code == 0, other.output
        shown = Transcript.load(source.with_suffix(".turns.json"))
        assert source.with_suffix(".md").read_text(encoding="utf-8") == to_markdown(shown)


def test_call_sweep_keeps_a_markdown_stamped_with_the_merge_that_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    _real_turns(monkeypatch)
    sweep = ["call-sweep", str(rec), "--to", str(out)]
    redone = cli.invoke(app, sweep)
    assert redone.exit_code == 0, redone.output
    merged, rendered = mic.with_suffix(".merged.json"), mic.with_suffix(".merged.md")
    stamp = _merge_stamp(merged.read_bytes())
    assert rendered.read_text().startswith(stamp)

    # Clocks that date the mic and its merge after their own render change nothing.
    later = rendered.stat().st_mtime_ns + 10**9
    for path in (mic, merged):
        os.utime(path, ns=(later, later))
    before = rendered.stat().st_mtime_ns
    skewed = cli.invoke(app, sweep)

    assert skewed.exit_code == 0, skewed.output
    assert rendered.stat().st_mtime_ns == before

    # A hand edit that keeps the line is kept.
    edited = rendered.read_text() + "a note by hand\n"
    rendered.write_text(edited)
    os.utime(rendered, ns=(later + 10**9, later + 10**9))
    kept = cli.invoke(app, sweep)

    assert kept.exit_code == 0, kept.output
    assert rendered.read_text() == edited

    # With no merge to compare, the line says nothing.
    held = merged.read_bytes()
    merged.unlink()
    unmerged = cli.invoke(app, sweep)

    assert unmerged.exit_code == 0, unmerged.output
    assert rendered.read_text() == edited

    # The line of another merge counts wherever it is, whatever ends it.
    merged.write_bytes(held)
    os.utime(merged, ns=(later, later))
    old = f"# Notes\r\n<!-- scribe merge sha256:{'0' * 64} -->\r\nORIGINAL\r\n"
    rendered.write_bytes(old.encode())
    os.utime(rendered, ns=(later + 10**9, later + 10**9))
    stale = cli.invoke(app, sweep)

    assert stale.exit_code == 0, stale.output
    assert rendered.read_text().startswith(stamp)
    assert "CORRECTED" in rendered.read_text()
    assert len(transcribed) == 4


def test_the_readme_says_call_sweep_renders_again_a_markdown_of_another_merge() -> None:
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8").split()
    )

    assert (
        "The `.merged.md` that `turns` renders from a call's `.merged.json` opens with a "
        "`<!-- scribe merge sha256:... -->` line that names the sha256 of that file. A "
        "`.merged.md` whose line names a file other than the `.merged.json` there now does not "
        "count as done, whatever its modification time, so a render of an earlier merge that "
        "lands late is rendered again. A hand edit that keeps the line of the current merge "
        "counts as it did before. The `voices apply`, `voices name` and `voices forget` "
        "commands keep that line in a markdown they rewrite. A `.merged.md` without the line, "
        "such as an older one or one whose line was removed by hand, counts by the rules above."
    ) in readme


def test_the_readme_says_a_list_beside_a_markdown_of_another_merge_is_not_of_this_one() -> None:
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8").split()
    )

    assert (
        "A list beside a `.merged.md` whose merge line names another file is of that earlier "
        "merge, not one the speaker pass had listed on this `.merged.json`."
    ) in readme


def test_call_sweep_renders_again_the_captions_an_earlier_turns_wrote_for_a_replaced_mic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    # Captions a `turns --format srt --format vtt` run wrote from the old merge.
    captions = [mic.with_suffix(".merged.srt"), mic.with_suffix(".merged.vtt")]
    for caption in captions:
        caption.write_text("ORIGINAL")
    suffixes = {"json": ".turns.json", "md": ".md", "srt": ".srt", "vtt": ".vtt"}

    def turns(input_path: Path, formats: Sequence[str] = ("json", "md")) -> None:
        words = " ".join(word.text for word in Transcript.load(input_path).words)
        # The real turns also rewrites, or removes, the speakers sidecar it wrote before.
        for suffix in (*(suffixes[str(written)] for written in formats), ".speakers.json"):
            input_path.with_name(f"{input_path.stem}{suffix}").write_text(words)

    monkeypatch.setattr(scribe_cli, "turns", turns)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert [caption.read_text() for caption in captions] == ["CORRECTED", "CORRECTED"]
    assert _holding(out, b"ORIGINAL") == []
    assert len(transcribed) == 4


def test_call_sweep_renders_the_captions_of_a_redone_merge_whose_turns_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    # Captions a `turns --format srt --format vtt` run wrote from the old merge.
    captions = [mic.with_suffix(".merged.srt"), mic.with_suffix(".merged.vtt")]
    for caption in captions:
        caption.write_text("ORIGINAL")
    suffixes = {"json": ".turns.json", "md": ".md", "srt": ".srt", "vtt": ".vtt"}

    def fails(input_path: Path, formats: Sequence[str] = ("json", "md")) -> None:
        raise typer.Exit(1)

    def turns(input_path: Path, formats: Sequence[str] = ("json", "md")) -> None:
        words = " ".join(word.text for word in Transcript.load(input_path).words)
        for suffix in (*(suffixes[str(written)] for written in formats), ".speakers.json"):
            input_path.with_name(f"{input_path.stem}{suffix}").write_text(words)

    monkeypatch.setattr(scribe_cli, "turns", fails)

    cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    # The merge was built from the corrected mic; its turns step failed, so the captions stay.
    assert len(transcribed) == 4
    assert [caption.read_text() for caption in captions] == ["ORIGINAL", "ORIGINAL"]
    monkeypatch.setattr(scribe_cli, "turns", turns)

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert [caption.read_text() for caption in captions] == ["CORRECTED", "CORRECTED"]
    assert len(transcribed) == 4
    readme = " ".join((Path(__file__).parent.parent / "README.md").read_text().split())
    assert (
        "A sweep that runs `turns` on a merge `call-finish` left undone renders those captions"
        " again the same way." in readme
    )
    sweep = " ".join((scribe_cli.call_sweep_command.__doc__ or "").split())
    assert (
        "turns runs on that merged.json, and renders again the srt and vtt captions that are"
        " beside it" in sweep
    )


def test_call_sweep_writes_the_captions_a_failed_write_left_uncorrected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_turns = scribe_cli.turns
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    captions = [mic.with_suffix(".merged.srt"), mic.with_suffix(".merged.vtt")]
    for caption in captions:
        caption.write_text("ORIGINAL")
    failures = [OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))]

    def full_disk_once(built: Transcript) -> str:
        if failures:
            raise failures.pop()
        return to_srt(built)

    monkeypatch.setattr(scribe_cli, "turns", real_turns)
    monkeypatch.setattr(scribe_cli, "to_srt", full_disk_once)

    first = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert failures == [], first.output
    assert "No space left on device" in first.output
    paid = len(transcribed)

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert ["CORRECTED" in caption.read_text() for caption in captions] == [True, True]
    assert len(transcribed) == paid


def test_call_sweep_writes_the_outputs_a_failed_write_left_beside_a_markdown_of_the_old_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_turns = scribe_cli.turns
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    markdown = mic.with_suffix(".merged.md")
    caption = mic.with_suffix(".merged.srt")
    # What voices apply leaves: the old words under the line of the merge they render.
    markdown.write_text(_merge_stamp(mic.with_suffix(".merged.json").read_bytes()) + "ORIGINAL")
    caption.write_text("ORIGINAL")
    later = mic.stat().st_mtime_ns + 10**9
    os.utime(markdown, ns=(later, later))
    failures = [OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))]

    def full_disk_once(built: Transcript) -> str:
        if failures:
            raise failures.pop()
        return to_srt(built)

    monkeypatch.setattr(scribe_cli, "turns", real_turns)
    monkeypatch.setattr(scribe_cli, "to_srt", full_disk_once)

    first = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert failures == [], first.output
    assert "No space left on device" in first.output
    paid = len(transcribed)

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert ["CORRECTED" in output.read_text() for output in (markdown, caption)] == [True, True]
    assert len(transcribed) == paid


def test_call_sweep_writes_the_vtt_a_failed_write_left_uncorrected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_turns = scribe_cli.turns
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    caption = mic.with_suffix(".merged.vtt")
    caption.write_text("ORIGINAL")
    failures = [OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))]

    def full_disk_once(built: Transcript) -> str:
        if failures:
            raise failures.pop()
        return to_vtt(built)

    monkeypatch.setattr(scribe_cli, "turns", real_turns)
    monkeypatch.setattr(scribe_cli, "to_vtt", full_disk_once)

    first = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert failures == [], first.output
    paid = len(transcribed)

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert "CORRECTED" in caption.read_text()
    assert len(transcribed) == paid
    readme = " ".join((Path(__file__).parent.parent / "README.md").read_text().split())
    assert (
        "`turns` writes its markdown after the captions, so a caption it fails to write leaves"
        " the call undone and the next sweep renders it again." in readme
    )


@pytest.mark.parametrize("link", ["to-the-held-mic", "to-the-receipt", "to-the-sidecar", "hard"])
def test_call_sweep_renders_no_caption_that_links_to_a_held_recording_or_a_publish_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    link: Literal["to-the-held-mic", "to-the-receipt", "to-the-sidecar", "hard"],
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, _ = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    held, receipt = rec / "published" / MIC, rec / RECEIPT
    published = out / RECEIPT.replace(".published", "")
    caption = mic.with_suffix(".merged.srt")
    match link:
        case "to-the-held-mic":
            caption.symlink_to(held)
        case "to-the-receipt":
            caption.symlink_to(receipt)
        case "to-the-sidecar":
            caption.symlink_to(published)
        case "hard":
            os.link(held, caption)

            # A new file that cannot take the caption's owner or group: it is written in place.
            def other_group(*_args: object) -> bool:
                return False

            monkeypatch.setattr(scribe_cli, "_same_access", other_group)
        case _:
            assert_never(link)
    _real_turns(monkeypatch)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    # The sweep publishes the replaced mic again, which rewrites the sidecar itself.
    named = (held, receipt, published)
    assert [path.name for path in named if b"CORRECTED" in path.read_bytes()] == []
    assert "CORRECTED" in mic.with_suffix(".merged.md").read_text()


def test_call_sweep_renders_again_a_caption_that_is_a_link_or_has_a_second_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, _ = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    kept = tmp_path / "subtitles"
    kept.mkdir()
    srt, vtt = mic.with_suffix(".merged.srt"), mic.with_suffix(".merged.vtt")
    # Captions an earlier turns run wrote: one through a link, one since given a second name.
    (kept / "call.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nSpeaker 1: ORIGINAL\n\n")
    srt.symlink_to(kept / "call.srt")
    vtt.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nSpeaker 1: ORIGINAL\n\n")
    os.link(vtt, kept / "call.vtt")
    _real_turns(monkeypatch)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert ["CORRECTED" in caption.read_text() for caption in (srt, vtt)] == [True, True]
    assert srt.is_symlink()


def test_call_sweep_redoes_a_mic_replaced_again_while_call_finish_transcribes_the_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, transcribed = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    transcribe = scribe_cli.transcribe

    def replaced_after_the_app(audio_path: Path, diarize: bool = True) -> None:
        transcribe(audio_path=audio_path, diarize=diarize)
        if len(transcribed) == 4:
            mic.write_bytes(b"corrected again")
            said[MIC] = "AGAIN"

    monkeypatch.setattr(scribe_cli, "transcribe", replaced_after_the_app)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert len(transcribed) == 4

    again = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert again.exit_code == 0, again.output
    assert len(transcribed) == 6
    assert mic.with_suffix(".merged.md").read_text() == "AGAIN"


def test_call_finish_merges_nothing_when_the_mic_is_gone_after_the_app_transcribe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    transcribed = _transcribes(monkeypatch, {MIC: "ONE", far.name: "TWO"})
    transcribe = scribe_cli.transcribe

    def removed_after_the_app(audio_path: Path, diarize: bool = True) -> None:
        transcribe(audio_path=audio_path, diarize=diarize)
        if audio_path == far:
            mic.unlink()

    monkeypatch.setattr(scribe_cli, "transcribe", removed_after_the_app)
    steps = _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 1, result.output
    assert f"scribe: {mic} changed while it was transcribed; nothing merged" in result.output
    assert len(transcribed) == 2
    assert steps == []
    assert not mic.with_suffix(".merged.json").exists()


def test_call_finish_merges_nothing_when_the_mic_changes_during_its_own_transcribe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    transcribed = _transcribes(monkeypatch, {MIC: "ONE", far.name: "TWO"})
    transcribe = scribe_cli.transcribe

    def replaced_by_the_mic_transcribe(audio_path: Path, diarize: bool = True) -> None:
        transcribe(audio_path=audio_path, diarize=diarize)
        if audio_path == mic:
            mic.write_bytes(b"new recording")

    monkeypatch.setattr(scribe_cli, "transcribe", replaced_by_the_mic_transcribe)
    steps = _steps(monkeypatch, "merge", "turns")

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 1, result.output
    assert f"scribe: {mic} changed while it was transcribed; nothing merged" in result.output
    assert len(transcribed) == 2
    assert steps == []
    assert not mic.with_suffix(".merged.json").exists()


def test_the_readme_and_finish_help_say_a_mic_changed_while_transcribed_is_not_merged() -> None:
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text("utf-8").split()
    )
    doc = " ".join((inspect.getdoc(scribe_cli.call_finish_command) or "").split())

    assert (
        "When the mic file changes while `call-finish` transcribes it, `call-finish` merges "
        "nothing and exits 1, so the next sweep finds the call due and runs it again."
    ) in readme
    assert (
        "When the mic stem's inode, size or mtime differs after the app transcribe from what "
        "it was before the mic transcribe, or the mic stem cannot be looked at, nothing is "
        "merged, one line says so, and the command exits 1: call-sweep then finds the call "
        "due again."
    ) in doc


def test_call_sweep_finishes_a_receipt_whose_mic_name_leaves_no_room_for_its_merged_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec"
    rec.mkdir()
    # 251 bytes: the mic file can be named, a 259-byte name beside it cannot be looked at.
    mic = rec / f"{MIC.removesuffix('.mp4')}{'x' * 225}.mp4"
    far = rec / "published app.mp4"
    for path in (mic, far):
        path.write_bytes(b"x")
    stem = {"path": mic.name, "md5": "0" * 32}
    (rec / RECEIPT).write_text(json.dumps({"mic": stem, "app": {**stem, "path": far.name}}))
    seen: list[tuple[Path, Path, Path | None]] = []
    _sweep_fake(monkeypatch, seen)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert [(m.name, a.name) for m, a, _ in seen] == [(mic.name, far.name)]


@pytest.mark.parametrize("suffix", [".merged.json", ".merged.md"])
def test_call_sweep_runs_no_step_on_a_call_whose_output_is_its_own_mic_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(rec)
    ahead = time.time_ns() + 2 * 3600 * 10**9
    os.utime(mic, ns=(ahead, ahead))
    mic, _far = publish(mic, far, out, run=ffprobe())
    published = time.time_ns() - 60 * 10**9
    os.utime(rec / RECEIPT, ns=(published, published))
    # A link at the output's path makes it the recording, newer than the receipt.
    alias = mic.with_suffix(suffix)
    os.link(mic, alias)
    said = mic.read_bytes()
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert calls == []
    assert f"{alias} is MIC" in result.output
    assert mic.read_bytes() == said


def test_call_sweep_help_and_readme_say_an_output_that_is_a_stem_runs_no_step() -> None:
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8").split()
    )
    doc = " ".join((inspect.getdoc(scribe_cli.call_sweep_command) or "").split())

    assert (
        "A call whose `.merged.json`, `.merged.md` or `.merged.turns.json` is the same file as "
        "its mic or app stem (a hard link or symlink) runs no step: the sweep writes "
        "`scribe: call-sweep: <output> is MIC` (or `APP`) to stderr and goes on."
    ) in readme
    assert (
        "A call whose merged.json, merged.md or merged.turns.json is the same file as its mic or "
        'app stem runs no step: one stderr line says "<output> is MIC" (or "is APP").'
    ) in doc


def test_call_sweep_runs_no_step_on_a_call_whose_output_is_its_own_app_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(rec)
    ahead = time.time_ns() + 2 * 3600 * 10**9
    os.utime(far, ns=(ahead, ahead))
    mic, far = publish(mic, far, out, run=ffprobe())
    published = time.time_ns() - 60 * 10**9
    os.utime(rec / RECEIPT, ns=(published, published))
    alias = mic.with_suffix(".merged.md")
    os.link(far, alias)
    said = far.read_bytes()
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert calls == []
    assert f"{alias} is APP" in result.output
    assert far.read_bytes() == said


@pytest.mark.parametrize("link", ["hard", "sym"])
@pytest.mark.parametrize("who", ["MIC", "APP"])
def test_call_sweep_runs_no_turns_on_a_call_whose_turns_file_is_its_mic_or_app_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, who: str, link: str
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = publish(*recorded(rec), out, run=ffprobe())
    published = time.time_ns() - 600 * 10**9
    os.utime(rec / RECEIPT, ns=(published, published))
    # A finish whose turns step did not run leaves a done merge and no markdown.
    _transcribes(monkeypatch, {mic.name: "hello there", far.name: "good morning"})
    _steps(monkeypatch, "turns")
    assert cli.invoke(app, ["call-finish", str(mic), str(far)]).exit_code == 0
    stem = mic if who == "MIC" else far
    alias = mic.with_suffix(".merged.turns.json")
    if link == "hard":
        os.link(stem, alias)
    else:
        alias.symlink_to(stem.name)
    said = stem.read_bytes()
    _real_turns(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert stem.read_bytes() == said
    assert f"{alias} is {who}" in result.output


@pytest.mark.parametrize("fault", ["directory", "loop"])
@pytest.mark.parametrize("side", ["mic", "app"])
def test_call_sweep_runs_turns_on_a_merged_call_past_a_fault_at_a_transcript_path_it_never_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: Literal["mic", "app"],
    fault: Literal["directory", "loop"],
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = publish(*recorded(rec), out, run=ffprobe())
    published = time.time_ns() - 600 * 10**9
    os.utime(rec / RECEIPT, ns=(published, published))
    # A finish whose turns step did not run leaves a done merge and no markdown.
    _transcribes(monkeypatch, {mic.name: "hello there", far.name: "good morning"})
    _steps(monkeypatch, "turns")
    assert cli.invoke(app, ["call-finish", str(mic), str(far)]).exit_code == 0
    match side:
        case "mic":
            transcript = mic.with_suffix(".transcript.json")
        case "app":
            transcript = far.with_suffix(".transcript.json")
        case _:
            assert_never(side)
    transcript.unlink()
    match fault:
        case "directory":
            transcript.mkdir()
        case "loop":
            transcript.symlink_to(transcript.name)
        case _:
            assert_never(fault)
    calls = _steps(monkeypatch, "transcribe", "merge", "turns")

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [(name, args["input_path"]) for name, args in calls] == [
        ("turns", mic.with_suffix(".merged.json"))
    ], result.output


def test_call_sweep_deletes_the_held_originals_only_once_drive_confirms_both_stems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()

    def pair(base: str) -> tuple[Path, Path]:
        return recorded(rec, f"{base} mic.mp4", f"{base} app.mp4", call=base.encode())

    confirmed = publish(*pair("Call 20261116 0900"), out, run=ffprobe())
    unsynced = publish(*pair("Call 20261117 0900"), out, run=ffprobe())
    changed = publish(*pair("Call 20261118 0900"), out, run=ffprobe())
    changed[1].write_bytes(b"other bytes")
    held_before = listing(rec / "published")
    with_id = {path.resolve() for path in (*confirmed, unsynced[0], *changed)}

    def drive_item_id(path: Path) -> str | None:
        return "item-id" if Path(path).resolve() in with_id else None

    # The sweep reads the Drive item id through this module attribute, so a test needs no Drive.
    monkeypatch.setattr(call_publish, "drive_item_id", drive_item_id, raising=False)
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert len(held_before) == 6
    assert listing(rec / "published") == [
        "Call 20261117 0900 app.mp4",
        "Call 20261117 0900 mic.mp4",
        "Call 20261118 0900 app.mp4",
        "Call 20261118 0900 mic.mp4",
    ]


def test_drive_item_id_is_none_for_a_file_with_no_item_id_attribute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stem = tmp_path / "Call 20261116 0900 mic.mp4"
    stem.write_bytes(b"bytes")
    read = getattr(call_publish, "drive_item_id", None)

    assert read is not None
    assert read(stem) is None
    assert read(tmp_path / "missing.mp4") is None

    looked_up: list[str] = []

    def getxattr() -> Callable[..., int]:
        looked_up.append("getxattr")
        return lambda *_args: -1

    # ctypes passes a path cut at its NUL byte, which would read another file's attribute.
    monkeypatch.setattr(call_publish, "_getxattr", getxattr, raising=False)

    assert read(tmp_path / "a\x00b.mp4") is None
    assert looked_up == []


def test_the_readme_and_the_call_sweep_help_say_when_the_held_originals_are_deleted() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    rule = (
        "After that the sweep deletes the held originals of a receipt of any age only when both "
        "published stems carry the Drive item id (extended attribute "
        "`com.google.drivefs.item-id#S`) and each "
        "stem's md5 is the receipt's; otherwise the pair stays held."
    )
    docstring = inspect.getdoc(scribe_cli.call_sweep_command) or ""

    assert rule in " ".join(readme.split())
    assert (
        "are deleted when both of its published stems carry a Drive item id and have the "
        "receipt's md5; otherwise they stay."
    ) in " ".join(docstring.split())


@pytest.mark.parametrize("fault", ["no-item-id", "changed-bytes"])
@pytest.mark.parametrize("side", ["mic", "app"])
def test_call_sweep_keeps_the_held_originals_when_either_stem_is_unconfirmed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: Literal["mic", "app"],
    fault: Literal["no-item-id", "changed-bytes"],
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()

    def pair(base: str) -> tuple[Path, Path]:
        return recorded(rec, f"{base} mic.mp4", f"{base} app.mp4", call=base.encode())

    confirmed = publish(*pair("Call 20261116 0900"), out, run=ffprobe())
    faulty = publish(*pair("Call 20261117 0900"), out, run=ffprobe())
    stem = {"mic": faulty[0], "app": faulty[1]}[side]
    with_id = {path.resolve() for path in (*confirmed, *faulty)}
    match fault:
        case "no-item-id":
            with_id.discard(stem.resolve())
        case "changed-bytes":
            stem.write_bytes(b"other bytes")
        case _:
            assert_never(fault)

    def drive_item_id(path: Path) -> str | None:
        return "item-id" if Path(path).resolve() in with_id else None

    monkeypatch.setattr(call_publish, "drive_item_id", drive_item_id, raising=False)
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    # The confirmed pair goes, so a pair that stays was kept by its own unconfirmed stem.
    assert listing(rec / "published") == [
        "Call 20261117 0900 app.mp4",
        "Call 20261117 0900 mic.mp4",
    ]


def _drive_holds(monkeypatch: pytest.MonkeyPatch, *stems: Path) -> set[Path]:
    """Give `stems` a fake Drive item id and fake the finishes; return the set to change."""
    with_id = {path.resolve() for path in stems}

    def drive_item_id(path: Path) -> str | None:
        return "item-id" if Path(path).resolve() in with_id else None

    monkeypatch.setattr(call_publish, "drive_item_id", drive_item_id, raising=False)
    _sweep_fake(monkeypatch, [])
    return with_id


Moment = Literal["app-stem-read", "app-item-id-read", "app-held-read"]
Event = Literal["gone", "no-item-id", "rewritten", "rewritten-in-place"]


@pytest.mark.parametrize(
    ("moment", "event"),
    [
        ("app-stem-read", "gone"),
        ("app-stem-read", "no-item-id"),
        ("app-stem-read", "rewritten"),
        ("app-stem-read", "rewritten-in-place"),
        ("app-held-read", "gone"),
        ("app-held-read", "no-item-id"),
        ("app-item-id-read", "gone"),
    ],
)
def test_call_sweep_keeps_the_held_originals_when_a_stem_changes_while_the_other_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moment: Moment, event: Event
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = publish(*recorded(rec), out, run=ffprobe())
    with_id = _drive_holds(monkeypatch, mic, far)
    before = mic.stat()

    def change() -> None:
        # Drive cancels the mic's upload, or it is rewritten, after the mic was checked.
        match event:
            case "gone":
                mic.unlink(missing_ok=True)
            case "no-item-id":
                with_id.discard(mic.resolve())
            case "rewritten":
                mic.write_bytes(b"other bytes")
            case "rewritten-in-place":
                with mic.open("r+b") as handle:
                    handle.write(b"M")
                # The mtime is put back; a coarse filesystem clock can need more than one try
                # before the ctime moves.
                os.utime(mic, ns=(before.st_atime_ns, before.st_mtime_ns))
                while mic.stat().st_ctime_ns == before.st_ctime_ns:
                    os.utime(mic, ns=(before.st_atime_ns, before.st_mtime_ns))
            case _:
                assert_never(event)

    digest = call_publish._digest  # pyright: ignore[reportPrivateUsage]  # test seam
    item_id = call_publish.drive_item_id
    md5_at = call_publish._md5_at  # pyright: ignore[reportPrivateUsage]  # test seam
    app_ids: list[Path] = []

    def read(path: Path) -> tuple[int, str]:
        if moment == "app-stem-read" and Path(path).resolve() == far.resolve():
            change()
        return digest(path)

    def look_up(path: Path) -> str | None:
        # The first lookup of the app stem's item id checks it; the second confirms it.
        if moment == "app-item-id-read" and Path(path).resolve() == far.resolve():
            app_ids.append(path)
            if len(app_ids) == 2:
                change()
        return item_id(path)

    def read_held(folder: int, name: str) -> tuple[str, os.stat_result]:
        if moment == "app-held-read" and name.startswith(APP):
            change()
        return md5_at(folder, name)

    monkeypatch.setattr(call_publish, "_digest", read)
    monkeypatch.setattr(call_publish, "drive_item_id", look_up)
    monkeypatch.setattr(call_publish, "_md5_at", read_held)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert listing(rec / "published") == [APP, MIC]


def test_call_sweep_moves_no_published_stem_when_the_calls_go_into_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = tmp_path / "rec"
    target = rec / "published"
    target.mkdir(parents=True)
    finals = publish(*recorded(rec), target, run=ffprobe())
    said = {path.name: path.read_bytes() for path in finals}
    _drive_holds(monkeypatch, *finals)
    renamed: list[str] = []
    rename = os.rename

    def spy(
        source: str, to: str, *, src_dir_fd: int | None = None, dst_dir_fd: int | None = None
    ) -> None:
        renamed.append(source)
        rename(source, to, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    monkeypatch.setattr(os, "rename", spy)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(target)])

    assert result.exit_code == 0, result.output
    assert {path.name: path.read_bytes() for path in target.glob("*.mp4")} == said
    # Drive would take a stem moved away and back for a change to sync.
    assert renamed == []


def test_call_sweep_deletes_nothing_through_a_published_link_to_the_recorder_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    said = {MIC: mic.read_bytes(), APP: far.read_bytes()}
    (rec / "published").symlink_to(".")
    _drive_holds(monkeypatch, *publish(mic, far, out, run=ffprobe()))

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert {path.name: path.read_bytes() for path in rec.glob("*.mp4")} == said
    assert f"cannot open {rec / 'published'}: " in result.output


def test_call_sweep_keeps_a_file_that_takes_a_held_name_after_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    _drive_holds(monkeypatch, *publish(*recorded(rec), out, run=ffprobe()))
    held = rec / "published" / MIC
    digest = call_publish._digest  # pyright: ignore[reportPrivateUsage]  # test seam
    replaced: list[Path] = []

    def read(path: Path) -> tuple[int, str]:
        checked = digest(path)
        if Path(path) == held and not replaced:
            other = tmp_path / "other.mp4"
            other.write_bytes(b"another recording")
            other.replace(held)
            replaced.append(held)
        return checked

    monkeypatch.setattr(call_publish, "_digest", read)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert listing(rec / "published") == [MIC]
    assert held.read_bytes() == b"another recording"


def test_call_sweep_reads_no_stem_of_a_pair_it_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    finals = publish(*recorded(rec), out, run=ffprobe())
    _drive_holds(monkeypatch, *finals)
    released = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    # Drive streams a stem it holds, so a read would download the recording again.
    for path in finals:
        path.chmod(0o000)
    try:
        result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    finally:
        for path in finals:
            path.chmod(0o644)

    assert released.exit_code == 0, released.output
    assert listing(rec / "published") == []
    assert result.exit_code == 0, result.output
    assert result.output == ""


def test_call_sweep_keeps_a_held_original_another_publish_named_as_its_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    finals = publish(*recorded(rec), out, run=ffprobe())
    # Another recorder publishes a copy of the same recording into rec/published/.
    copies = publish(*recorded(tmp_path / "other"), rec / "published", run=ffprobe())
    said = {path.name: path.read_bytes() for path in copies}
    _drive_holds(monkeypatch, *finals)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert {path.name: path.read_bytes() for path in (rec / "published").glob("*.mp4")} == said


def test_call_sweep_keeps_a_held_original_written_after_its_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    _drive_holds(monkeypatch, *publish(*recorded(rec), out, run=ffprobe()))
    md5_at = call_publish._md5_at  # pyright: ignore[reportPrivateUsage]  # test seam

    def read_held(folder: int, name: str) -> tuple[str, os.stat_result]:
        checked = md5_at(folder, name)
        if name.startswith(MIC):
            # A writer that kept the file open adds to it after it was read.
            descriptor = os.open(name, os.O_WRONLY | os.O_APPEND, dir_fd=folder)
            os.write(descriptor, b"late")
            os.close(descriptor)
        return checked

    monkeypatch.setattr(call_publish, "_md5_at", read_held)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert listing(rec / "published") == [MIC]
    assert (rec / "published" / MIC).read_bytes().endswith(b"late")


def test_call_sweep_reports_a_stem_it_cannot_stat_and_keeps_the_held_originals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = publish(*recorded(rec), out, run=ffprobe())
    _drive_holds(monkeypatch, mic, far)
    lstat = Path.lstat

    def failing(path: Path) -> os.stat_result:
        if path == far:
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return lstat(path)

    def reinstall_nothing(*_args: object, **_kwargs: object) -> list[str]:
        return []

    # Only the release is under test, so the reinstall that runs first looks at nothing.
    monkeypatch.setattr(call_publish, "reinstall_held", reinstall_nothing)
    monkeypatch.setattr(Path, "lstat", failing)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert f"{rec / RECEIPT}: cannot read {far}: Input/output error" in result.output
    assert listing(rec / "published") == [APP, MIC]


def test_call_sweep_installs_a_stem_again_after_its_held_original_failed_to_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = publish(*recorded(rec), out, run=ffprobe())
    said = mic.read_bytes()
    _drive_holds(monkeypatch, mic, far)
    unlink = os.unlink
    failed: list[str] = []

    def failing(path: str | Path, *, dir_fd: int | None = None) -> None:
        if str(path).endswith(".release") and not failed:
            failed.append(str(path))
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", failing)
    first = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    held_after_failure = listing(rec / "published")
    monkeypatch.setattr(os, "unlink", unlink)
    # Drive cancels the mic's upload and deletes the stem.
    mic.unlink()
    second = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert first.exit_code == 0, first.output
    assert "Input/output error" in first.output
    # The sweep whose delete failed gives the original its name back itself.
    assert held_after_failure == [APP, MIC]
    assert second.exit_code == 0, second.output
    assert mic.is_file()
    assert mic.read_bytes() == said


def test_call_sweep_gives_a_held_original_its_name_back_after_a_failed_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = publish(*recorded(rec), out, run=ffprobe())
    with_id = _drive_holds(monkeypatch, mic, far)
    md5_at = call_publish._md5_at  # pyright: ignore[reportPrivateUsage]  # test seam

    def read_held(folder: int, name: str) -> tuple[str, os.stat_result]:
        # Drive drops the app stem's item id while a held original is read, so both stay.
        with_id.discard(far.resolve())
        return md5_at(folder, name)

    def full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    link = os.link
    monkeypatch.setattr(call_publish, "_md5_at", read_held)
    monkeypatch.setattr(os, "link", full)
    first = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    monkeypatch.setattr(os, "link", link)
    second = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    assert listing(rec / "published") == [APP, MIC]


def test_call_sweep_names_on_stderr_each_held_pair_drive_has_not_confirmed_and_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()

    def pair(base: str) -> tuple[Path, Path]:
        return recorded(rec, f"{base} mic.mp4", f"{base} app.mp4", call=base.encode())

    confirmed = publish(*pair("Call 20261116 0900"), out, run=ffprobe())
    half = publish(*pair("Call 20261117 0900"), out, run=ffprobe())
    publish(*pair("Call 20261118 0900"), out, run=ffprobe())
    five_hours_ago = time.time_ns() - (5 * 3600 + 60) * 10**9
    os.utime(rec / "Call 20261117 0900.published.json", ns=(five_hours_ago, five_hours_ago))
    with_id = {path.resolve() for path in (*confirmed, half[0])}

    def drive_item_id(path: Path) -> str | None:
        return "item-id" if Path(path).resolve() in with_id else None

    # The sweep reads the Drive item id through this module attribute, so a test needs no Drive.
    monkeypatch.setattr(call_publish, "drive_item_id", drive_item_id, raising=False)
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    lines = result.stderr.splitlines()
    held = [line for line in lines if line.startswith("scribe: call-sweep: held ")]
    assert held == [
        "scribe: call-sweep: held Call 20261117 0900 mic.mp4 for 5 h: app not confirmed by Drive",
        "scribe: call-sweep: held Call 20261118 0900 mic.mp4 for 0 h: "
        "mic and app not confirmed by Drive",
    ]


def test_call_sweep_names_a_stem_whose_md5_differs_from_the_receipt_as_not_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = publish(
        *recorded(rec, "Call 20261119 0900 mic.mp4", "Call 20261119 0900 app.mp4", call=b"c"),
        out,
        run=ffprobe(),
    )
    mic.write_bytes(b"another recording")

    def drive_item_id(_path: Path) -> str | None:
        return "item-id"

    monkeypatch.setattr(call_publish, "drive_item_id", drive_item_id, raising=False)
    _sweep_fake(monkeypatch, [])

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert far.exists()
    held = [line for line in result.stderr.splitlines() if ": held " in line]
    assert held == [
        "scribe: call-sweep: held Call 20261119 0900 mic.mp4 for 0 h: mic not confirmed by Drive"
    ]


def test_readme_and_help_say_call_sweep_names_each_held_pair_on_stderr() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text()
    doc = " ".join((scribe_cli.call_sweep_command.__doc__ or "").split())
    assert 'One stderr line per held pair says "held <mic file> for <hours> h: <side>' in doc
    assert (
        "`scribe: call-sweep: held <mic file> for <hours> h: <side> not confirmed by Drive`"
        in readme
    )


def test_call_sweep_names_no_held_pair_whose_stems_drive_has_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    base = "Call 20261120 0900"
    stems = publish(
        *recorded(rec, f"{base} mic.mp4", f"{base} app.mp4", call=b"c"), out, run=ffprobe()
    )
    with_id = _drive_holds(monkeypatch)
    release_held = call_publish.release_held

    def release_then_confirm(receipt: Path) -> list[Path]:
        # Drive confirms both stems after the release looked, so the originals stay held.
        released = release_held(receipt)
        with_id.update(path.resolve() for path in stems)
        return released

    monkeypatch.setattr(call_publish, "release_held", release_then_confirm)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert (rec / "published" / f"{base} mic.mp4").exists()
    assert [line for line in result.stderr.splitlines() if ": held " in line] == []


@pytest.mark.parametrize("sidecar", [True, False], ids=["sidecar", "no-sidecar"])
def test_call_sweep_names_no_held_pair_for_a_stem_published_into_published_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar: bool
) -> None:
    rec = tmp_path / "rec"
    (rec / "published").mkdir(parents=True)
    # The published stems take the originals' names in published/, so neither is held.
    publish(*recorded(rec), rec / "published", run=ffprobe())
    if not sidecar:
        (rec / "published" / "Call 20261118 0958.json").unlink()
    _drive_holds(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(rec / "published")])

    assert result.exit_code == 0, result.output
    assert listing(rec) == [APP, MIC, "Call 20261118 0958.published.json", "published"]
    assert [line for line in result.stderr.splitlines() if ": held " in line] == []


def test_call_sweep_names_no_held_pair_whose_held_original_another_publish_named_as_its_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    publish(*recorded(rec), out, run=ffprobe())
    # Another recorder publishes a copy of the same recording into rec/published/.
    publish(*recorded(tmp_path / "other"), rec / "published", run=ffprobe())
    _drive_holds(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert listing(rec / "published") == [APP, MIC, "Call 20261118 0958.json"]
    assert [line for line in result.stderr.splitlines() if ": held " in line] == []


def test_call_sweep_names_no_held_pair_while_published_links_back_to_the_recorder_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    (rec / "published").symlink_to(".")
    publish(mic, far, out, run=ffprobe())
    _drive_holds(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    # The link holds nothing, so the originals stayed in the recorder folder unheld.
    assert listing(rec) == [APP, MIC, RECEIPT, "published"]
    assert [line for line in result.stderr.splitlines() if ": held " in line] == []


def test_call_sweep_names_a_held_zero_padded_original_beside_another_calls_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    padded = ("Call 20261118 0958 mic 02.mp4", "Call 20261118 0958 app 02.mp4")
    publish(*recorded(rec, *padded), out, run=ffprobe())
    # Another call's " 2" pair and its sidecar share the sidecar name the "02" original maps to.
    other = ("Call 20261118 0958 mic 2.mp4", "Call 20261118 0958 app 2.mp4")
    publish(*recorded(tmp_path / "other", *other, call=b"x"), rec / "published", run=ffprobe())
    _drive_holds(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert (rec / "published" / "Call 20261118 0958 2.json").exists()
    assert [line for line in result.stderr.splitlines() if ": held " in line] == [
        "scribe: call-sweep: held Call 20261118 0958 mic 02.mp4 for 0 h: "
        "mic and app not confirmed by Drive"
    ]


def test_call_sweep_names_a_stem_that_is_a_link_to_a_confirmed_copy_as_not_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = publish(*recorded(rec), out, run=ffprobe())
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(mic.read_bytes())
    mic.unlink()
    mic.symlink_to(copy)
    # Drive confirms the link's target, which the release does not take for the stem.
    _drive_holds(monkeypatch, copy, far)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert listing(rec / "published") == [APP, MIC]
    assert [line for line in result.stderr.splitlines() if ": held " in line] == [
        "scribe: call-sweep: held Call 20261118 0958 mic.mp4 for 0 h: mic not confirmed by Drive"
    ]


def test_call_sweep_names_a_held_original_a_sidecar_records_with_another_md5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    publish(*recorded(rec), out, run=ffprobe())
    # A sidecar left by another recording under the same names records other md5s.
    publish(*recorded(tmp_path / "other", call=b"x"), run=ffprobe())
    sidecar = "Call 20261118 0958.json"
    (rec / "published" / sidecar).write_bytes((tmp_path / "other" / sidecar).read_bytes())
    _drive_holds(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [line for line in result.stderr.splitlines() if ": held " in line] == [
        "scribe: call-sweep: held Call 20261118 0958 mic.mp4 for 0 h: "
        "mic and app not confirmed by Drive"
    ]


def test_call_sweep_reads_no_published_stem_for_a_receipt_whose_held_originals_are_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    stems = publish(*recorded(rec), out, run=ffprobe())
    _drive_holds(monkeypatch, *stems)
    release_held, lstat = call_publish.release_held, Path.lstat

    def failing(path: Path) -> os.stat_result:
        if path in stems:
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return lstat(path)

    def release_then_disconnect(receipt: Path) -> list[Path]:
        # Drive becomes unreadable once the release deleted the held originals.
        released = release_held(receipt)
        monkeypatch.setattr(Path, "lstat", failing)
        return released

    monkeypatch.setattr(call_publish, "release_held", release_then_disconnect)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert listing(rec / "published") == []
    assert "scribe: call-sweep:" not in result.output


def test_call_sweep_names_a_zero_padded_held_original_past_a_published_copy_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    padded = ("Call 20261118 0958 mic 01.mp4", "Call 20261118 0958 app 01.mp4")
    publish(*recorded(rec, *padded), out, run=ffprobe())
    # A copy of the same recording with its sidecar takes the receipt's spelling beside it.
    publish(*recorded(tmp_path / "other"), run=ffprobe())
    for name in (MIC, APP, "Call 20261118 0958.json"):
        (rec / "published" / name).write_bytes((tmp_path / "other" / name).read_bytes())
    _drive_holds(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [line for line in result.stderr.splitlines() if ": held " in line] == [
        "scribe: call-sweep: held Call 20261118 0958 mic 01.mp4 for 0 h: "
        "mic and app not confirmed by Drive"
    ]


@pytest.mark.parametrize("body", [b"{}", None], ids=["not-a-sidecar", "folder"])
def test_call_sweep_names_a_held_original_beside_a_sidecar_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: bytes | None
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    publish(*recorded(rec), out, run=ffprobe())
    beside = rec / "published" / "Call 20261118 0958.json"
    if body is None:
        beside.mkdir()
    else:
        beside.write_bytes(body)
    _drive_holds(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    assert [line for line in result.stderr.splitlines() if ": held " in line] == [
        "scribe: call-sweep: held Call 20261118 0958 mic.mp4 for 0 h: "
        "mic and app not confirmed by Drive"
    ]


def test_call_sweep_names_a_held_pair_whose_drive_folder_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    publish(*recorded(rec), out, run=ffprobe())
    # The Drive folder is renamed away, so the reinstall of the published stems fails.
    out.rename(tmp_path / "Calls gone")
    _drive_holds(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    lines = result.stderr.splitlines()
    assert [line for line in lines if ": held " in line] == [
        "scribe: call-sweep: held Call 20261118 0958 mic.mp4 for 0 h: "
        "mic and app not confirmed by Drive"
    ]
    assert len([line for line in lines if f": {rec / RECEIPT}: " in line]) == 1


def test_call_sweep_names_one_error_line_for_a_receipt_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    publish(*recorded(rec), out, run=ffprobe())
    (rec / RECEIPT).write_bytes(b"not json")
    _drive_holds(monkeypatch)

    result = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert result.exit_code == 0, result.output
    lines = result.stderr.splitlines()
    assert len([line for line in lines if f": {rec / RECEIPT}: " in line]) == 1
    assert [line for line in lines if ": held " in line] == []


def test_call_finish_leaves_a_caption_moved_away_while_turns_runs_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    srt, vtt = mic.with_suffix(".merged.srt"), mic.with_suffix(".merged.vtt")
    srt.write_text("ORIGINAL")
    vtt.write_text("ORIGINAL")
    kept = tmp_path / "kept.srt"
    _transcribes(monkeypatch, {mic.name: "CORRECTED", far.name: "good morning"})
    _real_turns(monkeypatch)

    def moved_away(built: Transcript) -> str:
        srt.rename(kept)
        return to_srt(built)

    monkeypatch.setattr(scribe_cli, "to_srt", moved_away)

    result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert kept.read_text() == "ORIGINAL"
    assert "CORRECTED" in vtt.read_text()
    assert "CORRECTED" in mic.with_suffix(".merged.md").read_text()
    assert not srt.exists()


def test_call_finish_keeps_a_moved_link_target_absent_and_a_later_turns_creates_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    vtt = mic.with_suffix(".merged.vtt")
    target, kept = tmp_path / "linked.vtt", tmp_path / "kept.vtt"
    target.write_text("WEBVTT\n\nORIGINAL")
    vtt.symlink_to(target)
    _transcribes(monkeypatch, {mic.name: "CORRECTED", far.name: "good morning"})
    _real_turns(monkeypatch)

    def moved_away(built: Transcript) -> str:
        target.rename(kept)
        return to_vtt(built)

    with monkeypatch.context() as during:
        during.setattr(scribe_cli, "to_vtt", moved_away)
        result = cli.invoke(app, ["call-finish", str(mic), str(far)])

    assert result.exit_code == 0, result.output
    assert not target.exists()
    assert kept.read_text() == "WEBVTT\n\nORIGINAL"

    # A turns the user runs afterwards still creates the file it is asked for.
    asked = ["turns", str(mic.with_suffix(".merged.json")), "--format", "vtt"]
    again = cli.invoke(app, [*asked, "--no-llm-speakers", "--no-audio-speakers"])

    assert again.exit_code == 0, again.output
    assert "CORRECTED" in target.read_text()


def test_call_sweep_leaves_a_caption_moved_away_while_turns_runs_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: dict[str, str] = {}
    rec, out, mic, _ = _merged_then_replaced(tmp_path, monkeypatch, said)
    said[MIC] = "CORRECTED"
    srt, kept = mic.with_suffix(".merged.srt"), tmp_path / "kept.srt"
    srt.write_text("ORIGINAL")

    def fails(input_path: Path, formats: Sequence[str] = ("json", "md")) -> None:
        raise typer.Exit(1)

    monkeypatch.setattr(scribe_cli, "turns", fails)
    cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])
    assert srt.read_text() == "ORIGINAL"

    _real_turns(monkeypatch)

    def moved_away(built: Transcript) -> str:
        srt.rename(kept)
        return to_srt(built)

    monkeypatch.setattr(scribe_cli, "to_srt", moved_away)

    swept = cli.invoke(app, ["call-sweep", str(rec), "--to", str(out)])

    assert swept.exit_code == 0, swept.output
    assert kept.read_text() == "ORIGINAL"
    assert "CORRECTED" in mic.with_suffix(".merged.md").read_text()
    assert not srt.exists()


def test_a_stem_drive_saw_before_its_copy_was_complete_frees_no_held_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out = tmp_path / "rec", tmp_path / "Calls"
    out.mkdir()
    mic, far = recorded(rec)
    # The files Drive has given an item id, by inode, which a rename keeps.
    known: set[int] = set()
    real = call_publish.copy_stem

    def copy(source: Path, part: Path) -> None:
        # Drive syncs while the copy runs, and gives an empty file its id at once.
        known.update(p.stat().st_ino for p in out.iterdir() if p.stat().st_size == 0)
        real(source, part)

    def item_id(path: Path) -> str | None:
        return "drive-item" if path.stat().st_ino in known else None

    monkeypatch.setattr("scribe.call_publish.copy_stem", copy)
    monkeypatch.setattr("scribe.call_publish.drive_item_id", item_id)
    published = publish(mic, far, out, run=ffprobe())
    held = rec / "published"

    call_publish.release_held(rec / RECEIPT)

    assert listing(held) == sorted([MIC, APP]), (
        "a held original was deleted while Drive had only an empty stem"
    )

    # The mic stem's upload ends; Drive cancels the app stem's and deletes its copy.
    known.add(published[0].stat().st_ino)
    published[1].unlink()
    assert call_publish.reinstall_held(rec / RECEIPT) == ["app"]
    assert call_publish.release_held(rec / RECEIPT) == [], (
        "a held original was deleted while Drive had only an empty stem installed again"
    )

    known.add(published[1].stat().st_ino)
    assert sorted(call_publish.release_held(rec / RECEIPT)) == sorted([held / MIC, held / APP])
    assert not list((tmp_path / "state" / "scribe").glob("*.part"))


def test_a_stem_on_another_volume_than_the_state_folder_is_staged_beside_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out, home = tmp_path / "Calls", tmp_path / "state" / "scribe"
    out.mkdir()
    real_stat = Path.stat
    real_copy = call_publish.copy_stem
    staged: list[Path] = []

    def stat(path: Path, *, follow_symlinks: bool = True) -> object:
        found = real_stat(path, follow_symlinks=follow_symlinks)
        if path != home:
            return found
        return SimpleNamespace(st_dev=found.st_dev + 1, st_mode=found.st_mode)

    def copy(source: Path, part: Path) -> None:
        staged.append(part.parent)
        real_copy(source, part)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr("scribe.call_publish.copy_stem", copy)

    with capture_logs() as logs:
        published = publish(mic, far, out, run=ffprobe(), state=home)

    warned = [entry.get("folder") for entry in logs if entry["log_level"] == "warning"]
    assert warned == [str(out), str(out)]
    assert staged == [out, out]
    assert all(path.is_file() for path in published)
    assert not [name for name in listing(out) + listing(home) if name.endswith(".part")]


def test_the_docs_say_where_a_stem_is_staged() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert (
        "each is copied to a `.part` name in scribe's state folder (in DIR when that is on"
        " another volume) and checked"
    ) in " ".join(readme.split())
    assert inspect.getdoc(call_publish.copy_stem) == "Copy a stem's bytes to its .part name."


@pytest.mark.parametrize(
    "lost", [BrokenPipeError(errno.EPIPE, "Broken pipe"), ValueError("I/O on closed file")]
)
def test_a_staging_warning_that_cannot_be_written_stops_no_publish_or_reinstall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: Exception
) -> None:
    mic, far = recorded(tmp_path / "rec")
    out, home = tmp_path / "Calls", tmp_path / "state" / "scribe"
    out.mkdir()
    real_stat = Path.stat
    refused: list[str] = []

    def stat(path: Path, *, follow_symlinks: bool = True) -> object:
        found = real_stat(path, follow_symlinks=follow_symlinks)
        if path != home:
            return found
        return SimpleNamespace(st_dev=found.st_dev + 1, st_mode=found.st_mode)

    def write(_logger: object, method: str, _entry: EventDict) -> EventDict:
        refused.append(method)
        raise lost

    def item_id(_path: Path) -> str:
        return "drive-item"

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr("scribe.call_publish.drive_item_id", item_id)
    structlog.configure(processors=[write])
    stopped: list[Exception] = []

    try:
        publish(mic, far, out, run=ffprobe(), state=home)
        (out / APP).unlink()
        call_publish.reinstall_held(tmp_path / "rec" / RECEIPT, state=home)
        call_publish.release_held(tmp_path / "rec" / RECEIPT, state=home)
    except (AppError, OSError, ValueError) as exc:
        stopped.append(exc)

    assert not stopped
    assert refused == ["warning", "warning", "info", "warning", "info", "info", "info"]
    assert listing(tmp_path / "rec" / "published") == []
    assert listing(out) == sorted([MIC, APP, "Call 20261118 0958.json"])


@pytest.mark.parametrize("broken", ["gone", "a file"])
def test_a_stem_that_cannot_be_staged_names_the_state_folder(tmp_path: Path, broken: str) -> None:
    mic, far = recorded(tmp_path / "rec")
    out, home = tmp_path / "Calls", tmp_path / "state"
    out.mkdir()

    def run(argv: list[str], **settings: object) -> subprocess.CompletedProcess[str]:
        # The stems are measured after the lock is taken and before the first is staged.
        if home.is_dir():
            home.rename(tmp_path / "moved")
            if broken == "a file":
                home.touch()
        return ffprobe()(argv, **settings)

    with pytest.raises(AppError) as refused:
        publish(mic, far, out, run=run, state=home)

    assert f"cannot stage {MIC} in {home}: " in str(refused.value)
    _refused_whole(tmp_path, (mic, far), out)


@pytest.mark.parametrize("place", ["Calls", "Calls/state/scribe", "link/state"])
def test_a_state_folder_inside_the_synced_one_frees_no_held_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, place: str
) -> None:
    rec, out, home = tmp_path / "rec", tmp_path / "Calls", tmp_path / place
    out.mkdir()
    (tmp_path / "link").symlink_to(out)
    known: set[int] = set()
    real = call_publish.copy_stem

    def copy(source: Path, part: Path) -> None:
        # Drive syncs every folder under its own, and gives an empty file its id at once.
        files = [path.stat() for path in out.rglob("*") if path.is_file()]
        known.update(info.st_ino for info in files if info.st_size == 0)
        real(source, part)

    def item_id(path: Path) -> str | None:
        return "drive-item" if path.stat().st_ino in known else None

    monkeypatch.setattr("scribe.call_publish.copy_stem", copy)
    monkeypatch.setattr("scribe.call_publish.drive_item_id", item_id)
    refused: list[str] = []

    def attempt(step: Callable[[], object]) -> None:
        try:
            step()
        except AppError as exc:
            refused.append(str(exc))

    attempt(lambda: publish(*recorded(rec), out, run=ffprobe(), state=home))
    attempt(lambda: call_publish.release_held(rec / RECEIPT, state=home))

    assert sorted(path.name for path in rec.rglob("*.mp4")) == sorted([MIC, APP]), (
        "a held original was deleted while Drive had only an empty stem"
    )
    assert f"the state folder {home} is inside {out}" in refused[0]
    assert not list(out.rglob("*.mp4*"))

    # A pair published with its state folder elsewhere, whose app stem Drive then deleted.
    publish(rec / MIC, rec / APP, out, run=ffprobe())
    (out / APP).unlink()
    refused.clear()
    attempt(lambda: call_publish.reinstall_held(rec / RECEIPT, state=home))

    assert [f"the state folder {home} is inside {out}" in line for line in refused] == [True]
    assert not list(out.rglob(f"{APP}*"))


@pytest.mark.skipif(
    sys.platform == "darwin", reason="macOS installs with one rename, and no folder is opened there"
)
@pytest.mark.parametrize(
    ("moment", "stems"),
    [("mic copied", []), ("mic linked", []), ("app linked", [APP, MIC])],
)
def test_a_state_folder_moved_during_a_publish_leaves_no_lone_stem_and_no_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moment: str, stems: list[str]
) -> None:
    rec, out, home = tmp_path / "rec", tmp_path / "Calls", tmp_path / "state"
    out.mkdir()
    mic, far = recorded(rec)
    real_copy, real_link = call_publish.copy_stem, os.link

    def reached(now: str) -> None:
        if now == moment:
            home.rename(tmp_path / "moved")

    def copy(source: Path, part: Path) -> None:
        real_copy(source, part)
        reached("mic copied" if source == mic else "app copied")

    def link(source: Path, final: Path) -> None:
        real_link(source, final)
        if final.parent == out:
            reached("mic linked" if final.name == MIC else "app linked")

    monkeypatch.setattr("scribe.call_publish.copy_stem", copy)
    monkeypatch.setattr(os, "link", link)

    with contextlib.suppress(AppError):
        publish(mic, far, out, run=ffprobe(), state=home)

    assert sorted(path.name for path in out.glob("*.mp4*")) == stems
    assert listing(tmp_path / "moved") == ["call-publish.lock"]
    assert sorted(path.name for path in rec.rglob("*.mp4")) == [APP, MIC]


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS installs with one rename")
def test_a_state_folder_moved_during_a_reinstall_reports_the_stem_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out, home = tmp_path / "rec", tmp_path / "Calls", tmp_path / "state"
    out.mkdir()
    publish(*recorded(rec), out, run=ffprobe(), state=home)
    (out / APP).unlink()
    real = os.link

    def link(source: Path, final: Path) -> None:
        real(source, final)
        home.rename(tmp_path / "moved")

    monkeypatch.setattr(os, "link", link)
    installed: list[str] = []

    with contextlib.suppress(AppError):
        installed.extend(call_publish.reinstall_held(rec / RECEIPT, state=home))

    assert installed == ["app"]
    assert listing(tmp_path / "moved") == ["call-publish.lock"]


@pytest.mark.parametrize("lost", ["broken pipe", "closed"])
def test_call_publish_whose_log_cannot_be_written_prints_both_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: str
) -> None:
    monkeypatch.setattr("scribe.call_publish.default_run", ffprobe())
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    stream = _GoneStderr() if lost == "broken pipe" else io.StringIO()

    runners: list[object] = []

    def configured() -> None:
        # The runner puts back the stderr it had, and reads its own, which lives while it is held.
        runners.append(sys.stderr)
        sys.stderr = stream
        configure()
        if lost == "closed":
            stream.close()

    monkeypatch.setattr("scribe.cli.configure", configured)

    result = cli.invoke(app, ["call-publish", str(mic), str(far), "--to", str(out)])

    # The runner's stream is not flushed again at shutdown; a child process tests the exit status.
    assert result.exception is None, repr(result.exception)
    assert result.stdout.splitlines() == [str(out / MIC), str(out / APP)]


_PUBLISH_CHILD = """
import subprocess
import sys
from scribe import call_publish, cli

def ffprobe(argv, **settings):
    assert argv[0] == "ffprobe"
    return subprocess.CompletedProcess(argv, 0, stdout="12.3456", stderr="")

call_publish.default_run = ffprobe
cli.app(["call-publish", *sys.argv[1:]])
"""


def test_call_publish_exits_0_in_a_process_whose_stderr_is_gone(tmp_path: Path) -> None:
    mic, far = recorded(tmp_path / "rec")
    out = tmp_path / "Calls"
    out.mkdir()
    argv = [sys.executable, "-c", _PUBLISH_CHILD, str(mic), str(far), "--to", str(out)]
    reader, writer = os.pipe()
    os.close(reader)
    try:
        # A real process: its shutdown flushes stderr again, which the runner's stream never does.
        # S603: this interpreter, a constant program and test-chosen arguments.
        child = subprocess.run(  # noqa: S603
            argv, stdout=subprocess.PIPE, stderr=writer, text=True, check=False, timeout=60
        )
    finally:
        os.close(writer)

    assert child.stdout.splitlines() == [str(out / MIC), str(out / APP)]
    assert child.returncode == 0, f"exit {child.returncode} after a complete publish"


def test_the_readme_says_a_lost_log_leaves_a_finished_call_publish_at_exit_0() -> None:
    text = " ".join((Path(__file__).parent.parent / "README.md").read_text().split())

    assert (
        "`call-publish` run on its own exits 0 after a finished publish even when stderr "
        "cannot take its log." in text
    )


def test_a_stem_no_rename_brings_out_of_the_state_folder_frees_no_held_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out, home = tmp_path / "rec", tmp_path / "Calls", tmp_path / "state"
    out.mkdir()
    known: set[int] = set()
    real_copy, real_install = call_publish.copy_stem, call_publish.install_final

    def copy(source: Path, part: Path) -> None:
        # Drive gives an empty file its id at once.
        known.update(p.stat().st_ino for p in out.iterdir() if p.stat().st_size == 0)
        real_copy(source, part)

    def install(part: Path, final: Path) -> None:
        # Two mounts of one filesystem: one st_dev, and no rename or link between them.
        if part.parent != final.parent:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_install(part, final)

    def item_id(path: Path) -> str | None:
        return "drive-item" if path.stat().st_ino in known else None

    monkeypatch.setattr("scribe.call_publish.copy_stem", copy)
    monkeypatch.setattr("scribe.call_publish.drive_item_id", item_id)
    refused: list[str] = []

    def attempt(step: Callable[[], object]) -> None:
        try:
            step()
        except AppError as exc:
            refused.append(str(exc))

    mic, far = recorded(rec)
    with monkeypatch.context() as mounts:
        mounts.setattr("scribe.call_publish.install_final", install)
        attempt(lambda: publish(mic, far, out, run=ffprobe(), state=home))
        attempt(lambda: call_publish.release_held(rec / RECEIPT, state=home))

    assert sorted(path.name for path in rec.rglob("*.mp4")) == sorted([MIC, APP]), (
        "a held original was deleted while Drive had only an empty stem"
    )
    assert all(text in refused[0] for text in (str(home), str(out), "XDG_STATE_HOME"))
    assert listing(out) == []

    # A pair published while one mount held both folders, whose app stem Drive then deleted.
    published = publish(mic, far, out, run=ffprobe(), state=home)
    known.add(published[0].stat().st_ino)
    published[1].unlink()
    refused.clear()
    with monkeypatch.context() as mounts:
        mounts.setattr("scribe.call_publish.install_final", install)
        attempt(lambda: call_publish.reinstall_held(rec / RECEIPT, state=home))
        attempt(lambda: call_publish.release_held(rec / RECEIPT, state=home))

    assert listing(rec / "published") == sorted([MIC, APP]), (
        "a held original was deleted while Drive had only an empty stem installed again"
    )
    assert all(text in refused[0] for text in (str(home), str(out), "XDG_STATE_HOME"))
    assert listing(out) == sorted([MIC, "Call 20261118 0958.json"])
    assert listing(home) == ["call-publish.lock"]


@pytest.mark.parametrize("moment", ["app copied", "app installed"])
def test_a_folder_put_in_place_of_the_one_published_into_gets_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moment: str
) -> None:
    rec, out, home = tmp_path / "rec", tmp_path / "Calls", tmp_path / "state"
    out.mkdir()
    mic, far = recorded(rec)
    # A run that stopped after its first install left the mic stem.
    (out / MIC).write_bytes(mic.read_bytes())
    real_copy, real_install = call_publish.copy_stem, call_publish.install_final

    def reached(now: str) -> None:
        if now == moment:
            out.rename(tmp_path / "moved")
            out.mkdir()

    def copy(source: Path, part: Path) -> None:
        real_copy(source, part)
        reached("app copied")

    def install(part: Path, final: Path) -> None:
        real_install(part, final)
        reached("app installed")

    monkeypatch.setattr("scribe.call_publish.copy_stem", copy)
    monkeypatch.setattr("scribe.call_publish.install_final", install)
    refused: list[str] = []

    try:
        publish(mic, far, out, run=ffprobe(), state=home)
    except AppError as exc:
        refused.append(str(exc))

    assert listing(out) == []
    assert [f"{out} was replaced" in line for line in refused] == [True]
    assert sorted(path.name for path in rec.rglob("*.mp4")) == sorted([MIC, APP])
    assert listing(home) == ["call-publish.lock"]


def test_a_stem_is_not_installed_again_into_a_folder_put_in_place_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, home = tmp_path / "Calls", tmp_path / "state"
    calls = {"one": b"mic side ", "two": b"mic wide "}
    for name, body in calls.items():
        out.mkdir()
        publish(*recorded(tmp_path / name, call=body), out, run=ffprobe(), state=home)
        (out / APP).unlink()
        out.rename(tmp_path / f"Calls of {name}")
    (tmp_path / "Calls of one").rename(out)
    real = call_publish.copy_stem

    def copy(source: Path, part: Path) -> None:
        real(source, part)
        out.rename(tmp_path / "Calls of one")
        (tmp_path / "Calls of two").rename(out)

    monkeypatch.setattr("scribe.call_publish.copy_stem", copy)
    refused: list[str] = []

    try:
        call_publish.reinstall_held(tmp_path / "one" / RECEIPT, state=home)
    except AppError as exc:
        refused.append(str(exc))

    assert listing(out) == sorted([MIC, "Call 20261118 0958.json"])
    assert [f"{out} was replaced" in line for line in refused] == [True]
    assert listing(home) == ["call-publish.lock"]


# False is macOS, where a publish opens no folder.
@pytest.mark.parametrize(
    ("moment", "opens_folders"), [("made", True), ("made", False), ("copied", False)]
)
def test_a_staged_copy_moved_with_the_state_folder_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moment: str, opens_folders: bool
) -> None:
    rec, out, home = tmp_path / "rec", tmp_path / "Calls", tmp_path / "state"
    out.mkdir()
    mic, far = recorded(rec)
    monkeypatch.setattr("scribe.call_publish._SYNCS_FOLDERS", opens_folders)
    real_open, real_copy = os.open, call_publish.copy_stem

    def reached(now: str) -> None:
        if now == moment:
            home.rename(tmp_path / "moved")

    def opened(path: str | os.PathLike[str], flags: int, *rest: int) -> int:
        descriptor = real_open(path, flags, *rest)
        if Path(path).suffix == ".part":
            reached("made")
        return descriptor

    def copy(source: Path, part: Path) -> None:
        real_copy(source, part)
        reached("copied")

    monkeypatch.setattr("scribe.call_publish.copy_stem", copy)
    refused: list[AppError] = []

    with monkeypatch.context() as patched:
        patched.setattr(os, "open", opened)
        try:
            publish(mic, far, out, run=ffprobe(), state=home)
        except AppError as exc:
            refused.append(exc)

    assert listing(tmp_path / "moved") == ["call-publish.lock"]
    assert len(refused) == 1
    _refused_whole(tmp_path, (mic, far), out)


def test_a_staged_copy_that_cannot_be_removed_fails_the_run_and_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out, home = tmp_path / "rec", tmp_path / "Calls", tmp_path / "state"
    out.mkdir()
    mic, far = recorded(rec)
    real = call_publish.copy_stem

    def copy(source: Path, part: Path) -> None:
        real(source, part)
        if source.name == APP:
            home.chmod(0o500)

    def run(step: Callable[[], object]) -> tuple[list[str], list[object]]:
        refused: list[str] = []
        with monkeypatch.context() as patched, capture_logs() as logs:
            patched.setattr("scribe.call_publish.copy_stem", copy)
            try:
                step()
            except AppError as exc:
                refused.append(str(exc))
            finally:
                home.chmod(0o700)
        return refused, [entry.get("path") for entry in logs if entry["log_level"] == "error"]

    refused, named = run(lambda: publish(mic, far, out, run=ffprobe(), state=home))

    left = sorted(str(path) for path in home.glob("*.part"))
    assert len(left) == 2
    assert sorted(map(str, named)) == left
    assert len(refused) == 1
    _refused_whole(tmp_path, (mic, far), out)

    for path in left:
        Path(path).unlink()
    publish(mic, far, out, run=ffprobe(), state=home)
    (out / APP).unlink()

    refused, named = run(lambda: call_publish.reinstall_held(rec / RECEIPT, state=home))

    assert named == [str(path) for path in home.glob("*.part")]
    assert len(named) == len(refused) == 1


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS opens no folder to follow it")
@pytest.mark.parametrize("moment", ["mic installed", "app checked"])
def test_a_folder_moved_between_two_installs_keeps_no_lone_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moment: str
) -> None:
    rec, out, home = tmp_path / "rec", tmp_path / "Calls", tmp_path / "state"
    out.mkdir()
    mic, far = recorded(rec)
    real = call_publish.install_final

    def reached(now: str) -> None:
        if now == moment:
            out.rename(tmp_path / "moved")
            out.mkdir()

    def install(part: Path, final: Path) -> None:
        if final.name == APP:
            reached("app checked")
        real(part, final)
        if final.name == MIC:
            reached("mic installed")

    monkeypatch.setattr("scribe.call_publish.install_final", install)
    refused: list[str] = []

    try:
        publish(mic, far, out, run=ffprobe(), state=home)
    except AppError as exc:
        refused.append(str(exc))

    assert listing(tmp_path / "moved") == []
    assert [f"{out} was replaced" in line for line in refused] == [True]
    _refused_whole(tmp_path, (mic, far), out)
    assert listing(home) == ["call-publish.lock"]


def test_a_stem_installed_again_as_its_folder_is_replaced_is_taken_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, out, home = tmp_path / "rec", tmp_path / "Calls", tmp_path / "state"
    out.mkdir()
    publish(*recorded(rec), out, run=ffprobe(), state=home)
    (out / APP).unlink()
    real = call_publish.install_final

    def install(part: Path, final: Path) -> None:
        # After the last look at the folder, before the link or rename.
        out.rename(tmp_path / "moved")
        out.mkdir()
        real(part, final)

    monkeypatch.setattr("scribe.call_publish.install_final", install)
    refused: list[str] = []

    try:
        call_publish.reinstall_held(rec / RECEIPT, state=home)
    except AppError as exc:
        refused.append(str(exc))

    assert listing(out) == []
    assert [f"{out} was replaced" in line for line in refused] == [True]
    assert listing(rec / "published") == sorted([MIC, APP])
    assert listing(home) == ["call-publish.lock"]
