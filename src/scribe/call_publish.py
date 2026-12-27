"""Move a finished call's two stems into the folder a sync client uploads, with a sidecar.

A sync client watching the recorder's own folder uploads partial copies while
the call runs, so the stems are recorded elsewhere and arrive here whole. The
sidecar names the pair and each stem's size and md5, which a reader of the
synced folder compares with the copies it sees.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import hashlib
import os
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from scribe.errors import (
    AppError,
    InputValidationError,
    NotFoundError,
    PublishBusyError,
    PublishError,
)
from scribe.gemini_stt import probe_duration
from scribe.session_terms import state_dir

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping

    from structlog.stdlib import BoundLogger

    from scribe.gemini_stt import Runner

SCHEMA = "scribe.call/1"
# Audio Hijack names a second run in the same minute "... mic 2" and "... app 2".
_RECEIPT_BASE = re.compile(r"(Call [0-9]{8} [0-9]{4})( [0-9]+)?")
STEM = re.compile(r"(Call [0-9]{8} [0-9]{4}) (mic|app)( [0-9]+)?\.mp4")
# A held original a release moved aside to check it before its delete.
_ASIDE = re.compile(r"(.+\.mp4)\.[0-9]+-[0-9a-f]{8}\.release")
PART = ".part"
HELD = "published"
RECEIPT_SUFFIX = ".published.json"
# The Drive sync client records a file's Drive item id under this extended attribute.
_ITEM_ID_XATTR = b"com.google.drivefs.item-id#S"
LOCK_SECONDS = 300.0
_RENAME_EXCL = 0x4

Side = Literal["mic", "app"]
SIDES: tuple[Side, Side] = ("mic", "app")
# What a stem needs: a copy, only its source deleted (a publish that stopped
# after its renames), or nothing.
Step = Literal["copy", "drop", "done"]

default_run: Runner = subprocess.run


def _logger() -> BoundLogger:
    return structlog.get_logger(__name__)  # pyright: ignore[reportAny]  # structlog.get_logger is Any


def _tell(write: Callable[..., object], event: str, **fields: object) -> None:
    # A log nobody reads any more (a closed stream or pipe) must not change what a run does.
    with contextlib.suppress(OSError, ValueError):
        write(event, **fields)


class StemRecord(BaseModel):
    """One stem as the sidecar describes it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    size: int = Field(ge=0)
    md5: str = Field(pattern=r"^[0-9a-f]{32}$")
    duration_ms: int = Field(gt=0)


class Stems(BaseModel):
    """The pair, by side."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mic: StemRecord
    app: StemRecord


class Sidecar(BaseModel):
    """The JSON written beside a published pair; its shape is fixed by its readers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # `schema` is taken on BaseModel, so the field carries it as its alias only.
    schema_id: Literal["scribe.call/1"] = Field(default=SCHEMA, alias="schema")
    # ISO 8601 text with a numeric offset; pydantic would write a UTC time with Z.
    start: str
    end: str
    host: str
    stems: Stems


class ReceiptStem(BaseModel):
    """Where one stem was published, and the md5 it had there."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    md5: str = Field(pattern=r"^[0-9a-f]{32}$")


class Receipt(BaseModel):
    """Left in the recorder folder before a publish deletes its sources."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mic: ReceiptStem
    app: ReceiptStem


@dataclass(frozen=True)
class _Measured:
    record: StemRecord
    birth: float | None
    atime_ns: int
    mtime_ns: int


@dataclass(frozen=True)
class _Slot:
    """Where a pair is published: its numbered names in the folder, and what each side needs."""

    finals: Mapping[Side, Path]
    sidecar: Path
    steps: Mapping[Side, Step]


def _split(mic: Path, far: Path) -> tuple[str, int]:
    mine, theirs = STEM.fullmatch(mic.name), STEM.fullmatch(far.name)
    if (
        mine is None
        or theirs is None
        or (mine[2], theirs[2]) != ("mic", "app")
        or (mine[1], mine[3]) != (theirs[1], theirs[3])
    ):
        raise InputValidationError(
            f"not the mic and app pair of one call: {mic.name!r} and {far.name!r}"
        )
    return mine[1], int(mine[3]) if mine[3] else 1


def _suffix(number: int) -> str:
    return "" if number == 1 else f" {number}"


def pair_name(mic: Path, far: Path) -> str:
    """Return the name a mic and app stem of one call share, as the sidecar is named."""
    base, number = _split(mic, far)
    return base + _suffix(number)


def birth_time(info: os.stat_result) -> float | None:
    """Return a file's birth time where the platform records one."""
    if sys.platform == "darwin":
        return info.st_birthtime
    return None


def _digest(path: Path) -> tuple[int, str]:
    # md5 because the synced folder's API reports md5Checksum, not for security.
    digest = hashlib.new("md5", usedforsecurity=False)
    size = 0
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
            size += len(block)
        # The source leaves its name on the strength of this copy, so it must be on disk first.
        os.fsync(handle.fileno())
    return size, digest.hexdigest()


def _measure(path: Path, run: Runner) -> _Measured:
    try:
        info = path.stat()
        size, md5 = _digest(path)
    except OSError as exc:
        raise PublishError(f"cannot read {path}: {exc.strerror or exc}") from exc
    if size != info.st_size:
        raise PublishError(f"{path} changed while it was read")
    duration_ms = round(probe_duration(path, run) * 1000)
    if duration_ms < 1:
        raise PublishError(f"{path} lasts under a millisecond")
    return _Measured(
        record=StemRecord(name=path.name, size=size, md5=md5, duration_ms=duration_ms),
        birth=birth_time(info),
        atime_ns=info.st_atime_ns,
        mtime_ns=info.st_mtime_ns,
    )


def _open_staging(final: Path) -> tuple[Path, int]:
    # Per run and created exclusively, so no other run's staged bytes can be
    # verified, overwritten or installed as this run's. Read-only, since a sync
    # client can wait for a file somebody holds open to write.
    part = final.with_name(f"{final.name}.{os.getpid()}-{secrets.token_hex(4)}{PART}")
    return part, os.open(part, os.O_CREAT | os.O_EXCL | os.O_RDONLY, 0o644)


def _staging(final: Path) -> Path:
    part, descriptor = _open_staging(final)
    os.close(descriptor)
    return part


def _path_of(descriptor: int) -> Path:
    # Where an open file is now, also after a folder above it was moved.
    if sys.platform == "darwin":
        name = fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024))
        return Path(os.fsdecode(name.split(b"\0", 1)[0]))
    return Path(f"/proc/self/fd/{descriptor}").readlink()


def _is_inside(path: Path, folder: os.stat_result) -> bool:
    # By file, not by name: a volume can take one name in two cases.
    real = path.resolve()
    return any(os.path.samestat(each.stat(), folder) for each in (real, *real.parents))


def _stem_staging(final: Path, home: Path) -> tuple[Path, int]:
    # A sync client can give a file its item id as soon as it sees it, an empty one
    # too, so a stem enters the folder only complete, by the rename that names it.
    # That rename needs one volume.
    folder = final.parent.stat()
    try:
        if home.stat().st_dev == folder.st_dev:
            if _is_inside(home, folder):
                raise PublishError(
                    f"cannot stage {final.name}: the state folder {home} is inside"
                    f" {final.parent}; set XDG_STATE_HOME to a folder outside it"
                )
            return _open_staging(home / final.name)
    except OSError as exc:
        reason = exc.strerror or exc
        raise PublishError(f"cannot stage {final.name} in {home}: {reason}") from exc
    _tell(_logger().warning, "staging a stem beside its name", folder=str(final.parent))
    return _open_staging(final)


@contextlib.contextmanager
def _staged_stem(final: Path, home: Path) -> Generator[Path]:
    """Yield a new .part file for a stem; at the end remove it unless it was installed.

    Raises:
        PublishError: the file cannot be removed, and no other error ended the work.
    """
    part, descriptor = _stem_staging(final, home)
    left: OSError | None = None
    try:
        yield part
    finally:
        # The open file gives its path, since a moved folder takes the file along.
        with contextlib.suppress(OSError):
            part = _path_of(descriptor)
        os.close(descriptor)
        # An installed file has its final name here, or " (deleted)" after its staging name.
        if part.suffix == PART:
            try:
                part.unlink(missing_ok=True)
            except OSError as exc:
                left = exc
                _tell(
                    _logger().error,
                    "cannot remove a staged copy",
                    path=str(part),
                    error=str(exc),
                )
    if left is not None:
        raise PublishError(f"cannot remove the staged copy {part}: {left.strerror or left}")


def _write_json(path: Path, text: str) -> None:
    part: Path | None = None
    try:
        part = _staging(path)
        with part.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        part.replace(path)
    except OSError as exc:
        if part is not None:
            part.unlink(missing_ok=True)
        raise PublishError(f"cannot write {path}: {exc.strerror or exc}") from exc


def copy_stem(source: Path, part: Path) -> None:
    """Copy a stem's bytes to its .part name."""
    shutil.copyfile(source, part)


def _stamp_times(part: Path, source: _Measured) -> None:
    if source.birth is not None:
        # macOS moves a birth time back to an mtime set earlier than it, so the
        # birth time goes in first, through the mtime, and the mtime after it.
        birth_ns = round(source.birth * 1e9)
        os.utime(part, ns=(source.atime_ns, birth_ns))
    os.utime(part, ns=(source.atime_ns, source.mtime_ns))


def _local(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).astimezone().isoformat(timespec="seconds")


def _write_sidecar(path: Path, measured: Mapping[Side, _Measured], host: str) -> None:
    mic, far = measured["mic"], measured["app"]
    start = (
        mic.birth if mic.birth is not None else mic.mtime_ns / 1e9 - mic.record.duration_ms / 1000
    )
    car = Sidecar(
        start=_local(int(start)),
        end=_local(max(mic.mtime_ns, far.mtime_ns) // 10**9),
        host=host,
        stems=Stems(mic=mic.record, app=far.record),
    )
    _write_json(path, car.model_dump_json(by_alias=True, indent=2) + "\n")


# On macOS, opening a folder that a File Provider manages can wait on a consent
# dialog with no time limit. A folder fsync adds nothing there: APFS orders
# metadata within a volume, so on the same APFS volume a source's unlink cannot
# persist ahead of the rename that installed its copy, and macOS fsync does not
# flush the drive's cache anyway.
_SYNCS_FOLDERS = sys.platform != "darwin"


def _sync_folder(folder: Path) -> None:
    # Makes the renames durable before a source is held; a platform that
    # cannot sync a folder this way leaves only the files' own sync.
    if not _SYNCS_FOLDERS:
        return
    with contextlib.suppress(OSError):
        descriptor = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


@contextlib.contextmanager
def _opened_folder(folder: Path) -> Generator[int | None]:
    # None where no folder is opened, or where this one cannot be.
    descriptor: int | None = None
    if _SYNCS_FOLDERS:
        with contextlib.suppress(OSError):
            descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield descriptor
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _same_folder(first: Path, second: Path) -> bool:
    if first.exists() and second.exists():
        return first.samefile(second)
    return first == second


@contextlib.contextmanager
def _locked(path: Path, timeout: float) -> Generator[None]:
    # One lock for every publish this user runs, so two of them never choose a
    # slot or install into one at once.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        raise PublishError(f"cannot open {path}: {exc.strerror or exc}") from exc
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise PublishBusyError(
                        f"another publish held {path} for {timeout:g} s"
                    ) from None
                time.sleep(0.1)
        yield
    finally:
        os.close(descriptor)


@cache
def _renamex_np() -> Callable[[bytes, bytes, int], int]:
    function = ctypes.CDLL(None, use_errno=True).renamex_np
    function.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    function.restype = ctypes.c_int
    renamex: Callable[[bytes, bytes, int], int] = function
    return renamex


def install_final(part: Path, final: Path, platform: str = sys.platform) -> None:
    """Give a staged file its final name, failing with FileExistsError if the name is taken.

    A rename would replace a final another run installed after this run checked.
    """
    if platform == "darwin":
        if _renamex_np()(os.fsencode(part), os.fsencode(final), _RENAME_EXCL) != 0:
            code = ctypes.get_errno()
            if code == errno.EEXIST:
                raise FileExistsError(code, os.strerror(code), str(final))
            raise OSError(code, os.strerror(code), str(final))
        return
    os.link(part, final)
    # The link is the install, so a staging name that cannot be removed fails nothing here:
    # _staged_stem tries it again, and reports it.
    with contextlib.suppress(OSError):
        part.unlink()


def _check_folder(final: Path, folder: os.stat_result) -> None:
    # A stem staged elsewhere would also enter a folder put in the place of its own.
    if not os.path.samestat(final.parent.stat(), folder):
        raise PublishError(f"{final.parent} was replaced while {final.name} was published")


def _install(part: Path, final: Path, folder: os.stat_result) -> None:
    _check_folder(final, folder)
    try:
        install_final(part, final)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        # Two mounts of one filesystem share a st_dev, and no rename or link crosses them.
        # A copy made beside the name instead would be seen before it is complete.
        raise PublishError(
            f"cannot move {final.name} from {part.parent} into {final.parent}, which is on another"
            " mount; set XDG_STATE_HOME to a folder on that mount, outside the publish folder"
        ) from exc


@cache
def _getxattr() -> Callable[..., int]:
    function = ctypes.CDLL(None, use_errno=True).getxattr
    head = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t)
    # getxattr(2) on macOS also takes a position and options, both 0 here.
    tail = (ctypes.c_uint32, ctypes.c_int) if sys.platform == "darwin" else ()
    function.argtypes = (*head, *tail)
    function.restype = ctypes.c_ssize_t
    read: Callable[..., int] = function
    return read


def drive_item_id(path: Path) -> str | None:
    """Return the Drive item id the sync client wrote on `path`, or None.

    None when the file has no such extended attribute or it cannot be read.
    """
    name = os.fsencode(path)
    # ctypes passes a path cut at its NUL byte, which names another file.
    if b"\0" in name:
        return None
    buffer = ctypes.create_string_buffer(1024)
    extra = (0, 0) if sys.platform == "darwin" else ()
    try:
        length = _getxattr()(name, _ITEM_ID_XATTR, buffer, len(buffer), *extra)
    except AttributeError:
        # A libc with no getxattr.
        return None
    if length <= 0:
        return None
    return buffer.raw[:length].decode("utf-8", errors="replace")


def short_host() -> str:
    """Return this machine's host name up to its first dot."""
    return socket.gethostname().split(".")[0]


def publish(
    mic: Path,
    far: Path,
    to: Path | None = None,
    *,
    run: Runner | None = None,
    host: str | None = None,
    state: Path | None = None,
    lock_timeout: float | None = None,
    held: dict[Side, tuple[int, int]] | None = None,
) -> tuple[Path, Path]:
    """Put a call's mic and app stems in `to` with their sidecar; return the two final paths.

    Without `to`, or with the stems' own folder, nothing moves and the sidecar
    is written beside them. Otherwise both stems arrive whole or neither does,
    under the first number from the stems' own that holds no other recording,
    and a source is held in `published/` beside it, never deleted, once both
    copies and the sidecar are in place. A run after one that stopped partway
    finishes its work. Runs wait on one lock in `state` (scribe's state
    directory) and give up after `lock_timeout`. No stem is copied while `state`
    is inside `to`, unless on another volume, and none is published where `to` is
    another mount of the volume `state` is on. A given `held` dict receives,
    for each side whose source was held, that file's device and inode.
    """
    base, number = _split(mic, far)
    sources: dict[Side, Path] = {"mic": mic.absolute(), "app": far.absolute()}
    folder = sources["mic"].parent.resolve()
    if not _same_folder(sources["app"].parent.resolve(), folder):
        raise InputValidationError(f"{mic.name!r} and {far.name!r} are in different folders")
    probe = run if run is not None else default_run
    machine = host if host is not None else short_host()
    target = folder if to is None else to.expanduser().resolve()
    home = state if state is not None else state_dir(os.environ, home=Path.home())
    wait = lock_timeout if lock_timeout is not None else LOCK_SECONDS
    with _locked(home / "call-publish.lock", wait):
        if _same_folder(target, folder):
            measured: dict[Side, _Measured] = {s: _measure(sources[s], probe) for s in SIDES}
            name = base + _suffix(number)
            _write_sidecar(folder / f"{name}.json", measured, machine)
            _tell(
                _logger().info, "call sidecar written", call=name, folder=str(folder), moved=False
            )
            return folder / mic.name, folder / far.name
        receipt = folder / f"{base}{_suffix(number)}.published.json"
        return _publish_into(target, base, number, sources, receipt, probe, machine, home, held)


def _publish_into(
    target: Path,
    base: str,
    number: int,
    sources: Mapping[Side, Path],
    receipt: Path,
    probe: Runner,
    machine: str,
    home: Path,
    held: dict[Side, tuple[int, int]] | None = None,
) -> tuple[Path, Path]:
    folder = _lstat(target)
    if folder is None or not stat.S_ISDIR(folder.st_mode):
        raise NotFoundError(f"no folder {target} to publish into")
    measured: dict[Side, _Measured] = {
        side: _measure(sources[side], probe) for side in SIDES if sources[side].exists()
    }
    present: dict[Side, StemRecord] = {side: found.record for side, found in measured.items()}
    if len(present) == len(SIDES):
        slot = _choose_slot(target, base, number, present)
    else:
        slot = _receipt_slot(receipt, target, base, present)
    finals = slot.finals
    log = _logger().bind(call=slot.sidecar.stem, folder=str(target))
    if all(step == "done" for step in slot.steps.values()) and slot.sidecar.exists():
        _tell(log.info, "call already published")
        return finals["mic"], finals["app"]
    for side in SIDES:
        if slot.steps[side] == "done":
            measured[side] = _measure(finals[side], probe)
        # The sidecar names the published file, which a taken name renumbers.
        named = measured[side].record.model_copy(update={"name": finals[side].name})
        measured[side] = replace(measured[side], record=named)

    copying: list[Side] = [side for side in SIDES if slot.steps[side] == "copy"]
    with _opened_folder(target) as opened:
        _move(copying, sources, finals, measured, home, folder, opened)
    _write_sidecar(slot.sidecar, measured, machine)
    _sync_folder(target)
    leaving: list[Side] = [side for side in SIDES if slot.steps[side] != "done"]
    if not leaving:
        _tell(log.info, "call sidecar written", moved=False)
        return finals["mic"], finals["app"]
    # Another run can install its own pair between this run's check and rename,
    # so a source goes only while its own bytes sit at the final it names.
    ours = all(_md5_of(finals[side]) == measured[side].record.md5 for side in leaving)
    if not (ours and slot.sidecar.exists()):
        raise PublishError(f"the stems in {target} are not this call's; kept the sources")
    ticket = Receipt(
        mic=ReceiptStem(path=str(finals["mic"]), md5=measured["mic"].record.md5),
        app=ReceiptStem(path=str(finals["app"]), md5=measured["app"].record.md5),
    )
    _write_json(receipt, ticket.model_dump_json(indent=2) + "\n")
    _sync_folder(receipt.parent)
    for side in leaving:
        # A copy in a synced folder is not yet an upload: the sync client can
        # cancel it and delete the copy, so the original is held, never deleted.
        try:
            identity = _hold(sources[side])
        except OSError as exc:
            _tell(
                log.error,
                "cannot hold a published source",
                path=str(sources[side]),
                error=str(exc),
            )
        else:
            if held is not None:
                held[side] = identity
    _tell(log.info, "call published", copied=copying)
    return finals["mic"], finals["app"]


def _hold(source: Path) -> tuple[int, int]:
    """Move a published original into `published/` beside it, under its own name.

    A different file already held under the name stays, and the source stays too.
    Returns the device and inode of the file held.
    """
    held = source.parent / HELD
    held.mkdir(exist_ok=True)
    # A link could lead back here or into the synced folder, so only a real folder holds.
    if held.is_symlink():
        raise OSError(errno.ENOTDIR, "published is a link, not a folder", str(held))
    final = held / source.name
    # Linux links a symlink itself, whose relative target would dangle from
    # published/, so a symlinked stem is held as the file it names.
    original = source.resolve(strict=True)
    with contextlib.suppress(FileExistsError):
        os.link(original, final)
    # A run that stopped between its link and its unlink finds the same file here;
    # any other file under the name, a symlink included, keeps the source.
    found = original.lstat()
    if not os.path.samestat(final.lstat(), found):
        raise OSError(errno.EEXIST, "another file is held under the name", str(final))
    source.unlink()
    return found.st_dev, found.st_ino


def reinstall_held(
    receipt: Path, *, state: Path | None = None, lock_timeout: float | None = None
) -> list[Side]:
    """Copy each published stem of `receipt` that is gone back from its held original.

    A held original is `published/<recorder name>` beside the receipt. It is copied only
    where the receipt's path holds nothing, and only when its md5 is the receipt's; the
    held originals stay. A receipt whose name holds no call installs nothing.
    Return the sides installed. Runs wait on the `publish` lock.

    Raises:
        PublishError: the receipt is unreadable, a stem could not be installed, or the
            staged copy of an installed one could not be removed.
    """
    base = _RECEIPT_BASE.fullmatch(receipt.name.removesuffix(RECEIPT_SUFFIX))
    if base is None:
        return []
    home = state if state is not None else state_dir(os.environ, home=Path.home())
    wait = lock_timeout if lock_timeout is not None else LOCK_SECONDS
    installed: list[Side] = []
    with _locked(home / "call-publish.lock", wait):
        # Read under the lock, so a publish that replaced the receipt meanwhile is the one obeyed.
        ticket = _read_receipt(receipt)
        _take_back_asides(receipt.parent / HELD)
        stems: dict[Side, ReceiptStem] = {"mic": ticket.mic, "app": ticket.app}
        for side in SIDES:
            final = Path(stems[side].path)
            if final.is_symlink() or final.exists():
                continue
            held = _held_original(receipt.parent / HELD, base, side, stems[side].md5)
            if held is None:
                continue
            if not _install_again(held, side, receipt, ticket, home):
                continue
            _tell(_logger().info, "call stem installed again", side=side, path=str(final))
            installed.append(side)
    return installed


def release_held(
    receipt: Path, *, state: Path | None = None, lock_timeout: float | None = None
) -> list[Path]:
    """Delete the held originals of `receipt` once Drive holds both of its stems.

    Both published stems the receipt names must carry a Drive item id and have the
    receipt's md5; otherwise the originals stay. Only a held original whose md5 is the
    receipt's is deleted. A receipt whose name holds no call deletes nothing.
    Return the paths deleted. Runs wait on the `publish` lock.

    Raises:
        PublishError: the receipt is unreadable, published/ is a link or cannot be opened,
            or a file could not be read or deleted.
    """
    base = _RECEIPT_BASE.fullmatch(receipt.name.removesuffix(RECEIPT_SUFFIX))
    if base is None:
        return []
    home = state if state is not None else state_dir(os.environ, home=Path.home())
    wait = lock_timeout if lock_timeout is not None else LOCK_SECONDS
    with _locked(home / "call-publish.lock", wait):
        # Read under the lock, so a publish that replaced the receipt meanwhile is the one obeyed.
        ticket = _read_receipt(receipt)
        _take_back_asides(receipt.parent / HELD)
        stems: dict[Side, ReceiptStem] = {"mic": ticket.mic, "app": ticket.app}
        finals: dict[Side, Path] = {side: Path(stems[side].path) for side in SIDES}
        seen: dict[Side, os.stat_result] = {}
        for side in SIDES:
            info = _synced(finals[side])
            if info is None:
                return []
            seen[side] = info
        found: dict[Side, Path | None] = {
            s: _held_original(receipt.parent / HELD, base, s, stems[s].md5) for s in SIDES
        }
        held: dict[Side, Path] = {s: path for s, path in found.items() if path is not None}
        # Looked for before the stems are read, so a sweep after the release downloads neither
        # from Drive again; a stem published into published/ itself is no held original of it.
        if not held or any(
            _published_beside(p) or _same_file(p, seen[s]) for p in held.values() for s in SIDES
        ):
            return []
        if any(_md5_of(finals[side]) != stems[side].md5 for side in SIDES):
            return []

        def confirmed() -> bool:
            # Drive can cancel an upload after its stem was checked, so both are checked again
            # last, each stem's file after every item id, as a lookup can take its time.
            synced = all(drive_item_id(finals[s]) is not None for s in SIDES)
            return synced and all(_same_file(finals[s], seen[s]) for s in SIDES)

        md5s: dict[Side, str] = {side: stems[side].md5 for side in SIDES}
        return _delete_held(receipt.parent / HELD, held, md5s, confirmed)


def unconfirmed_held(
    receipt: Path, *, now_ns: int | None = None
) -> tuple[str, int, list[Side]] | None:
    """Return what a held pair of `receipt` waits for, or None when no pair is held.

    A pair is held while the folder `published/` beside the receipt holds a file under a
    spelling of the receipt's mic name with the receipt's md5 that is no published stem. A
    published stem is a file a readable sidecar beside it records under its name and md5, or
    either stem of the receipt. The result is the first held file's name, the whole hours since
    the receipt's modification time (0 for one dated ahead of `now_ns`), and the sides not
    confirmed by Drive: a published stem that is no regular file with a Drive item id, or has
    an md5 other than the receipt's. The sides are empty when both are confirmed.

    Raises:
        PublishError: the receipt is unreadable or a published stem cannot be read.
    """
    base = _RECEIPT_BASE.fullmatch(receipt.name.removesuffix(RECEIPT_SUFFIX))
    # A link holds nothing (see _hold), and one back to the recorder folder finds its originals.
    if base is None or (receipt.parent / HELD).is_symlink():
        return None
    ticket = _read_receipt(receipt)
    stems: dict[Side, ReceiptStem] = {"mic": ticket.mic, "app": ticket.app}
    finals: dict[Side, Path] = {side: Path(stems[side].path) for side in SIDES}

    def published(path: Path) -> bool:
        # A stem published into published/ itself is no held original of it, as in the release.
        # The stems are looked at only for a file found, so nothing held reads nothing in Drive.
        if _named_beside(path, ticket.mic.md5):
            return True
        infos = (_lstat(final) for final in finals.values())
        return any(info is not None and _same_file(path, info) for info in infos)

    # A published stem can take a spelling of the call, so the search goes on past one.
    found = _held_originals(receipt.parent / HELD, base, "mic", ticket.mic.md5)
    held = next((path for path in found if not published(path)), None)
    if held is None:
        return None
    sides: list[Side] = [
        side
        for side in SIDES
        if _synced(finals[side]) is None or _md5_of(finals[side]) != stems[side].md5
    ]
    now = time.time_ns() if now_ns is None else now_ns
    hours = max(0, now - receipt.stat().st_mtime_ns) // (3600 * 10**9)
    return held.name, hours, sides


def _delete_held(
    folder: Path,
    held: Mapping[Side, Path],
    md5s: Mapping[Side, str],
    confirmed: Callable[[], bool],
) -> list[Path]:
    try:
        # Not following a link, so a published/ that leads elsewhere deletes nothing there.
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise PublishError(f"cannot open {folder}: {exc.strerror or exc}") from exc
    # Each held original is moved aside, so the file checked is the file deleted whatever takes
    # its name meanwhile, and none goes before every one is read and Drive's stems are checked
    # after that; a file that fails the check gets its name back.
    asides: dict[Side, str] = {}
    deleted: list[Path] = []
    try:
        for side, path in held.items():
            aside = f"{path.name}.{os.getpid()}-{secrets.token_hex(4)}.release"
            os.rename(path.name, aside, src_dir_fd=descriptor, dst_dir_fd=descriptor)
            asides[side] = aside
        read: dict[Side, tuple[str, os.stat_result]] = {
            side: _md5_at(descriptor, aside) for side, aside in asides.items()
        }
        confirmed_last = confirmed()
        for side, (md5, info) in read.items():
            # A writer that kept the file open can add to it after it was read.
            now = os.stat(asides[side], dir_fd=descriptor, follow_symlinks=False)
            if confirmed_last and md5 == md5s[side] and _unchanged(now, info):
                os.unlink(asides[side], dir_fd=descriptor)
                del asides[side]
                _tell(_logger().info, "call held original deleted", side=side, path=str(held[side]))
                deleted.append(held[side])
    except OSError as exc:
        raise PublishError(
            f"cannot delete a held original in {folder}: {exc.strerror or exc}"
        ) from exc
    finally:
        for side, aside in asides.items():
            _take_back(descriptor, aside, held[side].name)
        os.close(descriptor)
    return deleted


def _take_back_asides(folder: Path) -> None:
    # A release that failed or stopped while a held original had its aside name leaves it
    # there, where no lookup of a held original finds it.
    try:
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return
    try:
        for name in os.listdir(descriptor):  # noqa: PTH208  # lists an open folder, not a path
            if (aside := _ASIDE.fullmatch(name)) is not None:
                _take_back(descriptor, name, aside[1])
    finally:
        os.close(descriptor)


def _take_back(folder: int, aside: str, name: str) -> None:
    # A link replaces no file that took the name meanwhile, and the aside name goes only once
    # the name is the same file; what fails here is tried again by the next sweep.
    with contextlib.suppress(OSError):
        with contextlib.suppress(FileExistsError):
            os.link(aside, name, src_dir_fd=folder, dst_dir_fd=folder, follow_symlinks=False)
        both = (os.stat(n, dir_fd=folder, follow_symlinks=False) for n in (aside, name))
        if os.path.samestat(*both):
            os.unlink(aside, dir_fd=folder)


def _md5_at(folder: int, name: str) -> tuple[str, os.stat_result]:
    # A FIFO under the name would wait for a writer forever, so the open does not wait.
    descriptor = os.open(name, os.O_RDONLY | os.O_NONBLOCK, dir_fd=folder)
    try:
        info = os.fstat(descriptor)
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            digest = hashlib.file_digest(handle, lambda: hashlib.md5(usedforsecurity=False))
            return digest.hexdigest(), info
    finally:
        os.close(descriptor)


def held_by_receipt(receipt: Path) -> list[tuple[Side, Path]]:
    """Return each held original of `receipt`'s call that is under `published/` beside it.

    An original is found as reinstall finds one: a regular file under a spelling of the
    receipt's call whose md5 is the receipt's. Every such file is returned, since a published
    copy can take the receipt's spelling ahead of the recorder's own. A regular file there whose
    md5 cannot be read is returned too, since it can be the original. A receipt that cannot be
    read or names no call adds nothing, and a file or listing that cannot be read ends only
    its own check. Nothing is changed.
    """
    base = _RECEIPT_BASE.fullmatch(receipt.name.removesuffix(RECEIPT_SUFFIX))
    if base is None:
        return []
    try:
        ticket = _read_receipt(receipt)
    except PublishError:
        return []
    stems: dict[Side, ReceiptStem] = {"mic": ticket.mic, "app": ticket.app}
    found: list[tuple[Side, Path]] = []
    for side in SIDES:
        try:
            for path in _spellings(receipt.parent / HELD, base, side):
                # Each file on its own, so one that cannot be read hides no other.
                try:
                    if _holds(path, stems[side].md5):
                        found.append((side, path))
                except PublishError:
                    found.append((side, path))
                except OSError:
                    continue
        except OSError:
            continue
    return found


def _held_original(folder: Path, call: re.Match[str], side: Side, md5: str) -> Path | None:
    return next(_held_originals(folder, call, side, md5), None)


def _held_originals(folder: Path, call: re.Match[str], side: Side, md5: str) -> Iterator[Path]:
    return (path for path in _spellings(folder, call, side) if _holds(path, md5))


def _spellings(folder: Path, call: re.Match[str], side: Side) -> Iterator[Path]:
    # The receipt's own spelling comes first and needs no listing of the folder, which can be
    # refused; a recorder name can also spell its number "02", which the receipt gives as " 2".
    named = folder / f"{call[1]} {side}{call[2] or ''}.mp4"
    yield named
    try:
        names = sorted(folder.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return
    want = (call[1], side, int(call[2] or 1))
    for path in names:
        stem = STEM.fullmatch(path.name)
        if stem is None or path == named or (stem[1], stem[2], int(stem[3] or 1)) != want:
            continue
        yield path


def _holds(path: Path, md5: str) -> bool:
    return not path.is_symlink() and path.is_file() and _md5_of(path) == md5


def _published_beside(path: Path) -> bool:
    # Every publish writes a sidecar beside its stems, so a name with one is a published stem.
    stem = STEM.fullmatch(path.name)
    if stem is None:
        return True
    sidecar = path.with_name(f"{stem[1]}{_suffix(int(stem[3] or 1))}.json")
    return sidecar.is_symlink() or sidecar.exists()


def _named_beside(path: Path, md5: str) -> bool:
    # A recorder's "mic 02" maps to the sidecar name of another call's "mic 2", and a sidecar
    # can outlive its recording, so the sidecar beside a file makes it a published stem only
    # when it records the file's name with `md5`, the file's own; one unread records nothing.
    stem = STEM.fullmatch(path.name)
    if stem is None:
        return True
    sidecar = path.with_name(f"{stem[1]}{_suffix(int(stem[3] or 1))}.json")
    try:
        stems = Sidecar.model_validate_json(_read_regular(sidecar)).stems
    except (OSError, ValidationError):
        return False
    return any(each.name == path.name and each.md5 == md5 for each in (stems.mic, stems.app))


def _synced(final: Path) -> os.stat_result | None:
    # The lstat of a regular file with a Drive item id, taken before it is read.
    info = _lstat(final)
    if info is None or not stat.S_ISREG(info.st_mode) or drive_item_id(final) is None:
        return None
    return info


def _same_file(path: Path, before: os.stat_result) -> bool:
    now = _lstat(path)
    return now is not None and _unchanged(now, before)


def _lstat(path: Path) -> os.stat_result | None:
    # None for a path that names no file; a failure to look is reported, not taken for one.
    try:
        return path.lstat()
    except (FileNotFoundError, NotADirectoryError, ValueError):
        # ValueError: a receipt path holding a NUL byte.
        return None
    except OSError as exc:
        raise PublishError(f"cannot read {path}: {exc.strerror or exc}") from exc


def _unchanged(now: os.stat_result, before: os.stat_result) -> bool:
    # A file replaced or rewritten since `before` has another inode, size, mtime or ctime; a
    # rewrite that puts its mtime back still moves its ctime.
    times = (now.st_size, now.st_mtime_ns, now.st_ctime_ns)
    same = times == (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    return same and os.path.samestat(now, before)


def _own_slot(receipt: Path, ticket: Receipt, side: Side) -> None:
    # A publish of another recording can take the names of stems Drive deleted, so the
    # slot is this receipt's only while its other stem and its sidecar, where left, are.
    mic, far = Path(ticket.mic.path), Path(ticket.app.path)
    other, md5 = (far, ticket.app.md5) if side == "mic" else (mic, ticket.mic.md5)
    try:
        if other.is_symlink() or _md5_of(other) not in (None, md5):
            raise PublishError(f"{other} is another recording than {receipt} names")
        sidecar = mic.parent / f"{pair_name(mic, far)}.json"
        stems = Sidecar.model_validate_json(_read_regular(sidecar)).stems
    except FileNotFoundError:
        return
    except (InputValidationError, OSError, ValueError) as exc:
        reason = " ".join(str(exc).split())
        raise PublishError(f"cannot tell whose stems {receipt} names: {reason}") from exc
    if (stems.mic.md5, stems.app.md5) != (ticket.mic.md5, ticket.app.md5):
        raise PublishError(f"{sidecar} names another recording than {receipt}")


def _install_again(held: Path, side: Side, receipt: Path, ticket: Receipt, home: Path) -> bool:
    stem = ticket.mic if side == "mic" else ticket.app
    final = Path(stem.path)
    try:
        folder = final.parent.stat()
        _own_slot(receipt, ticket, side)
        with _staged_stem(final, home) as part:
            copy_stem(held, part)
            if _digest(part)[1] != stem.md5:
                raise PublishError(f"the copy of {held} for {final} does not match its receipt")
            # Both ways of installing keep the staged file's inode.
            inode = part.stat().st_ino
            _install(part, final, folder)
            try:
                _check_folder(final, folder)
            except PublishError:
                _uninstall({side: inode}, {side: final}, None)
                raise
    except FileExistsError:
        # Something other than a publish put a file at the name after the check; it stays.
        return False
    except OSError as exc:
        raise PublishError(f"cannot install {final} again: {exc.strerror or exc}") from exc
    except ValueError as exc:
        # A receipt path holding a NUL byte, which the message leaves out.
        raise PublishError(f"a path in the receipt names no file: {exc}") from exc
    return True


def _choose_slot(target: Path, base: str, number: int, present: Mapping[Side, StemRecord]) -> _Slot:
    # A final name is never overwritten: a pair whose names are taken by other
    # recordings goes under the next number, as Audio Hijack would name it.
    while True:
        suffix = _suffix(number)
        finals: dict[Side, Path] = {side: target / f"{base} {side}{suffix}.mp4" for side in SIDES}
        steps: dict[Side, Step] = {}
        for side in SIDES:
            if not finals[side].exists():
                steps[side] = "copy"
            elif _same_content(finals[side], present[side]):
                steps[side] = "drop"
        if len(steps) == len(SIDES):
            return _Slot(finals=finals, sidecar=target / f"{base}{suffix}.json", steps=steps)
        number += 1


def _receipt_slot(
    receipt: Path, target: Path, base: str, present: Mapping[Side, StemRecord]
) -> _Slot:
    # A missing source was published only where its receipt says, with the md5
    # it had: a file that merely carries its name may be another call's.
    ticket = _read_receipt(receipt)
    finals: dict[Side, Path] = {"mic": Path(ticket.mic.path), "app": Path(ticket.app.path)}
    md5s: dict[Side, str] = {"mic": ticket.mic.md5, "app": ticket.app.md5}
    try:
        published, number = _split(finals["mic"], finals["app"])
    except InputValidationError as exc:
        raise PublishError(f"published copy not found: {receipt} names no pair") from exc
    if published != base or not all(_same_folder(f.parent, target) for f in finals.values()):
        raise PublishError(f"published copy not found: {receipt} names no pair in {target}")
    steps: dict[Side, Step] = {}
    for side in SIDES:
        want = present.get(side)
        if want is None:
            if _md5_of(finals[side]) != md5s[side]:
                raise PublishError(f"published copy not found: {finals[side]} is gone or changed")
            steps[side] = "done"
        elif want.md5 != md5s[side]:
            raise PublishError(f"{receipt} names another recording than {want.name}")
        elif not finals[side].exists():
            steps[side] = "copy"
        elif _same_content(finals[side], want):
            steps[side] = "drop"
        else:
            raise PublishError(f"{finals[side]} differs from its source")
    return _Slot(finals=finals, sidecar=target / f"{base}{_suffix(number)}.json", steps=steps)


def _read_receipt(receipt: Path) -> Receipt:
    try:
        return Receipt.model_validate_json(_read_regular(receipt))
    except FileNotFoundError as exc:
        raise PublishError(f"published copy not found: no receipt at {receipt}") from exc
    except (OSError, ValidationError) as exc:
        reason = " ".join(str(exc).split())
        raise PublishError(f"published copy not found: unreadable {receipt}: {reason}") from exc


def _read_regular(path: Path) -> bytes:
    # A FIFO under the name would wait for a writer forever, so the open does not wait.
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        # Checked before fdopen, which refuses a folder without closing the descriptor.
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        os.set_blocking(descriptor, True)
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(descriptor)


def _md5_of(final: Path) -> str | None:
    try:
        return _digest(final)[1]
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise PublishError(f"cannot read {final}: {exc.strerror or exc}") from exc


def _same_content(final: Path, source: StemRecord) -> bool:
    try:
        if final.stat().st_size != source.size:
            return False
        return _digest(final) == (source.size, source.md5)
    except OSError as exc:
        raise PublishError(f"cannot read {final}: {exc.strerror or exc}") from exc


def _followed(final: Path, inode: int, opened: int | None) -> Path:
    # A folder moved after an install took that stem along.
    if opened is not None:
        with contextlib.suppress(OSError):
            path = _path_of(opened) / final.name
            if path.stat().st_ino == inode:
                return path
    return final


def _uninstall(
    installed: Mapping[Side, int], finals: Mapping[Side, Path], opened: int | None
) -> None:
    # A final name is never left for one side only. Only a final this run
    # installed goes, and only while it is still that file; its source is
    # still in place.
    for side, inode in installed.items():
        final = _followed(finals[side], inode, opened)
        try:
            if final.stat().st_ino == inode:
                final.unlink()
        except OSError as undo:
            _tell(_logger().error, "cannot take a stem back", path=str(final), error=str(undo))


def _move(
    copying: list[Side],
    sources: Mapping[Side, Path],
    finals: Mapping[Side, Path],
    measured: Mapping[Side, _Measured],
    home: Path,
    folder: os.stat_result,
    opened: int | None,
) -> None:
    parts: dict[Side, Path] = {}
    installed: dict[Side, int] = {}
    try:
        with contextlib.ExitStack() as staged:
            for side in copying:
                parts[side] = staged.enter_context(_staged_stem(finals[side], home))
                copy_stem(sources[side], parts[side])
                if _digest(parts[side]) != (measured[side].record.size, measured[side].record.md5):
                    raise PublishError(f"the copy of {sources[side]} does not match it")
            for side in copying:
                _stamp_times(parts[side], measured[side])
            for side in copying:
                if finals[side].exists():
                    raise InputValidationError(f"{finals[side]} appeared while publishing")
                # Both ways of installing keep the staged file's inode.
                inode = parts[side].stat().st_ino
                try:
                    _install(parts[side], finals[side], folder)
                except FileExistsError as exc:
                    raise InputValidationError(f"{finals[side]} appeared while publishing") from exc
                installed[side] = inode
            # The sidecar goes only beside the stems.
            for side in SIDES:
                _check_folder(finals[side], folder)
    except (OSError, AppError) as exc:
        _uninstall(installed, finals, opened)
        if isinstance(exc, AppError):
            raise
        target = finals["mic"].parent
        raise PublishError(f"cannot publish into {target}: {exc.strerror or exc}") from exc
