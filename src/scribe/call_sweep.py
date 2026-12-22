"""Find the calls a recorder folder left unfinished, for `scribe call-sweep`."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn, cast

from pydantic import ValidationError

from scribe.call_publish import STEM, Receipt
from scribe.schema import Transcript
from scribe.writers import MERGE_STAMP_LINE, to_markdown

if TYPE_CHECKING:
    from pathlib import Path

# A mic stem modified within this long may belong to a call still being recorded.
AGE_SECONDS = 600
# A receipt older than this is no longer retried.
RECEIPT_SECONDS = 7 * 86400
RECEIPT_SUFFIX = ".published.json"
_RECEIPT_BASE = re.compile(r"(Call [0-9]{8} [0-9]{4})( [0-9]+)?")
# A file's inode, size and modification time.
type _Fingerprint = tuple[int, int, int]


@dataclass(frozen=True)
class Unfinished:
    """One call to finish: its stems, and whether they are still in the recorder folder."""

    mic: Path
    app: Path
    stranded: bool
    # The receipt a published call was found by.
    receipt: Path | None = None
    # The merge and speakers file a published call was found with: its failed speaker pass runs
    # again only while both are those files, so a merge or pass run since, by call-finish or by
    # the job of another receipt of the call, is not followed by another in the same sweep.
    seen: tuple[_Fingerprint | None, _Fingerprint | None] | None = None


def find(folder: Path, *, now_ns: int, recording: bool) -> list[Unfinished]:
    """Return the unfinished calls of `folder`: stranded pairs, then unmerged published ones.

    `now_ns` is the time in nanoseconds since the epoch. `recording` says the call-watch session
    is mid-call, which leaves stranded pairs alone.

    Raises:
        OSError: `folder` cannot be listed.
    """
    names = sorted(folder.iterdir())
    found: list[Unfinished] = []
    for path in names:
        match = STEM.fullmatch(path.name)
        if match is None or match[2] != "mic":
            continue
        job = Unfinished(path, folder / f"{match[1]} app{match[3] or ''}.mp4", stranded=True)
        if due(job, now_ns=now_ns, recording=recording):
            found.append(job)
    for path in names:
        # Checked before the parse so the receipts of old calls are not read.
        if not path.name.endswith(RECEIPT_SUFFIX) or not _receipt_due(path, now_ns=now_ns):
            continue
        try:
            ticket = Receipt.model_validate_json(path.read_bytes())
        except (OSError, ValidationError):
            continue
        mic = folder / ticket.mic.path
        job = Unfinished(
            mic, folder / ticket.app.path, stranded=False, receipt=path, seen=_seen(mic)
        )
        if due(job, now_ns=now_ns, recording=recording):
            found.append(job)
    return found


def due(job: Unfinished, *, now_ns: int, recording: bool) -> bool:
    """Say whether `job` is still to finish, by the rules `find` chose it by, looked at now.

    Both stems must be files. A stranded pair also needs a mic stem `AGE_SECONDS` old and no
    call being recorded; a published one, a receipt at most `RECEIPT_SECONDS` old whose own mic
    source is gone, and no `.merged.md` newer than its receipt.
    """
    mtime = _file_mtime(job.mic)
    if mtime is None or _file_mtime(job.app) is None:
        return False
    if job.stranded:
        return not recording and now_ns - mtime >= AGE_SECONDS * 10**9
    return job.receipt is not None and _receipt_due(job.receipt, now_ns=now_ns) and not _merged(job)


def _receipt_due(receipt: Path, *, now_ns: int) -> bool:
    base = _RECEIPT_BASE.fullmatch(receipt.name.removesuffix(RECEIPT_SUFFIX))
    mtime = _file_mtime(receipt)
    # A receipt beside its own mic source belongs to a stranded pair.
    return (
        base is not None
        and mtime is not None
        and now_ns - mtime <= RECEIPT_SECONDS * 10**9
        and gone(receipt.parent / f"{base[1]} mic{base[2] or ''}.mp4")
    )


def gone(path: Path) -> bool:
    """Say whether `path` is known to be absent: one that cannot be looked at may still be there."""
    try:
        path.stat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def _seen(mic: Path) -> tuple[_Fingerprint | None, _Fingerprint | None]:
    merged, speakers = mic.with_suffix(".merged.json"), mic.with_suffix(".merged.speakers.json")
    return _fingerprint(merged), _fingerprint(speakers)


def _fingerprint(path: Path) -> _Fingerprint | None:
    # A file replaced has a new inode; one written in place, a new size or modification time.
    try:
        found = path.stat()
    except (OSError, ValueError):
        return None
    return found.st_ino, found.st_size, found.st_mtime_ns


def _file_mtime(path: Path) -> int | None:
    # Another call's publish can delete a file between the listing and this look, and a path that
    # cannot be looked at holds back only its own call. Whole nanoseconds, since a float of seconds
    # rounds an age 1 ns short of a bound onto it.
    try:
        found = path.stat()
    except (OSError, ValueError):
        return None
    return found.st_mtime_ns if stat.S_ISREG(found.st_mode) else None


def unrendered(job: Unfinished) -> bool:
    """Say whether `job`'s merge is done and its turns are not, a call call-finish skips."""
    return finished(job.mic.with_suffix(".merged.json"), job.mic, job.receipt) and not _merged(job)


def _merged(job: Unfinished) -> bool:
    output = job.mic.with_suffix(".merged.md")
    # A `.merged.md` rendered again from the old `.merged.json` after the mic was replaced is
    # newer than the mic, so only the `.merged.json` it came from shows the replacement. A
    # wordless call has no `.merged.json`, and its `.merged.md` alone decides. `_file_mtime`
    # looks for it because `is_file()` raises on a name too long to look at.
    merged = job.mic.with_suffix(".merged.json")
    if _file_mtime(merged) is not None and not finished(merged, job.mic, job.receipt):
        return False
    # A failed speaker pass leaves the markdown not done while its merge and speakers file are
    # the ones the call was found with. Only with a merge: call-finish would transcribe a call
    # with none.
    speakers = job.mic.with_suffix(".merged.speakers.json")
    if (
        _file_mtime(merged) is not None
        and _seen(job.mic) == job.seen
        and _speakers_failed(speakers)
    ):
        return False
    return (
        finished(output, job.mic, job.receipt)
        and not aliased(job, output)
        and not _of_another_merge(output, merged)
    )


def _of_another_merge(output: Path, merged: Path) -> bool:
    """Say whether `output` names, in its merge stamp, a file other than the one at `merged`.

    A render of an earlier merge that lands late is newer than every other file, so its mtime
    does not show it. With no stamp, or no merge to read, there is nothing to compare: False.
    """
    try:
        stamp = MERGE_STAMP_LINE.search(_read_file(output))
        return (
            stamp is not None
            and stamp[1] != hashlib.sha256(_read_file(merged)).hexdigest().encode()
        )
    except (OSError, ValueError):
        return False


def _speakers_failed(path: Path) -> bool:
    """Say whether the speakers file `path` lists chunks of the speaker pass that failed."""
    return bool(failed_chunks(path))


def failed_chunks(path: Path) -> list[object]:
    """Return the chunks of the speaker pass the speakers file `path` lists as failed.

    One that is absent, unreadable or not such a list says none failed, as a call whose pass
    never ran does.
    """
    try:
        loaded = cast("object", json.loads(_read_file(path), parse_constant=_not_json))
    # json raises RecursionError, not ValueError, on a file nested deeper than it can decode.
    except (OSError, ValueError, RecursionError):
        return []
    if not isinstance(loaded, dict):
        return []
    failed = cast("dict[str, object]", loaded).get("chunks_failed")
    return cast("list[object]", failed) if isinstance(failed, list) else []


def _not_json(constant: str) -> NoReturn:
    # json reads NaN, Infinity and -Infinity as numbers, but no JSON file holds them.
    raise ValueError(f"{constant} is not JSON")


def aliased(job: Unfinished, output: Path) -> str | None:
    """Return "MIC" or "APP" when `output` is the same file as that stem of `job`, else None.

    A link at the path of a step's output makes the recording the output, newer than the receipt
    when the recorder's clock ran ahead; such an output is never a step's, so no step runs for it.
    """
    for label, stem in (("MIC", job.mic), ("APP", job.app)):
        try:
            if output.samefile(stem):
                return label
        except (OSError, ValueError):
            continue
    return None


def finished(output: Path, mic: Path, receipt: Path | None) -> bool:
    """Say whether `output` is a file a step wrote after the call was published.

    It is newer than `receipt` when the call has one, else newer than `mic`: a mic stem whose
    recorder clock ran ahead keeps that mtime through publish, and a call published again
    after its outputs has a receipt newer than they are. With a receipt, a `mic` newer than
    `output` counts only when the mic is still the one the call was built from: a mic replaced
    after the outputs has new bytes, a mic whose clock ran ahead has the same. The sha256 of
    the mic track's source in the mic's `.merged.json` says what it was built from, so a mic a
    redo built from counts and the receipt's bytes put back after that redo do not; a markdown
    whose `.merged.turns.json` was built from other mic bytes was not rendered from it and does
    not count, one that is the markdown of a `.merged.turns.json` built from the mic counts
    whatever its mtime, and no other output older than that `.merged.json` counts. With no such
    sha256 (no `.merged.json`, an unreadable one, not exactly one mic track, or a mic track with
    no sha256) the mic's md5 must still be the receipt's. An output whose mic cannot be read is
    not finished, and neither is one whose receipt cannot be read when the receipt's md5 decides.
    """
    if receipt is None:
        return _newer(output, mic)
    if not _newer(output, receipt):
        return False
    try:
        if mic.stat().st_mtime_ns <= output.stat().st_mtime_ns:
            return True
        merged = mic.with_suffix(".merged.json")
        built = _built_from(_transcript(merged))
        if built is not None:
            return _rendered_from(output, merged, built) and _sha256(mic) == built
        ticket = Receipt.model_validate_json(receipt.read_bytes())
        return _md5(mic) == ticket.mic.md5
    # A pydantic ValidationError is a ValueError, as is a path with a NUL.
    except (OSError, ValueError):
        return False


def _rendered_from(output: Path, merged: Path, built: str) -> bool:
    """Say whether `output` was rendered from `merged`, whose mic track's sha256 is `built`.

    The `.merged.turns.json` a render writes with its markdown keeps the merge's tracks, so a
    markdown beside one of another merge does not count, and the rendering of one of `merged`
    does whatever the clock dated either file: turns writes the markdown after that file and
    voices apply before it. Another output counts when it is not older than `merged`: a turns
    JSON of the same bytes that it does not render may be older than a markdown of another merge.
    """
    if output == merged:
        return True
    turns = _transcript(merged.with_suffix(".turns.json"))
    rendered = _built_from(turns)
    if turns is not None and rendered is not None:
        if rendered != built:
            return False
        # The turns JSON does not hold the stamp that turns writes above its markdown.
        if MERGE_STAMP_LINE.sub(b"", _read_file(output), count=1) == to_markdown(turns).encode():
            return True
    return not _newer(merged, output)


def rendered_from_another(merged: Path) -> bool:
    """Say whether the `.md` or `.turns.json` beside `merged` was rendered from another merge.

    A render that writes no turns JSON names its merge only in the stamp of its markdown. One that
    writes it copies the words and tracks of its merge into it. With no stamp of another merge,
    and `merged` or the turns JSON absent or not a transcript, this is not known and the answer
    is no.
    """
    if _of_another_merge(merged.with_suffix(".md"), merged):
        return True
    source, rendered = _transcript(merged), _transcript(merged.with_suffix(".turns.json"))
    if source is None or rendered is None:
        return False
    return (rendered.words, rendered.tracks) != (source.words, source.tracks)


def _transcript(path: Path) -> Transcript | None:
    try:
        return Transcript.model_validate_json(_read_file(path))
    # A pydantic ValidationError is a ValueError, as is a path with a NUL.
    except (OSError, ValueError):
        return None


def _built_from(transcript: Transcript | None) -> str | None:
    """Return the sha256 of the mic bytes `transcript` was built from, if it says."""
    if transcript is None:
        return None
    tracks = [track for track in transcript.tracks or [] if track.role == "mic"]
    return tracks[0].source.sha256 if len(tracks) == 1 else None


def _read_file(path: Path) -> bytes:
    # A FIFO under the name would wait for a writer forever, so the open does not wait, and
    # only a file is read: a FIFO with a writer or a device may never end.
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    # md5 because the receipt records the published copy's md5, not for security.
    digest = hashlib.new("md5", usedforsecurity=False)
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _newer(path: Path, than: Path) -> bool:
    # Only a file is a step's output.
    try:
        found = path.stat()
        return stat.S_ISREG(found.st_mode) and found.st_mtime_ns > than.stat().st_mtime_ns
    except (OSError, ValueError):
        return False


def leftovers(job: Unfinished) -> list[Path]:
    """Return the files a failed publish's in-place steps left beside a stranded pair."""
    return [
        job.mic.with_suffix(".transcript.json"),
        job.app.with_suffix(".transcript.json"),
        job.mic.with_suffix(".merged.json"),
        job.mic.with_suffix(".merged.md"),
    ]
