"""Find the calls a recorder folder left unfinished, for `scribe call-sweep`."""

from __future__ import annotations

import re
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import ValidationError

from scribe.call_publish import STEM, Receipt

if TYPE_CHECKING:
    from pathlib import Path

# A mic stem modified within this long may belong to a call still being recorded.
AGE_SECONDS = 600.0
# A receipt older than this is no longer retried.
RECEIPT_SECONDS = 7 * 86400.0
RECEIPT_SUFFIX = ".published.json"
_RECEIPT_BASE = re.compile(r"(Call [0-9]{8} [0-9]{4})( [0-9]+)?")


@dataclass(frozen=True)
class Unfinished:
    """One call to finish: its stems, and whether they are still in the recorder folder."""

    mic: Path
    app: Path
    stranded: bool


def find(folder: Path, *, now: float, recording: bool) -> list[Unfinished]:
    """Return the unfinished calls of `folder`: stranded pairs, then unmerged published ones.

    `recording` says the call-watch session is mid-call, which leaves stranded pairs alone.

    Raises:
        OSError: `folder` cannot be listed.
    """
    names = sorted(folder.iterdir())
    found: list[Unfinished] = []
    for path in names:
        match = STEM.fullmatch(path.name)
        if recording or match is None or match[2] != "mic":
            continue
        partner = folder / f"{match[1]} app{match[3] or ''}.mp4"
        mtime = _file_mtime(path)
        if mtime is not None and now - mtime >= AGE_SECONDS and partner.is_file():
            found.append(Unfinished(path, partner, stranded=True))
    for path in names:
        if not path.name.endswith(RECEIPT_SUFFIX):
            continue
        base = _RECEIPT_BASE.fullmatch(path.name.removesuffix(RECEIPT_SUFFIX))
        mtime = _file_mtime(path)
        # A receipt beside its own sources belongs to a stranded pair, found above.
        if (
            base is None
            or mtime is None
            or now - mtime >= RECEIPT_SECONDS
            or (folder / f"{base[1]} mic{base[2] or ''}.mp4").exists()
        ):
            continue
        try:
            ticket = Receipt.model_validate_json(path.read_bytes())
        except (OSError, ValidationError):
            continue
        job = Unfinished(folder / ticket.mic.path, folder / ticket.app.path, stranded=False)
        if job.mic.is_file() and job.app.is_file() and not _merged(job):
            found.append(job)
    return found


def _file_mtime(path: Path) -> float | None:
    # Another call's publish can delete a file between the listing and this look.
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_mtime if stat.S_ISREG(found.st_mode) else None


def _merged(job: Unfinished) -> bool:
    try:
        return job.mic.with_suffix(".merged.md").stat().st_mtime_ns > job.mic.stat().st_mtime_ns
    except OSError:
        return False


def leftovers(job: Unfinished) -> list[Path]:
    """Return the files a failed publish's in-place steps left beside a stranded pair."""
    return [
        job.mic.with_suffix(".transcript.json"),
        job.app.with_suffix(".transcript.json"),
        job.mic.with_suffix(".merged.json"),
        job.mic.with_suffix(".merged.md"),
    ]
