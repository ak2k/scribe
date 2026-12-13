"""The voice library's setting, and the voices file a scan writes beside a transcript."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from scribe.attribution import unit
from scribe.cleanup import read_regular_bytes
from scribe.diarizer import DIMENSION, MODEL, REVISION
from scribe.errors import AppError, InputValidationError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scribe.schema import Turn, Word

# DIVERGE: an environment variable, not config.Settings: Settings reads .env with
# extra="forbid" and nothing but its own test constructs it; scribe's other per-host
# settings (SCRIBE_PARAKEET_*) are environment variables read where they are used.
LIBRARY_SETTING = "SCRIBE_VOICES_DIR"


def library_dir(environ: Mapping[str, str]) -> Path:
    """Return the voice library's folder.

    Raises:
        InputValidationError: The setting is unset or empty, is not an absolute path,
            or names no folder.
    """
    value = environ.get(LIBRARY_SETTING, "")
    if not value:
        raise InputValidationError(
            f"{LIBRARY_SETTING} is not set; it names the voice library's folder, "
            "and `scribe voices` is off without it"
        )
    path = Path(value)
    if not path.is_absolute():
        raise InputValidationError(f"{LIBRARY_SETTING} must be an absolute path, not {value}")
    try:
        is_folder = path.is_dir()
    except OSError:
        # is_dir re-raises a stat error other than a missing path (EACCES, ENAMETOOLONG);
        # a folder scribe cannot stat is no library either.
        is_folder = False
    if not is_folder:
        raise InputValidationError(f"{LIBRARY_SETTING} names {value}, which is not a folder")
    return path


def configured(environ: Mapping[str, str]) -> Path | None:
    """Return the voice library's folder, or None when the setting is unset or empty."""
    if not environ.get(LIBRARY_SETTING, ""):
        return None
    return library_dir(environ)


# Impostor and genuine scores overlapped at 5 and 10 segments and separated from 15.
MIN_SEGMENTS = 15
_TURNS_SUFFIX = ".turns.json"
_VOICES_SUFFIX = ".voices.json"
_NUMBERED = re.compile(r"Speaker (\d+)")
# A sync client's copy of a file: "call (2).turns.json".
_CONFLICT = re.compile(r"\(\d+\)")


def model_key() -> str:
    """Return the key of the model that makes a vector; device and package are metadata."""
    return f"{MODEL}@{REVISION}"


class VoicesAudio(BaseModel):
    """The recording a voices file was made from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ref: str
    sha256: str


class VoicesSpeaker(BaseModel):
    """One unnamed speaker's voice in one transcript."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Only the labels a scan writes: a file holding a name is not a scan's, so it is stale.
    label: str = Field(pattern=r"^Speaker (0|[1-9][0-9]*)$")
    segments: int
    seconds: float
    split_half: float | None
    centroid: list[FiniteFloat] | None
    reason: Literal["thin"] | None
    intervals: list[tuple[float, float]]


class VoicesFile(BaseModel):
    """What `scribe voices scan` writes beside a transcript."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # No default: a file without the key is of no known version, so a scan redoes it.
    schema_version: Literal[1]
    model: str
    package: str
    dimension: int
    device: str
    audio: VoicesAudio
    turns_fingerprint: str
    speakers: list[VoicesSpeaker]


def voices_path(turns_path: Path) -> Path:
    """Return NAME.voices.json, beside NAME.turns.json."""
    return turns_path.with_name(turns_path.name.removesuffix(_TURNS_SUFFIX) + _VOICES_SUFFIX)


def is_turns_name(name: str) -> bool:
    """Whether `name` is a *.turns.json file name."""
    return name.endswith(_TURNS_SUFFIX) and len(name) > len(_TURNS_SUFFIX)


def is_conflict_copy(name: str) -> bool:
    """Whether `name` holds a parenthesized number before .turns.json, as a sync copy does."""
    return _CONFLICT.search(name.removesuffix(_TURNS_SUFFIX)) is not None


def turns_fingerprint(turns: Sequence[Turn]) -> str:
    """Return the sha256 of the compact JSON list of every turn's [start, end, label].

    The label is in it because a relabel that keeps every boundary still changes
    which words a label holds.
    """
    listed = [[turn.start, turn.end, turn.speaker] for turn in turns]
    compact = json.dumps(listed, separators=(",", ":"))
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def align(turns: Sequence[Turn], words: Sequence[Word]) -> list[str]:
    """Return each word's turn label, the turns taken as consecutive runs of the words.

    Raises:
        InputValidationError: A turn's text is not the next words' texts joined by
            one space, or words are left after the last turn.
    """
    labels: list[str] = []
    for number, turn in enumerate(turns, start=1):
        taken = ""
        count = 0
        # At least one word: a turn of one empty word has the text "" it starts with.
        while (count == 0 or taken != turn.text) and len(labels) + count < len(words):
            word = words[len(labels) + count].text
            taken = word if count == 0 else f"{taken} {word}"
            count += 1
            if not turn.text.startswith(taken):
                break
        if count == 0 or taken != turn.text:
            raise InputValidationError(f"turn {number} is not made of the words that follow")
        labels += [turn.speaker] * count
    if len(labels) != len(words):
        raise InputValidationError(f"{len(words) - len(labels)} words belong to no turn")
    return labels


def speaker_number(label: str) -> int | None:
    """Return N for the label "Speaker N", and None for any other label.

    Raises:
        InputValidationError: N has more digits than Python reads as an int.
    """
    found = _NUMBERED.fullmatch(label)
    if found is None:
        return None
    digits = found.group(1)
    try:
        return int(digits)
    except ValueError:
        too_large = f"a speaker number of {len(digits)} digits is too large"
        raise InputValidationError(too_large) from None


def unit_mean(vectors: Sequence[Sequence[float]]) -> tuple[float, ...] | None:
    """Return the unit mean of `vectors`, None when they have no direction."""
    return unit([sum(column) / len(vectors) for column in zip(*vectors, strict=True)])


def split_half(vectors: Sequence[Sequence[float]]) -> float | None:
    """Return the cosine between the unit means of the first and second halves of `vectors`."""
    middle = len(vectors) // 2
    first, second = unit_mean(vectors[:middle]), unit_mean(vectors[middle:])
    if first is None or second is None:
        return None
    return math.sumprod(first, second)


def speaker_record(
    label: str, intervals: Sequence[tuple[float, float]], vectors: Sequence[Sequence[float] | None]
) -> VoicesSpeaker:
    """Return `label`'s record of the intervals that gave a vector; thin under MIN_SEGMENTS."""
    made = [
        (interval, vector)
        for interval, vector in zip(intervals, (unit(raw) for raw in vectors), strict=True)
        if vector is not None
    ]
    kept = [vector for _, vector in made]
    centroid = unit_mean(kept) if len(kept) >= MIN_SEGMENTS else None
    return VoicesSpeaker(
        label=label,
        segments=len(kept),
        seconds=sum(end - start for (start, end), _ in made),
        split_half=None if centroid is None else split_half(kept),
        centroid=None if centroid is None else list(centroid),
        reason="thin" if centroid is None else None,
        intervals=[interval for interval, _ in made],
    )


def is_current(path: Path, turns: Sequence[Turn]) -> bool:
    """Whether the voices file at `path` parses, has this model key and these turns' fingerprint.

    Its centroids must have DIMENSION values each, as every vector the worker gives does.
    """
    try:
        # Not read_bytes: opening a FIFO with no writer would wait forever.
        stored = VoicesFile.model_validate_json(read_regular_bytes(path, "the voices file"))
    # ValueError covers pydantic's ValidationError: a file of another shape is stale.
    except (AppError, ValueError):
        return False
    sized = stored.dimension == DIMENSION and all(
        len(speaker.centroid) == DIMENSION
        for speaker in stored.speakers
        if speaker.centroid is not None
    )
    return (
        sized
        and stored.model == model_key()
        and stored.turns_fingerprint == turns_fingerprint(turns)
    )
