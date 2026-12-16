"""The voice library's setting, and the voices file a scan writes beside a transcript."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import re
import statistics
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from scribe.attendees import looks_like_label
from scribe.attribution import unit
from scribe.cleanup import read_regular_bytes
from scribe.diarizer import DIMENSION, MODEL, REVISION
from scribe.errors import AppError, InputValidationError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Mapping, Sequence

    from scribe.schema import Transcript, Turn, Word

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
    if not is_folder(path):
        raise InputValidationError(f"{LIBRARY_SETTING} names {value}, which is not a folder")
    return path


def is_folder(path: Path) -> bool:
    """Whether `path` is a folder; one scribe cannot stat is none."""
    try:
        return path.is_dir()
    # is_dir re-raises a stat error other than a missing path (EACCES, ENAMETOOLONG).
    except OSError:
        return False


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


class VoicesNamed(BaseModel):
    """Who a speaker was enrolled as, and the library file that holds the voice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    by: Literal["enrolled", "matched"]
    # None for a match: no entry holds a voice that was only recognized.
    entry: str | None


def _is_none(value: object) -> bool:
    return value is None


Decision = Literal[
    "named",
    "enrolled",
    "taken",
    "excluded",
    "within_margin",
    "below_threshold",
    "uncalibrated",
    "thin",
    "cleared",
    "no_library",
]


class Match(BaseModel):
    """How one label scored against the library, and what `apply` decided."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Keyed by the library's spelling of each name.
    scores: dict[str, FiniteFloat]
    best: FiniteFloat | None
    runner_up: FiniteFloat | None
    margin: FiniteFloat | None
    # The calibration's own key names; None with no calibration.
    T: FiniteFloat | None
    M: FiniteFloat | None
    calibration: str | None
    decision: Decision
    name: str | None


class VoicesSpeaker(BaseModel):
    """One speaker's voice in one transcript."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Only the labels a scan writes: a file holding a name is not a scan's, so it is stale.
    label: str = Field(pattern=r"^Speaker (0|[1-9][0-9]*)$")
    segments: int
    # Finite, as every number here is: JSON holds no infinity, so a rewrite would write null.
    seconds: FiniteFloat
    split_half: FiniteFloat | None
    centroid: list[FiniteFloat] | None
    reason: Literal["thin", "named", "forgotten", "purged"] | None
    intervals: list[tuple[FiniteFloat, FiniteFloat]]
    named: VoicesNamed | None = None
    # Left out when None, as `mic` is: a scan writes none.
    match: Match | None = Field(default=None, exclude_if=_is_none)


class VoicesMic(BaseModel):
    """The mic side of a merged call: its own label, and where its voice went."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    segments: int
    seconds: FiniteFloat
    # The library file of the self entry; None when the mic side is thin. Never the centroid:
    # the operator's vector lives only in the library.
    entry: str | None
    reason: Literal["thin"] | None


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
    # Left out when None: a reader without the field refuses the key, and would rescan the
    # file and put back a centroid a forget cleared.
    mic: VoicesMic | None = Field(default=None, exclude_if=_is_none)


def voices_path(turns_path: Path) -> Path:
    """Return NAME.voices.json, beside NAME.turns.json."""
    return turns_path.with_name(turns_path.name.removesuffix(_TURNS_SUFFIX) + _VOICES_SUFFIX)


def is_turns_name(name: str) -> bool:
    """Whether `name` is a *.turns.json file name."""
    return name.endswith(_TURNS_SUFFIX) and len(name) > len(_TURNS_SUFFIX)


def is_conflict_copy(name: str) -> bool:
    """Whether `name` holds a parenthesized number before .turns.json, as a sync copy does."""
    return _CONFLICT.search(name.removesuffix(_TURNS_SUFFIX)) is not None


def rendered_labels(stored: VoicesFile, turns: Sequence[Turn]) -> dict[str, str]:
    """Return each named record's name mapped to its label, where no turn holds that label.

    Only such a label was replaced by a render: one a turn still holds kept its own.
    """
    present = {turn.speaker for turn in turns}
    return {
        each.named.name: each.label
        for each in stored.speakers
        if each.named is not None and each.label not in present
    }


def turns_fingerprint(turns: Sequence[Turn], renamed: Mapping[str, str] | None = None) -> str:
    """Return the sha256 of the compact JSON list of every turn's [start, end, label].

    The label is in it because a relabel that keeps every boundary still changes
    which words a label holds. A label in `renamed` counts as the label it maps to,
    so a rendered file keeps the fingerprint of the turns it was rendered from.
    """
    mapped = renamed or {}
    listed = [[turn.start, turn.end, mapped.get(turn.speaker, turn.speaker)] for turn in turns]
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
    """Whether the voices file at `path` parses and `fits` these turns."""
    try:
        # Not read_bytes: opening a FIFO with no writer would wait forever.
        stored = VoicesFile.model_validate_json(read_regular_bytes(path, "the voices file"))
    # ValueError covers pydantic's ValidationError: a file of another shape is stale.
    except (AppError, ValueError):
        return False
    return fits(stored, turns)


def is_sized_file(stored: VoicesFile) -> bool:
    """Whether `stored`'s centroids have DIMENSION values each, as every vector the worker gives."""
    return stored.dimension == DIMENSION and all(
        len(speaker.centroid) == DIMENSION
        for speaker in stored.speakers
        if speaker.centroid is not None
    )


def fits(stored: VoicesFile, turns: Sequence[Turn]) -> bool:
    """Whether `stored` `is_sized_file` and has this model key and these turns' fingerprint."""
    return is_sized_file(stored) and stored.model == model_key() and same_turns(stored, turns)


def same_turns(stored: VoicesFile, turns: Sequence[Turn]) -> bool:
    """Whether `turns` are the turns `stored` was scanned from, unchanged or rendered."""
    return stored.turns_fingerprint == turns_fingerprint(turns, rendered_labels(stored, turns))


# A name that is not one of these is no entry: sync conflict copies and temporaries.
_ENTRY_NAME = re.compile(r"[a-z0-9-]+\.[0-9a-f]{16}\.voice\.json")
_ENTRY_ID_LENGTH = 16
# What a write killed before its rename leaves: write_entry's temporary, and the
# voices file's from cli._new_sibling.
_TEMPORARY = re.compile(
    r"\.[0-9]+\.[a-z0-9-]+\.[0-9a-f]{16}\.voice\.json|\..+\.voices\.json\.[0-9.]+\.tmp"
)
# No name is applied to a voice scoring below this, so a forget that clears every centroid
# at or above it leaves none that would be named the forgotten person.
FORGET_CUT = 0.60
_NAME_REFUSED = (",", "|", "<", ">")
# A named entry is a speaker the operator named; a self entry is the operator, from a mic side.
EntryKind = Literal["named", "self"]


class VoiceSource(BaseModel):
    """The speech an entry was made from; the intervals let a later model embed it again."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transcript: str
    audio_sha256: str
    label: str
    intervals: list[tuple[FiniteFloat, FiniteFloat]]


class VoiceEntry(BaseModel):
    """One enrollment: one person's voice from one recording under one model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    name: str
    kind: EntryKind
    model: str
    package: str
    dimension: int
    vector: list[FiniteFloat]
    seconds: FiniteFloat
    segments: int
    source: VoiceSource
    enrolled_at: str
    host: str


class NamedFile(BaseModel):
    """The one key `forget` reads of a file that may hold an entry."""

    # DIVERGE: extra="ignore": a conflict copy or an entry of another version is
    # deleted by its name alone, whatever else it holds.
    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str


class HeldSource(BaseModel):
    """The recording a file that names the forgotten person says its voice is from."""

    # DIVERGE: extra="ignore", as in HeldVoice.
    model_config = ConfigDict(extra="ignore", frozen=True)

    audio_sha256: str


class HeldVoice(BaseModel):
    """The voice `forget` matches with, of a file that names the forgotten person."""

    # DIVERGE: extra="ignore": a field this version does not know hides no voice.
    model_config = ConfigDict(extra="ignore", frozen=True)

    model: str
    vector: list[FiniteFloat]
    source: HeldSource


def now() -> str:
    """Return the present moment as ISO 8601 UTC."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def this_host() -> str:
    """Return the name of this machine."""
    return platform.node()


def fold(name: str) -> str:
    """Return `name` NFC-normalized and casefolded: one key for its case and encoding variants."""
    return unicodedata.normalize("NFC", name).casefold()


def slug(name: str) -> str:
    """Return `name` folded, each run outside a-z0-9 a dash, ends trimmed."""
    return re.sub(r"[^a-z0-9]+", "-", fold(name)).strip("-") or "voice"


def entry_file_name(name: str, audio_sha256: str, model: str, kind: EntryKind = "named") -> str:
    """Return SLUG.ID.voice.json: one name, one recording, one model is one file name.

    A self entry's id leaves the name out: the mic recording and the model are the voice.
    """
    match kind:
        case "self":
            parts = [kind, audio_sha256, model]
        case "named":
            parts = [kind, fold(name), audio_sha256, model]
        case _:
            assert_never(kind)
    joined = "\0".join(parts)
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    return f"{slug(name)}.{digest[:_ENTRY_ID_LENGTH]}.voice.json"


@contextlib.contextmanager
def naming_folder(folder: Path) -> Generator[None]:
    """Put `folder` before the file names an OSError raised in the block carries.

    For calls made relative to `folder`'s descriptor, whose errors name only the file.
    """
    try:
        yield
    except OSError as exc:
        if isinstance(exc.filename, str):  # pyright: ignore[reportAny]  # typeshed types it Any
            exc.filename = str(folder / exc.filename)
        if isinstance(exc.filename2, str):  # pyright: ignore[reportAny]  # typeshed types it Any
            exc.filename2 = str(folder / exc.filename2)
        raise


def write_once(folder: Path, name: str, text: str, *, dir_fd: int | None = None) -> bool:
    """Write `text` as `name` in `folder` unless that name exists; return whether it wrote.

    The text goes to a dot-prefixed temporary file that is then linked onto the final
    name, which refuses a name that exists: no file is ever rewritten. With `dir_fd`,
    the descriptor of an open folder, the temporary file and the link are made in that
    folder, so a `folder` path renamed or replaced since it was opened gets neither.
    """
    if dir_fd is None:
        held = os.open(folder, os.O_RDONLY)
        try:
            return write_once(folder, name, text, dir_fd=held)
        finally:
            os.close(held)
    # A forget deletes it, so a write killed part way leaves no part of the voice.
    temporary = f".{os.getpid()}.{name}"
    with naming_folder(folder):
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666, dir_fd=dir_fd)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.link(temporary, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError:
            return False
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=dir_fd)
    return True


def write_entry(folder: Path, entry: VoiceEntry, *, dir_fd: int | None = None) -> tuple[str, bool]:
    """Write `entry` in `folder` unless its file name exists; return the name and whether it wrote.

    `dir_fd` is `write_once`'s.

    Raises:
        InputValidationError: The entry holds text UTF-8 cannot encode.
    """
    name = entry_file_name(entry.name, entry.source.audio_sha256, entry.model, entry.kind)
    try:
        text = entry.model_dump_json(indent=2) + "\n"
    # PydanticSerializationError, a ValueError, on a file name UTF-8 cannot encode.
    except ValueError as exc:
        raise InputValidationError(f"cannot write {name}: {exc}") from exc
    return name, write_once(folder, name, text, dir_fd=dir_fd)


def is_entry_name(name: str) -> bool:
    """Whether `name` is SLUG.ID.voice.json, as no conflict copy or temporary file is."""
    return _ENTRY_NAME.fullmatch(name) is not None


def is_temporary(name: str) -> bool:
    """Whether `name` is a temporary file of an entry or a voices file, as a killed write leaves."""
    return _TEMPORARY.fullmatch(name) is not None


def skipped_reason(exc: AppError | ValueError) -> str:
    """Return on one line why a file was skipped, quoting none of the values it holds."""
    if not isinstance(exc, ValidationError):
        return " ".join(line.strip() for line in str(exc).splitlines() if line.strip())
    found = exc.errors(include_url=False, include_context=False, include_input=False)
    return "; ".join(
        f"{'.'.join(map(str, error['loc']))}: {error['msg']}" if error["loc"] else error["msg"]
        for error in found
    )


def read_entries(folder: Path, warn: Callable[[str], None]) -> list[tuple[str, VoiceEntry]]:
    """Return the library's entries with their file names, one per (kind, name, recording, model).

    Only SLUG.ID.voice.json files are read, in name order; one that does not parse is
    one `warn` line and is skipped. A key's entry is its first one whose vector is sized,
    else its first.
    """
    kept: dict[tuple[str, str, str, str], tuple[str, VoiceEntry]] = {}
    for path in sorted(folder.iterdir()):
        if not is_entry_name(path.name):
            continue
        try:
            entry = VoiceEntry.model_validate_json(read_regular_bytes(path, "the entry"))
        # ValueError covers pydantic's ValidationError.
        except (AppError, ValueError) as exc:
            warn(f"voices: skipped {path.name}: {skipped_reason(exc)}")
            continue
        key = (entry.kind, fold(entry.name), entry.source.audio_sha256, entry.model)
        held = kept.get(key)
        # A damaged copy that sorts first would hide the whole entry from list and the scan.
        if held is None or (is_sized(entry) and not is_sized(held[1])):
            kept[key] = (path.name, entry)
    return list(kept.values())


def prototypes(entries: Sequence[VoiceEntry]) -> dict[str, tuple[float, ...]]:
    """Return each folded name's unit mean of `entries`, leaving out one with no direction.

    A recording counts once per name and model, as the first of its entries: a named and a
    self entry of one recording are one voice.
    """
    grouped: dict[str, dict[tuple[str, str], list[float]]] = {}
    for entry in entries:
        recording = (entry.source.audio_sha256, entry.model)
        grouped.setdefault(fold(entry.name), {}).setdefault(recording, entry.vector)
    found = {name: unit_mean(list(vectors.values())) for name, vectors in grouped.items()}
    return {name: mean for name, mean in found.items() if mean is not None}


def is_sized(entry: VoiceEntry) -> bool:
    """Whether `entry`'s vector has DIMENSION values, as its dimension says."""
    return len(entry.vector) == entry.dimension == DIMENSION


def is_named(entry: VoiceEntry) -> bool:
    """Whether `entry` holds a name the operator gave, not the operator's own self entry."""
    match entry.kind:
        case "named":
            return True
        case "self":
            return False
        case _:
            assert_never(entry.kind)


def current_entries(entries: Sequence[tuple[str, VoiceEntry]]) -> list[VoiceEntry]:
    """Return the sized entries of this model key."""
    return [entry for _, entry in entries if entry.model == model_key() and is_sized(entry)]


def display_names(entries: Sequence[VoiceEntry]) -> dict[str, str]:
    """Return each folded name's spelling in its earliest entry."""
    earliest: dict[str, VoiceEntry] = {}
    for entry in entries:
        held = earliest.get(fold(entry.name))
        if held is None or entry.enrolled_at < held.enrolled_at:
            earliest[fold(entry.name)] = entry
    return {folded: entry.name for folded, entry in earliest.items()}


def person_name(text: str) -> str:
    """Return PERSON trimmed and NFC-normalized.

    Raises:
        InputValidationError: It is empty, holds a line break, `,`, `|`, `<` or `>`,
            reads like a speaker label (once `*` and `:` around it go), or is not UTF-8
            text.
    """
    name = unicodedata.normalize("NFC", text.strip())
    if not name:
        raise InputValidationError("PERSON is empty")
    if name.splitlines() != [name] or any(mark in name for mark in _NAME_REFUSED):
        raise InputValidationError(
            f"PERSON {name!r} may not hold a line break, ',', '|', '<' or '>'"
        )
    if looks_like_label(name.strip(" \t*:")):
        raise InputValidationError(f"PERSON {name!r} reads like a speaker label")
    try:
        name.encode("utf-8")
    # An argument of bytes that are not UTF-8 arrives holding lone surrogates.
    except UnicodeEncodeError:
        raise InputValidationError(f"PERSON {name!r} is not UTF-8 text") from None
    return name


def companion(path: Path, suffix: str) -> Path:
    """Return the file beside a .md, .turns.json or .voices.json `path` that ends in `suffix`.

    Raises:
        InputValidationError: `path` ends in none of the three.
    """
    for ending in (".md", _TURNS_SUFFIX, _VOICES_SUFFIX):
        if path.name.endswith(ending) and len(path.name) > len(ending):
            return path.with_name(path.name.removesuffix(ending) + suffix)
    raise InputValidationError(f"{path} is not a .md, .turns.json or .voices.json file")


# No impostor scored above this in the probe, so no threshold goes below it until 200 certain
# impostor pairs measure the library's own.
THRESHOLD_FLOOR = 0.60
# The rule's room above the highest impostor score used.
THRESHOLD_ROOM = 0.02
# Certain impostor pairs from which the rule stands alone, without the floor.
RULE_ALONE_PAIRS = 200
# The margin used while fewer certain genuine pairs than this measure a better one.
FIXED_MARGIN = 0.05
MARGIN_MIN_PAIRS = 20
# statistics.quantiles needs two points.
QUANTILE_POINTS = 2
_CALIBRATION_NAME = re.compile(r"calibration\.[0-9]{8}T[0-9]{6}Z\.[0-9a-f]{8}\.json")


class Stats(BaseModel):
    """A count of scores and their median, 90th and 99th percentile and maximum."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int
    p50: FiniteFloat | None
    p90: FiniteFloat | None
    p99: FiniteFloat | None
    max: FiniteFloat | None


class CalibrationKinds(BaseModel):
    """The scores each kind of pair gave."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    certain_impostor: Stats
    proxy_impostor: Stats
    certain_genuine: Stats
    margin: Stats
    echo: Stats


class CalibrationInputs(BaseModel):
    """How much a calibration read."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    voices_files: int
    entries: int


class Calibration(BaseModel):
    """The threshold T and margin M every voice decision uses, with what they came from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    model: str
    rule_version: Literal[1]
    made_at: str
    host: str
    # The names the parent plan gives the file's keys, so the file reads as the plan does.
    T: FiniteFloat
    M: FiniteFloat
    certain_pairs: int
    kinds: CalibrationKinds
    proxy_dropped: int
    cross_host_self: dict[str, Stats]
    inputs: CalibrationInputs


def require_finite(scores: Sequence[float]) -> None:
    """Raise InputValidationError when a score is not a finite number."""
    if not all(map(math.isfinite, scores)):
        raise InputValidationError(
            "cannot calibrate from a stored vector: a score is not a finite number"
        )


def stats(scores: Sequence[float]) -> Stats:
    """Return the count of `scores` and, from the nearest rank, p50, p90, p99 and the maximum.

    A score that is not finite is refused: it counts, though no rank need show it.
    """
    require_finite(scores)
    ordered = sorted(scores)

    def rank(percent: int) -> float | None:
        if not ordered:
            return None
        return ordered[max(0, math.ceil(percent * len(ordered) / 100) - 1)]

    return Stats(count=len(ordered), p50=rank(50), p90=rank(90), p99=rank(99), max=rank(100))


def certain_impostor_pairs(entries: Sequence[VoiceEntry]) -> list[float]:
    """Return the score of each pair of named entries of two names and two recordings."""
    named = [entry for entry in entries if is_named(entry)]
    return [
        math.sumprod(one.vector, other.vector)
        for at, one in enumerate(named)
        for other in named[at + 1 :]
        if fold(one.name) != fold(other.name)
        and one.source.audio_sha256 != other.source.audio_sha256
    ]


def proxy_impostor_pairs(files: Sequence[VoicesFile]) -> list[float]:
    """Return the score of each pair of stored centroids of one voices file."""
    scores: list[float] = []
    for stored in files:
        kept = [speaker.centroid for speaker in stored.speakers if speaker.centroid is not None]
        scores += [
            math.sumprod(one, other) for at, one in enumerate(kept) for other in kept[at + 1 :]
        ]
    return scores


def proxy_cut(files: Sequence[VoicesFile]) -> float | None:
    """Return the median split_half of the stored records, None when no record has one."""
    halves = [
        speaker.split_half
        for stored in files
        for speaker in stored.speakers
        if speaker.split_half is not None
    ]
    return statistics.median(halves) if halves else None


def genuine_scores(
    entries: Sequence[VoiceEntry], counted: Sequence[VoiceEntry] = ()
) -> tuple[list[float], list[float]]:
    """Return the pair scores and the margins of the named entries of one name, and `counted`.

    A pair is two entries of one name from two recordings. An entry's margin is its score
    against its name's prototype minus its best score against another name's, each
    prototype built without the entry's recording. `counted` are the seed host's counted
    self entries; they count as entries of their name. A recording counts once per name and
    model, as the first of its entries, as in `prototypes`. A name only `counted` holds is the
    operator's: in its entries' margins another such name is no other name.
    """
    selves = {fold(entry.name) for entry in counted} - {
        fold(entry.name) for entry in entries if is_named(entry)
    }
    voices: dict[tuple[str, str, str], VoiceEntry] = {}
    for entry in [*(entry for entry in entries if is_named(entry)), *counted]:
        voices.setdefault((fold(entry.name), entry.source.audio_sha256, entry.model), entry)
    named = list(voices.values())
    pairs = [
        math.sumprod(one.vector, other.vector)
        for at, one in enumerate(named)
        for other in named[at + 1 :]
        if fold(one.name) == fold(other.name)
        and one.source.audio_sha256 != other.source.audio_sha256
    ]
    margins: list[float] = []
    for entry in named:
        apart = [held for held in named if held.source.audio_sha256 != entry.source.audio_sha256]
        means = prototypes(apart)
        own = means.pop(fold(entry.name), None)
        if fold(entry.name) in selves:
            means = {name: mean for name, mean in means.items() if name not in selves}
        if own is None or not means:
            continue
        margins.append(
            math.sumprod(entry.vector, own)
            - max(math.sumprod(entry.vector, m) for m in means.values())
        )
    return pairs, margins


def threshold(certain: Sequence[float], used: Sequence[float]) -> tuple[float, bool]:
    """Return T from the impostor scores `used` and whether the rule, not the floor, set it.

    T is the floor under RULE_ALONE_PAIRS `certain` pairs, and the rule alone from there.
    """
    if not used:
        return THRESHOLD_FLOOR, False
    rule = max(used) + THRESHOLD_ROOM
    if len(certain) >= RULE_ALONE_PAIRS:
        return rule, True
    return max(THRESHOLD_FLOOR, rule), rule > THRESHOLD_FLOOR


def margin(pairs: Sequence[float], margins: Sequence[float]) -> tuple[float, bool]:
    """Return M and whether it is the 5th percentile margin, not the fixed one."""
    if len(pairs) < MARGIN_MIN_PAIRS or len(margins) < QUANTILE_POINTS:
        return FIXED_MARGIN, False
    return max(0.0, statistics.quantiles(margins, n=20, method="inclusive")[0]), True


def calibration_name(made_at: str, text: str) -> str:
    """Return calibration.STAMP.SHA8.json for a calibration made at `made_at` holding `text`."""
    stamp = re.sub(r"[-:]", "", made_at)
    return f"calibration.{stamp}.{hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]}.json"


def calibration_in_use(
    folder: Path, warn: Callable[[str], None] | None
) -> tuple[str, Calibration] | None:
    """Return the file name and calibration of this model that every decision uses, or None.

    Of the files named as `calibration_name` names one, the one with the most certain
    pairs; a tie goes to the later made_at, then the file name. The newest does not win on
    its own: a host that cannot read half the folder writes a thinner file. A file that
    does not parse is one `warn` line and is skipped, or with no `warn` refused.

    Raises:
        InputValidationError: With no `warn`, a calibration file cannot be read or parsed.
    """
    found: list[tuple[str, Calibration]] = []
    for path in sorted(folder.iterdir()):
        if _CALIBRATION_NAME.fullmatch(path.name) is None:
            continue
        try:
            held = Calibration.model_validate_json(read_regular_bytes(path, "the calibration"))
        except (AppError, ValueError) as exc:
            if warn is None:
                raise InputValidationError(f"cannot read {path}: {skipped_reason(exc)}") from exc
            warn(f"voices: skipped {path.name}: {skipped_reason(exc)}")
            continue
        if held.model == model_key():
            found.append((path.name, held))
    return max(
        found, key=lambda pair: (pair[1].certain_pairs, pair[1].made_at, pair[0]), default=None
    )


def library_files(folder: Path) -> list[Path]:
    """Return each file of `folder` named as an entry or a calibration, whether it parses or not."""
    return [
        path
        for path in sorted(folder.iterdir())
        if is_entry_name(path.name) or _CALIBRATION_NAME.fullmatch(path.name) is not None
    ]


# The home entries that must agree before any self entry counts.
SELF_SEEDS = 3


def forget_cut(calibration: Calibration | None) -> float:
    """Return the score at or above which `forget` clears a stored centroid.

    FORGET_CUT, or the calibration's T when that is lower, so a forget still clears every
    centroid at or above T.
    """
    return FORGET_CUT if calibration is None else min(FORGET_CUT, calibration.T)


def _self_order(entry: VoiceEntry) -> tuple[str, str]:
    return entry.enrolled_at, entry.source.audio_sha256


def self_prototype(counted: Sequence[VoiceEntry]) -> tuple[float, ...]:
    """Return the unit mean of `counted`, self entries that count, at least one.

    Raises:
        InputValidationError: Their mean has no direction, so nothing scores against it.
    """
    prototype = unit_mean([entry.vector for entry in counted])
    if prototype is None:
        raise InputValidationError(
            "cannot calibrate from a stored vector: the counted self entries have no mean direction"
        )
    return prototype


def count_self(
    entries: Sequence[VoiceEntry], cut: float | None, measured: Collection[str]
) -> tuple[list[VoiceEntry], list[tuple[VoiceEntry, str]]]:
    """Return the self entries of `entries` that count and, per held one, its reason.

    `cut` is T, None with no calibration; `measured` are the hosts whose entries a
    calibration measured against the seed host's. The seed host is the host of the earliest
    self entry, by enrolled_at then recording; its entries are the home entries.

    Raises:
        InputValidationError: A score it compares with `cut` is not a finite number, or
            the counted entries' mean has no direction.
    """
    selves = sorted((entry for entry in entries if not is_named(entry)), key=_self_order)
    if cut is None:
        return [], [(entry, "uncalibrated") for entry in selves]
    if not selves:
        return [], []
    seed = selves[0].host
    home = [entry for entry in selves if entry.host == seed]
    if len(home) < SELF_SEEDS:
        return [], [(entry, f"seeding: {len(home)} of {SELF_SEEDS}") for entry in selves]
    first = home[:SELF_SEEDS]
    agreement = [
        math.sumprod(one.vector, other.vector)
        for at, one in enumerate(first)
        for other in first[at + 1 :]
    ]
    # A nan is never below the cut, and min() keeps the one it meets first.
    require_finite(agreement)
    lowest = min(agreement)
    if lowest < cut:
        why = f"the first {SELF_SEEDS} disagree (lowest pair {lowest:.2f})"
        return [], [(entry, why) for entry in selves]
    counted = list(first)
    held: list[tuple[VoiceEntry, str]] = []
    for entry in selves:
        if any(entry is one for one in first):
            continue
        if entry.host != seed and entry.host not in measured:
            held.append((entry, f"made on {entry.host}, no cross-host measurement yet"))
            continue
        score = math.sumprod(self_prototype(counted), entry.vector)
        require_finite([score])
        if score >= cut:
            counted.append(entry)
        else:
            held.append((entry, f"below T against the self prototype ({score:.2f})"))
    return counted, held


def counted_self(
    entries: Sequence[VoiceEntry], calibration: Calibration | None
) -> tuple[list[VoiceEntry], list[tuple[VoiceEntry, str]]]:
    """Return the self entries that count under `calibration` and, per held one, its reason.

    cross_host_self holds no score of the seed host it measured against: when the seed host
    is one of its hosts now, every score is against another prototype, and none is taken.
    """
    if calibration is None:
        return count_self(entries, None, ())
    measured = calibration.cross_host_self
    earliest = min(
        (entry for entry in entries if not is_named(entry)), key=_self_order, default=None
    )
    if earliest is not None and earliest.host in measured:
        measured = {}
    return count_self(entries, calibration.T, measured)


def cross_host_scores(
    entries: Sequence[VoiceEntry], counted: Sequence[VoiceEntry]
) -> dict[str, Stats]:
    """Return, per other host, the stats of its self entries' scores against `counted`'s mean.

    Raises:
        InputValidationError: `counted`'s mean has no direction.
    """
    if not counted:
        return {}
    prototype = self_prototype(counted)
    seed = counted[0].host
    scores: dict[str, list[float]] = {}
    for entry in entries:
        if is_named(entry) or entry.host == seed:
            continue
        scores.setdefault(entry.host, []).append(math.sumprod(prototype, entry.vector))
    return {host: stats(found) for host, found in scores.items()}


@dataclass(frozen=True)
class _Setting:
    """The calibration file name and calibration every decision of one `decide` run uses."""

    file: str | None
    chosen: Calibration | None

    def match(
        self,
        decision: Decision,
        scores: Mapping[str, float] | None = None,
        ranked: Sequence[float] = (),
        name: str | None = None,
    ) -> Match:
        """Return the Match of `decision`; `ranked` are the name scores, highest first."""
        best = ranked[0] if ranked else None
        runner = ranked[1] if len(ranked) > 1 else None
        return Match(
            scores=dict(scores or {}),
            best=best,
            runner_up=runner,
            margin=None if best is None or runner is None else best - runner,
            T=None if self.chosen is None else self.chosen.T,
            M=None if self.chosen is None else self.chosen.M,
            calibration=self.file,
            decision=decision,
            name=name,
        )


def _spoken(label: str) -> str:
    """Return the name a turn label reads as: folded, the space around it dropped."""
    return fold(label.strip())


def _judge(
    setting: _Setting,
    centroid: Sequence[float],
    means: Mapping[str, Sequence[float]],
    shown: Mapping[str, str],
    never: Collection[str],
) -> tuple[Match, tuple[float, str] | None]:
    """Return a centroid's Match and, for a candidate, its best score and folded name.

    A candidate's decision is "taken" until `decide` gives it its name.
    """
    scored = sorted(
        ((math.sumprod(mean, centroid), folded) for folded, mean in means.items()),
        key=lambda pair: (-pair[0], pair[1]),
    )
    ranked = [score for score, _ in scored]
    scores = {shown[folded]: score for score, folded in scored}
    chosen = setting.chosen
    decision: Decision
    if not scored:
        decision = "no_library"
    elif chosen is None:
        decision = "uncalibrated"
    elif ranked[0] < chosen.T:
        decision = "below_threshold"
    elif len(ranked) > 1 and ranked[0] - ranked[1] < chosen.M:
        decision = "within_margin"
    elif scored[0][1] in never:
        decision = "excluded"
    else:
        return setting.match("taken", scores, ranked), scored[0]
    return setting.match(decision, scores, ranked), None


def _kept(by: Literal["enrolled", "matched"]) -> Decision:
    """Return the decision a record named `by` this way keeps."""
    match by:
        case "enrolled":
            return "enrolled"
        case "matched":
            return "named"
        case _:
            assert_never(by)


def _unscored(reason: Literal["thin", "named", "forgotten", "purged"] | None) -> Decision:
    """Return the decision of a record with neither a centroid nor a name."""
    match reason:
        case "thin":
            return "thin"
        case "named" | "forgotten" | "purged" | None:
            return "cleared"
        case _:
            assert_never(reason)


def decide(
    stored: VoicesFile,
    entries: Sequence[VoiceEntry],
    calibration: tuple[str, Calibration] | None,
    labels: Collection[str],
    *,
    mine: Collection[str] = (),
    merged: bool = False,
) -> list[VoicesSpeaker]:
    """Return `stored`'s speakers, each with the match `apply` decided and the name it takes.

    `entries` are the library's current-model entries; none of this recording is scored:
    neither of `stored`'s audio nor of `mine`, the sha256 of each track of a merged call.
    They still count toward the self entries that count. A name a record here holds, a name
    already a turn label in `labels`, a name that holds a line break, and on a merged call
    (`merged`, or `stored` has a mic record) every self name are scored and never assigned.
    Candidates take their best name by descending score then label, each name once. A newly
    named record's centroid is None.
    """
    file, chosen = calibration if calibration is not None else (None, None)
    setting = _Setting(file=file, chosen=chosen)
    own = {stored.audio.sha256, *mine}
    scoring = [
        entry
        for entry in [*filter(is_named, entries), *counted_self(entries, chosen)[0]]
        if entry.source.audio_sha256 not in own
    ]
    means, shown = prototypes(scoring), display_names(scoring)
    held = {fold(each.named.name) for each in stored.speakers if each.named is not None}
    never = {_spoken(label) for label in labels} - held
    # A blank mic label leaves a merged call with no mic record.
    if merged or stored.mic is not None:
        never |= {fold(entry.name) for entry in entries if not is_named(entry)}
    # No one line carries such a name whole: the turns and the markdown would split it.
    never |= {folded for folded, name in shown.items() if name.splitlines() != [name]}
    judged: dict[str, tuple[Match, tuple[float, str] | None]] = {}
    for speaker in stored.speakers:
        if speaker.named is not None:
            kept = setting.match(_kept(speaker.named.by), name=speaker.named.name)
            judged[speaker.label] = (kept, None)
        elif speaker.centroid is None:
            judged[speaker.label] = (setting.match(_unscored(speaker.reason)), None)
        else:
            judged[speaker.label] = _judge(setting, speaker.centroid, means, shown, never)
    candidates = sorted(
        ((pick[0], label, pick[1]) for label, (_, pick) in judged.items() if pick is not None),
        key=lambda each: (-each[0], each[1]),
    )
    used = set(held)
    winners: dict[str, str] = {}
    for _, label, folded in candidates:
        if folded not in used:
            used.add(folded)
            winners[label] = shown[folded]
    speakers: list[VoicesSpeaker] = []
    for speaker in stored.speakers:
        found = judged[speaker.label][0]
        who = winners.get(speaker.label)
        if who is None:
            speakers.append(speaker.model_copy(update={"match": found}))
            continue
        update = {
            "centroid": None,
            "reason": "named",
            "named": VoicesNamed(name=who, by="matched", entry=None),
            "match": found.model_copy(update={"decision": "named", "name": who}),
        }
        speakers.append(speaker.model_copy(update=update))
    return speakers


def render(transcript: Transcript, record: VoicesFile) -> Transcript | None:
    """Return `transcript` with each named record's label replaced by its name; None if none is.

    A label keeps its own while another label of the turns reads, or would read, as its
    name, so no name lands on two speakers. The engine params gain voices, the record's
    model key, and voices_named, the count of names. A rendered transcript renders to itself.
    """
    named = {each.label: each.named.name for each in record.speakers if each.named is not None}
    present = {turn.speaker for turn in transcript.turns}
    readers: dict[str, set[str]] = {}
    for label in present:
        readers.setdefault(_spoken(named.get(label, label)), set()).add(label)
    names = {
        label: name
        for label, name in named.items()
        if label not in present or readers[_spoken(name)] == {label}
    }
    if not names:
        return None
    turns = [
        turn.model_copy(update={"speaker": names.get(turn.speaker, turn.speaker)})
        for turn in transcript.turns
    ]
    params = {**transcript.engine.params, "voices": record.model, "voices_named": len(names)}
    engine = transcript.engine.model_copy(update={"params": params})
    return transcript.model_copy(update={"turns": turns, "engine": engine})
