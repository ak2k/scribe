"""Render the reading copy of a cleaned transcript.

Each turn the cleaned text keeps is a block under its speaker and the time it
started, in the words the cleaned text has, with no provenance header: that
stays in the cleaned markdown and its sidecar. The first turn holding speech a
second transcription pass recovered says so, once for each recovered span, and
an optional front section, copied as written, opens the copy.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated

from pydantic import AfterValidator, ConfigDict, Json, TypeAdapter, ValidationError

from scribe.cleanup import read_regular_bytes, turn_label
from scribe.errors import InputValidationError
from scribe.schema import FiniteFloat
from scribe.writers import hms

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from scribe.cleanup import CleanupRequest
    from scribe.schema import Engine, Turn


def _ordered(span: tuple[float, float]) -> tuple[float, float]:
    if span[0] > span[1]:
        raise ValueError("a range cannot end before it starts")
    return span


# Strict: a quoted number or a boolean in the record is drift, not a time.
_FILL_RANGES = TypeAdapter(
    Json[list[Annotated[tuple[FiniteFloat, FiniteFloat], AfterValidator(_ordered)]]],
    config=ConfigDict(strict=True),
)


def fill_ranges(
    engine: Engine, source: Path, *, key: str = "fill_ranges"
) -> list[tuple[float, float]]:
    """The spans, in seconds, a fill recorded under `key`.

    By default those a second transcription pass inserted words into;
    fill_unresolved_ranges holds those it found dropped speech in and could
    not repair.

    Args:
        engine: Engine whose params may record a fill.
        source: File the transcript was read from, to name in an error.
        key: The param the spans are recorded under.

    Returns:
        Each recorded span as (start, end); none when no fill ran.

    Raises:
        InputValidationError: the record is not a JSON list of [start, end]
            pairs of finite numbers, each start at most its end.

    """
    recorded = engine.params.get(key)
    if recorded is None:
        return []
    try:
        return _FILL_RANGES.validate_python(recorded)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise InputValidationError(
            f"{source} has a malformed {key}: {first['msg']} (at {where or 'top level'})"
        ) from exc


def read_front(path: Path) -> str:
    """Read the text that opens the reading copy, exactly as the file holds it.

    Args:
        path: The --front file.

    Returns:
        Its text, a byte order mark and carriage returns included.

    Raises:
        InputValidationError: the file is unreadable, not a regular file or not UTF-8.

    """
    try:
        # Decoded from bytes: read as text, a byte order mark would go and a
        # CRLF would turn into LF.
        return read_regular_bytes(path, "--front").decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputValidationError(f"cannot read --front {path}: {exc}") from exc


def _touches(turn: Turn, start: float, end: float) -> bool:
    # A fill of words timed with no length is a point. On the boundary of two
    # turns it touches both; the earlier one carries its note.
    if start == end:
        return turn.start <= start <= turn.end
    return start < turn.end and turn.start < end


def _notes(
    kept: Sequence[tuple[Turn, str]],
    ranges: Sequence[tuple[float, float]],
    by_speaker: Mapping[str, Sequence[tuple[float, float]]],
) -> list[str]:
    # One note per fill range, on the first kept turn it touches: a fill that
    # spans several turns is one recovered passage, not one per fragment. A
    # range counts as noted within its own list: `ranges`, or the by_speaker
    # entry a turn uses.
    def own(turn: Turn) -> str | None:
        return turn.speaker if turn.speaker in by_speaker else None

    noted: set[tuple[str | None, int]] = set()
    notes: list[str] = []
    for turn, _ in kept:
        key = own(turn)
        spans = ranges if key is None else by_speaker[key]
        new = [
            index
            for index, (start, end) in enumerate(spans)
            if (key, index) not in noted and _touches(turn, start, end)
        ]
        noted.update((key, index) for index in new)
        if not new:
            notes.append("")
            continue
        # The note runs from the earliest to the latest kept turn a new range
        # touches, wherever they sit in `kept`, not to a place in a turn:
        # cleanup rewrites words, so no position inside a turn survives it.
        touched = [
            other
            for other, _ in kept
            if own(other) == key and any(_touches(other, *spans[index]) for index in new)
        ]
        low = max(min(spans[index][0] for index in new), min(other.start for other in touched))
        high = min(max(spans[index][1] for index in new), max(other.end for other in touched))
        notes.append(
            "[Includes speech recovered by a second transcription pass, "
            f"{hms(math.floor(low))}\N{EN DASH}{hms(math.ceil(high))}.] "
        )
    return notes


def render_curated(
    request: CleanupRequest,
    kept: Sequence[tuple[Turn, str]],
    ranges: Sequence[tuple[float, float]],
    front: str | None = None,
    *,
    by_speaker: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> str:
    """Render the reading copy of a cleaned transcript.

    Args:
        request: The request the text was cleaned from, for its labels.
        kept: Each turn that left a line in the cleaned text, with that
            line's text, in order.
        ranges: Spans, in seconds, a second transcription pass recovered
            speech in.
        front: Text to open the copy with, copied as written and ruled off
            from the turns.
        by_speaker: Spans that replace `ranges` for the turns of each
            speaker label named, as a merged transcript's mic track has.

    Returns:
        One `**Label | HH:MM:SS**` block per kept turn, its note if it is
        the first kept turn to touch a range, then its text; blocks
        separated by a blank line, ending in a newline.

    """
    notes = _notes(kept, ranges, by_speaker or {})
    blocks = [
        f"**{turn_label(request, turn)} | {hms(math.floor(turn.start))}**\n{note}{text}"
        for (turn, text), note in zip(kept, notes, strict=True)
    ]
    body = "\n\n".join(blocks) + "\n"
    if front is None:
        return body
    ended = front if front.endswith("\n") else f"{front}\n"
    return f"{ended}\n---\n\n{body}"
