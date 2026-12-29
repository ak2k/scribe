"""List the places the pick and the fill recorded two recognizers disagreeing, ranked for a reader.

The pick records each spot it compared, with both readings and the side it
took; the fill records each span it put the reference's words in, or found
speech in that it could not repair. Each becomes one entry, given as a
critical apparatus gives a variant: where, the reading the transcript holds
and its engine, the reading set aside and its engine. No recorded spot is
left out, as a filter drops many of the pick's errors along with its noise;
bands rank the entries instead, missed speech, the costliest error, first. The
pick also records each stretch of UNHEARD_WORDS or more words only the
reference recognizer heard, and each becomes an entry too. A shorter stretch,
or one only the transcript's recognizer heard, is not listed unless the fill
filled or flagged it.
"""

from __future__ import annotations

import math
import os
import shutil
import stat
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, assert_never

from pydantic import AfterValidator, ConfigDict, Json, NonNegativeInt, TypeAdapter, ValidationError

from scribe.coverage import GUARD_S, MATCH_S
from scribe.curated import fill_ranges
from scribe.errors import InputValidationError, ToolMissingError
from scribe.gaps import run_ffmpeg
from scribe.pick import GUARDED_DROP, UNHEARD_WORDS, Side, normalized, surplus
from scribe.schema import FiniteFloat
from scribe.vote import is_filler, word_key
from scribe.writers import escape_markdown, hms

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from scribe.gaps import Runner
    from scribe.schema import Transcript, Word

# A starting value taken from a simpler word count on one meeting's truth
# sample, to be re-measured per band: the pick's token folding differs from
# that count.
MANY_WORDS = 4
# Seconds of audio a clip holds on each side of its entry, so its words are
# heard with the words around them.
CLIP_MARGIN = 3.0

Band = Literal["A", "B", "C", "D", "E"]
Kind = Literal["spot", "fill", "unresolved", "unheard"]
BANDS: dict[Band, str] = {
    "A": "Words missing on one side",
    "B": "The pick was unsure or gave no answer",
    "C": f"{MANY_WORDS} or more words differ",
    "D": f"1 to {MANY_WORDS - 1} words differ",
    "E": (
        "Same words once folded; the difference is with the words around the spot "
        "(for example a number split differently)"
    ),
}
LISTED = (
    "Listed: every spot where the pick compared the two recognizers' readings, "
    "and every span the fill filled or flagged."
)
UNLISTED = (
    "Not listed: short stretches only one recognizer heard (unless the fill filled or flagged "
    "them), and words both got wrong the same way. Unlisted text is unverified."
)
# The two sentences above, for a transcript whose pick recorded its stretches.
LISTED_STRETCHES = (
    "Listed: every spot where the pick compared the two recognizers' readings, "
    "every span the fill filled or flagged, and every stretch of "
    f"{UNHEARD_WORDS} or more words only the reference recognizer heard."
)
UNLISTED_STRETCHES = (
    "Not listed: shorter stretches only one recognizer heard and stretches only the transcript's "
    "recognizer heard (unless the fill filled or flagged them), and words both got wrong the "
    "same way. Unlisted text is unverified."
)
STRETCHES_COUNTED = (
    "A stretch's words are counted as the pick counts them: fillers and repeats aside, "
    "a number written in words as one, a contraction as the words it stands for. A stretch "
    "where the transcript holds a filler is not listed, and words a later fill from the same "
    "reference put in are listed only with the fill; after more than one fill, so are the words "
    "any of them put in."
)
QUOTES = "Quotes are the words before cleanup; the reading copy may word them differently."
FILL_TIMED = (
    "Fill quotes are bounded by time only: this record does not say how many words each fill "
    "put in, so a quote may hold a word the transcript already had."
)

_Row = tuple[FiniteFloat, FiniteFloat, str, str, Side]


def _ordered(row: _Row) -> _Row:
    # Before 0 is outside the recording: a clip of it would hold the opening instead.
    if row[0] < 0:
        raise ValueError("a spot cannot start before the recording")
    if row[1] < row[0]:
        raise ValueError("a spot cannot end before it starts")
    return row


# Strict: a quoted number or a boolean in the record is drift, not a time.
_PICK_RECORD = TypeAdapter(
    Json[list[Annotated[_Row, AfterValidator(_ordered)]]],
    config=ConfigDict(strict=True),
)
_Stretch = tuple[FiniteFloat, FiniteFloat, str]


def _ordered_stretch(stretch: _Stretch) -> _Stretch:
    if stretch[0] < 0:
        raise ValueError("a stretch cannot start before the recording")
    if stretch[1] < stretch[0]:
        raise ValueError("a stretch cannot end before it starts")
    return stretch


_PICK_UNHEARD = TypeAdapter(
    Json[list[Annotated[_Stretch, AfterValidator(_ordered_stretch)]]],
    config=ConfigDict(strict=True),
)
_FILL_COUNTS = TypeAdapter(Json[list[NonNegativeInt]], config=ConfigDict(strict=True))


@dataclass(frozen=True)
class Dispute:
    """One entry: a place the two engines disagreed, and what the transcript holds there."""

    # Rank, from 1, running on across bands.
    number: int
    band: Band
    kind: Kind
    start: float
    end: float
    # The pick's side at a spot; None for a fill or unresolved span.
    side: Side | None
    # The words the transcript holds, and the name of the engine they came from:
    # blank for an unresolved span, whose words may be either engine's.
    delivered: str
    delivered_by: str
    # The reading set aside and its engine's name: at a fill, the engine that
    # heard nothing there. At an unheard stretch, the reference's words and engine.
    other: str
    other_by: str
    # The words quoted at a fill, or the transcript's words starting in an
    # unresolved span, ends included; 0 at a spot or an unheard stretch.
    words: int


@dataclass(frozen=True)
class Disputes:
    """A transcript's entries in rank order, and what they were made from."""

    # The source audio's file name.
    recording: str
    # Each engine's name, then its model where one is recorded.
    transcript_engine: str
    reference_engine: str
    fill_engine: str
    entries: tuple[Dispute, ...]
    # The record has fill spans but no fill_counts, so each fill quotes the
    # words inside its span's times.
    fills_by_time: bool
    # The record has pick_unheard, so the entries hold its stretches.
    stretches_listed: bool


def pick_record(transcript: Transcript, path: Path) -> list[_Row]:
    """Read the spots the pick recorded in `transcript`, read from `path`."""
    recorded = transcript.engine.params.get("pick_record")
    if recorded is None:
        raise InputValidationError(
            f"{path} has no pick_record; run `scribe transcribe` with the pick on, "
            "or `scribe pick`, first"
        )
    try:
        return _PICK_RECORD.validate_python(recorded)
    except ValidationError as exc:
        first = exc.errors()[0]
        row = f" row {first['loc'][0]}" if first["loc"] else ""
        raise InputValidationError(
            f"{path} has a malformed pick_record{row}: {first['msg']}"
        ) from exc


def _pick_unheard(transcript: Transcript, path: Path) -> list[_Stretch] | None:
    """Read the stretches only the reference heard; None for a pick that recorded none."""
    recorded = transcript.engine.params.get("pick_unheard")
    if recorded is None:
        return None
    try:
        return _PICK_UNHEARD.validate_python(recorded)
    except ValidationError as exc:
        first = exc.errors()[0]
        row = f" row {first['loc'][0]}" if first["loc"] else ""
        raise InputValidationError(
            f"{path} has a malformed pick_unheard{row}: {first['msg']}"
        ) from exc


def _engine_param(transcript: Transcript, path: Path, key: str, default: str | None) -> str:
    named = transcript.engine.params.get(key, default)
    if not isinstance(named, str) or not named.strip():
        raise InputValidationError(f"{path} has a pick_record but no {key} naming its engine")
    return named


def _ranges(transcript: Transcript, path: Path, key: str) -> list[tuple[float, float]]:
    ranges = fill_ranges(transcript.engine, path, key=key)
    for index, (start, _) in enumerate(ranges):
        if start < 0:
            raise InputValidationError(
                f"{path} has a malformed {key}: range {index} starts before the recording"
            )
    return ranges


def _counts(transcript: Transcript, path: Path, ranges: int) -> list[int] | None:
    recorded = transcript.engine.params.get("fill_counts")
    if recorded is None:
        return None
    try:
        counts = _FILL_COUNTS.validate_python(recorded)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise InputValidationError(
            f"{path} has a malformed fill_counts: {first['msg']} (at {where or 'top level'})"
        ) from exc
    if len(counts) != ranges:
        raise InputValidationError(
            f"{path} has a malformed fill_counts: not one count per range of fill_ranges "
            f"({len(counts)} against {ranges})"
        )
    return counts


def _filled(
    words: Sequence[Word], path: Path, index: int, span: tuple[float, float], count: int | None
) -> list[Word]:
    start, end = span
    if count is None:
        # Time alone cannot tell the word that closed the hole from the fill's
        # own words when it lies inside the span, or at its end with no length.
        return [word for word in words if start <= word.start and word.end <= end]
    # The fill put its words in as one run, just before the word that closed the
    # hole, the first starting at the span's start.
    first = next((at for at, word in enumerate(words) if word.start >= start), len(words))
    held = list(words[first : first + count])
    if len(held) < count:
        raise InputValidationError(
            f"{path} has a fill_counts of {count} for range {index} of fill_ranges, but only "
            f"{len(held)} words start at or after it"
        )
    return held


def _started(words: Sequence[Word], span: tuple[float, float]) -> list[str]:
    # An unresolved span's ends are window bounds, so a word starting on one is counted.
    start, end = span
    return [word.text for word in words if start <= word.start <= end]


def _name(engine: str) -> str:
    return engine.split(maxsplit=1)[0]


def _difference(mine: str, theirs: str) -> int:
    """Count the words, as the pick compares them, one reading holds beyond the other's."""
    first, second = Counter(normalized(mine)), Counter(normalized(theirs))
    return max((first - second).total(), (second - first).total())


def _band(side: Side, mine: str, theirs: str) -> Band:
    # A reading this much shorter than the other may have lost speech, whatever
    # the pick took.
    if side in {"guarded", "restored"} or abs(surplus(mine, theirs)) >= GUARDED_DROP:
        return "A"
    if side in {"unsure", "failed"}:
        return "B"
    differ = _difference(mine, theirs)
    if differ >= MANY_WORDS:
        return "C"
    # No word apart: the pick kept the spot because its readings differ with the
    # words around them, as "five" against "5" after "twenty".
    return "D" if differ else "E"


def _spot(row: _Row, said: str, heard: str) -> Dispute:
    start, end, mine, theirs, side = row
    # The pick's own rule: only these sides put the reference's words in.
    put_in = side in {"reference", "restored"}
    return Dispute(
        number=0,
        band=_band(side, mine, theirs),
        kind="spot",
        start=start,
        end=end,
        side=side,
        delivered=theirs if put_in else mine,
        delivered_by=heard if put_in else said,
        other=mine if put_in else theirs,
        other_by=said if put_in else heard,
        words=0,
    )


def _span(
    kind: Kind, held: Sequence[str], span: tuple[float, float], by: str, other: str
) -> Dispute:
    start, end = span
    return Dispute(
        number=0,
        band="A",
        kind=kind,
        start=start,
        end=end,
        side=None,
        delivered=" ".join(held),
        delivered_by=by,
        other="",
        other_by=other,
        words=len(held),
    )


def _unheard(stretch: _Stretch, said: str, heard: str) -> Dispute:
    start, end, words = stretch
    return Dispute(
        number=0,
        band="A",
        kind="unheard",
        start=start,
        end=end,
        side=None,
        delivered="",
        delivered_by=said,
        other=words,
        other_by=heard,
        words=0,
    )


def _timely(stretch: _Stretch, places: Mapping[int, Word]) -> bool:
    """Whether a run's words can be those at `places` of a stretch, by the stretch's times.

    The record times a stretch only as a whole: its first word starts, and its last ends, when
    it does.
    """
    start, end, quote = stretch
    first = min(word.start for word in places.values())
    last = max(first, *(word.end for word in places.values()))
    if first < start or last > end:
        return False
    if (0 in places and first != start) or (len(quote.split()) - 1 in places and last != end):
        return False
    # A run put in before the pick can lie beside the stretch, and hold its nearest words said
    # again at the instant the stretch starts or ends.
    return first != last or first not in {start, end}


def _unexplained(
    stretch: _Stretch, places: Mapping[int, Word], run: Sequence[Word], own: Sequence[Word]
) -> int:
    """Count the words of a stretch the fill treated otherwise, had `run` put in those at `places`.

    `coverage.fill_holes` walks the reference's words in a hole, each using up one copy of it
    among `own`, the transcript's own words, near the hole. A run goes from the first word with
    no copy left to the last, so each word before it, after it or left out of it has a copy, and
    its first has none. Words the stretch's times do not put in the hole are not counted.
    """
    start, end, quote = stretch
    opens = max((word.end for word in own if word.start < run[0].start), default=0.0)
    closes = min((word.start for word in own if word.start >= run[0].start), default=math.inf)
    copies = Counter(
        word_key(word.text) for word in own if opens - MATCH_S <= word.start <= closes + MATCH_S
    )
    heard = quote.split()
    # The first word of a stretch that starts at the edge of the hole is not in it.
    low = 0 if start >= opens + GUARD_S else 1 if start >= opens else min(places)
    high = len(heard) if end <= closes - GUARD_S else max(places) + 1
    count = 0
    for place in range(low, high):
        key = word_key(heard[place])
        copied = is_filler(key) or copies[key] > 0
        copies[key] -= 1
        if place not in places:
            count += not copied
        elif places[place] is run[0]:
            count += copied
    return count


def _keys(texts: Sequence[str]) -> list[str]:
    """Return what each word is compared by: a second run can write it in another case or mark."""
    return [word_key(text) or text for text in texts]


def _put_in(
    stretch: _Stretch, run: Sequence[Word], stop: int, own: Sequence[Word]
) -> dict[int, Word]:
    """Return the words of a stretch a fill's run put in, by place among its first `stop` words.

    A stretch and a run are each unbroken in the reference, so they share every word up to an
    end of one. A run is broken only where the fill left out a word the transcript has.
    """
    start, end, quote = stretch
    heard = quote.split()
    texts = [(text, word) for word in run for text in word.text.split()]
    ours, theirs = _keys(heard), _keys([text for text, _ in texts])
    found: list[tuple[tuple[bool, int, int, int], dict[int, Word]]] = []
    # Each place the run's first word can have, those before the stretch included.
    for at in range(1 - len(texts), stop):
        low, high = max(at, 0), min(at + len(texts), len(heard))
        shared = texts[low - at : high - at]
        if not shared or high > stop or theirs[low - at : high - at] != ours[low:high]:
            continue
        places = {low + index: word for index, (_, word) in enumerate(shared)}
        if not _timely(stretch, places):
            continue
        # Of words said more than once, the run holds those written as it writes them, then those
        # that start or end the stretch when it does, then those the fill's walk of the hole
        # explains best, then the last: it leaves out the first copies of words the transcript has.
        ends = (low == 0) + (high == len(heard))
        exact = [text for text, _ in shared] == heard[low:high]
        rank = (exact, ends, -_unexplained(stretch, places, run, own), at)
        found.append((rank, places))
    if found:
        return max(found, key=lambda place: place[0])[1]
    broken: dict[int, Word] = {}
    for key, (_, word) in zip(reversed(theirs), reversed(texts), strict=True):
        if start <= word.start and word.end <= end:
            place = next((at for at in reversed(range(stop)) if ours[at] == key), None)
            if place is None:
                return {}
            broken[place], stop = word, place
    # Such a run can also lie beside the stretch, and hold words of it said again.
    fits = (
        len(broken) > 1 and _timely(stretch, broken) and not _unexplained(stretch, broken, run, own)
    )
    return broken if fits else {}


def _left_out(
    stretch: _Stretch, runs: Sequence[Sequence[Word]], own: Sequence[Word]
) -> list[_Stretch]:
    """Return the parts of a stretch that hold no word a fill's runs put in: all, if none did.

    A part shorter than UNHEARD_WORDS is left out, as the pick leaves out such a stretch. A
    part's times are bounded by the put-in words beside it.
    """
    start, end, quote = stretch
    heard = quote.split()
    put_in: dict[int, Word] = {}
    for run in reversed(runs):
        if run and run[0].start <= end and start <= max(word.end for word in run):
            put_in |= _put_in(stretch, run, min(put_in, default=len(heard)), own)
    if not put_in:
        return [stretch]
    parts: list[_Stretch] = []
    at, low = 0, start
    for place in sorted(put_in):
        word = put_in[place]
        parts.append((low, max(low, word.start), " ".join(heard[at:place])))
        at, low = place + 1, max(low, word.end)
    parts.append((low, end, " ".join(heard[at:])))
    return [part for part in parts if len(normalized(part[2])) >= UNHEARD_WORDS]


def _credited(fill: str, heard: str, span: tuple[float, float], rows: Sequence[_Row]) -> str:
    """Name the engine(s) a fill's words may have come from, once the pick ran over them.

    A pick row that put the reference's words in (side reference or restored) and
    shares some length of time with the span may have replaced fill words with
    another engine's, so the entry then names both; the record does not say which
    words are whose. A row that meets the span only at an instant does not count.
    """
    start, end = span
    mixed = fill != heard and any(
        row[4] in {"reference", "restored"} and max(start, row[0]) < min(end, row[1])
        for row in rows
    )
    return f"{fill} and {heard}" if mixed else fill


def find_disputes(transcript: Transcript, path: Path) -> Disputes:
    """List every spot and stretch the pick recorded and every span the fill did, in rank order.

    Args:
        transcript: A transcript the pick ran on.
        path: File it was read from, to name in an error.

    Returns:
        Its entries numbered from 1 by band, A first, then by start and end.
        A: a reading GUARDED_DROP or more words shorter than the other, as
        the pick counts them, a spot guarded or restored, and every fill and
        unresolved span. B: the pick unsure or failed. C: readings MANY_WORDS
        or more words apart. D: fewer. E: none, the readings differing only
        with the words around them. Every stretch in pick_unheard is in A too,
        less the words a fill from the pick's reference put in, or any fill once
        an earlier one had put words in.

    Raises:
        InputValidationError: there is no pick_record, or it, pick_unheard, the
            engine it names, the fill's ranges or its counts are malformed, a time
            before 0 among them, or a count runs past the transcript's words.

    """
    rows = pick_record(transcript, path)
    engine = transcript.engine
    reference = _engine_param(transcript, path, "pick_reference", None)
    filler = _engine_param(transcript, path, "fill_reference", reference)
    said, heard = engine.name, _name(reference)
    words = transcript.words
    fills = _ranges(transcript, path, "fill_ranges")
    counts = _counts(transcript, path, len(fills))
    stretches = _pick_unheard(transcript, path)
    entries = [_spot(row, said, heard) for row in rows]
    runs = [
        _filled(words, path, index, span, None if counts is None else counts[index])
        for index, span in enumerate(fills)
    ]
    # A fill run after the pick can put in words of a stretch, and its own entry quotes them.
    # The record names the last fill's reference and counts its words. Where the runs hold more,
    # an earlier fill put some in, and its reference, the pick's or not, is not recorded.
    earlier = counts is not None and sum(counts) != engine.params.get("fill_words", sum(counts))
    put_in = runs if filler == reference or earlier else []
    inserted = {id(word) for run in runs for word in run}
    own = [word for word in words if id(word) not in inserted]
    entries += [
        _unheard(part, said, heard)
        for stretch in stretches or []
        for part in _left_out(stretch, put_in, own)
    ]
    entries += [
        _span(
            "fill",
            [word.text for word in run],
            span,
            _credited(_name(filler), heard, span, rows),
            said,
        )
        for span, run in zip(fills, runs, strict=True)
    ]
    entries += [
        _span("unresolved", _started(words, span), span, "", "")
        for span in _ranges(transcript, path, "fill_unresolved_ranges")
    ]
    ranked = sorted(entries, key=lambda entry: (entry.band, entry.start, entry.end))
    return Disputes(
        recording=Path(transcript.source.ref).name,
        transcript_engine=said if engine.model is None else f"{said} {engine.model}",
        reference_engine=reference,
        fill_engine=filler,
        entries=tuple(replace(entry, number=number) for number, entry in enumerate(ranked, 1)),
        fills_by_time=bool(fills) and counts is None,
        stretches_listed=stretches is not None,
    )


def _quoted(reading: str) -> str:
    collapsed = " ".join(reading.split())
    return f'"{escape_markdown(collapsed)}"' if collapsed else "(nothing)"


def _times(entry: Dispute) -> str:
    # Rounded outward, so the span shown holds every word of the entry.
    return f"{hms(math.floor(entry.start))}\N{EN DASH}{hms(math.ceil(entry.end))}"


def _line(entry: Dispute, clip: Path | None) -> str:
    match entry.kind:
        case "fill":
            body = (
                f"{entry.other_by} heard nothing; filled from {entry.delivered_by}: "
                f"{_quoted(entry.delivered)}"
            )
        case "unheard":
            body = (
                f"{entry.delivered_by} heard nothing; not in the transcript, from "
                f"{entry.other_by}: {_quoted(entry.other)}"
            )
        case "unresolved":
            words = f"{entry.words} {'word' if entry.words == 1 else 'words'}"
            body = f"possible dropped speech the fill could not repair; {words} delivered here"
        case "spot":
            body = (
                f"{entry.delivered_by} ({entry.side}): {_quoted(entry.delivered)} ] "
                f"{entry.other_by}: {_quoted(entry.other)}"
            )
        case _:
            assert_never(entry.kind)
    linked = "" if clip is None else f" \N{MIDDLE DOT} clip: {clip.as_posix()}"
    return f"{entry.number}. {_times(entry)} \N{MIDDLE DOT} {body}{linked}"


def render_disputes(disputes: Disputes, clips: Mapping[int, Path] | None = None) -> str:
    """Render the entries as Markdown: a header, then one section per band that holds any.

    Args:
        disputes: What `find_disputes` found.
        clips: Each entry's clip by its number, as a path relative to the
            Markdown file; an entry without one is not linked.

    Returns:
        The Markdown, ending in a newline.

    """
    entries, linked = disputes.entries, clips or {}
    bands = Counter(entry.band for entry in entries)
    kinds = Counter(entry.kind for entry in entries)
    lines = [
        f"# Disputes: {disputes.recording}",
        "",
        f"- Transcript: {disputes.transcript_engine}",
        f"- Reference: {disputes.reference_engine}",
    ]
    if disputes.fill_engine != disputes.reference_engine:
        lines.append(f"- Fill reference: {disputes.fill_engine}")
    lines += [
        f"- Fill spans: {kinds['fill']}; unresolved spans: {kinds['unresolved']} "
        "(both listed in A)",
        "",
        LISTED_STRETCHES if disputes.stretches_listed else LISTED,
        "",
        UNLISTED_STRETCHES if disputes.stretches_listed else UNLISTED,
        "",
        *([STRETCHES_COUNTED, ""] if disputes.stretches_listed else []),
        QUOTES,
        "",
        *([FILL_TIMED, ""] if disputes.fills_by_time else []),
        "Entries by band, likeliest errors first:",
        "",
        *(f"- {band}. {label}: {bands[band]}" for band, label in BANDS.items()),
    ]
    for band, label in BANDS.items():
        held = [entry for entry in entries if entry.band == band]
        if held:
            lines += ["", f"## {band}. {label} ({len(held)})", ""]
            lines += [_line(entry, linked.get(entry.number)) for entry in held]
    return "\n".join(lines) + "\n"


def summarize(disputes: Disputes) -> str:
    """Count the entries per band, and the fill's spans among them, for a progress line."""
    entries = disputes.entries
    bands = Counter(entry.band for entry in entries)
    kinds = Counter(entry.kind for entry in entries)
    counts = ", ".join(f"{band} {bands[band]}" for band in BANDS)
    listed = f"{len(entries)} {'entry' if len(entries) == 1 else 'entries'}"
    fills = f"{kinds['fill']} fill {'span' if kinds['fill'] == 1 else 'spans'}"
    return f"{listed}: {counts}; {fills}, {kinds['unresolved']} unresolved"


def clips_directory(markdown: Path) -> Path:
    """Name the directory beside `markdown` for its clips: .md becomes .clips, else it is added."""
    if markdown.suffix == ".md":
        return markdown.with_suffix(".clips")
    return markdown.with_name(f"{markdown.name}.clips")


def _window(entry: Dispute, duration: float | None) -> tuple[float, float]:
    """Return where an entry's clip starts and how long it runs, in seconds."""
    start, end = max(entry.start - CLIP_MARGIN, 0.0), entry.end + CLIP_MARGIN
    if duration is not None:
        # The entry's own start, not its clip's: a clip of an entry just past the
        # end would hold only the lead-in, none of the entry.
        if entry.start >= duration:
            raise InputValidationError(
                f"entry {entry.number} starts at {hms(entry.start)}, at or past the "
                f"recording's end at {hms(duration)}"
            )
        end = min(end, duration)
    return start, end - start


def _check_directory(directory: Path) -> None:
    if not directory.is_dir():
        # A dangling link too: making the directory would fail on it.
        if directory.exists() or directory.is_symlink():
            raise InputValidationError(f"{directory}, where the clips go, is not a directory")
        return
    try:
        held = next(directory.iterdir(), None)
    except OSError as exc:
        raise InputValidationError(f"cannot read the clips directory {directory}: {exc}") from exc
    # Never emptied or written over: they may be the only copy of an earlier run's clips.
    if held is not None:
        raise InputValidationError(
            f"the clips directory {directory} is not empty; clips an earlier run left, whole "
            "or partial, block this one until the directory is removed"
        )


def _clips_mode(target: Path) -> int:
    """The mode the clips directory ends with: the existing one's, else mkdir's."""
    if target.is_dir():
        return stat.S_IMODE(target.stat().st_mode)
    umask = os.umask(0)
    os.umask(umask)
    return 0o777 & ~umask


def cut_clips(
    entries: Sequence[Dispute],
    audio: Path,
    directory: Path,
    *,
    duration: float | None,
    run: Runner = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> dict[int, Path]:
    """Cut each entry's span of `audio`, CLIP_MARGIN s on each side, into an AAC file.

    A clip starts no earlier than 0 and, when `duration` is known, ends no
    later than it. It is named for its entry's number, padded to 3 digits,
    and start: 001-000840.m4a. Everything is checked before anything is made;
    the clips are cut into a temporary directory beside `directory`, or beside
    the directory it links to, and moved into place when every cut has
    succeeded. An existing `directory` is used only if it is empty.

    Args:
        entries: The entries to cut a clip for.
        audio: The recording, already checked to be the transcript's.
        directory: Where the clips go.
        duration: The recording's length in seconds, where known.
        run: Runs ffmpeg.
        which: Finds ffmpeg on PATH.

    Returns:
        Each entry's number and the clip cut for it.

    Raises:
        ToolMissingError: ffmpeg is not on PATH.
        InputValidationError: `directory` is not a directory or is not empty,
            or an entry starts at or past the recording's end.
        ExternalServiceError: ffmpeg failed; `directory` is left as it was.

    """
    if which("ffmpeg") is None:
        raise ToolMissingError("ffmpeg is not on PATH; the clips are cut with it")
    cuts = [
        (entry.number, directory / f"{entry.number:03d}-{hms(entry.start).replace(':', '')}.m4a")
        for entry in entries
    ]
    windows = [_window(entry, duration) for entry in entries]
    _check_directory(directory)
    # A link to an empty directory passes the check, and rename does not replace
    # a link: the clips go to the directory it names, as they would through it.
    target = directory.resolve() if directory.is_symlink() else directory
    try:
        staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=target.parent))
    except OSError as exc:
        raise InputValidationError(f"cannot make the clips directory {directory}: {exc}") from exc
    # Absolute, so a colon in a relative name is not read as a protocol; -vn, so
    # the picture of a video container is not decoded for nothing; -ss before
    # -i, so ffmpeg seeks rather than decodes its way to the start.
    source = str(audio.absolute())
    try:
        # mkdtemp makes it 0o700; the directory it replaces keeps its mode, and a new one
        # gets what mkdir would give.
        staging.chmod(_clips_mode(target))
        for (_, clip), (start, length) in zip(cuts, windows, strict=True):
            timing = ["-ss", f"{start:.3f}", "-t", f"{length:.3f}"]
            argv = ["ffmpeg", "-nostdin", "-v", "error", *timing, "-i", source]
            run_ffmpeg(run, [*argv, "-vn", "-c:a", "aac", str((staging / clip.name).absolute())])
        # Onto an empty directory, which _check_directory proved it is, rename replaces it.
        staging.rename(target)
    except BaseException as exc:
        # A failed cut leaves `directory` as it was: no clip of this run beside an earlier list.
        shutil.rmtree(staging, ignore_errors=True)
        if isinstance(exc, OSError):
            raise InputValidationError(
                f"cannot make the clips directory {directory}: {exc}"
            ) from exc
        raise
    return dict(cuts)
