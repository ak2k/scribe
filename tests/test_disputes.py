"""`scribe disputes`: every spot the two recognizers disagreed on, ranked, in one sidecar file."""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import stat
import subprocess
from collections import Counter
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from scribe import disputes
from scribe.cli import app, disputes_command
from scribe.coverage import fill_holes
from scribe.disputes import find_disputes, render_disputes
from scribe.errors import InputValidationError
from scribe.pick import Side, assemble, find_spots
from scribe.schema import Engine, Source, Transcript, Word

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from typer.testing import Result

    from scribe.disputes import Dispute, Disputes

Row = tuple[float, float, str, str, str]

REFERENCE = "parakeet-mlx mlx-community/parakeet-tdt-0.6b-v3"
LISTED = (
    "Listed: every spot where the pick compared the two recognizers' readings, "
    "and every span the fill filled or flagged."
)
UNLISTED = (
    "Not listed: short stretches only one recognizer heard (unless the fill filled or flagged "
    "them), and words both got wrong the same way. Unlisted text is unverified."
)
QUOTES = "Quotes are the words before cleanup; the reading copy may word them differently."
FILL_TIMED = (
    "Fill quotes are bounded by time only: this record does not say how many words each fill "
    "put in, so a quote may hold a word the transcript already had."
)
FOLDED = (
    "Same words once folded; the difference is with the words around the spot "
    "(for example a number split differently)"
)
SIDES: tuple[str, ...] = get_args(Side)
runner = CliRunner()


def _transcript(
    rows: Sequence[Row] = (),
    *,
    words: Sequence[Word] = (),
    params: Mapping[str, float | str | None] | None = None,
    duration: float | None = 60.0,
    ref: str = "recording.mp3",
    sha256: str | None = None,
) -> Transcript:
    """A picked transcript whose pick_record holds `rows`; a param set to None is left out."""
    recorded: dict[str, float | str | None] = {
        "pick_reference": REFERENCE,
        "pick_spots": len(rows),
        "pick_record": json.dumps([list(row) for row in rows]),
    }
    recorded |= params or {}
    return Transcript(
        source=Source(kind="audio", ref=ref, sha256=sha256),
        engine=Engine(
            name="xai-stt",
            model="grok-voice-transcribe-2.0",
            params={key: value for key, value in recorded.items() if value is not None},
        ),
        duration=duration,
        text=" ".join(word.text for word in words),
        words=list(words),
    )


def _entries(*rows: Row, **params: float | str | None) -> tuple[Dispute, ...]:
    return find_disputes(_transcript(rows, params=params), Path("meeting.json")).entries


def _numbered(markdown: str) -> list[str]:
    return [line for line in markdown.splitlines() if re.match(r"\d+\. ", line)]


def _invoke(path: Path, *args: str) -> Result:
    return runner.invoke(app, ["disputes", str(path), *args])


@pytest.mark.parametrize(
    ("side", "mine", "theirs", "band"),
    [
        pytest.param("unsure", "go", "go and fetch my red hat", "A", id="unsure-surplus-5-is-A"),
        pytest.param("transcript", "go and fetch my red hat", "go", "A", id="surplus-minus-5-is-A"),
        pytest.param("transcript", "go", "go and fetch my hat", "C", id="surplus-4-is-not-A"),
        pytest.param(
            "reference", "see. And so that's the,", "think", "A", id="folded-surplus-5-is-A"
        ),
        pytest.param("restored", "cat", "hat", "A", id="restored-is-A"),
        pytest.param("guarded", "cat", "hat", "A", id="guarded-is-A"),
        pytest.param("failed", "the cat sat down", "a dog ran up", "B", id="failed-is-B"),
        pytest.param("failed", "go", "go and fetch my red hat", "A", id="failed-surplus-5-is-A"),
        pytest.param("unsure", "cat", "hat", "B", id="unsure-is-B"),
        pytest.param(
            "reference", "the cat sat down", "a dog ran up", "C", id="reference-cdiff-4-C"
        ),
        pytest.param("transcript", "the big red", "a small blue", "D", id="cdiff-3-is-D"),
        pytest.param("reference", "cat", "hat", "D", id="cdiff-1-is-D"),
        pytest.param("transcript", "a cat and a dog", "a cat and dog", "D", id="repeat-counts"),
        pytest.param("transcript", "gonna go", "going to go", "E", id="cdiff-0-is-E"),
        pytest.param("reference", "Cat.", "cat", "E", id="punctuation-only-is-E"),
    ],
)
def test_each_spot_takes_the_first_band_its_rule_matches(
    side: str, mine: str, theirs: str, band: str
) -> None:
    (entry,) = _entries((1.0, 2.0, mine, theirs, side))

    assert (entry.kind, entry.band, entry.side) == ("spot", band, side)


def _timed(*texts: str) -> list[Word]:
    return [Word(text=text, start=float(at), end=at + 0.5) for at, text in enumerate(texts)]


def test_a_number_split_across_a_spots_edge_is_the_same_words_once_folded() -> None:
    said = _timed("we", "had", "twenty", "five", "people")
    heard = _timed("we", "had", "twenty", "5", "people")
    (spot,) = find_spots(said, heard)
    mine = said[spot.transcript.start : spot.transcript.stop]
    theirs = heard[spot.reference.start : spot.reference.stop]
    row: Row = (
        mine[0].start,
        max(word.end for word in mine),
        " ".join(word.text for word in mine),
        " ".join(word.text for word in theirs),
        "transcript",
    )
    # Only the edge of the number is in the spot: 25 against 20 5 is outside it.
    assert row[2:4] == ("five", "5")

    found = find_disputes(_transcript([row]), Path("m.json"))

    (entry,) = found.entries
    assert entry.band == "E"
    assert f"\n## E. {FOLDED} (1)\n" in render_disputes(found)


def test_a_spot_on_a_word_that_ends_before_it_starts_is_listed() -> None:
    # The schema allows a word that ends before it starts; the pick records a spot on it.
    heard = _timed("we", "had", "hats", "today")
    said = [*heard[:2], Word(text="cats", start=2.0, end=1.9), heard[3]]
    reference = Transcript(
        source=Source(kind="audio", ref="recording.mp3"),
        engine=Engine(name="parakeet-mlx", model="mlx-community/parakeet-tdt-0.6b-v3"),
        duration=None,
        text="",
        words=heard,
    )
    spots = find_spots(said, heard)
    sides: list[Side] = ["transcript"] * len(spots)
    picked = assemble(_transcript(words=said), reference, spots, sides, {})

    try:
        entries = find_disputes(picked, Path("m.json")).entries
    except InputValidationError as exc:
        entries, refused = (), str(exc)
    else:
        refused = ""

    assert refused == ""
    assert [(entry.start, entry.delivered, entry.other) for entry in entries] == [
        (2.0, "cats", "hats")
    ]


@pytest.mark.parametrize("side", SIDES)
def test_the_delivered_reading_is_the_one_the_transcript_holds(side: str) -> None:
    (entry,) = _entries((1.0, 2.0, "said", "say", side))

    put_in = side in {"reference", "restored"}
    delivered = ("say", "parakeet-mlx") if put_in else ("said", "xai-stt")
    other = ("said", "xai-stt") if put_in else ("say", "parakeet-mlx")
    assert (entry.delivered, entry.delivered_by) == delivered
    assert (entry.other, entry.other_by) == other


def test_a_spot_line_names_the_delivered_reading_its_engine_and_the_rejected_one() -> None:
    found = find_disputes(
        _transcript([(520.05, 520.19, "said", "say", "reference")]), Path("m.json")
    )

    (line,) = _numbered(render_disputes(found))
    assert line == (
        '1. 00:08:40\N{EN DASH}00:08:41 \N{MIDDLE DOT} parakeet-mlx (reference): "say" ] '
        'xai-stt: "said"'
    )


def test_a_reading_is_quoted_with_what_would_render_as_markup_escaped() -> None:
    found = find_disputes(
        _transcript([(1.0, 2.0, "*real* <unk>", "__init__ `x` &amp; [1] a\\b", "transcript")]),
        Path("m.json"),
    )

    (line,) = _numbered(render_disputes(found))
    assert line.endswith(
        'xai-stt (transcript): "\\*real\\* \\<unk>" ] '
        'parakeet-mlx: "\\_\\_init\\_\\_ \\`x\\` \\&amp; \\[1] a\\\\b"'
    )


def test_readings_collapse_whitespace_and_an_empty_one_is_nothing() -> None:
    found = find_disputes(
        _transcript([(1.0, 2.0, "  the\n cat\t sat ", "", "transcript")]), Path("m.json")
    )

    (line,) = _numbered(render_disputes(found))
    assert line.endswith('xai-stt (transcript): "the cat sat" ] parakeet-mlx: (nothing)')


def test_every_row_is_listed_once_ranked_by_band_then_time_and_numbered_throughout() -> None:
    rows: list[Row] = [
        (40.0, 41.0, "cat", "hat", "transcript"),
        (30.0, 31.0, "cat", "hat", "unsure"),
        (20.0, 22.0, "cat", "hat", "reference"),
        (20.0, 21.0, "cat", "hat", "transcript"),
        (10.0, 11.0, "cat", "hat", "guarded"),
        (5.0, 6.0, "gonna go", "going to go", "transcript"),
        (1.0, 2.0, "cat", "hat", "failed"),
    ]

    entries = _entries(*rows)

    assert [(entry.number, entry.band, entry.start, entry.end) for entry in entries] == [
        (1, "A", 10.0, 11.0),
        (2, "B", 1.0, 2.0),
        (3, "B", 30.0, 31.0),
        (4, "D", 20.0, 21.0),
        (5, "D", 20.0, 22.0),
        (6, "D", 40.0, 41.0),
        (7, "E", 5.0, 6.0),
    ]


def test_the_header_names_the_recording_both_engines_the_counts_and_the_caveats() -> None:
    rows: list[Row] = [
        (1.0, 2.0, "cat", "hat", "guarded"),
        (3.0, 4.0, "cat", "hat", "unsure"),
        (5.0, 6.0, "cat", "hat", "failed"),
        (7.0, 8.0, "cat", "hat", "transcript"),
    ]
    transcript = _transcript(
        rows,
        params={"fill_ranges": "[[10.0, 11.0]]", "fill_unresolved_ranges": "[[9.0, 20.0]]"},
        ref="/audio/meetings/recording.mp3",
    )

    markdown = render_disputes(find_disputes(transcript, Path("m.json")))

    assert markdown.startswith("# Disputes: recording.mp3\n")
    assert "- Transcript: xai-stt grok-voice-transcribe-2.0\n" in markdown
    assert f"- Reference: {REFERENCE}\n" in markdown
    assert "- Fill spans: 1; unresolved spans: 1 (both listed in A)\n" in markdown
    assert f"\n{LISTED}\n" in markdown
    assert f"\n{UNLISTED}\n" in markdown
    assert f"\n{QUOTES}\n" in markdown
    assert (
        "- A. Words missing on one side: 3\n"
        "- B. The pick was unsure or gave no answer: 2\n"
        "- C. 4 or more words differ: 0\n"
        "- D. 1 to 3 words differ: 1\n"
        f"- E. {FOLDED}: 0\n"
    ) in markdown
    sections = re.findall(r"^## .*$", markdown, re.MULTILINE)
    assert sections == [
        "## A. Words missing on one side (3)",
        "## B. The pick was unsure or gave no answer (2)",
        "## D. 1 to 3 words differ (1)",
    ]
    assert len(_numbered(markdown)) == len(rows) + 2


def test_a_fill_entry_carries_the_words_delivered_in_its_span() -> None:
    words = [
        Word(text=text, start=start, end=start + 0.2)
        for text, start in [("before", 9.7), ("we", 10.0), ("lost", 11.0), ("this", 11.8)]
    ]
    words.append(Word(text="after", start=12.0, end=12.3))
    transcript = _transcript(words=words, params={"fill_ranges": "[[10.0, 12.0]]"})

    found = find_disputes(transcript, Path("m.json"))

    (entry,) = found.entries
    assert (entry.kind, entry.band, entry.delivered, entry.words) == (
        "fill",
        "A",
        "we lost this",
        3,
    )
    (line,) = _numbered(render_disputes(found))
    assert line == (
        "1. 00:00:10\N{EN DASH}00:00:12 \N{MIDDLE DOT} xai-stt heard nothing; "
        'filled from parakeet-mlx: "we lost this"'
    )


Timed = tuple[str, float, float]


def _filled(own: Sequence[Timed], heard: Sequence[Timed]) -> Transcript:
    """Fill a picked transcript of `own` from `heard`, as the fill does."""
    reference = Transcript(
        source=Source(kind="audio", ref="recording.mp3"),
        engine=Engine(name="parakeet-mlx", model="mlx-community/parakeet-tdt-0.6b-v3"),
        duration=None,
        text="",
        words=[Word(text=text, start=start, end=end) for text, start, end in heard],
    )
    own_words = [Word(text=text, start=start, end=end) for text, start, end in own]
    filled, _ = fill_holes(_transcript(words=own_words), reference)
    return filled


ONE_TWO: list[Timed] = [("one", 1.0, 1.4), ("two", 1.8, 2.2)]


@pytest.mark.parametrize(
    ("own", "heard", "ranges"),
    [
        pytest.param(
            [("before", 0.0, 0.4), ("after", 3.0, 3.3)],
            [*ONE_TWO, ("three", 2.5, 3.0), ("after", 3.0, 3.3)],
            "[[1.0, 3.0]]",
            id="closer-starts-at-the-span-end",
        ),
        pytest.param(
            [("before", 0.0, 0.4), ("the", 3.0, 3.2)],
            [*ONE_TWO, ("three", 2.5, 3.25)],
            "[[1.0, 3.25]]",
            id="closer-inside-the-span",
        ),
        pytest.param(
            [("before", 0.0, 0.4), ("the", 3.0, 3.2), ("end", 3.4, 3.7)],
            [*ONE_TWO, ("three", 2.5, 3.8)],
            "[[1.0, 3.8]]",
            id="span-overshoots-the-next-word",
        ),
        pytest.param(
            [("before", 0.0, 0.4), ("after", 3.0, 3.0)],
            [*ONE_TWO, ("three", 2.5, 3.0)],
            "[[1.0, 3.0]]",
            id="zero-length-closer-at-the-span-end",
        ),
    ],
)
def test_a_fill_entry_holds_only_the_words_the_fill_put_in(
    own: list[Timed], heard: list[Timed], ranges: str
) -> None:
    filled = _filled(own, heard)
    assert filled.engine.params["fill_ranges"] == ranges

    found = find_disputes(filled, Path("m.json"))

    (entry,) = found.entries
    assert (entry.kind, entry.delivered, entry.words) == ("fill", "one two three", 3)
    assert entry.words == filled.engine.params["fill_words"]
    assert FILL_TIMED not in render_disputes(found)


def test_a_record_without_fill_counts_bounds_its_fill_quotes_by_time_and_says_so() -> None:
    words = [
        Word(text=text, start=start, end=end)
        for text, start, end in [
            ("before", 0.0, 0.4),
            *ONE_TWO,
            ("three", 2.5, 3.25),
            ("the", 3.0, 3.2),
            ("end", 3.4, 3.7),
        ]
    ]
    transcript = _transcript(words=words, params={"fill_ranges": "[[1.0, 3.25]]"})

    markdown = render_disputes(find_disputes(transcript, Path("m.json")))

    # A closer inside the span is quoted: time alone cannot tell it from a filled word.
    (line,) = _numbered(markdown)
    assert line.endswith('filled from parakeet-mlx: "one two three the"')
    assert f"\n{QUOTES}\n\n{FILL_TIMED}\n" in markdown
    unfilled = _transcript(words=words, params={"fill_ranges": "[]"})
    assert FILL_TIMED not in render_disputes(find_disputes(unfilled, Path("m.json")))


def test_a_fill_entry_quotes_its_count_of_words_from_the_first_at_its_start() -> None:
    words = [
        Word(text=text, start=start, end=end)
        for text, start, end in [
            ("before", 0.0, 0.4),
            *ONE_TWO,
            ("three", 2.5, 3.25),
            ("the", 3.0, 3.2),
        ]
    ]
    counted = {"fill_ranges": "[[1.0, 3.25], [3.0, 3.0]]", "fill_counts": "[3, 0]"}

    entries = find_disputes(_transcript(words=words, params=counted), Path("m.json")).entries

    assert [(entry.delivered, entry.words) for entry in entries] == [("one two three", 3), ("", 0)]


@pytest.mark.parametrize(
    "recorded",
    [
        pytest.param("[3, 4]", id="more-than-the-ranges"),
        pytest.param("[]", id="fewer-than-the-ranges"),
        pytest.param("[-1]", id="negative"),
        pytest.param("[3.0]", id="float"),
        pytest.param("[true]", id="boolean"),
        pytest.param("3", id="not-a-list"),
    ],
)
def test_malformed_fill_counts_exit_2_naming_them(tmp_path: Path, recorded: str) -> None:
    path = tmp_path / "meeting.json"
    _transcript(params={"fill_ranges": "[[1.0, 2.0]]", "fill_counts": recorded}).dump(path)

    result = _invoke(path)

    assert result.exit_code == 2
    assert result.stderr.startswith(f"scribe: {path} has a malformed fill_counts")
    assert not (tmp_path / "meeting.disputes.md").exists()


def test_a_fill_count_past_the_last_word_exits_2_naming_its_range(tmp_path: Path) -> None:
    path = tmp_path / "meeting.json"
    words = [
        Word(text=text, start=start, end=start + 0.2) for text, start in [("a", 1.0), ("b", 2.0)]
    ]
    _transcript(words=words, params={"fill_ranges": "[[1.0, 2.2]]", "fill_counts": "[3]"}).dump(
        path
    )

    result = _invoke(path)

    assert result.exit_code == 2
    assert "fill_counts" in result.stderr
    assert "range 0" in result.stderr
    assert not (tmp_path / "meeting.disputes.md").exists()


def test_an_unresolved_entry_counts_the_words_delivered_in_its_span() -> None:
    starts = [29.9, 30.0, 45.0, 60.0, 60.1]
    words = [Word(text="w", start=start, end=start + 0.1) for start in starts]
    transcript = _transcript(words=words, params={"fill_unresolved_ranges": "[[30.0, 60.0]]"})

    found = find_disputes(transcript, Path("m.json"))

    (entry,) = found.entries
    assert (entry.kind, entry.band, entry.words) == ("unresolved", "A", 3)
    (line,) = _numbered(render_disputes(found))
    assert line == (
        "1. 00:00:30\N{EN DASH}00:01:00 \N{MIDDLE DOT} possible dropped speech the fill "
        "could not repair; 3 words delivered here"
    )


def test_fill_and_unresolved_spans_sort_with_band_a_spots_and_overlaps_stay() -> None:
    entries = _entries(
        (12.0, 13.0, "cat", "hat", "guarded"),
        (50.0, 51.0, "cat", "hat", "transcript"),
        fill_ranges="[[11.0, 11.5]]",
        fill_unresolved_ranges="[[10.0, 40.0]]",
    )

    assert [(entry.number, entry.kind, entry.band, entry.start) for entry in entries] == [
        (1, "unresolved", "A", 10.0),
        (2, "fill", "A", 11.0),
        (3, "spot", "A", 12.0),
        (4, "spot", "D", 50.0),
    ]


def test_fill_words_are_credited_to_the_engine_the_fill_took_them_from() -> None:
    words = [Word(text="heard", start=3.0, end=3.2)]
    transcript = _transcript(
        words=words,
        params={"fill_ranges": "[[3.0, 3.2]]", "fill_reference": "gemini-stt gemini-3-pro"},
    )

    found = find_disputes(transcript, Path("m.json"))

    (entry,) = found.entries
    assert entry.delivered_by == "gemini-stt"
    assert "- Fill reference: gemini-stt gemini-3-pro\n" in render_disputes(found)


def test_a_fill_whose_words_a_later_pick_from_another_engine_replaced_credits_both() -> None:
    words = [Word(text="heard", start=3.0, end=3.2)]
    transcript = _transcript(
        [(3.0, 3.2, "herd", "heard", "reference")],
        words=words,
        params={"fill_ranges": "[[3.0, 3.2]]", "fill_reference": "gemini-stt gemini-3-pro"},
    )

    found = find_disputes(transcript, Path("m.json"))

    (fill,) = [entry for entry in found.entries if entry.kind == "fill"]
    assert fill.delivered_by == "gemini-stt and parakeet-mlx"
    assert "filled from gemini-stt and parakeet-mlx: " in render_disputes(found)


def test_a_fill_whose_words_a_later_restore_from_another_engine_replaced_credits_both() -> None:
    words = [Word(text="heard", start=3.0, end=3.2)]
    transcript = _transcript(
        [(3.0, 3.2, "", "heard", "restored")],
        words=words,
        params={"fill_ranges": "[[3.0, 3.2]]", "fill_reference": "gemini-stt gemini-3-pro"},
    )

    found = find_disputes(transcript, Path("m.json"))

    (fill,) = [entry for entry in found.entries if entry.kind == "fill"]
    assert fill.delivered_by == "gemini-stt and parakeet-mlx"
    assert "filled from gemini-stt and parakeet-mlx: " in render_disputes(found)


@pytest.mark.parametrize(
    ("row", "reference"),
    [
        pytest.param((3.0, 3.2, "herd", "heard", "transcript"), "gemini-stt", id="kept-side"),
        pytest.param((3.0, 3.2, "herd", "heard", "guarded"), "gemini-stt", id="guarded-side"),
        pytest.param((3.2, 3.4, "herd", "heard", "reference"), "gemini-stt", id="touching"),
        pytest.param((5.0, 5.2, "herd", "heard", "reference"), "gemini-stt", id="apart"),
        pytest.param((3.0, 3.2, "herd", "heard", "reference"), REFERENCE, id="same-engine"),
    ],
)
def test_a_fill_no_reference_pick_row_from_another_engine_overlaps_names_its_own_engine(
    row: Row, reference: str
) -> None:
    words = [Word(text="heard", start=3.0, end=3.2)]
    transcript = _transcript(
        [row],
        words=words,
        params={"fill_ranges": "[[3.0, 3.2]]", "fill_reference": reference},
    )

    found = find_disputes(transcript, Path("m.json"))

    (fill,) = [entry for entry in found.entries if entry.kind == "fill"]
    assert fill.delivered_by == reference.split(maxsplit=1)[0]


@pytest.mark.parametrize(
    ("row", "ranges"),
    [
        pytest.param((3.1, 3.1, "herd", "heard", "reference"), "[[3.0, 3.2]]", id="zero-row"),
        pytest.param((3.0, 3.2, "herd", "heard", "reference"), "[[3.1, 3.1]]", id="zero-fill"),
    ],
)
def test_a_fill_a_reference_pick_row_shares_only_an_instant_with_names_its_own_engine(
    row: Row, ranges: str
) -> None:
    words = [Word(text="heard", start=3.0, end=3.2)]
    transcript = _transcript(
        [row],
        words=words,
        params={"fill_ranges": ranges, "fill_reference": "gemini-stt gemini-3-pro"},
    )

    found = find_disputes(transcript, Path("m.json"))

    (fill,) = [entry for entry in found.entries if entry.kind == "fill"]
    assert fill.delivered_by == "gemini-stt"


def test_a_record_from_before_restore_existed_is_read(tmp_path: Path) -> None:
    path = tmp_path / "meeting.picked.json"
    old = {"pick_to_reference": 1, "pick_guarded": 0, "pick_unsure": 1, "pick_failed": 0}
    _transcript(
        [(1.0, 2.0, "cat", "hat", "reference"), (3.0, 4.0, "cat", "hat", "unsure")], params=old
    ).dump(path)
    assert "pick_restored" not in Transcript.load(path).engine.params

    result = _invoke(path)

    assert result.exit_code == 0, result.output
    written = tmp_path / "meeting.picked.disputes.md"
    assert result.stdout == f"{written}\n"
    assert len(_numbered(written.read_text(encoding="utf-8"))) == 2


def test_the_summary_line_and_the_header_count_the_same_entries(tmp_path: Path) -> None:
    path = tmp_path / "meeting.json"
    rows: list[Row] = [
        (1.0, 2.0, "cat", "hat", "restored"),
        (3.0, 4.0, "cat", "hat", "unsure"),
        (5.0, 6.0, "the cat sat down", "a dog ran up", "transcript"),
        (7.0, 8.0, "cat", "hat", "transcript"),
        (9.0, 10.0, "cat", "hat", "reference"),
        (11.0, 12.0, "Cat.", "cat", "transcript"),
    ]
    spans = {"fill_ranges": "[[20.0, 21.0], [22.0, 23.0]]", "fill_unresolved_ranges": "[]"}
    _transcript(rows, params=spans).dump(path)

    result = _invoke(path, "--out", str(tmp_path / "list.md"))

    assert result.exit_code == 0, result.output
    assert result.stderr == (
        "scribe: 8 entries: A 3, B 1, C 1, D 2, E 1; 2 fill spans, 0 unresolved\n"
    )
    markdown = (tmp_path / "list.md").read_text(encoding="utf-8")
    assert "- A. Words missing on one side: 3\n" in markdown
    assert "- C. 4 or more words differ: 1\n" in markdown
    assert "- D. 1 to 3 words differ: 2\n" in markdown
    assert "- Fill spans: 2; unresolved spans: 0 (both listed in A)\n" in markdown
    assert len(_numbered(markdown)) == 8


@pytest.mark.parametrize(
    ("recorded", "named"),
    [
        pytest.param('[[1.0, 2.0, "a", "b"]]', "row 0", id="four-fields"),
        pytest.param('[[1.0, 2.0, "a", "b", "maybe"]]', "row 0", id="unknown-side"),
        pytest.param(
            '[[1.0, 2.0, "a", "b", "transcript"], [3.0, 2.0, "a", "b", "transcript"]]',
            "row 1",
            id="end-before-start",
        ),
        pytest.param('[[NaN, 2.0, "a", "b", "transcript"]]', "row 0", id="nan"),
        pytest.param('[[1.0, 1e400, "a", "b", "transcript"]]', "row 0", id="infinite"),
        pytest.param('[["1.0", 2.0, "a", "b", "transcript"]]', "row 0", id="quoted-number"),
        pytest.param('[[true, 2.0, "a", "b", "transcript"]]', "row 0", id="boolean"),
        pytest.param('[[1.0, 2.0, 3, "b", "transcript"]]', "row 0", id="number-as-text"),
        pytest.param('{"start": 1.0}', "pick_record", id="object"),
        pytest.param("[[1.0, 2.0", "pick_record", id="bad-json"),
        pytest.param(3.0, "pick_record", id="not-a-string"),
    ],
)
def test_a_malformed_pick_record_exits_2_naming_the_problem(
    tmp_path: Path, recorded: str | float, named: str
) -> None:
    path = tmp_path / "meeting.json"
    _transcript(params={"pick_record": recorded}).dump(path)

    result = _invoke(path)

    assert result.exit_code == 2
    assert result.stderr.startswith(f"scribe: {path} has a malformed pick_record")
    assert named in result.stderr
    assert not (tmp_path / "meeting.disputes.md").exists()


def test_an_end_before_its_start_is_named_as_such(tmp_path: Path) -> None:
    path = tmp_path / "meeting.json"
    _transcript([(3.0, 2.0, "a", "b", "transcript")]).dump(path)

    result = _invoke(path)

    assert result.exit_code == 2
    assert "row 0" in result.stderr
    assert "cannot end before it starts" in result.stderr


def test_a_spot_starting_before_the_recording_is_named_as_such(tmp_path: Path) -> None:
    path = tmp_path / "meeting.json"
    # Ending after 0, so only its start is out of the recording.
    _transcript([(1.0, 2.0, "a", "b", "transcript"), (-0.5, 1.0, "a", "b", "transcript")]).dump(
        path
    )

    result = _invoke(path)

    assert result.exit_code == 2
    assert "row 1" in result.stderr
    assert "cannot start before the recording" in result.stderr
    assert not (tmp_path / "meeting.disputes.md").exists()


@pytest.mark.parametrize("key", ["fill_ranges", "fill_unresolved_ranges"])
def test_a_range_starting_before_the_recording_exits_2_naming_it(tmp_path: Path, key: str) -> None:
    path = tmp_path / "meeting.json"
    _transcript(params={key: "[[1.0, 2.0], [-0.5, 3.0]]"}).dump(path)

    result = _invoke(path)

    assert result.exit_code == 2
    assert f"has a malformed {key}: range 1 starts before the recording" in result.stderr
    assert not (tmp_path / "meeting.disputes.md").exists()


def test_a_transcript_with_no_pick_record_exits_2_saying_what_to_run(tmp_path: Path) -> None:
    path = tmp_path / "meeting.json"
    _transcript(params={"pick_record": None}).dump(path)

    result = _invoke(path)

    assert result.exit_code == 2
    assert "no pick_record" in result.stderr
    assert "`scribe transcribe`" in result.stderr
    assert "`scribe pick`" in result.stderr


@pytest.mark.parametrize("recorded", [None, 3.0, ""])
def test_a_record_with_no_reference_engine_exits_2(
    tmp_path: Path, recorded: float | str | None
) -> None:
    path = tmp_path / "meeting.json"
    _transcript(params={"pick_reference": recorded}).dump(path)

    result = _invoke(path)

    assert result.exit_code == 2
    assert "pick_reference" in result.stderr


def test_a_malformed_unresolved_range_exits_2_naming_its_key(tmp_path: Path) -> None:
    path = tmp_path / "meeting.json"
    _transcript(params={"fill_unresolved_ranges": "[[5.0, 4.0]]"}).dump(path)

    result = _invoke(path)

    assert result.exit_code == 2
    assert "fill_unresolved_ranges" in result.stderr


class Ffmpeg:
    """A stand-in for ffmpeg that records each argv and writes each clip."""

    def __init__(self, code: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.code = code

    def run(self, argv: list[str], **_settings: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        if self.code == 0:
            Path(argv[-1]).write_bytes(b"clip")
        return subprocess.CompletedProcess(argv, self.code, stdout="", stderr="Invalid data")


def _ffmpeg(monkeypatch: pytest.MonkeyPatch, *, code: int = 0, found: bool = True) -> Ffmpeg:
    fake = Ffmpeg(code)
    located = "/usr/bin/ffmpeg" if found else None
    cut = partial(disputes.cut_clips, run=fake.run, which=lambda _name: located)
    monkeypatch.setattr("scribe.cli.cut_clips", cut)
    return fake


def _recording(tmp_path: Path, rows: Sequence[Row], *, sha256: str | None = None) -> Path:
    """Write an audio file and a transcript of it; return the transcript's path."""
    audio = tmp_path / "recording.mp3"
    audio.write_bytes(b"pretend this is audio")
    digest = hashlib.sha256(audio.read_bytes()).hexdigest() if sha256 is None else sha256
    path = tmp_path / "meeting.json"
    _transcript(rows, ref=str(audio), sha256=digest).dump(path)
    return path


CLIPPED: list[Row] = [
    (1.0, 2.0, "cat", "hat", "transcript"),
    (30.0, 31.0, "cat", "hat", "transcript"),
    (58.5, 59.5, "cat", "hat", "transcript"),
]


def test_clips_cut_one_per_entry_clamped_to_the_recording_and_linked_by_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED)

    result = _invoke(path, "--clips")

    assert result.exit_code == 0, result.output
    audio = str((tmp_path / "recording.mp3").absolute())
    clips = tmp_path / "meeting.disputes.clips"
    names = ["001-000001.m4a", "002-000030.m4a", "003-000058.m4a"]
    windows = [("0.000", "5.000"), ("27.000", "7.000"), ("55.500", "4.500")]
    assert [call[:-1] for call in fake.calls] == [
        [
            *("ffmpeg", "-nostdin", "-v", "error", "-ss", start, "-t", length, "-i", audio),
            *("-vn", "-c:a", "aac"),
        ]
        for start, length in windows
    ]
    # Cut beside the clips directory, in one temporary directory, then moved into place.
    cut_into = {Path(call[-1]).parent for call in fake.calls}
    assert len(cut_into) == 1
    (staging,) = cut_into
    assert staging != clips.absolute()
    assert staging.parent == tmp_path.absolute()
    assert [Path(call[-1]).name for call in fake.calls] == names
    assert sorted(child.name for child in clips.iterdir()) == names
    lines = _numbered((tmp_path / "meeting.disputes.md").read_text(encoding="utf-8"))
    assert [line.rsplit(" \N{MIDDLE DOT} ", 1)[1] for line in lines] == [
        f"clip: meeting.disputes.clips/{name}" for name in names
    ]


def test_without_a_duration_a_clip_runs_its_full_three_seconds_past_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    audio = tmp_path / "recording.mp3"
    audio.write_bytes(b"pretend this is audio")
    path = tmp_path / "meeting.json"
    _transcript([(58.5, 59.5, "cat", "hat", "transcript")], ref=str(audio), duration=None).dump(
        path
    )

    result = _invoke(path, "--clips")

    assert result.exit_code == 0, result.output
    (call,) = fake.calls
    assert call[call.index("-ss") + 1 : call.index("-t") + 2] == ["55.500", "-t", "7.000"]


def test_clips_read_the_source_audio_relative_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    (tmp_path / "recording.mp3").write_bytes(b"pretend this is audio")
    # Elsewhere than the working directory, so a ref read beside it is not found.
    path = tmp_path / "run" / "meeting.json"
    path.parent.mkdir()
    _transcript(CLIPPED[:1], ref="recording.mp3").dump(path)
    monkeypatch.chdir(tmp_path)

    result = _invoke(path, "--clips")

    assert result.exit_code == 0, result.output
    (call,) = fake.calls
    assert call[call.index("-i") + 1] == str((tmp_path / "recording.mp3").absolute())


def test_an_out_not_ending_md_gets_its_name_plus_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED[:1])
    out = tmp_path / "list.txt"

    result = _invoke(path, "--clips", "--out", str(out))

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{out}\n"
    assert [child.name for child in (tmp_path / "list.txt.clips").iterdir()] == ["001-000001.m4a"]
    assert out.read_text(encoding="utf-8").count("clip: list.txt.clips/001-000001.m4a") == 1


def test_clips_refuse_an_out_that_is_the_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED)
    audio = tmp_path / "recording.mp3"

    result = _invoke(path, "--clips", "--out", str(audio))

    assert result.exit_code == 2
    assert "is the audio file" in result.stderr
    assert fake.calls == []
    assert audio.read_bytes() == b"pretend this is audio"


def test_an_out_that_is_the_source_audio_is_refused_without_clips(tmp_path: Path) -> None:
    path = _recording(tmp_path, CLIPPED)
    audio = tmp_path / "recording.mp3"

    result = _invoke(path, "--out", str(audio))

    assert result.exit_code == 2, result.output
    assert result.stderr.count("\n") == 1
    assert result.stdout == ""
    assert audio.read_bytes() == b"pretend this is audio"


def test_an_empty_clips_directory_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED[:1])
    (tmp_path / "meeting.disputes.clips").mkdir()

    result = _invoke(path, "--clips")

    assert result.exit_code == 0, result.output
    assert len(fake.calls) == 1


def test_a_clips_directory_that_links_to_an_empty_directory_gets_the_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED[:1])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link = tmp_path / "meeting.disputes.clips"
    link.symlink_to(elsewhere)

    result = _invoke(path, "--clips")

    assert result.exit_code == 0, result.output
    assert len(fake.calls) == 1
    assert link.is_symlink()
    assert link.resolve() == elsewhere.resolve()
    assert [child.name for child in elsewhere.iterdir()] == ["001-000001.m4a"]
    assert sorted(child.name for child in tmp_path.iterdir()) == [
        "elsewhere",
        "meeting.disputes.clips",
        "meeting.disputes.md",
        "meeting.json",
        "recording.mp3",
    ]


def _refused_before_anything(result: Result, fake: Ffmpeg, tmp_path: Path) -> None:
    assert result.exit_code == 2
    assert len(result.stderr.splitlines()) == 1
    assert fake.calls == []
    assert not (tmp_path / "meeting.disputes.md").exists()


def test_audio_of_another_hash_is_refused_before_any_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED, sha256="0" * 64)

    result = _invoke(path, "--clips")

    _refused_before_anything(result, fake, tmp_path)
    assert "is not the audio the transcript was made from" in result.stderr
    assert not (tmp_path / "meeting.disputes.clips").exists()


def test_a_missing_audio_option_is_refused_before_any_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED)
    missing = tmp_path / "gone.mp3"

    result = _invoke(path, "--clips", "--audio", str(missing))

    _refused_before_anything(result, fake, tmp_path)
    assert str(missing) in result.stderr
    assert not (tmp_path / "meeting.disputes.clips").exists()


def test_a_missing_source_audio_is_refused_before_any_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED)
    (tmp_path / "recording.mp3").unlink()

    result = _invoke(path, "--clips")

    _refused_before_anything(result, fake, tmp_path)
    assert "pass --audio" in result.stderr
    assert not (tmp_path / "meeting.disputes.clips").exists()


@pytest.mark.parametrize(
    ("start", "shown"),
    [
        pytest.param(60.0, "00:01:00", id="at-the-end"),
        pytest.param(61.0, "00:01:01", id="within-the-lead-in"),
        pytest.param(70.0, "00:01:10", id="past-the-lead-in"),
    ],
)
def test_an_entry_starting_at_or_past_the_recordings_end_is_refused_before_any_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: float, shown: str
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, [*CLIPPED, (start, start + 1.0, "cat", "hat", "transcript")])

    result = _invoke(path, "--clips")

    _refused_before_anything(result, fake, tmp_path)
    assert f"starts at {shown}, at or past the recording's end" in result.stderr
    assert not (tmp_path / "meeting.disputes.clips").exists()


def test_a_clips_directory_an_earlier_run_left_is_refused_and_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED)
    clips = tmp_path / "meeting.disputes.clips"
    clips.mkdir()
    (clips / "001-000001.m4a").write_bytes(b"old clip")

    result = _invoke(path, "--clips")

    _refused_before_anything(result, fake, tmp_path)
    assert "earlier run" in result.stderr
    assert [child.name for child in clips.iterdir()] == ["001-000001.m4a"]
    assert (clips / "001-000001.m4a").read_bytes() == b"old clip"


def test_a_file_where_the_clips_directory_goes_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED)
    (tmp_path / "meeting.disputes.clips").write_bytes(b"not a directory")

    result = _invoke(path, "--clips")

    _refused_before_anything(result, fake, tmp_path)
    assert "not a directory" in result.stderr


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads through any mode bits")
def test_an_unreadable_clips_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED)
    clips = tmp_path / "meeting.disputes.clips"
    clips.mkdir()
    clips.chmod(0o000)
    try:
        result = _invoke(path, "--clips")
    finally:
        clips.chmod(0o755)

    _refused_before_anything(result, fake, tmp_path)
    assert "cannot read the clips directory" in result.stderr


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
def test_an_unwritable_list_is_refused_before_any_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED)
    out = tmp_path / "out"
    out.mkdir()
    out.chmod(0o555)
    try:
        result = _invoke(path, "--clips", "--out", str(out / "list.md"))
    finally:
        out.chmod(0o755)

    assert result.exit_code == 2
    assert "cannot write" in result.stderr
    assert fake.calls == []
    assert list(out.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
def test_a_clips_directory_that_cannot_be_made_is_an_input_error(tmp_path: Path) -> None:
    fake = Ffmpeg()
    entries = find_disputes(_transcript(CLIPPED), Path("m.json")).entries
    parent = tmp_path / "locked"
    parent.mkdir()
    parent.chmod(0o555)
    try:
        with pytest.raises(InputValidationError, match="cannot make the clips directory"):
            disputes.cut_clips(
                entries,
                tmp_path / "recording.mp3",
                parent / "list.clips",
                duration=60.0,
                run=fake.run,
                which=lambda _name: "/usr/bin/ffmpeg",
            )
    finally:
        parent.chmod(0o755)

    assert fake.calls == []


def test_missing_ffmpeg_exits_2_naming_it_before_the_clips_directory_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch, found=False)
    path = _recording(tmp_path, CLIPPED)

    result = _invoke(path, "--clips")

    _refused_before_anything(result, fake, tmp_path)
    assert "ffmpeg" in result.stderr
    assert not (tmp_path / "meeting.disputes.clips").exists()


def test_a_failed_clip_exits_2_and_writes_no_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch, code=1)
    path = _recording(tmp_path, CLIPPED)

    result = _invoke(path, "--clips")

    assert result.exit_code == 2
    assert result.stderr.startswith("scribe: ffmpeg exited 1")
    assert len(fake.calls) == 1
    assert not (tmp_path / "meeting.disputes.md").exists()


def test_audio_without_clips_exits_2(tmp_path: Path) -> None:
    path = _recording(tmp_path, CLIPPED)

    result = _invoke(path, "--audio", str(tmp_path / "recording.mp3"))

    assert result.exit_code == 2
    assert "--clips" in result.stderr
    assert not (tmp_path / "meeting.disputes.md").exists()


def test_without_clips_the_audio_is_never_read(tmp_path: Path) -> None:
    path = tmp_path / "meeting.json"
    _transcript(CLIPPED, ref=str(tmp_path / "nowhere.mp3"), sha256="0" * 64).dump(path)

    result = _invoke(path)

    assert result.exit_code == 0, result.output
    assert "clip:" not in (tmp_path / "meeting.disputes.md").read_text(encoding="utf-8")


def test_the_help_says_what_it_writes_and_that_it_sends_nothing() -> None:
    result = runner.invoke(app, ["disputes", "--help"], terminal_width=200)
    text = " ".join(result.stdout.split())

    assert result.exit_code == 0
    assert ".disputes.md" in text
    assert "sends nothing over the network" in text
    assert "Unlisted text is unverified" in text
    assert "an entry that starts at or past the audio's end" in text
    assert "5 or more words shorter than the other as the pick counts them" in text
    assert "fillers and repeats aside" in text
    assert "each entry names its clip" in text
    assert f"E: {FOLDED[0].lower()}{FOLDED[1:]}." in text


_WORDS = ["the", "cat", "hat", "a", "sat", "uh", "gonna", "going", "to", "Cat.", "mat", "on"]
_READING = st.lists(st.sampled_from(_WORDS), max_size=8).map(" ".join)
_TIME = st.floats(min_value=0, max_value=1e5, allow_nan=False)
_LENGTH = st.floats(min_value=0, max_value=60, allow_nan=False)
_ROWS = st.lists(st.tuples(_TIME, _LENGTH, _READING, _READING, st.sampled_from(SIDES)))
_SPANS = st.lists(st.tuples(_TIME, _LENGTH).map(lambda span: [span[0], span[0] + span[1]]))


def _recorded(entry: Dispute) -> Row:
    """The pick_record row an entry was made from."""
    put_in = entry.side in {"reference", "restored"}
    mine, theirs = (entry.other, entry.delivered) if put_in else (entry.delivered, entry.other)
    return (entry.start, entry.end, mine, theirs, str(entry.side))


@given(rows=_ROWS, fills=_SPANS, unresolved=_SPANS)
def test_every_row_is_listed_exactly_once_by_band_then_time(
    rows: list[tuple[float, float, str, str, str]],
    fills: list[list[float]],
    unresolved: list[list[float]],
) -> None:
    record: list[Row] = [
        (start, start + length, mine, theirs, side) for start, length, mine, theirs, side in rows
    ]
    spans = {"fill_ranges": json.dumps(fills), "fill_unresolved_ranges": json.dumps(unresolved)}

    found = find_disputes(_transcript(record, params=spans), Path("m.json"))

    entries = found.entries
    spots = [entry for entry in entries if entry.kind == "spot"]
    assert Counter(map(_recorded, spots)) == Counter(record)
    assert Counter(entry.kind for entry in entries if entry.kind != "spot") == Counter(
        fill=len(fills), unresolved=len(unresolved)
    )
    assert [entry.number for entry in entries] == list(range(1, len(entries) + 1))
    keys = [(entry.band, entry.start, entry.end) for entry in entries]
    assert keys == sorted(keys)
    assert len(_numbered(render_disputes(found))) == len(entries)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_an_out_that_is_a_fifo_with_no_reader_exits_2_without_clips(tmp_path: Path) -> None:
    path = tmp_path / "meeting.json"
    _transcript([(1.0, 2.0, "cat", "hat", "transcript")]).dump(path)
    listed = tmp_path / "list.md"
    os.mkfifo(listed)

    def hung(_signum: int, _frame: object) -> None:
        raise AssertionError("the run hung on the FIFO")

    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(30)
    try:
        result = _invoke(path, "--out", str(listed))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith(f"scribe: cannot write {listed}: "), result.stderr
    assert stat.S_ISFIFO(listed.lstat().st_mode)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the platform has no FIFOs")
def test_an_out_that_is_a_fifo_with_a_waiting_reader_gets_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "meeting.json"
    _transcript([(1.0, 2.0, "cat", "hat", "transcript")]).dump(path)
    plain = tmp_path / "plain.md"
    written = _invoke(path, "--out", str(plain))
    assert written.exit_code == 0, written.output
    listed = tmp_path / "list.md"
    os.mkfifo(listed)
    # Open before the run starts, as a reader waiting for it is.
    readers = [os.open(listed, os.O_RDONLY | os.O_NONBLOCK)]

    def the_reader_reads(found: Disputes, linked: Mapping[int, Path] | None = None) -> str:
        # The read a waiting reader such as `cat` makes once a writer comes: end of file
        # sends it away.
        try:
            if os.read(readers[0], 1) == b"":
                os.close(readers.pop())
        except BlockingIOError:
            pass
        return render_disputes(found, linked)

    monkeypatch.setattr("scribe.cli.render_disputes", the_reader_reads)

    def hung(_signum: int, _frame: object) -> None:
        raise AssertionError("the run hung on the FIFO")

    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(30)
    try:
        result = _invoke(path, "--out", str(listed))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    read = b"".join(os.read(reader, 1 << 20) for reader in readers)
    for reader in readers:
        os.close(reader)

    assert result.exit_code == 0, result.output
    assert read == plain.read_bytes()


def test_a_rerun_whose_second_clip_fails_leaves_the_earlier_list_and_no_new_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED)
    earlier = tmp_path / "meeting.disputes.md"
    earlier.write_text("the earlier run's list\n", encoding="utf-8")
    succeeded = fake.run

    def second_fails(argv: list[str], **settings: object) -> subprocess.CompletedProcess[str]:
        if fake.calls:
            fake.calls.append(argv)
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="Invalid data")
        return succeeded(argv, **settings)

    cut = partial(disputes.cut_clips, run=second_fails, which=lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr("scribe.cli.cut_clips", cut)

    result = _invoke(path, "--clips")

    assert result.exit_code == 2, result.output
    assert len(fake.calls) == 2
    assert earlier.read_text(encoding="utf-8") == "the earlier run's list\n"
    assert sorted(child.name for child in tmp_path.iterdir()) == [
        "meeting.disputes.md",
        "meeting.json",
        "recording.mp3",
    ]


def test_the_help_and_the_readme_say_a_failed_cut_leaves_the_directory_as_it_was() -> None:
    help_text = " ".join(runner.invoke(app, ["disputes", "--help"]).output.split())
    readme = " ".join(
        (Path(__file__).resolve().parents[1] / "README.md").read_text("utf-8").split()
    )

    assert "A failed cut exits 2 too: it leaves the clips directory" in help_text
    assert "the clips cut before it stay" not in help_text
    assert "A failed cut leaves the clips directory and any earlier list as they were." in readme


# 0o750 is neither mkdtemp's 0o700 nor mkdir's 0o755 under the usual umask 022.
def test_an_empty_clips_directory_keeps_its_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED[:1])
    clips = tmp_path / "meeting.disputes.clips"
    clips.mkdir()
    clips.chmod(0o750)

    result = _invoke(path, "--clips")

    assert result.exit_code == 0, result.output
    assert len(fake.calls) == 1
    assert stat.S_IMODE(clips.stat().st_mode) == 0o750


def test_a_new_clips_directory_gets_the_mode_mkdir_would_give(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _ffmpeg(monkeypatch)
    path = _recording(tmp_path, CLIPPED[:1])
    clips = tmp_path / "meeting.disputes.clips"
    before = os.umask(0o027)
    try:
        result = _invoke(path, "--clips")
    finally:
        os.umask(before)

    assert result.exit_code == 0, result.output
    assert len(fake.calls) == 1
    assert stat.S_IMODE(clips.stat().st_mode) == 0o750


def test_a_stretch_of_three_words_only_the_reference_heard_is_listed_first() -> None:
    talk = (
        "we ship on friday if that is possible I think so too "
        "then we review every number again on monday with all of them"
    )
    both = _timed(*talk.split())
    # Only the reference heard "I think so too" and "every number"; only the
    # transcript's engine heard "with all of them"; "today" is a spot.
    said = [word for at, word in enumerate(both) if at not in {*range(8, 12), 15, 16}]
    said[3] = both[3].model_copy(update={"text": "today"})
    heard = both[:20]
    reference = Transcript(
        source=Source(kind="audio", ref="recording.mp3"),
        engine=Engine(name="parakeet-mlx", model="mlx-community/parakeet-tdt-0.6b-v3"),
        duration=None,
        text="",
        words=heard,
    )
    spots = find_spots(said, heard)
    sides: list[Side] = ["transcript"] * len(spots)
    picked = assemble(_transcript(words=said), reference, spots, sides, {})

    found = find_disputes(picked, Path("m.json"))

    assert [(entry.band, entry.start, entry.end, entry.other) for entry in found.entries] == [
        ("A", 8.0, 11.5, "I think so too"),
        ("D", 3.0, 3.5, "friday"),
    ]
    first, _ = _numbered(render_disputes(found))
    assert first == (
        "1. 00:00:08\N{EN DASH}00:00:12 \N{MIDDLE DOT} xai-stt heard nothing; "
        'not in the transcript, from parakeet-mlx: "I think so too"'
    )


def _picked(said: Sequence[Word], heard: Sequence[Word]) -> Transcript:
    reference = Transcript(
        source=Source(kind="audio", ref="recording.mp3"),
        engine=Engine(name="parakeet-mlx"),
        duration=None,
        text="",
        words=list(heard),
    )
    spots = find_spots(said, heard)
    sides: list[Side] = ["transcript"] * len(spots)
    return assemble(_transcript(words=said), reference, spots, sides, {})


@pytest.mark.parametrize(
    ("said", "heard", "recorded"),
    [
        pytest.param(
            _timed("we", "had", "twenty", "people", "here"),
            _timed("we", "had", "twenty-five", "of", "the", "old", "people", "here"),
            [[3.0, 5.5, "of the old"]],
            id="a-word-a-match-holds-is-left-out",
        ),
        pytest.param(
            _timed("we", "stay"),
            [
                Word(text="we", start=0.0, end=0.5),
                Word(text="can", start=3.0, end=2.0),
                Word(text="not", start=4.0, end=2.0),
                Word(text="go", start=5.0, end=2.0),
                Word(text="stay", start=6.0, end=6.5),
            ],
            [[3.0, 3.0, "can not go"]],
            id="the-end-is-no-earlier-than-the-start",
        ),
        pytest.param(
            _timed("fifty", "%", "okay"),
            _timed("fifty", "percent", "of", "them", "okay"),
            [],
            id="a-percent-apart-is-aligned-as-the-spots-are",
        ),
        pytest.param(
            _timed("it", "grew", "then"),
            _timed("it", "grew", "fifty", "%", "overall", "then"),
            [[2.0, 4.5, "fifty % overall"]],
            id="a-percent-apart-inside-is-quoted-and-counted",
        ),
        pytest.param(
            _timed("so", "um", "yes"),
            _timed("so", "we", "need", "to", "go", "yes"),
            [],
            id="a-run-with-a-transcript-word-is-not-one",
        ),
        pytest.param(
            _timed("five", "a-b"),
            _timed("b-c-a", "know", "twenty", "c", "b-c-a"),
            [],
            id="words-a-spot-quotes-are-left-out",
        ),
    ],
)
def test_the_pick_records_the_stretches_only_the_reference_heard(
    said: list[Word], heard: list[Word], recorded: list[list[float | str]]
) -> None:
    assert _picked(said, heard).engine.params.get("pick_unheard") == json.dumps(recorded)


@pytest.mark.parametrize(
    ("model", "entries"),
    [
        pytest.param("tdt-v3", [("fill", "I think so too")], id="the-pick's-reference"),
        pytest.param(
            "tdt-v2", [("unheard", ""), ("fill", "I think so too")], id="another-reference"
        ),
    ],
)
def test_a_stretch_a_later_fill_put_in_is_listed_only_as_the_fill(
    model: str, entries: list[tuple[str, str]]
) -> None:
    talk = "we ship if possible I think so too then we go on"
    both = _timed(*talk.split())
    said = [word for at, word in enumerate(both) if at not in range(4, 8)]
    picked = _picked(said, both)
    picked.engine.params["pick_reference"] = "parakeet-mlx tdt-v3"
    reference = Transcript(
        source=Source(kind="audio", ref="recording.mp3"),
        engine=Engine(name="parakeet-mlx", model=model),
        duration=None,
        text="",
        words=both,
    )

    filled, _ = fill_holes(picked, reference)

    assert filled.engine.params["pick_unheard"] == '[[4.0, 7.5, "I think so too"]]'
    found = find_disputes(filled, Path("m.json"))
    assert [(entry.kind, entry.delivered) for entry in found.entries] == entries


@pytest.mark.parametrize(
    "recorded",
    [
        "not json",
        '[["1.0", 2.0, "a b c"]]',
        '[[-1.0, 2.0, "a b c"]]',
        '[[3.0, 2.0, "a b c"]]',
        "[[1.0, 2.0]]",
    ],
)
def test_a_malformed_pick_unheard_exits_2_and_names_the_key(tmp_path: Path, recorded: str) -> None:
    path = tmp_path / "talk.json"
    _transcript(params={"pick_unheard": recorded}).dump(path)

    result = _invoke(path)

    assert result.exit_code == 2, result.output
    assert "malformed pick_unheard" in result.output


def test_the_header_names_the_stretches_only_where_the_pick_recorded_them() -> None:
    recorded = _transcript(params={"pick_unheard": "[]"})

    header = render_disputes(find_disputes(recorded, Path("m.json")))

    assert (
        "Listed: every spot where the pick compared the two recognizers' readings, "
        "every span the fill filled or flagged, and every stretch of 3 or more words "
        "only the reference recognizer heard."
    ) in header.splitlines()
    assert (
        "Not listed: shorter stretches only one recognizer heard and stretches only the "
        "transcript's recognizer heard (unless the fill filled or flagged them), and words "
        "both got wrong the same way. Unlisted text is unverified."
    ) in header.splitlines()
    older = render_disputes(find_disputes(_transcript(), Path("m.json"))).splitlines()
    assert LISTED in older
    assert UNLISTED in older


def test_the_docs_say_which_stretches_only_one_engine_heard_are_listed() -> None:
    root = Path(__file__).parents[1]
    readme = " ".join((root / "README.md").read_text().split())
    described = " ".join(str(disputes_command.__doc__).split())
    module = " ".join(str(disputes.__doc__).split())

    assert (
        "It also lists every stretch of 3 or more words only the reference recognizer "
        "(Parakeet) heard, with its time and words, where the transcript's pick recorded them; "
        "a transcript picked by an earlier scribe gets them when it is picked again."
    ) in readme
    assert "a stretch of 3 or more words only the reference heard." in readme
    assert (
        "Not listed: shorter stretches only one engine heard and stretches only the "
        "transcript's engine heard, unless the fill filled or flagged them, and words both "
        "got wrong the same way. Unlisted text is unverified."
    ) in readme
    assert (
        "So is every stretch of 3 or more words only the reference recognizer heard, where "
        "the transcript's pick recorded them."
    ) in described
    assert "unresolved span; or such a stretch." in described
    assert (
        "Not listed: shorter stretches only one engine heard and stretches only the "
        "transcript's engine heard, unless the fill filled or flagged them"
    ) in described
    assert (
        "The pick also records each stretch of UNHEARD_WORDS or more words only the "
        "reference recognizer heard, and each becomes an entry too."
    ) in module


@pytest.mark.parametrize(
    ("talk", "dropped", "recorded", "left"),
    [
        pytest.param(
            "we ship and test it and I think so too then we go on",
            range(5, 10),
            [[5.0, 9.5, "and I think so too"]],
            [],
            id="all-but-its-first-word",
        ),
        pytest.param(
            "so we ship it today but nobody told us we then we go on",
            range(5, 10),
            [[5.0, 9.5, "but nobody told us we"]],
            [],
            id="all-but-its-last-word",
        ),
        pytest.param(
            "so we ship it today and nobody told them so far we then we go on and stop",
            range(5, 12),
            [[5.0, 11.5, "and nobody told them so far we"]],
            [],
            id="words-left-on-each-side-are-not-one-stretch",
        ),
        pytest.param(
            "so we ship and test it when we ship and nobody told them so far then you go on",
            range(7, 15),
            [[7.0, 14.5, "we ship and nobody told them so far"]],
            [(7.0, 10.0, "we ship and")],
            id="three-words-left-before",
        ),
        pytest.param(
            "well we could ship it but nobody told them so far we could ship then you go on",
            range(6, 14),
            [[6.0, 13.5, "nobody told them so far we could ship"]],
            [(10.5, 13.5, "we could ship")],
            id="three-words-left-after",
        ),
    ],
)
def test_a_stretch_a_later_fill_put_in_partly_is_listed_without_those_words(
    talk: str,
    dropped: range,
    recorded: list[list[float | str]],
    left: list[tuple[float, float, str]],
) -> None:
    both = _timed(*talk.split())
    said = [word for at, word in enumerate(both) if at not in dropped]
    picked = _picked(said, both)
    reference = Transcript(
        source=Source(kind="audio", ref="recording.mp3"),
        engine=Engine(name="parakeet-mlx", model="mlx-community/parakeet-tdt-0.6b-v3"),
        duration=None,
        text="",
        words=both,
    )

    filled, _ = fill_holes(picked, reference)

    assert filled.engine.params["pick_unheard"] == json.dumps(recorded)
    found = find_disputes(filled, Path("m.json")).entries
    assert [entry.kind for entry in found].count("fill") == 1
    assert [
        (entry.start, entry.end, entry.other) for entry in found if entry.kind == "unheard"
    ] == left


def test_a_stretch_keeps_the_words_a_fill_put_in_at_another_time() -> None:
    filled = _transcript(
        words=[Word(text="so", start=20.0, end=20.5), Word(text="be it", start=21.0, end=21.5)],
        params={
            "pick_unheard": '[[4.0, 6.5, "so be it"]]',
            "fill_ranges": "[[20.0, 21.5]]",
            "fill_counts": "[2]",
        },
    )

    found = find_disputes(filled, Path("m.json")).entries

    assert [(entry.start, entry.end, entry.other, entry.delivered) for entry in found] == [
        (4.0, 6.5, "so be it", ""),
        (20.0, 21.5, "", "so be it"),
    ]


@pytest.mark.parametrize(
    ("said", "heard", "recorded"),
    [
        pytest.param(
            "we grew then stopped",
            "we grew about 5 % then stopped",
            [[2.0, 4.5, "about 5 %"]],
            id="at-its-end",
        ),
        pytest.param(
            "we grew fifty then stopped",
            "we grew fifty % of sales then stopped",
            [[3.0, 5.5, "% of sales"]],
            id="at-its-start",
        ),
        pytest.param(
            "then we stopped",
            "% of sales then we stopped",
            [[0.0, 2.5, "% of sales"]],
            id="at-the-start-of-the-reference",
        ),
        pytest.param(
            "we grew 5% then stopped",
            "we grew 5 % of all sales then stopped",
            [[4.0, 6.5, "of all sales"]],
            id="not-one-the-transcript-has-on-its-number",
        ),
        pytest.param(
            "we had five people",
            "we had most of the twenty-five % people",
            [[2.0, 4.5, "most of the"]],
            id="not-one-after-a-word-a-match-holds",
        ),
        pytest.param(
            "we had twenty people",
            "we had % twenty-five of the old people",
            [[4.0, 6.5, "of the old"]],
            id="not-one-before-a-word-a-match-holds",
        ),
    ],
)
def test_a_percent_apart_at_the_edge_of_a_stretch_is_in_it(
    said: str, heard: str, recorded: list[list[float | str]]
) -> None:
    picked = _picked(_timed(*said.split()), _timed(*heard.split()))

    assert picked.engine.params["pick_unheard"] == json.dumps(recorded)


def test_the_docs_and_the_header_say_how_a_stretch_is_counted_and_which_are_left_out() -> None:
    root = Path(__file__).parents[1]
    readme = " ".join((root / "README.md").read_text().split())
    described = " ".join(str(disputes_command.__doc__).split())
    recorded = _transcript(params={"pick_unheard": "[]"})
    header = render_disputes(find_disputes(recorded, Path("m.json"))).splitlines()

    counted = (
        "A stretch's words are counted as the pick counts them: fillers and repeats aside, "
        "a number written in words as one, a contraction as the words it stands for. A stretch "
        "where the transcript holds a filler is not listed, and words a later fill from the same "
        "reference put in are listed only with the fill; after more than one fill, so are the "
        "words any of them put in."
    )
    assert counted in readme
    assert counted in described
    assert counted in header
    older = render_disputes(find_disputes(_transcript(), Path("m.json")))
    assert "A stretch's words" not in older


def test_the_readme_says_how_a_transcript_picked_before_gets_its_stretches() -> None:
    readme = " ".join((Path(__file__).parents[1] / "README.md").read_text().split())

    assert (
        "gets them when it is picked again. `scribe pick` refuses a transcript picked before, "
        "so give it the one from before that pick, with `--sides-from` the picked one to reuse "
        "its picks, or run `scribe transcribe` again."
    ) in readme


def test_a_stretch_the_reference_times_before_the_recording_is_listed_from_its_start() -> None:
    talk = _timed("so", "nobody", "knew", "then", "we", "stopped")
    early = [word.model_copy(update={"start": word.start - 0.25}) for word in talk]
    before = [
        word.model_copy(update={"start": word.start - 9.0, "end": word.end - 9.0})
        for word in talk[:3]
    ]

    for heard, end in ((early, 2.5), ([*before, *talk[3:]], 0.0)):
        picked = _picked(talk[3:], heard)

        assert picked.engine.params["pick_unheard"] == json.dumps([[0.0, end, "so nobody knew"]])
        (entry,) = find_disputes(picked, Path("m.json")).entries
        assert (entry.start, entry.end, entry.other) == (0.0, end, "so nobody knew")


@pytest.mark.parametrize(
    ("dropped", "recorded"),
    [
        pytest.param("it's fine", [[1.0, 2.5, "it's fine"]], id="a-contraction-as-its-words"),
        pytest.param("I uh agree", [], id="a-filler-as-none"),
        pytest.param("no no no", [], id="a-repeat-once"),
        pytest.param("one hundred twenty", [], id="a-number-as-one"),
    ],
)
def test_a_stretch_is_measured_in_words_as_the_pick_compares_them(
    dropped: str, recorded: list[list[float | str]]
) -> None:
    both = _timed("okay", *dropped.split(), "then", "we", "stopped")

    picked = _picked([both[0], *both[-3:]], both)

    assert picked.engine.params["pick_unheard"] == json.dumps(recorded)


def _parakeet(
    words: Sequence[Word], model: str = "mlx-community/parakeet-tdt-0.6b-v3"
) -> Transcript:
    return Transcript(
        source=Source(kind="audio", ref="recording.mp3"),
        engine=Engine(name="parakeet-mlx", model=model),
        duration=None,
        text="",
        words=list(words),
    )


def _at(*timed: tuple[str, float, float]) -> list[Word]:
    return [Word(text=text, start=start, end=end) for text, start, end in timed]


def _stretches(transcript: Transcript) -> list[tuple[float, float, str]]:
    found = find_disputes(transcript, Path("m.json")).entries
    return [(entry.start, entry.end, entry.other) for entry in found if entry.kind == "unheard"]


@pytest.mark.parametrize(
    ("last", "after"),
    [
        pytest.param(
            7.5,
            [("then", 7.5, 7.5), ("start", 7.5, 7.5), ("with", 8.0, 8.5), ("sales", 9.0, 9.5)],
            id="the-fill-starts-as-the-stretch-ends",
        ),
        pytest.param(
            7.9,
            [("then", 7.5, 7.5), ("start", 7.5, 7.6), ("with", 7.6, 8.5), ("sales", 9.0, 9.5)],
            id="the-fill-starts-before-the-stretch-ends",
        ),
    ],
)
def test_a_stretch_beside_words_a_fill_put_in_before_the_pick_is_listed_whole(
    last: float, after: list[tuple[str, float, float]]
) -> None:
    opening = _timed("when", "can", "we", "start", "then")
    closing = _at(("again", 10.0, 10.5), ("on", 11.0, 11.5), ("monday", 12.0, 12.5))
    missed = _at(("we", 5.0, 5.5), ("can", 6.0, 6.5), ("start", 7.0, last), *after)
    heard = [*opening[:4], *missed, *closing]

    filled, _ = fill_holes(_transcript(words=[*opening, *closing]), _parakeet(heard))
    recorded = _picked(filled.words, heard).engine.params["pick_unheard"]
    filled.engine.params["pick_unheard"] = recorded

    assert filled.engine.params["fill_counts"] == "[3]"
    assert recorded == json.dumps([[5.0, last, "we can start"]])
    assert _stretches(filled) == [(5.0, last, "we can start")]


def test_a_stretch_is_listed_without_the_words_of_a_fill_that_skipped_one_of_them() -> None:
    quote = "so we all think that they should go home"
    heard = [
        word.model_copy(update={"start": word.start + 4, "end": word.end + 4})
        for word in _timed(*quote.split())
    ]
    filled = _transcript(
        words=[
            *_timed("so", "we", "all", "they"),
            *(heard[at] for at in (3, 4, 6, 7)),
            *_at(("home", 13.0, 13.5)),
        ],
        params={
            "pick_unheard": json.dumps([[4.0, 12.5, quote]]),
            "fill_ranges": "[[7.0, 11.5]]",
            "fill_counts": "[4]",
        },
    )

    assert _stretches(filled) == [(4.0, 7.0, "so we all")]


@pytest.mark.parametrize(
    ("talk", "dropped", "left"),
    [
        pytest.param(
            "you already know the rules know the rules you know the rules then we stop",
            range(5, 12),
            [(5.0, 9.0, "know the rules you")],
            id="at-its-end",
        ),
        pytest.param(
            "before friday please send it please send it before friday please send it then we go",
            range(5, 13),
            [(5.0, 10.0, "please send it before friday")],
            id="at-its-end-after-more-words",
        ),
        pytest.param(
            "and so you know the rules and know the rules you know the rules so then we stop",
            range(6, 14),
            [(6.0, 11.0, "and know the rules you")],
            id="inside-it",
        ),
    ],
)
def test_words_said_twice_in_a_stretch_are_left_out_where_the_fill_put_them_in(
    talk: str, dropped: range, left: list[tuple[float, float, str]]
) -> None:
    both = _timed(*talk.split())
    picked = _picked([word for at, word in enumerate(both) if at not in dropped], both)

    filled, _ = fill_holes(picked, _parakeet(both))

    whole = " ".join(talk.split()[dropped.start : dropped.stop])
    recorded = [[float(dropped.start), dropped.stop - 0.5, whole]]
    assert filled.engine.params["pick_unheard"] == json.dumps(recorded)
    assert filled.engine.params["fill_counts"] == "[3]"
    assert _stretches(filled) == left


@pytest.mark.parametrize(
    ("start", "quote", "put_in", "left"),
    [
        pytest.param(
            4.0,
            "send it now but send it now please",
            [4.0],
            [(6.5, 11.5, "but send it now please")],
            id="the-first",
        ),
        pytest.param(
            4.0,
            "send it now but please send it now",
            [9.0],
            [(4.0, 9.0, "send it now but please")],
            id="the-last",
        ),
        pytest.param(4.0, "so send it now but send it now please", [5.0, 9.0], [], id="both"),
        pytest.param(
            7.25,
            "so send it now please",
            [5.0],
            [(7.25, 11.75, "so send it now please")],
            id="neither-but-one-before-the-stretch",
        ),
        pytest.param(
            4.0,
            "so send it now please",
            [8.25],
            [(4.0, 8.5, "so send it now please")],
            id="neither-but-one-after-the-stretch",
        ),
        pytest.param(
            4.0,
            "send it now but send it now please",
            [8.0],
            [(4.0, 8.0, "send it now but")],
            id="the-last-where-the-first-starts-the-stretch",
        ),
    ],
)
def test_words_said_twice_in_a_stretch_are_told_apart_by_the_times_of_the_fill(
    start: float, quote: str, put_in: list[float], left: list[tuple[float, float, str]]
) -> None:
    end = start + len(quote.split()) - 0.5
    filled = _transcript(
        words=[
            word.model_copy(update={"start": word.start + at, "end": word.end + at})
            for at in put_in
            for word in _timed("send", "it", "now")
        ],
        params={
            "pick_unheard": json.dumps([[start, end, quote]]),
            "fill_ranges": json.dumps([[at, at + 2.5] for at in put_in]),
            "fill_counts": json.dumps([3 for _ in put_in]),
        },
    )

    assert _stretches(filled) == left


@pytest.mark.parametrize("second", ["fills-nothing", "fills-another-hole"])
def test_a_second_fill_from_another_reference_leaves_the_first_ones_words_out(second: str) -> None:
    talk = "we ship if possible I think so too then we go on with what they said and stop"
    both = _timed(*talk.split())
    said = [word for at, word in enumerate(both) if at not in {*range(4, 8), *range(13, 16)}]
    picked = _picked(said, both)
    picked.engine.params["pick_reference"] = "parakeet-mlx tdt-v3"
    first = _parakeet([*both[:13], *both[16:]], "tdt-v3")
    other = _parakeet(both if second == "fills-another-hole" else first.words, "tdt-v2")

    once, _ = fill_holes(picked, first)
    twice, _ = fill_holes(once, other)

    assert twice.engine.params["fill_reference"] == "parakeet-mlx tdt-v2"
    left = [] if second == "fills-another-hole" else [(13.0, 15.5, "what they said")]
    assert _stretches(twice) == left


@pytest.mark.parametrize(
    ("said", "heard", "recorded"),
    [
        pytest.param("5%", "5 percent of orders", [], id="as-a-word"),
        pytest.param("5%,", "5 percent, of orders", [], id="with-punctuation"),
        pytest.param("5%", "5 per cent of orders", [], id="as-two-words"),
        pytest.param("5 %", "5 per cent of orders", [], id="written-apart-as-two-words"),
        pytest.param("5-10%", "5 to 10 percent of orders", [], id="after-a-range"),
        pytest.param(
            "5%", "5 percent of all orders", [[4.0, 6.5, "of all orders"]], id="then-three-words"
        ),
        pytest.param(
            "5", "5 percent of orders", [[3.0, 5.5, "percent of orders"]], id="not-on-the-number"
        ),
        pytest.param(
            "5%", "5 of 9 percent", [[3.0, 5.5, "of 9 percent"]], id="on-a-number-of-the-stretch"
        ),
    ],
)
def test_the_percent_the_transcript_has_on_its_number_is_in_no_stretch(
    said: str, heard: str, recorded: list[list[float | str]]
) -> None:
    talk = ("we shipped", "then we paused")

    picked = _picked(*(_timed(*f"{talk[0]} {side} {talk[1]}".split()) for side in (said, heard)))

    assert picked.engine.params["pick_unheard"] == json.dumps(recorded)


@pytest.mark.parametrize(
    ("quote", "text"),
    [pytest.param("", "so", id="a-stretch"), pytest.param("so we go", " ", id="a-fill")],
)
def test_a_stretch_or_a_fill_of_blank_words_takes_nothing_out(quote: str, text: str) -> None:
    filled = _transcript(
        words=_timed(text, text),
        params={
            "pick_unheard": json.dumps([[0.0, 1.5, quote]]),
            "fill_ranges": "[[0.0, 1.5]]",
            "fill_counts": "[2]",
        },
    )

    assert _stretches(filled) == [(0.0, 1.5, quote)]


@pytest.mark.parametrize("end", [7.5, 7.6])
def test_a_stretch_beside_a_fill_of_its_last_word_alone_is_listed_whole(end: float) -> None:
    filled = _transcript(
        words=_at(("start", 7.5, end)),
        params={
            "pick_unheard": '[[5.0, 7.9, "we can start"], [6.0, 7.5, "they will start"]]',
            "fill_ranges": json.dumps([[7.5, end]]),
            "fill_counts": "[1]",
        },
    )

    assert _stretches(filled) == [(5.0, 7.9, "we can start"), (6.0, 7.5, "they will start")]


@pytest.mark.parametrize(
    ("said", "missed", "count"),
    [
        pytest.param(
            "where can we start then",
            "we 5 5.5, can 6 6.5, start 7 7.9, then 7.5 7.5, can 7.5 7.6, start 7.6 7.8, "
            "with 8 8.5, sales 9 9.5",
            4,
            id="its-last-two",
        ),
        pytest.param(
            "where can we start now then",
            "we 6 6.3, can 6.4 6.6, start 6.7 6.9, now 7 7.9, then 7.5 7.5, can 7.5 7.6, "
            "start 7.6 7.8, with 8 8.5",
            3,
            id="two-before-its-last",
        ),
        pytest.param(
            "where can we all start then",
            "we 5.6 5.9, can 6 6.3, all 6.4 6.8, start 7 7.5, then 7.5 7.5, can 7.5 7.5, "
            "start 7.5 7.5, with 8 8.5",
            3,
            id="two-of-no-length-apart-in-it",
        ),
    ],
)
def test_a_stretch_whose_words_an_earlier_fill_put_in_said_again_is_listed_whole(
    said: str, missed: str, count: int
) -> None:
    opening = _timed(*said.split())
    closing = _at(("again", 10.0, 10.5), ("on", 11.0, 11.5), ("monday", 12.0, 12.5))
    timed = [word.split() for word in missed.split(", ")]
    late = _at(*((text, float(start), float(end)) for text, start, end in timed))
    dropped = late[: len(opening) - 2]
    whole = (dropped[0].start, dropped[-1].end, " ".join(word.text for word in dropped))
    heard = [*_timed("when", *said.split()[1:-1]), *late, *closing]

    filled, _ = fill_holes(_transcript(words=[*opening, *closing]), _parakeet(heard))
    recorded = _picked(filled.words, heard).engine.params["pick_unheard"]
    filled.engine.params["pick_unheard"] = recorded

    assert filled.engine.params["fill_counts"] == json.dumps([count])
    assert recorded == json.dumps([list(whole)])
    assert _stretches(filled) == [whole]


@pytest.mark.parametrize(
    ("we", "send", "late"),
    [
        pytest.param(3.0, "send", "", id="the-stretch-starts-in-the-hole"),
        pytest.param(2.6, "send", "", id="its-first-word-is-at-the-holes-edge"),
        pytest.param(3.0, "send", "but we send it back", id="they-are-said-again-far-from-it"),
        pytest.param(3.0, "Send", "", id="the-fill-writes-them-another-way"),
    ],
)
def test_words_said_twice_in_a_stretch_are_left_out_where_the_hole_the_fill_put_them_in_was(
    we: float, send: str, late: str
) -> None:
    far = [
        word.model_copy(update={"start": word.start + 20, "end": word.end + 20})
        for word in _timed("later", *late.split())
    ]
    said = [*_timed("we", "ship", "now"), *_at(("then", 7.0, 7.5), ("leave", 8.0, 8.5)), *far]
    again = _timed("but", "send", "it", "back", "again", "then", "leave")
    heard = [
        *_timed("we", "go", "now"),
        *_at(("we", we, 3.5), ("send", 4.0, 4.5), ("it", 5.0, 5.5), ("back", 6.0, 6.5)),
        *_at(*((word.text, 7 + word.start / 4, 7.25 + word.start / 4) for word in again)),
        *far,
    ]

    picked = _picked(said, heard)
    heard[4] = heard[4].model_copy(update={"text": send})

    filled, _ = fill_holes(picked, _parakeet(heard))

    whole = [we, 8.25, "we send it back but send it back again"]
    assert filled.engine.params["pick_unheard"] == json.dumps([whole])
    assert filled.engine.params["fill_ranges"] == "[[4.0, 6.5]]"
    assert _stretches(filled) == [(6.5, 8.25, "but send it back again")]


@pytest.mark.parametrize(
    ("own", "start", "last", "whole"),
    [
        pytest.param("so we they", 4.0, "go", False, id="has-the-word-left-out"),
        pytest.param("so we they", 4.0, "Go.", False, id="has-it-and-writes-another-way"),
        pytest.param("and we they", 2.6, "go", False, id="lacks-one-at-the-holes-edge"),
        pytest.param("so we all", 4.0, "go", True, id="lacks-the-word-left-out"),
        pytest.param("and we they", 4.0, "go", True, id="lacks-one-in-the-hole"),
    ],
)
def test_a_fill_left_out_of_its_words_only_a_filler_and_what_the_transcript_has(
    own: str, start: float, last: str, *, whole: bool
) -> None:
    put_in = _at(("think", 7.0, 7.5), ("should", 9.0, 9.5), (last, 10.5, 11.0))
    stretch = (start, 11.0, "so uh we think they should go")
    filled = _transcript(
        words=[*_timed(*own.split()), *put_in],
        params={
            "pick_unheard": json.dumps([stretch]),
            "fill_ranges": "[[7.0, 11.0]]",
            "fill_counts": "[3]",
        },
    )

    assert _stretches(filled) == ([stretch] if whole else [])


@pytest.mark.parametrize(
    ("end", "whole"),
    [pytest.param(7.8, False, id="its-last-word"), pytest.param(7.9, True, id="one-said-again")],
)
def test_a_fill_that_left_out_a_word_holds_the_last_word_only_where_the_stretch_ends(
    end: float, *, whole: bool
) -> None:
    stretch = (5.0, end, "we can all start")
    said = _at(("all", 1.0, 1.5), ("then", 7.0, 7.2), ("monday", 10.0, 10.5))
    put_in = _at(("can", 7.5, 7.6), ("start", 7.6, 7.8), ("with", 8.0, 8.5))
    filled = _transcript(
        words=[*said[:2], *put_in, said[2]],
        params={
            "pick_unheard": json.dumps([stretch]),
            "fill_ranges": "[[7.5, 8.5]]",
            "fill_counts": "[3]",
        },
    )

    assert _stretches(filled) == ([stretch] if whole else [])


@pytest.mark.parametrize(
    ("again", "left"),
    [
        pytest.param("It's fine now", [], id="with-a-capital"),
        pytest.param("it\N{RIGHT SINGLE QUOTATION MARK}s fine now", [], id="with-a-curly-mark"),
        pytest.param("it's fine, now.", [], id="with-punctuation"),
        pytest.param("it's fine today", [(4.0, 6.5, "it's fine now")], id="with-another-word"),
    ],
)
def test_a_stretch_the_fills_reference_wrote_another_way_is_listed_only_as_the_fill(
    again: str, left: list[tuple[float, float, str]]
) -> None:
    both = _timed("we", "ship", "if", "possible", "it's", "fine", "now", "then", "we", "go", "on")
    picked = _picked([*both[:4], *both[7:]], both)
    rerun = _timed(*f"we ship if possible {again} then we go on".split())

    filled, _ = fill_holes(picked, _parakeet(rerun))

    assert filled.engine.params["pick_unheard"] == json.dumps([[4.0, 6.5, "it's fine now"]])
    assert [entry.delivered for entry in find_disputes(filled, Path("m.json")).entries][-1] == again
    assert _stretches(filled) == left


def test_words_said_twice_in_a_stretch_are_told_apart_by_how_the_fill_writes_them() -> None:
    own = _at(("so", 4.5, 5.0), ("please", 9.0, 9.5))
    filled = _transcript(
        words=[own[0], *_at(("Send", 6.0, 6.5), ("it", 7.0, 7.5), ("now", 8.0, 8.5)), own[1]],
        params={
            "pick_unheard": '[[4.0, 12.5, "all right Send it now but send it now okay"]]',
            "fill_ranges": "[[6.0, 8.5]]",
            "fill_counts": "[3]",
        },
    )

    assert _stretches(filled) == [(8.5, 12.5, "but send it now okay")]


@pytest.mark.parametrize(
    ("said", "heard", "recorded"),
    [
        pytest.param("5%", "5 uh percent of orders", [], id="before-it"),
        pytest.param("5%", "5 uh per cent of orders", [], id="before-its-two-words"),
        pytest.param("5%", "5 per uh cent of orders", [], id="between-its-two-words"),
        pytest.param("5 %", "5 uh um per cent of orders", [], id="two-before-it"),
        pytest.param(
            "5%",
            "5 uh per cent of all orders",
            [[6.0, 8.5, "of all orders"]],
            id="then-three-words",
        ),
        pytest.param(
            "5%",
            "5 uh per order of ten",
            [[3.0, 7.5, "uh per order of ten"]],
            id="before-another-word",
        ),
    ],
)
def test_a_filler_said_with_the_percent_the_transcript_has_adds_no_word_to_a_stretch(
    said: str, heard: str, recorded: list[list[float | str]]
) -> None:
    talk = ("we shipped", "then we paused")

    picked = _picked(*(_timed(*f"{talk[0]} {side} {talk[1]}".split()) for side in (said, heard)))

    assert picked.engine.params["pick_unheard"] == json.dumps(recorded)
