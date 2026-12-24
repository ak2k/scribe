"""Two spoken numbers before a unit of time or "percent" are a range."""

from __future__ import annotations

from scribe.cleanup import verify_numbers
from scribe.spoken_numbers import digitize

_UNIT_WORDS = (
    "seconds",
    "minute",
    "minutes",
    "hour",
    "hours",
    "days",
    "weeks",
    "months",
    "years",
    "percent",
)


def test_two_numbers_before_a_unit_are_a_range() -> None:
    cleaned = [
        ("give me ten fifteen minutes", "give me 10 to 15 minutes"),
        ("fifteen twenty minutes", "15 to 20 minutes"),
        ("ten twelve percent", "10 to 12%"),
    ]
    diffs = [verify_numbers(before, after) for before, after in cleaned]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(cleaned)

    assert [digitize(f"ten fifteen {unit}") for unit in _UNIT_WORDS] == [
        f"10 15 {unit}" for unit in _UNIT_WORDS
    ]
    rows = [
        ("six twenty five minutes", "6 25 minutes"),
        ("twenty thirty five percent", "20 35 percent"),
        ("a ten-fifteen Minute walk", "a 10-15 Minute walk"),
        # A lone "one" stays a word, as it does anywhere else.
        ("one fifteen minutes", "one 15 minutes"),
        # An "oh" makes the pair a time or a year.
        ("six oh five minutes", "6:05 minutes"),
        ("twenty oh five percent", "2005 percent"),
        # Any other next word, or punctuation before the unit, leaves the pair.
        ("at six thirty people left", "at 6:30 people left"),
        ("the twenty twenty six year end", "the 2026 year end"),
        ("six twenty second", "6:20 second"),
        ("at ten fifteen, minutes later", "at 10:15, minutes later"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]


def test_digitize_documents_the_range_before_a_unit() -> None:
    documented = " ".join((digitize.__doc__ or "").split())

    assert (
        'Two numbers directly before a unit of time or "percent" are a range '
        '("ten fifteen minutes" becomes "10 15 minutes"), not a clock time or a year, '
        'unless the pair holds an "oh" ("six oh five minutes" stays "6:05 minutes").'
    ) in documented
