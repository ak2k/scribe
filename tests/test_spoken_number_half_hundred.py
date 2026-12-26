"""A bare "hundred" after a number and a half sizes that number."""

from __future__ import annotations

from scribe.cleanup import verify_numbers
from scribe.spoken_numbers import digitize


def test_a_hundred_after_and_a_half_sizes_the_number_before_it() -> None:
    said = "two and a half hundred users"
    reads = [
        (said, "2.5 hundred users"),
        ("one and a half hundred users", "1.5 hundred users"),
        ("twenty two and a half hundred users", "22.5 hundred users"),
        ("two and a half-hundred users", "2.5-hundred users"),
        ("2 and a half hundred users", "2.5 hundred users"),
        ("2-and-a-half-hundred users", "2.5-hundred users"),
        ("a two-and-a-half-hundred-dollar loan", "a 2.5-hundred-dollar loan"),
        ("a 2-and-a-half-hundred-dollar loan", "a 2.5-hundred-dollar loan"),
        ("two and a half hundred and a half hundred", "2.5 hundred and a half 100"),
    ]
    cleaned = ["250 users", "2.5 hundred users", "2.5-hundred users"]
    diffs = [verify_numbers(said, after) for after in cleaned]

    assert (
        [digitize(spoken) for spoken, _ in reads],
        [(diff.missing, diff.added) for diff in diffs],
    ) == (
        [written for _, written in reads],
        [([], [])] * len(cleaned),
    )

    documented = " ".join((digitize.__doc__ or "").split())
    assert (
        'A bare "hundred" after "and a half" is not counted either, when that half '
        'folds into the number before it ("two and a half hundred" becomes "2.5 hundred"): '
        "blanks or one unspaced hyphen stand before it, and it heads no compound "
        'unless a hyphen ties it to "half".'
    ) in documented


def test_a_hundred_after_any_other_half_stays_a_hundred() -> None:
    rows = [
        # A number "and a half" does not fold into keeps its "hundred" apart.
        ("two thousand and a half hundred", "2000 and a half 100"),
        ("six thirty and a half hundred", "6:30 and a half 100"),
        ("two point five and a half hundred", "2.5 and a half 100"),
        ("1,000 and a half hundred", "1,000 and a half 100"),
        ("2000 and a half hundred", "2000 and a half 100"),
        ("10:30 and a half hundred", "10:30 and a half 100"),
        ("2.5 and a half hundred", "2.5 and a half 100"),
        ("v2 and a half hundred", "v2 and a half 100"),
        ("two and a half or so hundred", "2.5 or so 100"),
        # A dash before "hundred", or a compound after it, is a 100 of its own.
        ("two and a half - hundred", "2.5 - 100"),
        ("2 and a half - hundred", "2.5 - 100"),
        ("two and a half hundred-dollar bills", "2.5 100-dollar bills"),
        ("2 and a half hundred-dollar bills", "2.5 100-dollar bills"),
        # One that opens a longer number is read whole.
        ("two and a half hundred thousand", "2.5 100000"),
        # No number stands before the half.
        ("and a half hundred", "and a half 100"),
        ("a half hundred and a", "a half 100 and a"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]
