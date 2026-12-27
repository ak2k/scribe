"""A count equal to the size in the measure after it is no stutter."""

from __future__ import annotations

from pathlib import Path

from scribe.cleanup import verify_numbers

_README = Path(__file__).resolve().parent.parent / "README.md"
# Not "dollar": the amount fold reads it into its number ("$5") before this check.
_MEASURE_WORDS = ("day", "week", "month", "year", "page", "mile", "foot")


def test_a_count_equal_to_the_measure_after_it_is_no_stutter() -> None:
    lost = [
        ("ten ten-year loans", "10-year loans", "10"),
        ("five five page reports", "5-page reports", "5"),
        ("five five\u00a0Page reports", "5-page reports", "5"),
        *((f"five five-{word} plans", f"5-{word} plans", "5") for word in _MEASURE_WORDS),
    ]
    invented = [("five page reports", "five 5-page reports", "5")]
    same = [
        # Faithful rewrites: cleanup writes the count as a digit or adds the hyphen.
        ("ten ten-year loans", "10 10-year loans"),
        ("five five page reports", "five 5-page reports"),
        # Repeats that are still stutters.
        ("six, six, six", "6"),
        ("six, six, page two", "6, page 2"),
        ("six, six days", "6 days"),
    ]
    rows = [(before, after) for before, after, _ in lost + invented] + same
    diffs = [verify_numbers(before, after) for before, after in rows]
    assert [(diff.missing, diff.reduced, diff.added) for diff in diffs] == (
        [([], [value], []) for _, _, value in lost]
        + [([], [], [value]) for _, _, value in invented]
        + [([], [], [])] * len(same)
    )


def test_readme_says_a_count_before_its_measure_is_no_repeat() -> None:
    assert (
        "A number said twice running counts once, as a stutter, unless the second is the "
        'size in a measure: "ten ten-year loans" cleaned to "10-year loans" lists 10 there.'
    ) in " ".join(_README.read_text(encoding="utf-8").split())
