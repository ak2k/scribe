"""A spoken pair before "basis points" is an amount, never a clock time or a year."""

from __future__ import annotations

from scribe.cleanup import verify_numbers
from scribe.spoken_numbers import digitize


def test_a_pair_before_basis_points_is_an_amount() -> None:
    diff = verify_numbers("cut by one fifty basis points", "cut by 150 basis points")
    assert (diff.missing, diff.added) == ([], [])

    rows = [
        # A first word of one to nine: one number of hundreds.
        ("one fifty basis points", "150 basis points"),
        ("a one fifty basis point cut", "a 150 basis point cut"),
        ("one seventy five basis points", "175 basis points"),
        ("two oh five basis points", "205 basis points"),
        ("one twenty five basis points", "125 basis points"),
        ("five ten basis points", "510 basis points"),
        ("a One-Fifty Basis-Points move", "a 150 Basis-Points move"),
        # A first word of ten or more: a range.
        ("ten fifteen basis points", "10 15 basis points"),
        ("twelve fifty basis points", "12 50 basis points"),
        ("twenty twenty five basis points", "20 25 basis points"),
        # An "oh" keeps a time or a year after a first word of ten or more.
        ("ten oh five basis points", "10:05 basis points"),
        # Any other next word, or punctuation before the unit, leaves the pair.
        ("at one fifty basis trades", "at 1:50 basis trades"),
        ("at one fifty, basis points fell", "at 1:50, basis points fell"),
        ("at one fifty points", "at 1:50 points"),
        # "zero" opens no number of hundreds: the pair stays two values.
        ("zero fifty basis points", "0 50 basis points"),
        # A year before the unit is a range, so no day is read before it.
        ("May six twenty twenty six basis points", "May 6:20 26 basis points"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]

    documented = " ".join((digitize.__doc__ or "").split())
    assert (
        'Directly before "basis point" or "basis points" a pair is never a clock time '
        "or a year: after a first word of one to nine it is one number of hundreds "
        '("one fifty basis points" becomes "150 basis points"), and after ten or more '
        'it is a range ("ten fifteen basis points" becomes "10 15 basis points") '
        'unless it holds an "oh".'
    ) in documented
