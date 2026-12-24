"""A day spoken between a month name and a year is that day."""

from __future__ import annotations

from scribe.spoken_numbers import digitize

_MONTHS = "January February March April May June July August September October November December"


def test_a_day_between_a_month_and_a_spoken_year_is_a_day() -> None:
    rows = [(f"{month} six twenty twenty six", f"{month} 6 2026") for month in _MONTHS.split()]
    rows += [
        ("due May six twenty twenty six", "due May 6 2026"),
        ("March thirteen twenty twenty six", "March 13 2026"),
        ("May twelve nineteen oh five", "May 12 1905"),
        ("May one twenty twenty six", "May 1 2026"),
        ("May thirty one twenty twenty six", "May 31 2026"),
        ("May twenty one nineteen ninety nine", "May 21 1999"),
        # No day: the year reads as it did.
        ("in May twenty twenty six", "in May 2026"),
        ("May thirty two twenty twenty six", "May 32 2026"),
        # No month before the number: a clock time still comes first.
        ("six twenty twenty six", "6:20 26"),
        ("at six twenty twenty six", "at 6:20 26"),
        ("May, six twenty twenty six", "May, 6:20 26"),
        # Only a year of the 1900s or 2000s makes the number a day.
        ("you may six fourteen fifty", "you may 6:14 50"),
        ("May six thirty", "May 6:30"),
        # The month has to come before the number, not end the text.
        ("six twenty twenty six in May", "6:20 26 in May"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]
    stated = (
        "Between a month name and a year of the 1900s or 2000s a number is the day, "
        '"one" included: "May six twenty twenty six" becomes "May 6 2026".'
    )
    assert stated in " ".join((digitize.__doc__ or "").split())
