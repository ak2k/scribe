"""A "hundred" after a hundred's tail starts a new number."""

from __future__ import annotations

from scribe.spoken_numbers import digitize


def test_a_hundred_followed_by_another_hundred_is_two_numbers() -> None:
    rows = [
        ("between four hundred and five hundred people", "between 400 and 500 people"),
        ("two hundred three hundred dollars", "200 300 dollars"),
        ("one hundred and one hundred and fifty", "100 and 150"),
        ("two thousand one hundred and two hundred", "2100 and 200"),
        ("four hundred and five hundred thousand", "400 and 500000"),
        # A tail that opens no hundred still joins, before a scale word too.
        ("four hundred and five", "405"),
        ("four hundred and five thousand", "405000"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]
