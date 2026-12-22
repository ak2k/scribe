"""A lone article after a scale word is prose: it adds no 1 to the number."""

from __future__ import annotations

from scribe.cleanup import NumberDiff, verify_numbers


def test_a_lone_article_after_a_scale_word_adds_nothing_to_the_number() -> None:
    rows = [
        ("it costs five thousand a month", "it costs 5,000 a month"),
        ("a thousand an hour", "1,000 an hour"),
        ("we spend two million a year", "we spend 2 million a year"),
        ("two million and a bit", "2,000,000 and a bit"),
        ("two thousand a hundred", "2,100"),
        ("two million a thousand", "2,001,000"),
    ]
    assert [verify_numbers(b, a) for b, a in rows] == [NumberDiff(checked=1)] * len(rows)


def test_a_lone_article_after_billion_adds_nothing_to_the_number() -> None:
    assert verify_numbers("three billion a year", "3 billion a year") == NumberDiff(checked=1)
