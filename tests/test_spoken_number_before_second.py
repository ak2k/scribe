from __future__ import annotations

from scribe.cleanup import NumberDiff, verify_numbers


def test_a_count_ending_on_a_unit_or_teen_before_an_ordinal_word_is_checked() -> None:
    # "second" after a count that ends on a unit or teen word is a time unit, not an ordinal tail.
    counted = [
        verify_numbers("a five second delay", "a 5 second delay"),
        verify_numbers("wait ten second", "wait second"),
        verify_numbers("a fifteen second ad", "a 15 second ad"),
    ]
    # A tens word, "hundred" or a scale word still ends a compound ordinal: no count.
    tails = [
        verify_numbers(text, text)
        for text in (
            "the twenty-first century",
            "on the one hundred and first day",
            "the thirty second mark",
        )
    ]

    assert (counted, tails) == (
        [
            NumberDiff(checked=1),
            NumberDiff(missing=["10"], checked=1),
            NumberDiff(checked=1),
        ],
        [NumberDiff(checked=0)] * 3,
    )


def test_a_count_before_a_scale_ordinal_is_part_of_the_ordinal() -> None:
    # "two hundredth" is the 200th, a position: dropping it drops no count.
    texts = (
        "the two hundredth anniversary",
        "the twelve hundredth run",
        "the twenty-five thousandth fan",
        "the three millionth customer",
        "the four billionth request",
    )

    assert [verify_numbers(text, "the day") for text in texts] == [NumberDiff(checked=0)] * 5


def test_a_scale_word_before_an_ordinal_word_ends_a_compound_ordinal() -> None:
    # "two thousand first" is the 2001st, a position, as "twenty-first" is.
    texts = ("the two thousand first visitor", "the three million and second try")

    assert [verify_numbers(text, "the visitor") for text in texts] == [NumberDiff(checked=0)] * 2
