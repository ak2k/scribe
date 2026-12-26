"""A trillion is a scale word in the number check, as a billion is."""

from __future__ import annotations

from decimal import localcontext

from scribe.cleanup import NumberDiff, spoken_values, verify_numbers


def test_a_trillion_is_checked_as_a_scale() -> None:
    same = [
        ("two trillion dollars", "$2 trillion"),
        ("one trillion", "1 trillion"),
        ("two trillion dollars", "$2T"),
        ("two trillion", "2,000,000,000,000"),
        ("half a trillion dollars", "$500,000,000,000"),
        ("point five trillion dollars", "$.5 trillion"),
        ("$500,000,000,000", "$.5 trillion"),
    ]
    changed = verify_numbers("two trillion", "2 billion")
    # A scale ordinal is a position, not a count: nothing is left to check.
    ordinals = [
        verify_numbers(text, "the visitor")
        for text in ("the two trillionth visitor", "the one hundred and trillionth visitor")
    ]

    assert (
        [verify_numbers(before, after) for before, after in same],
        (changed.missing, changed.added),
        ordinals,
        # "T" means trillion only after a currency sign.
        spoken_values("a 3T scanner"),
    ) == (
        [NumberDiff(checked=1)] * len(same),
        (["2000000000000"], ["2000000000"]),
        [NumberDiff(checked=0)] * 2,
        "a 3T scanner",
    )


def test_a_scale_word_with_a_letter_outside_ascii_is_left_as_written() -> None:
    # Unicode case folding matches a dotless or dotted I to "i" and a long s to "s".
    texts = [
        "2 tr\u0131ll\u0131on",
        "$2 TR\u0130LL\u0130ON",
        ".5 tr\u0131ll\u0131on",
        "2 b\u0131ll\u0131on",
        "2 M\u0130LL\u0130ON",
        "2 thou\u017fand",
    ]

    assert [spoken_values(text) for text in texts] == texts
    assert [verify_numbers(text, text) for text in texts] == [NumberDiff(checked=1)] * len(texts)


def test_a_false_start_cleanup_changes_or_adds_is_reported() -> None:
    # Written out, "$2T" and "$2B" both begin "$200T", but neither is its false start.
    two, billion, hundreds = "$2000000000000", "$2000000000", "$200000000000000"
    changed = NumberDiff(missing=[two], added=[billion], checked=2)
    rows = [
        ("$2T, $200T", "$2B, $200T", changed),
        ("$2T, $200T", "$2B and $200T", changed),
        ("$2T, $200T", "$2, $200T", NumberDiff(missing=[two], added=["$2"], checked=2)),
        (
            "two trillion, two hundred trillion",
            "2 billion, 200 trillion",
            NumberDiff(missing=[two[1:]], added=[billion[1:]], checked=2),
        ),
        (
            "$2T, $200T",
            "$2B, $200B",
            NumberDiff(missing=[two, hundreds], added=[billion, "$200000000000"], checked=2),
        ),
        ("$200T", "$2B, $200T", NumberDiff(added=[billion], checked=1)),
        # Cleanup may drop a false start beside an amount it changes.
        (
            "86, 86,400 of $2T, $200T",
            "86,400 of $2B, $200T",
            NumberDiff(missing=[two], added=[billion], checked=3),
        ),
        ("86, 86,400", "86,401", NumberDiff(missing=["86400"], added=["86401"], checked=1)),
    ]

    assert [verify_numbers(before, after) for before, after, _ in rows] == [
        diff for _, _, diff in rows
    ]


def test_a_changed_trillion_is_lost_beside_the_false_start_of_another_turn() -> None:
    # The "$2B" the second turn drops is no stand-in for the one the first turn gains.
    before = "GDP was $2T, $200T.\n\nSales were $2B, $200B."
    after = "GDP was $2B and $200T.\n\nSales were $200B."

    assert verify_numbers(before, after) == NumberDiff(missing=["$2000000000000"], checked=3)


def test_an_amount_dropped_before_a_trillion_is_lost() -> None:
    rows = [
        ("two billion, two trillion", "two trillion", "2000000000"),
        ("$20B, $2T", "$2T", "$20000000000"),
        ("$200 million, $2 trillion", "$2 trillion", "$200000000"),
        ("two thousand, two trillion", "two trillion", "2000"),
        ("$2.5B, $2.5T", "$2.5T", "$2500000000"),
        ("$1.5K, $1.5T", "$1.5T", "$1500"),
        ("$2T, $200T", "$200T", "$2000000000000"),
        ("two billion, two trillion and five", "two trillion and five", "2000000000"),
    ]
    # Only a leading part of the count of trillions is a false start.
    begun = [
        ("two, two trillion", "2 trillion"),
        ("eighty six, eighty six trillion", "86 trillion"),
        ("two, two hundred trillion", "200 trillion"),
        ("fifteen hundred, fifteen hundred trillion", "1500 trillion"),
        # A long number that is no round amount is begun anywhere.
        ("account 12345, 1234567890123", "account 1234567890123"),
    ]

    assert [verify_numbers(before, after) for before, after, _ in rows] == [
        NumberDiff(missing=[lost], checked=2) for _, _, lost in rows
    ]
    assert [verify_numbers(before, after) for before, after in begun] == [
        NumberDiff(checked=1)
    ] * len(begun)


def test_an_amount_dropped_before_one_at_a_larger_scale_is_lost() -> None:
    rows = [
        ("$20M, $2B", "$2B", "$20000000"),
        ("two million, two billion", "two billion", "2000000"),
        ("$200 thousand, $2 million", "$2 million", "$200000"),
        ("$1.5K, $1.5M", "$1.5M", "$1500"),
    ]
    begun = [
        # A count below a thousand says no scale of its own.
        ("eighty six, eighty six million", "86 million"),
        ("five hundred, five hundred thousand", "500 thousand"),
        ("86, 86,400", "86,400"),
        # The same scale: thousands, millions or billions on both sides.
        ("$2M, $200M", "$200M"),
        ("two billion, two hundred billion", "200 billion"),
        # Digits after a decimal point do not raise the scale.
        ("2000, 2000.000", "2000.000"),
        # A long number that is no round amount is begun anywhere.
        ("account 12345, 1234567891", "account 1234567891"),
    ]

    assert (
        [verify_numbers(before, after) for before, after, _ in rows],
        [verify_numbers(before, after) for before, after in begun],
    ) == (
        [NumberDiff(missing=[lost], checked=2) for _, _, lost in rows],
        [NumberDiff(checked=1)] * len(begun),
    )


def test_a_dropped_false_start_is_not_lost_beside_a_changed_amount() -> None:
    rows = [
        (
            "Revenue was $2M, $200M.\n\nCosts were $3K.",
            "Revenue was $200M.\n\nCosts were $2K.",
            NumberDiff(missing=["$3000"], added=["$2000"], checked=2),
        ),
        (
            "$2M today. Earlier $2M, $200M.",
            "$2K today. Earlier $2M, $200M.",
            NumberDiff(missing=["$2000000"], added=["$2000"], checked=2),
        ),
    ]

    assert [verify_numbers(before, after) for before, after, _ in rows] == [
        diff for _, _, diff in rows
    ]


def test_a_dropped_false_start_is_not_lost_beside_a_later_number() -> None:
    rows = [("$2M, $200M", "$200M and $2", "$2"), ("86, 86400", "86400 and 8", "8")]

    assert [verify_numbers(before, after) for before, after, _ in rows] == [
        NumberDiff(added=[new], checked=1) for _, _, new in rows
    ]


def test_a_count_from_a_trillion_up_is_checked_before_an_ordinal_word() -> None:
    same = [
        ("two trillion third-party requests", "2 trillion third-party requests"),
        ("two trillion third party requests", "two trillion third-party requests"),
        ("a two trillion second delay", "a 2 trillion second delay"),
        (
            "two trillion three hundred billion third-party requests",
            "2,300,000,000,000 third-party requests",
        ),
    ]
    changed = verify_numbers(
        "two trillion third-party requests", "two billion third-party requests"
    )

    assert [verify_numbers(before, after) for before, after in same] == [
        NumberDiff(checked=1)
    ] * len(same)
    assert changed == NumberDiff(missing=["2000000000000"], added=["2000000000"], checked=1)


def test_an_amount_is_scaled_exactly_under_any_decimal_precision() -> None:
    rows = [
        ("two trillion dollars", "$2.001T", "$2001000000000"),
        ("$2T", "$2,001 billion", "$2001000000000"),
        ("$2T", f"$2.{'0' * 27}1T", f"$2000000000000.{'0' * 15}1"),
    ]
    with localcontext(prec=3):
        narrow = [verify_numbers(before, after) for before, after, _ in rows]
    default = [verify_numbers(before, after) for before, after, _ in rows]

    assert (narrow, default) == (
        [NumberDiff(missing=["$2000000000000"], added=[new], checked=1) for _, _, new in rows],
    ) * 2
