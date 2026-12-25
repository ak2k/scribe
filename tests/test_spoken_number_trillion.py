"""A trillion is a scale word in the number check, as a billion is."""

from __future__ import annotations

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
    # Written out, "$2T" and "$2B" both begin "$200T", so each reads as its false start.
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
        # Cleanup may drop a false start, also beside one it changes.
        ("$2T, $200T", "$200T", NumberDiff(checked=1)),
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
