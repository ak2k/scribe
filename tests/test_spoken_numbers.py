from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scribe.cleanup import CleanupRequest, NumberDiff, chunk_turns, clean, verify_numbers
from scribe.schema import Turn
from scribe.spoken_numbers import digitize
from tests.cleanup_fakes import FakeBackend

_README = Path(__file__).resolve().parent.parent / "README.md"

_ONES = [
    "",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _below_hundred(n: int, joiner: str) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (joiner + _ONES[ones] if ones else "")


def _below_thousand(n: int, joiner: str, *, with_and: bool) -> str:
    hundreds, rest = divmod(n, 100)
    words = [f"{_ONES[hundreds]} hundred"] if hundreds else []
    if rest:
        if hundreds and with_and:
            words.append("and")
        words.append(_below_hundred(rest, joiner))
    return " ".join(words)


def _spell(n: int, *, hyphen: bool, with_and: bool) -> str:
    """Spell 1..999,999 in English words, independently of the code under test."""
    joiner = "-" if hyphen else " "
    thousands, rest = divmod(n, 1000)
    words = (
        [f"{_below_thousand(thousands, joiner, with_and=with_and)} thousand"] if thousands else []
    )
    if rest:
        words.append(_below_thousand(rest, joiner, with_and=with_and))
    return " ".join(words)


@given(n=st.integers(min_value=2, max_value=999_999), hyphen=st.booleans(), with_and=st.booleans())
def test_a_spoken_number_matches_its_digits(n: int, *, hyphen: bool, with_and: bool) -> None:
    spoken = _spell(n, hyphen=hyphen, with_and=with_and)

    diff = verify_numbers(f"we counted {spoken} of them", f"we counted {n} of them")

    assert diff == NumberDiff(checked=1), spoken


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("we ordered forty two jars", "we ordered 42 jars"),
        ("we ordered forty-two jars", "we ordered 42 jars"),
        ("seventeen more", "17 more"),
        ("Seventeen more", "seventeen more"),
        ("two hundred and five people", "205 people"),
        ("fifteen hundred people", "1,500 people"),
        ("a hundred people", "100 people"),
        ("a thousand people", "1000 people"),
        ("one hundred people", "100 people"),
        # Speech recognition drops the article: "a hundred plus tests" heard bare.
        ("hundred plus tests", "100-plus tests"),
        ("hundred and five people", "105 people"),
        ("five hundred people", "500 people"),
        ("two million three hundred thousand", "2,300,000"),
        ("a rate of three point five", "a rate of 3.5"),
        ("a rate of one point five", "a rate of 1.5"),
        ("a rate of zero point two five", "a rate of 0.25"),
        ("see you at six PM", "see you at 6 PM"),
        ("the score was zero", "the score was 0"),
        ("meet at six thirty", "meet at 6:30"),
        ("meet at six-thirty", "meet at 6:30"),
        ("meet at six oh five", "meet at 6:05"),
        ("meet at eleven forty five", "meet at 11:45"),
    ],
)
def test_a_spoken_number_and_its_digits_are_the_same_number(before: str, after: str) -> None:
    assert verify_numbers(before, after) == NumberDiff(checked=1)


def test_a_decimal_spoken_with_oh_matches_its_digits() -> None:
    rows = [
        ("a rate of two point oh five", "a rate of 2.05"),
        ("it grew one point oh oh three percent", "it grew 1.003%"),
    ]
    assert [verify_numbers(b, a) for b, a in rows] == [NumberDiff(checked=1)] * len(rows)


def test_a_spoken_number_dropped_in_cleanup_is_missing_in_digit_form() -> None:
    assert verify_numbers("we ordered forty two jars", "we ordered jars") == NumberDiff(
        missing=["42"], checked=1
    )


def test_a_spoken_number_changed_in_cleanup_is_missing_and_added() -> None:
    assert verify_numbers("seventeen more", "70 more") == NumberDiff(
        missing=["17"], added=["70"], checked=1
    )


@pytest.mark.parametrize(
    ("before", "tokens"),
    [
        # A scale word after the minutes makes it a count, not a clock time.
        ("six twenty thousand", ["6", "20000"]),
        ("twelve thousand", ["12000"]),
        # Past twelve there is no hour to read, so it is a year.
        ("thirteen thirty", ["1330"]),
        ("twenty thirty", ["2030"]),
        ("fourteen ninety two", ["1492"]),
        # No year opens with a composite or a tens word past twenty.
        ("forty five fifty", ["45", "50"]),
        ("twenty one twenty two", ["21", "22"]),
        ("thirty forty", ["30", "40"]),
        # Sixty is no minute, and no year opens with an hour.
        ("ten sixty", ["10", "60"]),
        # A word that only opens with a scale or unit is neither.
        ("2 thousandths", ["2"]),
        ("5 percentage points", ["5"]),
        # A scale word after the second half makes it a count, not a year; the
        # first twenty, a leading part of it across a stutter gap, is its false start.
        ("twenty twenty thousand", ["20000"]),
        ("twenty oh", ["20"]),
        # Sixty is no minute.
        ("six sixty", ["6", "60"]),
        ("six hundred thirty", ["630"]),
        # "oh" makes a time only before a digit word one to nine.
        ("six oh", ["6"]),
        ("six oh zero", ["6", "0"]),
        ("five six seven", ["5", "6", "7"]),
        ("five, six", ["5", "6"]),
        ("twenty, five", ["20", "5"]),
        ("two thousand three thousand", ["2000", "3000"]),
        ("two thousand zero", ["2000", "0"]),
        ("a thousand and one nights", ["1001"]),
    ],
)
def test_how_a_run_of_number_words_splits(before: str, tokens: list[str]) -> None:
    assert verify_numbers(before, "") == NumberDiff(missing=tokens, checked=len(tokens))


@pytest.mark.parametrize(
    "text",
    [
        "the one who left",
        "one of them",
        "a lot of them",
        "an hour or so",
        "oh well",
        "the first and second items",
        "the twenty-first century",
        "on the one hundred and first day",
        "hundreds of people",
        "the hundredth time",
    ],
)
def test_words_that_are_rarely_a_count_are_not_checked(text: str) -> None:
    assert verify_numbers(text, text) == NumberDiff(checked=0)


def test_a_lone_one_is_not_checked_even_when_cleanup_drops_it() -> None:
    assert verify_numbers("the one who left", "who left") == NumberDiff(checked=0)


def test_an_article_before_point_is_not_a_decimal() -> None:
    assert verify_numbers(
        "let me make a point one more time", "Let me make a point. One more time."
    ) == NumberDiff(checked=0)


def test_zero_is_checked_on_its_own() -> None:
    assert verify_numbers("zero", "") == NumberDiff(missing=["0"], checked=1)


def test_a_bare_hundred_after_a_quantifier_decimal_or_zero_is_not_a_separate_100() -> None:
    for text in (
        "a couple hundred people",
        "a few hundred people",
        "one point five hundred",
        "zero hundred",
    ):
        assert "100" not in verify_numbers(text, "").missing, text


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("1.5 hundred", "one point five hundred"),
        ("one point five hundred", "1.5 hundred"),
        ("0 hundred", "zero hundred"),
        ("zero hundred", "0 hundred"),
    ],
)
def test_a_written_zero_or_decimal_before_a_bare_hundred_matches_its_spoken_form(
    before: str, after: str
) -> None:
    assert verify_numbers(before, after) == NumberDiff(checked=1)


def test_a_written_whole_number_before_hundred_matches_its_spoken_form() -> None:
    # "2 thousand" already reads as "two thousand"; "2 hundred" must too.
    pairs = [
        ("two hundred people", "2 hundred people"),
        ("five hundred dollars", "5 hundred dollars"),
        ("twelve hundred", "12 hundred"),
    ]

    assert [verify_numbers(before, after) for before, after in pairs] == [NumberDiff(checked=1)] * 3


def test_a_unicode_space_before_hundred_reads_as_a_space() -> None:
    # Every blank digitize reads a bare "hundred" across, not only a no-break space.
    pairs = [
        (spoken, f"{written}{blank}hundred")
        for spoken, written in [("two hundred", "2"), ("one point five hundred", "1.5")]
        for blank in ["\u2009", "\u202f", "\u3000"]
    ]

    assert [verify_numbers(before, after) for before, after in pairs] == [NumberDiff(checked=1)] * 6


def test_a_hundred_hyphenated_to_the_next_word_after_a_quantifier_is_checked() -> None:
    assert verify_numbers(
        "I brought a few hundred-dollar bills", "I brought a few bills"
    ) == NumberDiff(missing=["100"], checked=1)


def test_a_hundred_hyphenated_to_a_zero_before_it_is_checked_as_a_range_end() -> None:
    assert verify_numbers("Use the zero-hundred scale", "Use the zero scale") == NumberDiff(
        missing=["100"], checked=2
    )


@pytest.mark.parametrize("hyphen", ["\u2010", "\u2011"], ids=["hyphen", "no_break_hyphen"])
def test_a_hundred_joined_by_a_unicode_hyphen_to_the_next_word_after_a_quantifier_is_checked(
    hyphen: str,
) -> None:
    assert verify_numbers(
        f"I brought a few hundred{hyphen}dollar bills", "I brought a few bills"
    ) == NumberDiff(missing=["100"], checked=1)


def test_a_repeated_bare_hundred_after_a_quantifier_is_not_a_100() -> None:
    assert verify_numbers(
        "A couple hundred hundred people came.", "A couple hundred people came."
    ) == NumberDiff(checked=0)


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (
            "a few hundred thousand people",
            "a few people",
            NumberDiff(missing=["100000"], checked=1),
        ),
        (
            "a few hundred and fifty thousand",
            "fifty thousand",
            NumberDiff(missing=["150000"], added=["50000"], checked=1),
        ),
        ("1.5 hundred thousand", "1.5", NumberDiff(missing=["100000"], checked=2)),
        ("zero hundred and five", "zero", NumberDiff(missing=["105"], checked=2)),
    ],
)
def test_a_hundred_that_opens_a_longer_number_after_a_quantifier_or_number_is_checked(
    before: str, after: str, expected: NumberDiff
) -> None:
    assert verify_numbers(before, after) == expected


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            "A couple hundred - maybe more - showed up.",
            "A couple hundred \u2014 maybe more \u2014 showed up.",
        ),
        ("a several hundred page report", "a several-hundred-page report"),
    ],
)
def test_a_spaced_dash_or_a_hyphen_from_its_quantifier_keeps_a_bare_hundred_approximate(
    before: str, after: str
) -> None:
    assert verify_numbers(before, after) == NumberDiff(checked=0)


@pytest.mark.parametrize(
    ("before", "after", "checked"),
    [
        ("one point five hundred", "1.5\u00a0hundred", 1),
        ("a couple hundred people", "a couple\u00a0hundred people", 0),
    ],
)
def test_a_no_break_space_before_a_bare_hundred_reads_as_a_space(
    before: str, after: str, checked: int
) -> None:
    assert verify_numbers(before, after) == NumberDiff(checked=checked)


def test_a_digit_time_is_still_one_time() -> None:
    assert verify_numbers("at 6:30", "at 6:30") == NumberDiff(checked=1)


def test_a_spoken_time_rewritten_in_digits_is_the_same_time() -> None:
    assert verify_numbers("at six thirty", "at 6:30") == NumberDiff(checked=1)


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("like six, six, six, six PM", "6 PM", NumberDiff(checked=1)),
        ("42 42", "42", NumberDiff(checked=1)),
        ("42, 43", "42", NumberDiff(missing=["43"], checked=2)),
        # A word between two equal values makes them two values.
        ("10 and 10", "10", NumberDiff(reduced=["10"], checked=2)),
        ("6. 6", "6", NumberDiff(reduced=["6"], checked=2)),
        # Turns are joined by a blank line; a repeat across one is not a stutter.
        (
            "it came to six\n\nsix people came",
            "it came to six\n\npeople came",
            NumberDiff(reduced=["6"], checked=2),
        ),
    ],
)
def test_a_stuttered_repeat_is_one_number(before: str, after: str, expected: NumberDiff) -> None:
    assert verify_numbers(before, after) == expected


def test_a_number_changed_to_the_value_beside_it_is_reported() -> None:
    said = "The rates were 0.5%, 1.5%, 1.5%, and 2%."
    spelled = "The rates were 0.5%, 1.5%, one and a half percent, and 2%."
    changed = "The rates were 0.5%, 0.5%, 1.5%, and 2%."
    rows: dict[tuple[str, str], tuple[list[str], list[str], list[str]]] = {
        (said, changed): ([], ["1.5%"], ["0.5%"]),
        (spelled, changed): ([], ["1.5%"], ["0.5%"]),
        (said, "The rates were 0.5%, 1.5%, 2%, and 2%."): ([], ["1.5%"], ["2%"]),
        # Each copy over what was said is listed.
        (said, "The rates were 0.5%, 0.5%, 0.5%, and 2%."): (["1.5%"], [], ["0.5%", "0.5%"]),
        # A stutter removed elsewhere leaves fewer numbers, and the new copy is still added.
        (f"six, six. {said}", f"six. {changed}"): ([], [], ["0.5%"]),
        # A stutter that cleanup removes is still no difference.
        ("six, six, six", "six"): ([], [], []),
        (said, "The rates were 0.5%, 1.5%, and 2%."): ([], [], []),
    }
    diffs = {row: verify_numbers(*row) for row in rows}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == rows


def test_readme_says_a_number_changed_beside_a_repeat_is_listed() -> None:
    text = " ".join(_README.read_text(encoding="utf-8").split())

    assert (
        "A number that the cleaned text has more often than the input, each repeat counted, "
        "is listed as added. Where both texts have equally many numbers, no stutter is taken "
        "as removed, and a number that the cleaned text has less often is listed too."
    ) in text


def test_an_amount_with_no_zero_changed_beside_itself_still_drifts() -> None:
    rows: dict[tuple[str, str], tuple[list[str], list[str], list[str]]] = {
        ("They were $.50, $.50 and $1.", "They were $.50, 50 and $1."): ([], ["$0.5"], ["50"]),
        ("They were $.50, $.50 and 50.", "They were $.50, 50 and 50."): ([], ["$0.5"], ["50"]),
        ("It was fifty cents, $.50.", "It was 50, fifty cents."): (["$0.5"], [], ["50"]),
    }
    diffs = {row: verify_numbers(*row) for row in rows}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == rows
    assert all(diff.drifted for diff in diffs.values())


def test_readme_says_a_false_start_is_not_listed_as_lost() -> None:
    text = " ".join(_README.read_text(encoding="utf-8").split())

    assert (
        'listed too. The exception is a false start of the number said next, as the "86" in '
        '"86, 86,400": it is no number of its own, so it is not listed when it is gone.'
    ) in text
    diff = verify_numbers("We had 86, 86,400.", "We had 86,400, 86,400.")
    assert (diff.missing, diff.reduced, diff.added) == ([], [], ["86400"])


def test_cents_written_as_an_amount_beside_a_repeat_are_no_change() -> None:
    rows: dict[tuple[str, str], tuple[list[str], list[str], list[str]]] = {
        ("It was 50, fifty cents, $.50.", "It was 50, $.50, $.50."): ([], [], []),
        ("It was 50, $0.50, $0.50.", "It was 50, fifty cents, $0.50."): ([], [], []),
        ("It was 50, fifty pence, £.50.", "It was 50, £.50, £.50."): ([], [], []),
        ("Its 50, fifty-cent, $.50 and 7, no, 7.", "Its 50, $.50, $.50 and 7."): ([], ["7"], []),
        # A 50 of something else is no number of cents, so a change of one is listed.
        ("50, 50, 50, $0.50, $0.50", "50, 50, fifty cents, fifty cents, $0.50"): (
            [],
            ["$0.5"],
            ["50"],
        ),
        ("It was $0.50, $0.50, $.50.", "It was $0.50, 50, fifty cents."): ([], ["$0.5"], ["50"]),
        ("It was 50, 50, fifty cents, $.50.", "It was 50, $.50, $.50, $.50."): (
            [],
            ["50"],
            ["$0.5"],
        ),
        ("It was 50, 50, $.50.", "It was 50, $.50, $.50."): ([], ["50"], ["$0.5"]),
        ("150, 150 cents, $0.15", "150, $0.15, $0.15"): ([], ["150"], ["$0.15"]),
        # Read as bare numbers, these only merge a restated 50.
        ("fifty cents, fifty cents and $0.50", "$0.50, $.50"): ([], ["50"], []),
    }
    diffs = {row: verify_numbers(*row) for row in rows}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == rows
    assert (
        'These two rules do not count "fifty cents" written as "$0.50", or the reverse, '
        "as a change."
    ) in " ".join(_README.read_text(encoding="utf-8").split())


def test_a_number_after_an_ellipsis_is_no_number_of_cents() -> None:
    changed = verify_numbers("We had 50, then...50, $0.50.", "We had 50, then $0.50, $0.50.")
    assert (changed.missing, changed.reduced, changed.added) == ([], ["50"], ["$0.5"])
    # The 50 of a "$ .50" is one, so it does not hide the $0.50 changed to 50.
    changed = verify_numbers("It was $0.50, $0.50, $ .50.", "It was $0.50, 50, fifty cents.")
    assert (changed.missing, changed.reduced, changed.added) == ([], ["$0.5"], ["50"])


def test_a_stutter_removed_beside_cents_written_as_an_amount_is_no_change() -> None:
    said = "We had 50, 50 people. It was 50, fifty cents, $.50."
    assert not verify_numbers(said, "We had 50 people. It was 50, $.50, $.50.").drifted
    assert not verify_numbers(said, "We had 50 people. It was 50, fifty cents, $0.50.").drifted
    # With no stutter removed, a 50 written as an amount is still a change.
    changed = verify_numbers(said, "We had 50, $.50 people. It was 50, $.50, $.50.")
    assert (changed.missing, changed.reduced, changed.added) == ([], ["50"], ["$0.5"])


def test_pence_written_as_an_amount_in_another_currency_are_a_change() -> None:
    rows: dict[tuple[str, str], tuple[list[str], list[str], list[str]]] = {
        ("It was 50, 50 pence, $0.50.", "It was 50, $0.50, $0.50."): ([], ["50"], ["$0.5"]),
        ("It was 50, 50 cents, £0.50.", "It was 50, £0.50, £0.50."): ([], ["50"], ["£0.5"]),
        ("It was £.50, 50.", "It was $0.50, 50."): (["£0.5"], [], ["$0.5"]),
        # The pence are the second £0.50, so the second $0.50 is the one added.
        (
            "It was 50, fifty pence, £0.50 and $0.50.",
            "It was 50, £0.50, £0.50 and $0.50, $0.50.",
        ): ([], [], ["$0.5"]),
        # Cents are of a dollar or of a euro.
        (
            "It was 50, fifty cents, €0.50, then 50, fifty cents, $0.50.",
            "It was 50, €0.50, €0.50, then 50, $0.50, $0.50.",
        ): ([], [], []),
        ("It was 5, five cents, $0.05.", "It was 5, $0.05, $0.05."): ([], [], []),
        # Each is the same amount in its own currency.
        (
            "It was 50, fifty pence, £0.50, $0.50, $0.50.",
            "It was 50, fifty cents, £0.50, £0.50, $0.50.",
        ): ([], [], []),
    }
    diffs = {row: verify_numbers(*row) for row in rows}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == rows


def test_an_amount_with_one_decimal_digit_is_no_number_of_cents() -> None:
    rows: dict[tuple[str, str], tuple[list[str], list[str], list[str]]] = {
        ("They were $0.05, $.5, 5 cents.", "They were $0.05, $0.05, 5 cents."): (
            ["$0.5"],
            [],
            ["$0.05"],
        ),
        ("They were $0.50, $ .5.", "They were $ .5, 5."): ([], ["$0.5"], ["5"]),
        ("They were $.5 and $.05.", "They were $0.50 and $0.05."): ([], [], []),
    }
    diffs = {row: verify_numbers(*row) for row in rows}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == rows


def test_a_dropped_false_start_is_not_lost_beside_an_equal_number() -> None:
    rows: dict[tuple[str, str], tuple[list[str], list[str], list[str]]] = {
        ("We had 86. Then 86, 86,400.", "We had 86. Then 86,400, 86,400."): ([], [], ["86400"]),
        # A false start can be said twice running.
        ("We had 86. Then 86, 86, 86,400.", "We had 86. Then 86,400, 86,400, 86,400."): (
            [],
            [],
            ["86400", "86400"],
        ),
        # The size in a measure repeats a number and starts none.
        ("The 10 10-year loans had 6%, 7%, 7%.", "The 10 10-year loans had 6%, 6%, 7%."): (
            [],
            ["7%"],
            ["6%"],
        ),
        # The 86 changed to 87 is no false start.
        ("We had 86, 86. Then 86, 86,400.", "We had 86, 87. Then 86, 86,400."): (
            [],
            ["86"],
            ["87"],
        ),
        ("We had 86, 86. Then 86, 86,400.", "We had 86, 87. Then 86,400, 86,400."): (
            [],
            ["86"],
            ["87", "86400"],
        ),
    }
    diffs = {row: verify_numbers(*row) for row in rows}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == rows


def test_an_amount_with_one_decimal_digit_does_not_hide_a_changed_currency() -> None:
    said = "It was fifty pence. Then it was $0.5."
    diff = verify_numbers(said, "It was €.50. Then it was $.5.")
    assert (diff.missing, diff.reduced, diff.added) == (["50"], [], ["€0.5"])


def test_a_number_added_beside_cents_and_pence_written_as_amounts_still_drifts() -> None:
    said = "It was 50, fifty cents, $0.50, then 50, fifty pence, £0.50."
    assert not verify_numbers(said, "It was 50, $0.50, $0.50, then 50, £0.50, £0.50.").drifted
    assert verify_numbers(said, "It was 50, $0.50, $0.50, then 50, 50, £0.50, £0.50.").drifted


def test_opposite_rewritings_of_cents_in_two_turns_are_no_change() -> None:
    said = "It was 50, fifty cents, $0.50.\n\nIt was 50, €0.50, €0.50."
    kept = "It was 50, $0.50, $0.50.\n\nIt was 50, fifty cents, €0.50."
    assert not verify_numbers(said, kept).drifted
    assert not verify_numbers(f"We sold six, six. {said}", f"We sold six. {kept}").drifted
    # So is a rewriting beside cents that both texts have.
    cents = "It was 50, fifty cents, $0.50. It was fifty cents."
    assert not verify_numbers(cents, cents.replace("50, fifty cents", "50, $0.50")).drifted
    # So is one after a turn that is gone, with a new paragraph.
    said_later, kept_first = (
        "Um.\n\nIt was 50, fifty cents, $0.50. Yes.",
        "It was 50, $0.50, $0.50.",
    )
    assert not verify_numbers(said_later, f"{kept_first}\n\nYes.").drifted
    # A second dollar amount said as euros is a change.
    diff = verify_numbers(said, kept.replace("cents, €0.50", "cents, $0.50"))
    assert (diff.missing, diff.reduced, diff.added) == (["€0.5"], [], ["$0.5"])


def test_a_currency_changed_beside_cents_written_as_an_amount_is_reported() -> None:
    rows: dict[tuple[str, str], tuple[list[str], list[str], list[str]]] = {
        (
            "I paid ten cents.\n\nThe rates were $.50, $.50, £.50.",
            "I paid $.10.\n\nThe rates were $.50, £.50, £.50.",
        ): ([], ["$0.5"], ["£0.5"]),
        ("It was fifty pence.", "It was $.50."): (["50"], [], ["$0.5"]),
        # Also beside a restated number that cleanup merged.
        (
            "I paid ten cents for 7, no, 7. The rates were $.50, $.50, £.50.",
            "I paid $.10 for 7. The rates were $.50, £.50, £.50 and £.50.",
        ): ([], ["7", "$0.5"], ["50", "£0.5"]),
        # Cents that both texts have do not hide it.
        (
            "It was fifty cents, $0.50, $0.50, €0.50.",
            "It was fifty cents, $0.50, €0.50, €0.50.",
        ): ([], ["$0.5"], ["€0.5"]),
        # Nor in a paragraph of their own.
        (
            "It was $0.50, $0.50, €0.50, fifty cents.",
            "It was $0.50, €0.50, €0.50.\n\nFifty cents.",
        ): ([], ["$0.5"], ["€0.5"]),
        # Nor does an hour, which is no form of an amount.
        ("It was 10, £0.10, £0.10, £0.10.", "It was 10, ten pence, £0.10 and 10 a.m."): (
            [],
            ["£0.1"],
            ["10"],
        ),
        # The pound amount is only written in words.
        (
            "It was fifty cents, $0.50, $0.50 and 50, £0.50, £0.50.",
            "It was fifty cents, $0.50, 7 and 50, fifty pence, £0.50.",
        ): ([], ["$0.5"], ["7"]),
        # A number that is listed as a bare one is not listed again as an amount.
        ("It was ten cents and twenty cents.", "It was $.10, $.20, $.50, $.25 and 7."): (
            [],
            [],
            ["50", "25", "7"],
        ),
    }
    diffs = {row: verify_numbers(*row) for row in rows}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == rows


def test_negative_cents_written_as_an_amount_beside_a_repeat_are_no_change() -> None:
    said = "We sold six, six. It was -50, negative fifty cents, -$0.50."
    assert not verify_numbers(said, "We sold six. It was -50, -$0.50, -$0.50.").drifted
    # An amount that lost its sign is a change.
    diff = verify_numbers(said, "We sold six. It was -50, $0.50, -$0.50.")
    assert (diff.missing, diff.reduced, diff.added) == ([], [], ["$0.5"])


@pytest.mark.parametrize("gap", [", uh, ", " um, uh ", " c- ", "-", ", you know, "])
def test_what_cleanup_drops_before_cents_does_not_make_them_a_change(gap: str) -> None:
    said = f"We sold six, six. It was 50, fifty{gap}cents, $0.50."
    assert not verify_numbers(said, "We sold six. It was 50, $0.50, $0.50.").drifted
    # The cents of another turn are none of this number.
    said = said.replace(gap, f"{gap.rstrip()}\n\n")
    assert verify_numbers(said, "We sold six. It was 50, $0.50.\n\ncents, $0.50.").drifted


def test_one_cent_written_as_an_amount_beside_a_repeat_is_no_change() -> None:
    rows: dict[tuple[str, str], tuple[list[str], list[str], list[str]]] = {
        ("Six, six. It was one cent, $0.01.", "Six. It was $0.01, $0.01."): ([], [], []),
        ("Six, six. It was a cent, $0.01.", "Six. It was $0.01, $0.01."): ([], [], []),
        ("Six, six. It was 1, 1 cent.", "Six. It was 1, one cent."): ([], [], []),
        ("It was -1, negative one cent.", "It was -1, -1 cent."): ([], [], []),
        # With no stutter removed, a rate changed to the one beside it is lost too.
        (
            "It was one cent, $0.01. The rates were 5%, 6%, 6%.",
            "It was $0.01, $0.01. The rates were 5%, 5%, 6%.",
        ): ([], ["6%"], ["5%"]),
        # One cent stands for one amount.
        ("It was one cent, $0.01.", "It was $0.01, $0.01, $0.01."): ([], [], ["$0.01"]),
    }
    diffs = {row: verify_numbers(*row) for row in rows}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == rows


def test_amounts_in_words_that_share_a_form_hide_no_changed_rate() -> None:
    said = "It was 100 and 1%, 1%. It was a dollar, 100, $1, 100 cents."
    kept = "It was 100 and 1%, 1%. It was a dollar, 100, $1, $1."
    assert not verify_numbers(said, kept).drifted
    diff = verify_numbers(said, kept.replace("1%, 1%", "100, 1%"))
    assert (diff.missing, diff.reduced, diff.added) == ([], ["1%"], ["$1"])


@pytest.mark.parametrize(
    ("number", "words", "digits", "other"),
    [
        ("5", "five euros", "€5", "£5"),
        ("5", "five pounds", "£5", "€5"),
        ("150", "150 cents", "$1.50", "$0.15"),
        ("150", "150 pence", "£1.50", "$1.50"),
        ("2.5", "2.5 cents", "$0.025", "$0.25"),
        ("10", "ten o'clock", "10:00", "$10"),
        ("10", "10 a.m.", "10:00", "10%"),
        ("2", "a dollar", "$1", "$2"),
    ],
)
def test_a_unit_in_words_written_in_digits_beside_a_repeat_is_no_change(
    number: str, words: str, digits: str, other: str
) -> None:
    said = f"It was {number}, {words}, {digits} and {other}."
    assert not verify_numbers(said, f"It was {number}, {digits}, {digits} and {other}.").drifted
    assert verify_numbers(said, f"It was {number}, {digits} and {other}, {other}.").drifted
    assert (
        'The same goes for "five euros" and "€5", and for "ten o\'clock" and "10:00".'
    ) in " ".join(_README.read_text(encoding="utf-8").split())


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("two million", "2 million"),
        ("two million dollars", "$2 million"),
        ("one point five million", "1.5 million"),
        ("one point five million", "1,500,000"),
        ("a million", "1 million"),
        ("three hundred million", "300 million"),
        ("fifty thousand", "50K"),
        ("fifty thousand", "50k"),
        ("fifty thousand", "50,000"),
        ("we raised 2 million", "we raised two million"),
        ("twenty twenty-six", "2026"),
        ("nineteen eighty-four", "1984"),
        ("twenty oh five", "2005"),
        ("ten percent", "10%"),
        ("ten percent", "10 percent"),
        ("ten per cent", "10%"),
        ("1.2345 thousand", "1,234.5"),
        # A unit that opens with a suffix letter is not a scale.
        ("a 5km run", "a 5 km run"),
        ("five dollars", "$5"),
        ("twenty bucks", "$20"),
        ("five dollars", "$5.00"),
        ("5%", "5.0%"),
        ("€5.00", "€5"),
        ("£5.00", "£5"),
        ("two million dollars", "$2M"),
        ("three billion", "3B"),
        ("one point five billion", "1.5bn"),
        ("2 Million", "2,000,000"),
        ("5 Dollars", "$5"),
        ("a two dollar fee", "a $2 fee"),
    ],
)
def test_a_faithful_rewrite_of_a_number_is_no_difference(before: str, after: str) -> None:
    assert verify_numbers(before, after) == NumberDiff(checked=1)


@pytest.mark.parametrize(
    ("before", "after", "missing", "added"),
    [
        ("two million", "3 million", "2000000", "3000000"),
        ("two million dollars", "$3 million", "$2000000", "$3000000"),
        ("one point five million", "2.5 million", "1500000", "2500000"),
        ("a million", "2 million", "1000000", "2000000"),
        ("fifty thousand", "60K", "50000", "60000"),
        ("twenty twenty-six", "2025", "2026", "2025"),
        ("nineteen eighty-four", "1985", "1984", "1985"),
        ("twenty oh five", "2006", "2005", "2006"),
        ("ten percent", "20%", "10%", "20%"),
        ("five dollars", "$6", "$5", "$6"),
        ("twenty bucks", "$30", "$20", "$30"),
        ("$5", "$5.50", "$5", "$5.5"),
        ("$5.05", "$5.5", "$5.05", "$5.5"),
    ],
)
def test_a_changed_value_is_reported_whatever_its_form(
    before: str, after: str, missing: str, added: str
) -> None:
    assert verify_numbers(before, after) == NumberDiff(missing=[missing], added=[added], checked=1)


def test_half_a_million_is_checked_as_half_of_it() -> None:
    cases: list[tuple[str, str, list[str], list[str]]] = [
        ("half a million users", "1 million users", ["500000"], ["1000000"]),
        ("half a billion dollars", "$1 billion", ["$500000000"], ["$1000000000"]),
        ("half a million users", "500,000 users", [], []),
        ("half a million users", "0.5 million users", [], []),
        ("half a million users", "half a million users", [], []),
    ]
    for before, after, missing, added in cases:
        diff = verify_numbers(before, after)

        assert (diff.missing, diff.added) == (missing, added), (before, after)

    doc = " ".join((digitize.__doc__ or "").split())
    sentence = (
        '"half a" or "half an" before a scale word is half of that scale '
        '("half a million" becomes "500000").'
    )
    assert sentence in doc


def test_half_a_percent_is_checked_as_half_of_one() -> None:
    cases: list[tuple[str, str, list[str], list[str]]] = [
        ("up half a percent", "up 0.5%", [], []),
        ("up half a per cent", "up 0.5%", [], []),
        ("up half a percent", "up .5 percent", [], []),
        ("up half a percent", "up half a percent", [], []),
        ("up half a percent", "up 5%", ["0.5%"], ["5%"]),
        ("up half a percent", "up", ["0.5%"], []),
        # The same amount in other words is still the same amount.
        ("up a half percent", "up 0.5%", [], []),
        ("up half a percent", "up half percent", [], []),
        ("up half a percent", "up half of a percent", [], []),
        # A count and a half, and a longer word, stay as they are.
        ("up one and a half percent", "up 1.5%", [], []),
        ("up one and half percent", "up one and half percent", [], []),
        ("half a percentage point", "half a percentage point", [], []),
    ]
    found = [
        (before, after, diff.missing, diff.added)
        for before, after, _, _ in cases
        for diff in [verify_numbers(before, after)]
    ]
    assert found == cases


def test_the_half_percent_rule_has_its_limits_and_is_written_down() -> None:
    # A bare "half" after "and" is left to its count, also where "and" opens the text.
    assert digitize("up one and half percent") == "up one and half percent"
    assert digitize("and half percent") == "and half percent"
    # "of" is read only before an article, and an article ends the tie to "and".
    assert digitize("up half of percent") == "up half of percent"
    assert digitize("up one percent and half a percent") == "up 1 percent and 0.5 percent"

    doc = " ".join((digitize.__doc__ or "").split())
    sentence = (
        '"half a percent", "half of a percent" and "half percent", with "percent" or '
        '"per cent", are 0.5 ("half a percent" becomes "0.5 percent"), but with no '
        'article after it a "half" that follows "and" or "and a" is left to its count.'
    )
    assert sentence in doc
    readme = Path(__file__).resolve().parent.parent / "README.md"
    assert (
        'The number check reads "half a percent", "half of a percent" and "half percent" '
        '("per cent" too) as 0.5 percent, so "0.5%" written for one is no difference.'
    ) in " ".join(readme.read_text(encoding="utf-8").split())


def test_a_half_percent_after_and_with_no_count_reads_the_same_in_every_form() -> None:
    forms = ("half percent", "a half percent", "half a percent", "half of a percent", "0.5%")
    leads = [
        ("one percent and", "1% and"),
        ("one percent and", "one percent, and"),
        ("inflation and", "inflation, and"),
        ("a fee of five dollars and", "a fee of $5 and"),
        ("two percent in twenty twenty five and", "2% in 2025 and"),
        ("two percent on May fifth and", "2% on May 5 and"),
    ]
    found = [
        (f"{before} {said}", f"{after} {cleaned}", diff.missing, diff.added)
        for spoken, written in leads
        for before, after in ((spoken, spoken), (spoken, written), (written, spoken))
        for said in forms
        for cleaned in forms
        for diff in [verify_numbers(f"{before} {said}", f"{after} {cleaned}")]
        if diff.missing or diff.added
    ]
    assert found == []
    # A count right before "and" keeps its half, spoken or written.
    for count in ("one", "two", "2", "twenty five", "25", "a couple"):
        assert "0.5" not in digitize(f"up {count} and half percent"), count
        assert "0.5" not in digitize(f"up {count} and a half percent"), count


def test_an_article_before_half_percent_is_part_of_the_amount() -> None:
    cases: list[tuple[str, str, list[str], list[str]]] = [
        ("minus half a percent", "minus a half percent", [], []),
        ("minus a half percent", "-0.5%", [], []),
        ("negative a half per cent", "-0.5%", [], []),
        ("minus a half percent", "0.5%", ["-0.5%"], ["0.5%"]),
        # A repeat of the amount is one value, whatever the form.
        ("up half a percent, half a percent", "up half a percent, a half percent", [], []),
        ("up one and a half percent", "up 1.5%", [], []),
    ]
    found = [
        (before, after, diff.missing, diff.added)
        for before, after, _, _ in cases
        for diff in [verify_numbers(before, after)]
    ]
    assert found == cases


def test_the_readme_says_which_half_percent_is_left_to_its_number() -> None:
    diff = verify_numbers("up one and half percent", "up one and 0.5%")
    assert (diff.missing, diff.added) == ([], ["0.5%"])
    readme = Path(__file__).resolve().parent.parent / "README.md"
    assert (
        'so "0.5%" written for one is no difference. A "half percent" after a number and "and", '
        'as in "one and half percent", belongs to that number and is not read.'
    ) in " ".join(readme.read_text(encoding="utf-8").split())


def test_half_a_percentage_point_is_not_read_as_half_a_percent() -> None:
    for text in ("up half a percentage point", "up half percentage points"):
        assert digitize(text) == text


def test_which_half_percent_is_left_to_a_count() -> None:
    cases = {
        # An opening mark or blank does not hide that the count may be cut off.
        "\n... and half percent": "\n... and half percent",
        # A decimal, a price or a number from 1,000 up has no half after it.
        "up one point five and half percent": "up 1.5 and 0.5 percent",
        "up 1.5 and half percent": "up 1.5 and 0.5 percent",
        "a fee of $ 5 and half percent": "a fee of $ 5 and 0.5 percent",
        "1,000 and half percent": "1,000 and 0.5 percent",
        # An article after "half" makes it 0.5 also beside a count.
        "two and half a percent": "2 and 0.5 percent",
        "two and a half a percent": "2 and a 0.5 percent",
        "2 and a half of a percent": "2 and a 0.5 percent",
    }
    assert {text: digitize(text) for text in cases} == cases


def test_a_half_percent_stays_with_its_count_across_a_comma() -> None:
    cases: list[tuple[str, str, list[str], list[str]]] = [
        ("up one, and a half percent", "up 0.5%", [], ["0.5%"]),
        ("up a dozen and a half percent", "up 0.5%", [], ["0.5%"]),
        ("up two, and half percent", "up two and half percent", [], []),
        ("up 2 and half percent", "up 2, and half percent", [], []),
        ("up a couple, and half percent", "up a couple and half percent", [], []),
        # A day, a year or a percentage before the comma is no count.
        ("on May five, and half percent", "on May 5, and half a percent", [], []),
        ("in twenty twenty five, and half percent", "in 2025, and half a percent", [], []),
        ("up one percent, and half percent", "up 1%, and half a percent", [], []),
    ]
    found = [
        (before, after, diff.missing, diff.added)
        for before, after, _, _ in cases
        for diff in [verify_numbers(before, after)]
    ]
    assert found == cases
    # Only the half of a percent reaches over the comma.
    assert digitize("two, and a half hundred") == "2, and a half 100"


def test_a_long_turn_cut_before_and_half_percent_reads_as_it_did_whole() -> None:
    found: list[tuple[str, list[str], list[str]]] = []
    for said in (
        "The rate rose by one and half percent",
        "The rate rose by, say, two and half percent",
        "The rate rose by about 2 and half percent",
        "The rate rose a couple and half percent",
        "The rate rose by one, and half percent",
        "The rate rose by one, and a half percent",
        "The rate rose by two - and half percent",
        "The bill of May 5 and half percent",
        "He has thoughts on inflation and half percent",
    ):
        for size in range(3, len(said.split())):
            turn = Turn(speaker="A", start=0, end=1, text=said)
            result = clean(CleanupRequest(turns=[turn]), FakeBackend(), max_words=size)
            assert result.chunks > 1
            diff = verify_numbers(said, "\n\n".join(text for _, text in result.kept))
            if diff.drifted:
                found.append((said, diff.missing, diff.added))
    assert found == []


def test_a_break_before_and_half_percent_is_read_with_the_count_before_it() -> None:
    cases: list[tuple[str, str, list[str], list[str]]] = [
        ("up two\n\nand half percent", "up two and half percent", [], []),
        ("up 2\nand half percent", "up two and half percent", [], []),
        # With no count before the break the half is an amount.
        ("on inflation\n\nand half percent", "On inflation.\n\nAnd 0.5%.", [], []),
        ("up 2%\n\nand half percent", "Up 2%.\n\nAnd 0.5%.", [], []),
        ("up one percent\n\nand half percent", "Up 1%.\n\nAnd 0.5%.", [], []),
        ("We hired two\n\nand a half percent", "We hired two.\n\nAnd a 0.5%", [], []),
    ]
    found = [
        (before, after, diff.missing, diff.added)
        for before, after, _, _ in cases
        for diff in [verify_numbers(before, after)]
    ]
    assert found == cases


def test_a_turn_that_opens_with_and_half_percent_can_get_a_period_or_a_capital() -> None:
    said = "We hired two\n\nand half percent"
    two = "up two\n\nand half percent, down three\n\nand half percent"
    cases: list[tuple[str, str, list[str], list[str]]] = [
        (said, "We hired two.\n\nAnd half percent.", [], []),
        (said, "We hired 2.\n\nand half percent", [], []),
        ("up two\n\nand half percent", "up two\n\nAnd half percent", [], []),
        (
            "We saw a few\n\nand a half percent",
            "We saw a few.\n\nAnd a half percent.",
            [],
            [],
        ),
        # Of two places, one that is an amount already is passed over.
        (
            f"on inflation\n\nand half percent, {said}",
            "On inflation\n\nand half percent, we hired two.\n\nAnd half percent.",
            [],
            [],
        ),
        (two, "Up two.\n\nAnd half percent, down three\n\nand half percent", [], []),
        # A half written in digits, or one that was not said, is still added.
        (two, "Up two\n\nand half percent, down three.\n\nAnd 0.5%.", [], ["0.5%"]),
        (said, f"{said}.\n\nAnd half percent.", [], ["0.5%"]),
        ("We hired two", "We hired two.\n\nAnd half percent.", [], ["0.5%"]),
        (said, "We hired two and half percent.\n\nAnd half percent.", [], ["0.5%"]),
        # "and half of them" is no half percent left to a count.
        (
            f"{said}. Half of them stayed",
            "We hired two.\n\nAnd half percent. And half of them stayed.",
            [],
            [],
        ),
        # A dropped "half a percent" is still missing.
        (f"{said}. Down half a percent.", f"{said}. Down.", ["0.5%"], []),
    ]
    found = [
        (before, after, diff.missing, diff.added)
        for before, after, _, _ in cases
        for diff in [verify_numbers(before, after)]
    ]
    assert found == cases


def test_an_unsaid_half_percent_is_added_however_cleanup_spells_the_counted_one() -> None:
    said = "We hired two\n\nand half percent"
    spellings = (
        "and half",
        "and half\npercent",
        "and half \u2014 percent",
        "and half of percent",
        "and \u00bd percent",
    )
    cases = [(said, f"We hired two {half}.\n\nAnd half percent.") for half in spellings]
    # A dropped "half of them" is not the counted half.
    cases.append(
        (f"{said}. Half of them stayed", "We hired two and half percent.\n\nAnd half percent.")
    )
    found = [(before, after, verify_numbers(before, after).added) for before, after in cases]
    assert found == [(before, after, ["0.5%"]) for before, after in cases]


def test_an_unsaid_half_percent_is_added_whatever_else_cleanup_does_to_a_half() -> None:
    said = "We hired two\n\nand half percent"
    cases: list[tuple[str, str, list[str]]] = [
        (
            f"{said} for renewals\n\nHalf half of us agreed",
            "We hired two and \u00bd percent for renewals.\n\nAnd half percent. Half of us agreed.",
            ["0.5%"],
        ),
        (
            f"{said} for renewals\n\nWe are half way",
            "We hired two and \u00bd percent for renewals.\n\nAnd half percent. We are halfway.",
            ["0.5%"],
        ),
        (f"{said}. Half of them stayed", "We hired two and half.\n\nAnd half percent.", ["0.5%"]),
        # The same count stands before the unsaid half, but in another place.
        (
            f"{said}. We lost two, half of them new",
            "We hired two and \u00bd percent. We lost two.\n\nAnd half percent.",
            ["0.5%"],
        ),
        # An unsaid half does not make up for another one that is no longer read as 0.5.
        (
            f"{said}, then on inflation\n\nand half percent",
            "We hired two.\n\nAnd half percent, then on inflation and half\npercent."
            "\n\nAnd half percent.",
            ["0.5%"],
        ),
        (said, "We hired two.\n\nAnd half percent. We left.\n\nAnd half percent.", ["0.5%"]),
        # Without its count the half is another amount.
        (said, "We hired.\n\nAnd half percent.", ["0.5%"]),
        # A half that was only parted stays silent, whatever is added or dropped elsewhere.
        (f"{said} at halftime", "We hired two.\n\nAnd half percent at half-time.", []),
        ("few\n\nand a half percent", "Few.\n\nAnd a half percent.", []),
        (f"{said}. " * 40, "We hired two.\n\nAnd half percent. " * 40, []),
        ("We hired two, uh, two\n\nand half percent", "We hired two.\n\nAnd half percent.", []),
    ]
    found = [(before, after, verify_numbers(before, after).added) for before, after, _ in cases]
    assert found == cases


def test_a_half_in_digits_is_added_beside_a_half_percent_that_cleanup_moves_to_a_new_line() -> None:
    said = "We quoted two\n\nand half percent for renewals"
    digits = "We quoted two.\n\nAnd 0.5% for renewals"
    cases = [
        (
            f"{said}\n\nAnd half a percent for new accounts",
            f"{digits}.\n\nAnd a half percent for new accounts.",
        ),
        (
            f"{said}\n\nOne for loans and half percent for new accounts",
            f"{digits}.\n\nOne for loans\n\nand half percent for new accounts.",
        ),
    ]
    found = [(before, after, verify_numbers(before, after).added) for before, after in cases]
    assert found == [(before, after, ["0.5%"]) for before, after in cases]


def test_an_unsaid_half_percent_is_added_near_the_counted_one() -> None:
    said = "We quoted two\n\nand half percent for renewals"
    cases = [
        (said, f"We quoted two.\n\nAnd half percent for a few{rest} for renewals")
        for rest in ("\n\nand half percent", " and half percent", "\n\nand half", " \u00bd percent")
    ]
    cases += [
        (
            f"{said}, a few, half of them new",
            "We quoted two.\n\nAnd half percent for renewals, a few\n\nand half percent of new.",
        ),
        # A half after a period in the same line is an amount of its own.
        (f"{said}, a few\n\nand half percent", f"{said}, a few. Half a percent."),
        # The same count stands before the unsaid half, but cleanup added it too.
        ("We hired a few\n\nand half percent", "We hired a few, a few.\n\nAnd half percent."),
    ]
    found = [(before, after, verify_numbers(before, after).added) for before, after in cases]
    assert found == [(before, after, ["0.5%"]) for before, after in cases]


def test_an_unsaid_half_percent_is_added_where_another_is_no_longer_an_amount() -> None:
    said = "We quoted two\n\nand half percent for renewals\n\nand half percent for new accounts"
    parted = "We quoted two.\n\nAnd half percent for renewals"
    more = "Rates fell on loans. "
    cases = [
        (said, f"{parted}.\n\nAnd {lost} for new accounts.\n\nAnd {unsaid} for deposits.")
        for lost in ("\u00bd percent", "half")
        for unsaid in ("0.5%", "half percent", "half a percent")
    ]
    cases += [
        (said, f"{parted} and \u00bd percent for new accounts, half a percent for deposits."),
        # A half that cleanup drops is not the one that it adds past the next words.
        *(
            (
                f"{said}. Loans fell half a percent {rest}",
                f"{parted} and half percent for new accounts. Loans fell {rest}."
                "\n\nAnd half percent for deposits.",
            )
            for rest in ("overall", "for renewals")
        ),
        (
            f"{said}. {more * 20}Rates fell half a percent on loans. {more * 20}",
            f"{parted} and half percent for new accounts. {more * 21}And half percent. {more * 19}",
        ),
        # The unsaid half stands where "half of them" or a respelled counted half was.
        (
            f"{said}. We lost ten, half of them old",
            f"{parted} and \u00bd percent for new accounts. We lost ten.\n\nAnd half percent.",
        ),
        (
            f"{said}. We lost ten\n\nand half percent, half of them old",
            f"{parted} and \u00bd percent for new accounts. We lost ten and half."
            "\n\nAnd half percent.",
        ),
    ]
    found = [(before, after, verify_numbers(before, after).added) for before, after in cases]
    assert found == [(before, after, ["0.5%"]) for before, after in cases]


def test_a_half_percent_that_cleanup_parts_is_not_added_beside_one_that_it_keeps() -> None:
    said = "We quoted two\n\nand half percent for deposits"
    kept = [
        ("And half of a percent for loans. ", "And half of a percent for loans. "),
        ("Loan\n\nand half a percent. ", "Loans\n\nand a half percent. "),
        ("It went up half a percent on it, uh, went up on loans. ", "It went up 0.5% on loans. "),
        (
            "Costs rose two, uh, costs rose two\n\nand half percent, costs of all kinds. ",
            "Costs rose two.\n\nAnd half percent, costs. ",
        ),
        ("Half, uh, half a percent left at halftime. ", "Half a percent went at half-time. "),
    ]
    cases = [
        (f"{before}{said}", f"{after}{parted} half percent for deposits")
        for before, after in kept
        for parted in ("We quoted two.\n\nand", "We quoted two\n\nAnd")
    ]
    assert [pair for pair in cases if verify_numbers(*pair).drifted] == []


def test_a_dropped_half_percent_is_reduced_beside_one_that_cleanup_parts() -> None:
    said = "We quoted two\n\nand half percent for deposits. Loans fell"
    diff = verify_numbers(f"{said} half a percent.", said.replace("\n\nand", ".\n\nAnd"))
    assert (diff.missing, diff.reduced, diff.added) == ([], ["0.5%"], [])


def test_a_half_percent_after_a_sentence_or_a_pause_is_an_amount() -> None:
    forms = ("half percent", "a half percent", "half a percent", "0.5%")
    found = [
        (f"{count}{gap}And {said}", cleaned, diff.missing, diff.added)
        for count in ("two", "2", "a couple")
        for gap in (". ", ".\n\n", "?\n\n", " \u2014 ", "... ", "; ")
        for said in forms
        for cleaned in forms
        for diff in [verify_numbers(f"{count}{gap}And {said}", f"{count}{gap}And {cleaned}")]
        if diff.drifted
    ]
    assert found == []


def test_a_price_is_no_count_of_a_half_percent_whatever_blanks_it_holds() -> None:
    blanks = ("", " ", "  ", "\t ", "\u00a0 ", " " * 9)
    fees = [f"{sign}{gap}5" for sign in "$\u20ac\u00a3" for gap in blanks]
    fees += [f"${gap}five" for gap in blanks[1:]]
    found = [
        (fee, form, diff.missing, diff.added)
        for fee in fees
        for form in ("half percent", "a half percent", "half a percent", "0.5%")
        for diff in [verify_numbers(f"A fee of {fee} and {form}", f"A fee of {fee} and 0.5%")]
        if diff.drifted
    ]
    assert found == []
    # So a lost percentage is reported beside each of them.
    for fee in fees:
        assert verify_numbers(f"A fee of {fee} and half percent", f"A fee of {fee}").missing == [
            "0.5%"
        ], fee
    assert digitize("a fee of $  one and half percent") == "a fee of $  one and 0.5 percent"


def test_a_number_and_a_half_percent_after_a_month_is_one_amount() -> None:
    cases: list[tuple[str, str, list[str], list[str]]] = [
        ("In May one and a half percent of loans", "In May, 1.5% of loans", [], []),
        ("In May one and a half percent", "In May 1 and 0.5%", ["1.5%"], ["1", "0.5%"]),
        ("By May 2 and a half percent of loans", "By May, 2.5% of loans", [], []),
        ("Prices march two and a half percent", "Prices march 2.5%", [], []),
        # With no "on" the number is no day, so its bare half stays with it too.
        ("In May two and half percent", "In May, two and half percent", [], []),
        ("in early May 2 and half percent", "In early May, 2 and half percent", [], []),
        # An ordinal is a day, and so is a number after "on".
        ("on May five and a half percent", "on May 5 and 0.5%", [], []),
        ("since May fifth and half percent", "since May 5 and 0.5%", [], []),
        ("since May fifth, and a half percent", "since May 5, and 0.5%", [], []),
        ("on May five\n\nand half percent", "on May 5.\n\nAnd 0.5%", [], []),
    ]
    found = [
        (before, after, diff.missing, diff.added)
        for before, after, _, _ in cases
        for diff in [verify_numbers(before, after)]
    ]
    assert found == cases
    for lead in ("in", "during", "early", "mid", "late", "last", "this", "next"):
        assert digitize(f"{lead} May 2 and half percent") == f"{lead} May 2 and half percent"


def test_a_dash_between_half_and_percent_parts_the_two() -> None:
    first = "That was the first half"
    pairs = [
        (f"{first} - percent changes come next.", f"{first}. Percent changes come next."),
        (f"{first} -percent changes come next.", f"{first}. Percent changes come next."),
        (f"{first} - per cent changes come next.", f"{first}. Per cent changes come next."),
        (f"{first} - a percent change comes next.", f"{first}. A percent change comes next."),
        ("They took half of a - percent signs aside", "They took half of a, percent signs aside"),
        ("They gave half per - cent coins only", "They gave half per, cent coins only"),
    ]
    found = [
        (before, diff.missing, diff.added)
        for before, after in pairs
        for diff in [verify_numbers(before, after)]
        if diff.drifted
    ]
    assert found == []
    # An unspaced hyphen joins them.
    for said in ("half-percent", "half-a-percent", "half a per-cent", "half  of  a  percent"):
        assert verify_numbers(f"a {said} rise", "a 0.5% rise").drifted is False, said


def test_a_number_after_a_month_is_a_day_only_after_on_or_a_weekday() -> None:
    rest = "and half percent of loans were overdue"
    found = [
        (f"{lead} {count}", diff.missing, diff.added)
        for lead in ("By May", "Since May", "Until May", "As of May", "May", "In May")
        for count in ("one", "two", "2", "twenty five")
        for diff in [verify_numbers(f"{lead} {count} {rest}", f"{lead}, {count} {rest}")]
        if diff.drifted
    ]
    assert found == []
    # So "0.5%" written for a count and its half is reported.
    for lead in ("By May", "Since May", "May"):
        diff = verify_numbers(f"{lead} one {rest}", f"{lead} 0.5% of loans were overdue")
        assert (diff.missing, diff.added) == ([], ["0.5%"]), lead
    # The half after a day is an amount of its own.
    for day in ("on May five", "on May 5", "On Friday, May 5", "since monday may five"):
        for form in ("half percent", "a half percent", "half a percent"):
            assert not verify_numbers(f"{day} and {form}", f"{day} and 0.5%").drifted, (day, form)


def test_the_verbs_march_and_may_leave_a_count_its_half_percent() -> None:
    cases: list[tuple[str, str, list[str], list[str]]] = [
        ("Prices march two and half percent", "Prices march 2 and half percent", [], []),
        ("Prices march two and half percent", "Prices march 2 and 0.5%", [], ["0.5%"]),
        ("Results may one and half percent", "Results may one and 0.5%", [], ["0.5%"]),
        ("Results may one and half percent", "Results may 0.5%", [], ["0.5%"]),
    ]
    found = [
        (before, after, diff.missing, diff.added)
        for before, after, _, _ in cases
        for diff in [verify_numbers(before, after)]
    ]
    assert found == cases


def test_the_end_of_a_written_date_or_price_is_no_count_of_a_half_percent() -> None:
    dates = ("12/24", "12/24/25", "12-24-25", "2025-12-24", "2025\u20111\u20115")
    amounts = ("$1\u202f250", "$1 250", "\u20ac 1\u00a0250\u00a0500", "1\u202f250", "1'250")
    forms = ("half percent", "a half percent", "half a percent", "half of a percent", "0.5%")
    found = [
        (lead, said, cleaned, diff.missing, diff.added)
        for lead in (*dates, *amounts)
        for said in forms
        for cleaned in forms
        for diff in [verify_numbers(f"up {lead} and {said}", f"up {lead} and {cleaned}")]
        if diff.drifted
    ]
    assert found == []
    # The end of a range, or a number after another one, is a count.
    for count in ("10-20", "10\u201320", "2025 5", "10 250"):
        text = f"up {count} and half percent"
        assert digitize(text) == text
    assert digitize("up 2-3 and a half percent") == "up 2-3.5 percent"
    assert digitize("up 10 250 and a half percent") == "up 10 250.5 percent"


def test_a_new_turn_that_opens_with_and_has_a_half_percent_of_its_own() -> None:
    forms = ("half percent", "a half percent", "half a percent", "half of a percent", "0.5%")
    found: list[tuple[str, str, str, list[str], list[str]]] = []
    for last in ("We hired two", "We hired 2", "We hired a couple", "We hired two,"):
        for said in forms:
            turns = [
                Turn(speaker="A", start=0, end=1, text=last),
                Turn(speaker="B", start=1, end=2, text=f"And {said} of payroll goes to training"),
            ]
            for cleaned in forms:
                backend = FakeBackend(
                    mutate=lambda reply, said=said, cleaned=cleaned: reply.replace(
                        f"And {said} of", f"And {cleaned} of"
                    )
                )
                kept = clean(CleanupRequest(turns=turns), backend).kept
                assert f"And {cleaned} of payroll" in kept[1][1]
                diff = verify_numbers(
                    "\n\n".join(turn.text for turn in turns), "\n\n".join(text for _, text in kept)
                )
                if diff.drifted:
                    found.append((last, said, cleaned, diff.missing, diff.added))
    assert found == []


def test_a_long_turn_cut_after_a_dozen_or_a_quantifier_reads_as_it_did_whole() -> None:
    turns = [
        f"The rate rose by {count} {half}"
        for count in ("a dozen", "a dozen -", "a couple", "a few", "several", "a couple hundred")
        for half in ("and a half percent", "and a half per cent", "and half percent")
    ]
    turns += ["THE RATE ROSE BY A DOZEN AND A HALF PERCENT", "IT ROSE BY TWO AND HALF PERCENT"]
    found: list[tuple[str, list[str], list[str]]] = []
    for said in turns:
        for size in range(3, len(said.split())):
            turn = Turn(speaker="A", start=0, end=1, text=said)
            result = clean(CleanupRequest(turns=[turn]), FakeBackend(), max_words=size)
            assert result.chunks > 1
            diff = verify_numbers(said, "\n\n".join(text for _, text in result.kept))
            if diff.drifted:
                found.append((said, diff.missing, diff.added))
    assert found == []
    # "one and a half percent" is read whole, so its half is an amount after the break.
    assert digitize("We hired one\n\nand a half percent") == "We hired one\n\nand 0.5 percent"


def test_a_number_and_a_half_is_checked_with_its_half() -> None:
    rows: list[tuple[str, str, list[str], list[str]]] = [
        ("in two and a half years", "in two years", ["2.5"], ["2"]),
        ("in two and a half years", "in 2.5 years", [], []),
        ("in two and a half years", "in 2 and a half years", [], []),
        ("Two And A Half years", "2.5 years", [], []),
        ("a two-and-a-half-year plan", "a 2.5-year plan", [], []),
        ("up two and a half percent", "up 2.5%", [], []),
        ("two and a half million users", "2.5 million users", [], []),
        ("two and a half billion dollars", "$2.5 billion", [], []),
        ("twenty two and a half miles", "22.5 miles", [], []),
        # "one and a half" counts, though a lone "one" does not.
        ("one and a half hours", "1.5 hours", [], []),
        ("one and a half hours", "one hour", ["1.5"], []),
        ("one and a few more", "one and a few more", [], []),
        # A scale number keeps its value.
        ("a million and a half", "1 million and a half", [], []),
    ]

    diffs = [verify_numbers(before, after) for before, after, _, _ in rows]

    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in rows
    ]

    # A time, a decimal, a number of 1,000 or more and digits right after a letter
    # take no half, and "halfway" is not one.
    for text in (
        "at 10:30 and a half",
        "2.5 and a half",
        "1,000 and a half",
        "2026 and a half",
        "v2 and a half",
        "2 and a halfway",
    ):
        assert digitize(text) == text

    doc = " ".join((digitize.__doc__ or "").split())
    sentence = (
        'A number of one to three digits, spoken or written, directly before "and a half" '
        'is that number and a half ("two and a half" becomes "2.5").'
    )
    assert sentence in doc


def test_a_lone_one_before_and_is_not_counted_without_a_half() -> None:
    # Only the before side holds "one", so counting it reports a missing 1.
    rows = [
        ("one and a few more", "a few more"),
        ("one and done", "done"),
    ]

    diffs = [verify_numbers(before, after) for before, after in rows]

    assert [(diff.missing, diff.added) for diff in diffs] == [([], []) for _ in rows]


def test_a_three_digit_number_and_a_half_is_checked_with_its_half() -> None:
    rows = [
        ("nine hundred and a half", "900.5"),
        ("999 and a half", "999.5"),
    ]

    diffs = [verify_numbers(before, after) for before, after in rows]

    assert [(diff.missing, diff.added) for diff in diffs] == [([], []) for _ in rows]


def test_a_decimal_spoken_without_its_zero_is_checked_as_a_decimal() -> None:
    rows: list[tuple[str, str, list[str], list[str]]] = [
        ("up point five percent", "up 5%", ["0.5%"], ["5%"]),
        ("up point two five percent", "up 0.25%", [], []),
        ("up point oh five percent", "up 0.05%", [], []),
        ("up point five percent", "up .5%", [], []),
        ("up 0.5%", "up .5%", [], []),
        ("down minus point five percent", "down -.5%", [], []),
        ("point five million users", "500,000 users", [], []),
        ("point five billion dollars", "$.5 billion", [], []),
        # The written forms that take the zero.
        ("up 0.5%", "up .5 %", [], []),
        ("up 0.5%", "up .5 percent", [], []),
        ("up 0.5%", "up .5 per cent", [], []),
        ("500,000 users", ".5 million users", [], []),
        ("$500,000,000", "$.5 billion", [], []),
        ("$500,000", "$.5M", [], []),
        ("$500,000,000", "$.5B", [], []),
        ("$500,000,000", "$.5bn", [], []),
        # After a determiner "point" is a noun, and the number is whole.
        *[
            (f"{word} point five percent left", f"{word} point, 5% left", [], [])
            for word in [
                *("a", "an", "the", "this", "that", "some"),
                *("which", "what", "any", "each", "every", "no", "another"),
            ]
        ],
        ("at any point five million left", "at any point, 5 million left", [], []),
        ("three point five percent", "3.5%", [], []),
        # "one point five" stays the number 1.5.
        ("at one point five percent left", "at 1.5% left", [], []),
        # Without one of the four words after it nothing changes.
        ("point five on the list", "point 5 on the list", [], []),
        ("a forty five caliber", "a .45 caliber", [], []),
        # After a letter, a "." or a "," the "." is not the point of a decimal.
        ("about five million", "approx.5 million", [], []),
        ("up five percent", "up...5%", [], []),
        ("up five percent", "up,.5%", [], []),
    ]

    diffs = [verify_numbers(before, after) for before, after, _, _ in rows]

    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in rows
    ]

    doc = " ".join((digitize.__doc__ or "").split())
    sentence = (
        '"point" and its digit words right before "percent", "million", "billion" or '
        '"trillion" are a decimal below one ("point five percent" becomes "0.5 percent"), '
        'unless a determiner such as "a", "the" or "this" comes right before "point".'
    )
    assert sentence in doc


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("it is fifty fifty", "it is 50-50"),
        ("it is fifty fifty", "it is 50/50"),
        ("forty five fifty", "45, 50"),
        ("twenty five thirty people", "25, 30 people"),
        ("twenty one twenty two", "21, 22"),
        ("thirty forty percent", "30 to 40%"),
    ],
)
def test_a_spoken_range_written_in_digits_is_no_difference(before: str, after: str) -> None:
    diff = verify_numbers(before, after)

    assert (diff.missing, diff.added) == ([], [])


_SCALE_VALUES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}


@given(
    n=st.integers(min_value=1, max_value=999),
    scale=st.sampled_from(sorted(_SCALE_VALUES)),
    hyphen=st.booleans(),
    with_and=st.booleans(),
)
def test_a_scaled_amount_matches_in_every_form(
    n: int, scale: str, *, hyphen: bool, with_and: bool
) -> None:
    spoken = f"{_spell(n, hyphen=hyphen, with_and=with_and)} {scale}"

    for written in (f"{n} {scale}", f"{n * _SCALE_VALUES[scale]:,}"):
        assert verify_numbers(spoken, written) == NumberDiff(checked=1), (spoken, written)


@pytest.mark.parametrize(
    ("before", "after", "missing", "added"),
    [
        ("-5", "5", "-5", "5"),
        ("\N{MINUS SIGN}5", "5", "-5", "5"),
        ("the rate was minus five percent", "the rate was five percent", "-5%", "5%"),
        ("negative five dollars", "$5", "-$5", "$5"),
        ("down -3.2% year on year", "down 3.2% year on year", "-3.2%", "3.2%"),
        ("(-12)", "(12)", "-12", "12"),
        ("C$5", "$5", "C$5", "$5"),
        ("A$5", "C$5", "A$5", "C$5"),
        ("negative-five percent", "5 percent", "-5%", "5%"),
    ],
)
def test_a_dropped_sign_or_currency_prefix_is_reported(
    before: str, after: str, missing: str, added: str
) -> None:
    assert verify_numbers(before, after) == NumberDiff(missing=[missing], added=[added], checked=1)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("minus five", "-5"),
        ("negative five", "\N{MINUS SIGN}5"),
        ("minus one", "-1"),
        ("minus five percent", "-5%"),
        ("negative two million dollars", "-$2M"),
        ("it fell to negative two point five", "it fell to -2.5"),
        ("the rate was minus 5%", "the rate was -5%"),
        ("negative $12", "-$12"),
        ("US$5", "$5"),
        ("C$5.00", "C$5"),
    ],
)
def test_a_kept_sign_or_currency_prefix_is_no_difference(before: str, after: str) -> None:
    assert verify_numbers(before, after) == NumberDiff(checked=1)


@pytest.mark.parametrize(
    ("before", "after", "tokens"),
    [
        ("zero or negative five", "0 or -5", ["0", "-5"]),
        ("ten plus negative three", "10 + -3", ["10", "-3"]),
        ("negative-five percent", "-5%", ["-5%"]),
    ],
)
def test_a_sign_after_any_word_but_a_tolerance_is_kept(
    before: str, after: str, tokens: list[str]
) -> None:
    assert verify_numbers(before, after) == NumberDiff(checked=len(tokens))
    assert verify_numbers(before, "") == NumberDiff(missing=tokens, checked=len(tokens))


@pytest.mark.parametrize(
    ("before", "after", "missing", "added"),
    [
        ("zero or negative five", "0 or 5", "-5", "5"),
        ("ten plus negative three", "10 + 3", "-3", "3"),
    ],
)
def test_a_sign_dropped_after_any_word_but_a_tolerance_is_reported(
    before: str, after: str, missing: str, added: str
) -> None:
    assert verify_numbers(before, after) == NumberDiff(missing=[missing], added=[added], checked=2)


@pytest.mark.parametrize(
    ("before", "after", "tokens"),
    [
        # A hyphen between two numbers joins a range, a score or a date.
        ("5-10", "5-10", ["5", "10"]),
        ("3-2", "3-2", ["3", "2"]),
        ("2026-09-09", "2026-09-09", ["2026", "09"]),
        # "minus" after a number is arithmetic, not a sign.
        ("five minus three", "5 - 3", ["5", "3"]),
        ("5 minus 3", "5 - 3", ["5", "3"]),
        ("ten dollars minus five dollars", "$10 minus $5", ["$10", "$5"]),
        ("ten dollars minus five dollars", "$10 - $5", ["$10", "$5"]),
        # "plus or minus" is a tolerance, not a negative value.
        ("plus or minus five percent", "\N{PLUS-MINUS SIGN}5%", ["5%"]),
        ("plus or minus five percent", "+/- 5%", ["5%"]),
        ("plus minus five percent", "\N{PLUS-MINUS SIGN}5%", ["5%"]),
        ("plus  or\tminus five percent", "\N{PLUS-MINUS SIGN}5%", ["5%"]),
    ],
)
def test_a_hyphen_between_numbers_is_not_a_sign(before: str, after: str, tokens: list[str]) -> None:
    assert verify_numbers(before, after) == NumberDiff(checked=len(tokens))
    assert verify_numbers(before, "") == NumberDiff(missing=tokens, checked=len(tokens))


def test_negative_after_a_number_is_a_sign_whose_loss_is_reported() -> None:
    assert verify_numbers("five negative three", "5, -3") == NumberDiff(checked=2)
    assert verify_numbers("five negative three", "5, 3") == NumberDiff(
        missing=["-3"], added=["3"], checked=2
    )


def test_a_false_start_on_a_longer_value_is_one_number() -> None:
    # A value begun and then said in full ("86, 86,400") is one value, as a
    # stutter is; a following value only one digit longer, or that does not
    # begin with it, is a value of its own.
    rows = [
        ("that's like, 86, 86,400 seconds", "that's 86,400 seconds"),
        ("eighty six, eighty six thousand four hundred", "86,400"),
        ("out of 12000, or 12, 1200, right?", "out of 12000, or 1200, right?"),
        ("a 2, 25 split", "a 25 split"),
        ("42, 43", "42"),
    ]

    assert [verify_numbers(before, after) for before, after in rows] == [
        NumberDiff(checked=1),
        NumberDiff(checked=1),
        NumberDiff(checked=2),
        NumberDiff(missing=["2"], checked=2),
        NumberDiff(missing=["43"], checked=2),
    ]


def test_a_leading_part_across_a_line_break_or_a_word_is_its_own_number() -> None:
    # Only a stutter gap makes a leading part a false start: turns are joined
    # by a blank line, and a word between them makes two values.
    rows = [
        ("it came to 86\n\n86,400 seconds is a day", "it came to\n\n86,400 seconds is a day"),
        ("it came to 86\n86,400 seconds", "it came to\n86,400 seconds"),
        ("86 or 86,400", "86,400"),
        ("eighty six or eighty six thousand four hundred", "86,400"),
    ]

    assert [verify_numbers(before, after) for before, after in rows] == [
        NumberDiff(missing=["86"], checked=2)
    ] * len(rows)


def test_a_range_or_fraction_whose_lower_part_is_dropped_is_a_lost_number() -> None:
    # A hyphen or slash joins the two ends of a range or fraction; it is no
    # false-start gap, so a dropped lower part is a lost number.
    rows = [("pages 1-100", "pages 100"), ("1/100 of it", "100 of it")]

    assert [verify_numbers(before, after) for before, after in rows] == [
        NumberDiff(missing=["1"], checked=2)
    ] * len(rows)


def test_a_false_start_folded_on_one_side_only_is_neither_lost_nor_new() -> None:
    # Cleanup dropping the word between a value and a longer one, or parting a
    # false start from its value, keeps every value said.
    rows = [
        ("that's 86, um, 86,400 seconds", "that's 86, 86,400 seconds"),
        ("eighty six, um, eighty six thousand four hundred", "86, 86,400"),
        ("so 86, 86,400 seconds", "so 86,\n\n86,400 seconds"),
        ("86, um, 86,400", "86,400"),
    ]

    assert [verify_numbers(before, after) for before, after in rows] == [
        NumberDiff(checked=2),
        NumberDiff(checked=2),
        NumberDiff(checked=1),
        NumberDiff(missing=["86"], checked=2),
    ]


def test_a_word_level_split_parts_a_false_start_from_a_value_that_fits() -> None:
    # The false start and its value together run past the ceiling; the value
    # alone fits, so the cut falls between them and not inside the value.
    text = "eighty six, eighty six thousand four hundred seconds"
    turn = Turn(speaker="A", start=0.0, end=1.0, text=text)

    pieces = [piece.text for chunk in chunk_turns([turn], max_words=6) for piece in chunk]

    assert pieces == ["eighty six,", "eighty six thousand four hundred seconds"]
    assert verify_numbers(text, "\n\n".join(pieces)) == NumberDiff(checked=1)


def test_a_false_start_kept_through_cleanup_covers_no_other_number() -> None:
    # A false start on both sides is no stand-in for a separate value of the
    # same digits that cleanup drops or adds.
    rows = [
        ("we hired 86; a day is 86, 86,400 seconds", "we hired; a day is 86, 86,400 seconds"),
        ("we hired; a day is 86, 86,400 seconds", "we hired 86; a day is 86, 86,400 seconds"),
        ("We had 10. Then 10, 1000.", "Then 10, 1000."),
        ("86. Later 86, 86400. Later 86.", "86, 86400"),
    ]

    assert [verify_numbers(before, after) for before, after in rows] == [
        NumberDiff(missing=["86"], checked=2),
        NumberDiff(added=["86"], checked=1),
        NumberDiff(missing=["10"], checked=2),
        NumberDiff(missing=["86", "86"], checked=3),
    ]


@pytest.mark.parametrize("hyphen", ["-", "\u2010", "\u2011"], ids=["ascii", "hyphen", "no_break"])
def test_a_scale_word_after_a_hyphen_keeps_its_scale(hyphen: str) -> None:
    changed = verify_numbers("it costs five dollars", f"it costs $5{hyphen}million")
    assert (changed.missing, changed.added) == (["$5"], ["$5000000"])

    for spoken, cleaned in (
        ("a five million dollar deal", f"a $5{hyphen}million deal"),
        ("five million users", f"5{hyphen}million users"),
        ("five hundred users", f"5{hyphen}hundred users"),
        ("two and a half billion dollars", f"$2.5{hyphen}billion"),
        ("a two hundred thousand dollar loan", f"a $200{hyphen}thousand loan"),
        (f"it costs point five{hyphen}thousand dollars", "it costs $500"),
        (f"it costs point five{hyphen}million dollars", f"it costs .5{hyphen}million dollars"),
        ("point five million users", f".5{hyphen}million users"),
    ):
        same = verify_numbers(spoken, cleaned)
        assert (cleaned, same.missing, same.added) == (cleaned, [], [])


@pytest.mark.parametrize("hyphen", ["-", "\u2010", "\u2011"], ids=["ascii", "hyphen", "no_break"])
def test_a_hundred_after_a_hyphen_sizes_a_decimal_in_words(hyphen: str) -> None:
    for spoken, cleaned in (
        (f"two point five{hyphen}hundred users", f"2.5{hyphen}hundred users"),
        (f"Two Point Five{hyphen}Hundred dollars", "$250"),
        (f"two{hyphen}point{hyphen}oh  five{hyphen}hundred users", "205 users"),
    ):
        same = verify_numbers(spoken, cleaned)
        assert (cleaned, same.missing, same.added) == (cleaned, [], [])

    changed = verify_numbers(f"two point five{hyphen}hundred dollars", "$2.5")
    assert (changed.missing, changed.added) == (["$250"], ["$2.5"])


@pytest.mark.parametrize("dash", [" - ", "- ", "\u2013", "\u2014"])
def test_a_dash_leaves_the_scale_word_after_it_apart(dash: str) -> None:
    for scale, added in (("million", []), ("hundred", ["100"])):
        diff = verify_numbers("it costs five dollars", f"it costs $5{dash}{scale}")
        assert (scale, diff.missing, diff.added) == (scale, [], added)


@pytest.mark.parametrize("hyphen", ["-", "\u2010", "\u2011"], ids=["ascii", "hyphen", "no_break"])
def test_a_zero_hundred_after_a_point_that_is_no_decimal_stays_a_range(hyphen: str) -> None:
    for lead in ("at this point", "the breaking point", "at six thirty point", "2 point"):
        spoken = f"{lead} zero{hyphen}hundred dollars"
        lost = verify_numbers(spoken, f"{lead} $0")
        assert (lead, lost.missing, lost.added) == (lead, ["0", "$100"], ["$0"])
        kept = verify_numbers(spoken, f"{lead} 0-100 dollars")
        assert (lead, kept.missing, kept.added) == (lead, [], [])

    decimal = verify_numbers(f"two point zero{hyphen}hundred dollars", "$200")
    assert (decimal.missing, decimal.added) == ([], [])


@pytest.mark.parametrize("hyphen", ["-", "\u2010", "\u2011"], ids=["ascii", "hyphen", "no_break"])
def test_a_pause_inside_a_decimal_leaves_the_hundred_after_it_sized(hyphen: str) -> None:
    for pause in (f" {hyphen} ", f"{hyphen} ", f" {hyphen}"):
        for spoken, cleaned in (
            (f"two point{pause}five-hundred dollars", "two point five-hundred dollars"),
            (f"two point oh{pause}five-hundred dollars", "2.05-hundred dollars"),
        ):
            same = verify_numbers(spoken, cleaned)
            assert (spoken, same.missing, same.added) == (spoken, [], [])

        split = verify_numbers(f"two point oh{pause}five-hundred dollars", "2.05 and $1-hundred")
        assert (split.missing, split.added) == (["$205"], ["2.05", "$100"])

        apart = verify_numbers(f"two point five{pause}hundred dollars", "$250")
        assert (pause, apart.added) == (pause, ["$250"])
