"""A number "and one half" is that number and a half, as with "and a half"."""

from __future__ import annotations

import time
from pathlib import Path

from scribe.cleanup import verify_numbers
from scribe.spoken_numbers import digitize


def test_a_number_and_one_half_is_checked_with_its_half() -> None:
    rows: list[tuple[str, str, list[str], list[str]]] = [
        ("up one and one half percent", "up 1.5%", [], []),
        ("up one and one half percent", "up 0.5%", ["1.5%"], ["0.5%"]),
        ("up two and one-half per cent", "up 2.5%", [], []),
        ("up 2 and one half percent", "up 2.5%", [], []),
        ("in two and one half years", "in 2.5 years", [], []),
        ("in two and one half years", "in two and a half years", [], []),
        ("in two and one half years", "in two years", ["2.5"], ["2"]),
        ("two and one half million users", "2.5 million users", [], []),
        ("two and one half hundred users", "250 users", [], []),
        ("2 and one half hundred users", "250 users", [], []),
        # With no count before it the half stands alone, and a longer word is no half.
        ("up one half percent", "up 0.5%", [], []),
        ("two and one halfway", "2 and one halfway", [], []),
        # The "one" goes into the 201, so the half is an amount of its own.
        ("up two hundred and one half percent", "up 201", ["0.5%"], []),
        ("up two hundred and one half percent", "up 201 and 0.5%", [], []),
    ]
    found = [
        (before, after, diff.missing, diff.added)
        for before, after, _, _ in rows
        for diff in [verify_numbers(before, after)]
    ]
    assert found == rows

    doc = " ".join((digitize.__doc__ or "").split())
    assert '"one half" reads there as "a half" does ("two and one half" becomes "2.5").' in doc
    readme = Path(__file__).resolve().parent.parent / "README.md"
    assert (
        'After a number and "and", "one half" reads as "a half" does, so "2.5" written '
        'for "two and one half" is no difference.'
    ) in " ".join(readme.read_text(encoding="utf-8").split())


def test_the_docs_say_a_spoken_hundred_takes_the_one_before_half() -> None:
    rows = [
        ("two hundred and one half percent", "201 0.5 percent"),
        ("nineteen hundred and one half percent", "1901 0.5 percent"),
        ("a thousand and one half percent", "1001 0.5 percent"),
        ("two million and one half percent", "2000001 0.5 percent"),
        # In digits, or not ending in such a word, the number leaves the "one" to its half.
        ("200 and one half percent", "200.5 percent"),
        ("two hundred five and one half percent", "205.5 percent"),
    ]
    assert [(text, digitize(text)) for text, _ in rows] == rows
    diff = verify_numbers("up two hundred and one half percent", "up 200.5%")
    assert (diff.missing, diff.added) == (["201", "0.5%"], ["200.5%"])

    doc = " ".join((digitize.__doc__ or "").split())
    assert (
        'A number in words that ends in "hundred" or a larger scale word takes that "one" '
        'itself ("two hundred and one half percent" becomes "201 0.5 percent").'
    ) in doc
    readme = Path(__file__).resolve().parent.parent / "README.md"
    assert (
        'A number in words that ends in "hundred", "thousand" or a larger such word takes '
        'that "one" itself: "two hundred and one half percent" reads as 201 and 0.5 percent, '
        'so "200.5%" written for it is a difference.'
    ) in " ".join(readme.read_text(encoding="utf-8").split())


def test_one_half_percent_with_no_number_to_take_it_is_an_amount_of_its_own() -> None:
    for lead in (
        "And",
        "We finished phase two, and",
        "We finished phase 2, and",
        "It lost a couple and",
        "It lost a couple\nand",
        "It lost a dozen and",
        "See x.two and",
    ):
        before = f"{lead} one half percent of the loans defaulted."
        kept = verify_numbers(before, f"{lead} 0.5% of the loans defaulted.")
        lost = verify_numbers(before, f"{lead} the loans defaulted.")
        assert (lead, kept.missing, kept.added) == (lead, [], [])
        assert (lead, lost.missing, lost.added) == (lead, ["0.5%"], [])

    doc = " ".join((digitize.__doc__ or "").split())
    assert (
        '"and one half percent" with no number directly before it is 0.5 too ("a couple '
        'and one half percent" becomes "a couple and one 0.5 percent").'
    ) in doc
    assert digitize("a couple and one half percent") == "a couple and one 0.5 percent"
    readme = Path(__file__).resolve().parent.parent / "README.md"
    assert (
        'With a comma or no number right before that "and", "one half percent" is 0.5 percent.'
    ) in " ".join(readme.read_text(encoding="utf-8").split())


def test_a_one_before_and_one_half_counts_only_where_the_half_folds_into_it() -> None:
    for before, after in (
        ("We closed on May one and one half percent was due.", "on May one and 0.5% was due."),
        ("I like this one and one half a percent agree.", "I like this one and 0.5% agree."),
        ("I like this one and one half of a percent agree.", "I like this one and 0.5% agree."),
        ("I like this one and one half a million agree.", "I like this one and 500,000 agree."),
        ("See x.one and one half percent.", "See x.one and 0.5%."),
    ):
        diff = verify_numbers(before, after)
        assert (before, diff.missing, diff.added) == (before, [], [])
    assert digitize("on May one and one half percent") == "on May one and one 0.5 percent"
    assert digitize("by May one and one half percent") == "by May 1.5 percent"
    assert digitize("minus one and one half percent") == "minus 1.5 percent"
    # A half that runs on into another letter is a longer word.
    assert digitize("this one and one half\u00e9") == "this one and one half\u00e9"


def test_the_day_of_a_date_takes_no_one_half() -> None:
    for day, rest in (
        ("on May one", "and one half of the fee was due"),
        ("on May twenty-one", "and one half of the fee was due"),
        ("on May 5", "and one half of the fee was due"),
        ("on Friday, May 5", "and one half the fee was due"),
        ("on May 5", "and one half million users joined"),
        ("on May 5", "and one half hundred users joined"),
        ("on May five", "and one-half hundred users joined"),
    ):
        diff = verify_numbers(f"It was {day} {rest}.", f"It was {day}, {rest}.")
        assert (day, rest, diff.missing, diff.added) == (day, rest, [], [])
    said = "It closed on May fifth and one half of the fee was due."
    diff = verify_numbers(said, said.replace("fifth", "5"))
    assert (diff.missing, diff.added) == ([], [])
    diff = verify_numbers(said.replace("fifth", "five"), said.replace("fifth", "nine"))
    assert (diff.missing, diff.added) == (["5"], ["9"])
    # With no "on" or weekday the number is a count, and "a half" goes with a day too.
    assert digitize("by May 5 and one half million") == "by May 5.5 million"
    assert digitize("on May 5 and a half million") == "on May 5.5 million"

    doc = " ".join((digitize.__doc__ or "").split())
    assert (
        'The day of a date takes no "one half" ("on May two and one half of it" becomes '
        '"on May 2 and one half of it").'
    ) in doc
    assert digitize("on May two and one half of it") == "on May 2 and one half of it"
    readme = Path(__file__).resolve().parent.parent / "README.md"
    assert (
        'The day of a date takes no "one half": "on May 5 and one half of it" holds a 5.'
    ) in " ".join(readme.read_text(encoding="utf-8").split())


def test_a_long_text_is_read_in_linear_time() -> None:
    def seconds(text: str) -> float:
        took: list[float] = []
        for _ in range(3):
            # The thread's own time, which a busy host does not add to.
            started = time.thread_time()
            digitize(text)
            took.append(time.thread_time() - started)
        return min(took)

    # A copy, for each number, of the numbers before it takes several times the parts.
    numbers = "two apples "
    assert seconds(numbers * 30_000) < 2.5 * 30 * seconds(numbers * 1_000)
    # A copy, for each half, of the text before it takes over ten times the parts.
    word, halves = "x" * 1_000_000, " two and one half percent." * 1_000
    assert seconds(word + halves) < 5 * (seconds(word) + seconds(halves))
