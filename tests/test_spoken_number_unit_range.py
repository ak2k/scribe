"""Two spoken numbers before a unit of time or "percent" are a range."""

from __future__ import annotations

from scribe.cleanup import verify_numbers
from scribe.spoken_numbers import digitize

_UNIT_WORDS = (
    "seconds",
    "minute",
    "minutes",
    "hour",
    "hours",
    "days",
    "weeks",
    "months",
    "years",
    "percent",
)


def test_two_numbers_before_a_unit_are_a_range() -> None:
    cleaned = [
        ("give me ten fifteen minutes", "give me 10 to 15 minutes"),
        ("fifteen twenty minutes", "15 to 20 minutes"),
        ("ten twelve percent", "10 to 12%"),
    ]
    diffs = [verify_numbers(before, after) for before, after in cleaned]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(cleaned)

    assert [digitize(f"ten fifteen {unit}") for unit in _UNIT_WORDS] == [
        f"10 15 {unit}" for unit in _UNIT_WORDS
    ]
    rows = [
        ("six twenty five minutes", "6 25 minutes"),
        ("twenty thirty five percent", "20 35 percent"),
        ("a ten-fifteen Minute walk", "a 10-15 Minute walk"),
        # A lone "one" stays a word, as it does anywhere else.
        ("one fifteen minutes", "one 15 minutes"),
        # An "oh" makes the pair a time or a year.
        ("six oh five minutes", "6:05 minutes"),
        ("twenty oh five percent", "2005 percent"),
        # Any other next word, or punctuation before the unit, leaves the pair.
        ("at six thirty people left", "at 6:30 people left"),
        ("the twenty twenty six year end", "the 2026 year end"),
        ("six twenty second", "6:20 second"),
        ("at ten fifteen, minutes later", "at 10:15, minutes later"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]


def test_digitize_documents_the_range_before_a_unit() -> None:
    documented = " ".join((digitize.__doc__ or "").split())

    assert (
        'Two numbers directly before a unit of time or "percent" are a range '
        '("ten fifteen minutes" becomes "10 15 minutes"), not a clock time or a year, '
        'unless the pair holds an "oh" ("six oh five minutes" stays "6:05 minutes").'
    ) in documented


def test_a_count_before_a_hyphenated_measure_is_a_number_of_its_own() -> None:
    faithful = [
        ("we hold two ten-year loans", "we hold 2 10-year loans"),
        ("send two thirty-day notices", "send 2 30-day notices"),
        ("two forty-five-page reports", "2 45-page reports"),
        ("twenty twenty-dollar bills", "20 $20 bills"),
        ("Twenty one-dollar bills", "Twenty $1 bills"),
        ("five hundred-dollar bills", "5 $100 bills"),
        ("one hundred five-dollar bills", "100 $5 bills"),
    ]
    diffs = [verify_numbers(before, after) for before, after in faithful]
    assert [(diff.missing, diff.reduced, diff.added) for diff in diffs] == [([], [], [])] * len(
        faithful
    )

    changed = verify_numbers("Twenty one-dollar bills", "$21 bills")
    assert (changed.missing, changed.added) == (["20", "$1"], ["$21"])

    measures = ("day", "week", "month", "year", "page", "mile", "foot", "dollar")
    assert [digitize(f"two thirty-{measure} ones") for measure in measures] == [
        f"2 30-{measure} ones" for measure in measures
    ]
    worths = {"one": 1, "two": 2, "five": 5, "ten": 10, "twenty": 20, "fifty": 50, "hundred": 100}
    assert [digitize(f"thirty {worth}-dollar coins") for worth in worths] == [
        f"30 {value}-dollar coins" for value in worths.values()
    ]
    rows = [
        ("May twenty one twenty twenty-year notes", "May 21 20 20-year notes"),
        # An article is no count, so nothing is split off it.
        ("a hundred-dollar bills", "100-dollar bills"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]

    documented = " ".join((digitize.__doc__ or "").split())
    assert (
        'So is a pair that an unspaced hyphen joins to "day", "week", "month", "year", '
        '"page", "mile", "foot" or "dollar" ("two ten-year loans" becomes "2 10-year loans").'
    ) in documented
    assert (
        'Before "bills" or "coins", a worth of one, two, five, ten, twenty, fifty or '
        "hundred that a blank parts from the number before it and an unspaced hyphen joins "
        'to "dollar" is a number of its own ("twenty one-dollar bills" becomes '
        '"20 1-dollar bills").'
    ) in documented


def test_a_time_a_year_or_one_price_before_a_noun_stays_one_number() -> None:
    rows = [
        ("at two thirty day two starts", "at 2:30 day 2 starts"),
        ("the two thirty-ish call", "the 2:30-ish call"),
        ("the twenty twenty year end", "the 2020 year end"),
        ("a two oh five-page report", "a 2:05-page report"),
        ("a twenty-five-year loan", "a 25-year loan"),
        ("a twenty five-dollar fee", "a 25-dollar fee"),
        ("a twenty five-dollar bill", "a 25-dollar bill"),
        ("a five hundred-dollar fee", "a 500-dollar fee"),
        ("twenty-one-dollar bills", "21-dollar bills"),
        ("a few hundred-dollar bills", "a few 100-dollar bills"),
        # A spaced hyphen is a dash, and only a named worth in dollars is split off.
        ("at two thirty - day two starts", "at 2:30 - day 2 starts"),
        ("twenty one - dollar bills", "21 - dollar bills"),
        ("twenty three-dollar bills", "23-dollar bills"),
        ("twenty five-pound bills", "25-pound bills"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]


def test_a_pair_a_hyphen_joins_before_a_measure_stays_one_number() -> None:
    changed = [
        ("a one-fifty-dollar fee", "a $50 fee"),
        ("a one-twenty-day trial", "a 20-day trial"),
    ]
    diffs = [verify_numbers(before, after) for before, after in changed]
    assert [diff.missing for diff in diffs] == [["1"], ["1:20"]]

    rows = [
        ("the nineteen-eighty-dollar fee", "the 1980-dollar fee"),
        ("May six twenty-twenty-year notes", "May 6 2020-year notes"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]

    documented = " ".join((digitize.__doc__ or "").split())
    assert (
        "A hyphen between the two numbers of that pair keeps it one "
        '("one-fifty-dollar fee" becomes "1:50-dollar fee").'
    ) in documented


def test_ten_twenty_and_fifty_dollar_bills_after_a_hundred_keep_their_count() -> None:
    # "hundred" runs into these worths; "thirty ten" is two numbers with or without the rule.
    worths = {"ten": 10, "twenty": 20, "fifty": 50}
    assert [digitize(f"one hundred {worth}-dollar bills") for worth in worths] == [
        f"100 {value}-dollar bills" for value in worths.values()
    ]


def test_a_hundred_that_sizes_a_quantifier_is_no_count_before_a_bills_worth() -> None:
    changed = [
        ("We handed out several hundred $10 bills.", "We handed out one hundred $10 bills."),
        ("one hundred $10 bills", "several hundred $10 bills"),
        ("a couple hundred ten-dollar bills", "one hundred ten-dollar bills"),
        ("a few hundred twenty five-dollar bills", "120 $5 bills"),
        ("several hundred ten-dollar bills", "several ten-dollar bills"),
        ("a couple hundred one-dollar bills", "a couple $1 bills"),
        ("a few hundred and five-dollar coins", "a few 5-dollar coins"),
    ]
    diffs = [verify_numbers(before, after) for before, after in changed]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        ([], ["100"]),
        (["100"], []),
        (["$110"], ["100", "$10"]),
        (["$125"], ["120", "$5"]),
        (["$110"], ["$10"]),
        (["$101"], ["$1"]),
        (["$105"], ["$5"]),
    ]

    kept = ["several hundred $10 bills", "a few hundred bills", "a few hundred and 20 bills"]
    assert [digitize(text) for text in kept] == kept
    assert (
        'Nothing is split off a "hundred" or a "one" right after a quantifier, or off the '
        'number after that "hundred" ("several hundred ten-dollar bills" becomes "several '
        '110-dollar bills").'
    ) in " ".join((digitize.__doc__ or "").split())


def test_an_article_before_one_keeps_a_measured_pair_one_number() -> None:
    changed = [
        ("We charged a one fifty-dollar fee.", "We charged a $50 fee."),
        ("a one twenty-day trial", "a 20-day trial"),
    ]
    diffs = [verify_numbers(before, after) for before, after in changed]
    assert [diff.missing for diff in diffs] == [["1"], ["1:20"]]

    rows = [
        # After any other word "one" can be a count, and any other count is kept.
        ("the one fifty-dollar bill", "the one 50-dollar bill"),
        ("a two thirty-day trial", "a 2 30-day trial"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]
    assert (
        '("one-fifty-dollar fee" becomes "1:50-dollar fee"). So does "a" or "an" before a '
        'pair that opens with "one".'
    ) in " ".join((digitize.__doc__ or "").split())


def test_a_day_before_a_count_and_its_measure_joins_neither() -> None:
    loans = "On May twenty nineteen ten-year loans came due."
    changed = verify_numbers(loans, "In May 2019, 10-year loans came due.")
    assert (changed.missing, changed.added) == (["20", "19"], ["2019"])

    rows = [
        (loans, "On May 20 19 10-year loans came due."),
        ("May six twenty twenty-dollar bills", "May 6 20 20-dollar bills"),
        ("May one twenty thirty-day notices", "May 1 20 30-day notices"),
        ("May six twenty oh five-page reports", "May 6 2005-page reports"),
        ("May six twenty thirty minutes later", "May 6:20 30 minutes later"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]
    assert (
        "It is also the day before a pair of nineteen or twenty and a hyphenated measure "
        '("May six twenty ten-year loans" becomes "May 6 20 10-year loans").'
    ) in " ".join((digitize.__doc__ or "").split())


def test_a_count_of_hundreds_before_hundred_dollar_bills_is_one_number() -> None:
    packed = "We packed one hundred twenty-five hundred-dollar bills."
    changed = verify_numbers(packed, "We packed 100 bundles of 25 $100 bills.")
    assert (changed.missing, changed.added) == (["125"], ["100", "25"])

    counts = {
        "one hundred twenty-five": 125,
        "a hundred and five": 105,
        "one hundred fifty": 150,
        "two hundred and twenty one": 221,
        "one thousand two hundred forty-five": 1245,
        "two hundred": 200,
    }
    assert [digitize(f"{count} hundred-dollar bills") for count in counts] == [
        f"{value} 100-dollar bills" for value in counts.values()
    ]
    # With no bill or coin after it, the tail still opens the next number.
    assert digitize("one hundred five hundred-dollar fees") == "100 500-dollar fees"


def test_a_year_that_repeats_its_half_or_holds_a_hyphen_is_no_day_and_count() -> None:
    # Read as "20 20", the second would pass for a stutter, and its loss with it.
    changed = verify_numbers("May twenty twenty ten-year loans", "May 20, 10-year loans")
    assert (changed.missing, changed.added) == (["2020"], ["20"])

    rows = [
        ("May twenty twenty ten-year loans", "May 2020 10-year loans"),
        ("May twenty-nineteen ten-year loans", "May 2019 10-year loans"),
        ("May twenty one twenty ten-year loans", "May 21 20 10-year loans"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]
    assert (
        "A number that a hyphen joins to that pair, or that the pair repeats, is no day "
        '("May twenty twenty ten-year loans" becomes "May 2020 10-year loans").'
    ) in " ".join((digitize.__doc__ or "").split())


def test_a_worth_after_several_hundred_can_be_written_in_any_form() -> None:
    forms = ("$10.00", "US$10.00", "$  10", "10.00-dollar", "10-dollar", "10 dollar")
    spoken = "We had several hundred $10 bills."
    diffs = [verify_numbers(spoken, f"We had several hundred {form} bills.") for form in forms]
    assert [diff.missing + diff.reduced + diff.added for diff in diffs] == [[]] * len(forms)


def test_a_count_that_repeats_the_day_is_not_split_from_what_follows() -> None:
    # Split off, the count would pass for a stutter of the day, and its loss with it.
    changed = [
        ("On May twenty twenty five-dollar bills were stolen.", "On May 20, $5 bills were stolen."),
        (
            "On May twenty, twenty five-dollar bills were stolen.",
            "On May 20, $5 bills were stolen.",
        ),
        ("On May 20, twenty hundred-dollar bills were found.", "On May 20, $100 bills were found."),
        ("June twenty-one twenty one hundred-dollar bills", "June 21, $100 bills"),
        ("May two two ten-year loans", "May 2, 10-year loans"),
        ("May two, two ten-year loans", "May 2, 10-year loans"),
    ]
    diffs = [verify_numbers(before, after) for before, after in changed]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        (["$25"], ["$5"]),
        (["$25"], ["$5"]),
        (["$2000"], ["$100"]),
        (["$2100"], ["$100"]),
        (["2:10"], ["10"]),
        (["2:10"], ["10"]),
    ]

    rows = [
        # Any other count is split as it is anywhere else.
        ("May twenty one, twenty five-dollar bills", "May 21, 20 5-dollar bills"),
        ("May two, two hundred ten-dollar bills", "May 2, 200 10-dollar bills"),
        ("May sixteen, six ten-year loans", "May 16, 6 10-year loans"),
        # A unit still makes a range of the pair, and with no month a repeat is a stutter.
        ("May ten, ten fifteen minutes later", "May 10, 10 15 minutes later"),
        ("we hold two, two ten-year loans", "we hold 2, 2 10-year loans"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]
    assert (
        "A count that repeats the day right before it is not split from its measure or worth "
        '("May two two ten-year loans" becomes "May 2 2:10-year loans").'
    ) in " ".join((digitize.__doc__ or "").split())


def test_one_hundred_dollar_bills_after_a_quantifier_are_no_count_of_one() -> None:
    cut = verify_numbers(
        "several hundred one hundred-dollar bills", "several one hundred-dollar bills"
    )
    assert (cut.missing, cut.added) == (["$100"], ["100"])

    rows = [
        ("a few one hundred-dollar bills", "a few 100-dollar bills"),
        ("a few hundred one hundred-dollar bills", "a few hundred 100-dollar bills"),
        # Any other number right after a quantifier is split as it is anywhere else.
        ("a few twenty one-dollar bills", "a few 20 1-dollar bills"),
    ]
    assert [digitize(spoken) for spoken, _ in rows] == [written for _, written in rows]
