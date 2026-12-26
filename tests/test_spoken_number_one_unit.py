"""A "one" before a percent or dollar word is an amount the number check counts."""

from __future__ import annotations

import time

from scribe.cleanup import spoken_values, verify_numbers
from scribe.spoken_numbers import digitize


def test_a_one_before_percent_or_dollar_is_checked() -> None:
    cleaned = [
        ("up one percent", "up 1%"),
        ("up one per cent", "up 1%"),
        ("it costs one dollar", "it costs $1"),
        ("one dollars more", "$1 more"),
        ("one bucks more", "$1 more"),
        # A hyphen stands for the blank before the unit, as cleanup writes a modifier.
        ("a one percent raise", "a one-percent raise"),
        ("a two dollar bill", "a two-dollar bill"),
        ("a two dollar bill", "a two\u2010dollar bill"),
        ("a two dollar bill", "a two\u2011dollar bill"),
        ("a ten per cent cut", "a 10-per cent cut"),
        ("up point five percent", "up .5-percent"),
        # A hyphenated 100 after a quantifier heads a compound and takes no unit.
        ("a few hundred-dollar bills", "a few 100-dollar bills"),
        ("a hundred dollar bill", "a hundred-dollar bill"),
        ("a few five dollar bills", "a few 5-dollar bills"),
        ("a few one hundred dollar bills", "a few $100 bills"),
        # A "one" before any other word is still not counted.
        ("the one who left", "who left"),
        ("one of them left", "they left"),
        ("one per head", "per head"),
        ("one. Percent is the unit", "Percent is the unit"),
    ]
    diffs = [verify_numbers(before, after) for before, after in cleaned]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(cleaned)

    dropped = [
        verify_numbers("a one percent raise", "a raise"),
        verify_numbers("a few hundred-dollar bills", "a few bills"),
        verify_numbers("Several hundred-dollar bills", "Several bills"),
    ]
    assert [diff.missing for diff in dropped] == [["1%"], ["100"], ["100"]]

    # Only one hyphen with no blank beside it stands for the blanks before a unit.
    apart = [verify_numbers("five percent", written) for written in ("5 - percent", "5--percent")]
    assert [(diff.missing, diff.added) for diff in apart] == [(["5%"], ["5"])] * 2

    documented = " ".join((digitize.__doc__ or "").split())
    stated = (
        'a lone "one" directly before "percent", "per cent", "dollar", "dollars" or '
        '"bucks" is counted'
    )
    assert stated in documented


def test_a_hyphenated_100_apart_from_a_quantifier_takes_its_unit() -> None:
    pairs = [
        ("a few fifty, one hundred dollar bills", "a few 50, 100-dollar bills"),
        ("I have few. One hundred dollar bills help", "I have few. 100-dollar bills help"),
        ("a hundred percent stake", "100-percent stake"),
    ]
    diffs = [verify_numbers(before, after) for before, after in pairs]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(pairs)


def test_a_scaled_100_after_a_quantifier_keeps_its_hyphenated_unit() -> None:
    # The scale word makes one larger number of the 100, so the unit is its own.
    pairs = [
        ("a few hundred million-dollar homes", "a few 100 million-dollar homes"),
        ("several hundred thousand-dollar bonuses", "several 100 thousand-dollar bonuses"),
        ("a few hundred thousand-dollar bonuses", "a few 100K-dollar bonuses"),
        ("a couple hundred million-dollar homes", "a couple 100M-dollar homes"),
    ]
    diffs = [verify_numbers(before, after) for before, after in pairs]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(pairs)


def test_a_one_before_a_spaced_hyphen_and_a_unit_word_is_not_counted() -> None:
    # A hyphen with a blank beside it is a dash, so the "one" is still a pronoun.
    pairs = [
        ("He is the one, dollars don't scare him", "He is the one - dollars don't scare him"),
        ("He is the one - dollars don't scare him", "He is the one, dollars don't scare him"),
        ("the one, percent wise", "the one \u2011 percent wise"),
        ("the one, per cent wise", "the one - per cent wise"),
        ("the one, bucks aside", "the one- bucks aside"),
        ("the one, bucks aside", "the one -bucks aside"),
    ]
    diffs = [verify_numbers(before, after) for before, after in pairs]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(pairs)


def test_a_hyphenated_100_parted_from_a_quantifier_by_a_dash_takes_its_unit() -> None:
    # A hyphen with a blank beside it parts the two as a comma does.
    pairs = [
        ("We took a few, hundred-dollar bills mostly", "We took a few - 100-dollar bills mostly"),
        ("We took a few - a hundred-dollar bill each", "We took a few, a hundred-dollar bill each"),
        ("We took several, hundred-dollar bills", "We took several- 100-dollar bills"),
    ]
    diffs = [verify_numbers(before, after) for before, after in pairs]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(pairs)


def test_a_spoken_decimal_below_one_keeps_its_point_before_every_counted_unit() -> None:
    rows: list[tuple[str, str, list[str], list[str]]] = [
        ("up point one per cent", "up 0.1%", [], []),
        ("up point oh one per cent", "up 0.01%", [], []),
        ("down minus point one per cent", "down -0.1%", [], []),
        ("point one dollars a mile", "$0.10 a mile", [], []),
        ("a rate of point five-dollar steps", "a rate of $0.50 steps", [], []),
        ("point two five bucks a mile", "$0.25 a mile", [], []),
        ("up point one per cent", "up 1%", ["0.1%"], ["1%"]),
        ("point one dollars a mile", "$1 a mile", ["$0.1"], ["$1"]),
        ("point five bucks a mile", "$5 a mile", ["$0.5"], ["$5"]),
        # After a determiner, or before a dash, "point" is a noun.
        ("at that point one dollar was left", "at that point, $1 was left", [], []),
        ("point five - dollars are scarce", "point 5. Dollars are scarce", [], []),
    ]
    diffs = [verify_numbers(before, after) for before, after, _, _ in rows]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in rows
    ]


def test_a_written_decimal_with_no_zero_keeps_its_point_before_every_unit() -> None:
    rows: list[tuple[str, str, list[str], list[str]]] = [
        ("a .50-dollar fee", "a $0.50 fee", [], []),
        ("a .50 dollar fee", "a $0.50 fee", [], []),
        ("point five bucks each", ".5 bucks each", [], []),
        ("a .5K-dollar fee", "a $500 fee", [], []),
        ("point five thousand dollars", ".5 thousand dollars", [], []),
        ("a .50-dollar fee", "a $50 fee", ["$0.5"], ["$50"]),
        ("a $50 fee", "a .50\u2011dollar fee", ["$50"], ["$0.5"]),
        ("a .5K-dollar fee", "a $5K fee", ["$500"], ["$5000"]),
        ("a .5 thousand-dollar fee", "a $5,000 fee", ["$500"], ["$5000"]),
        ("point five thousand-dollar steps", "$5,000 steps", ["$500"], ["$5000"]),
        # With no unit a decimal still reads as before.
        ("a forty five caliber", "a .45-caliber", [], []),
        ("point five thousand people", ".5 thousand people", [], []),
    ]
    diffs = [verify_numbers(before, after) for before, after, _, _ in rows]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in rows
    ]


def test_a_unit_after_any_blank_the_one_is_counted_across_is_checked() -> None:
    # A no-break blank, or a hyphen in "per-cent", is no reason to lose the unit.
    blanks = ("\t", "\u00a0", "\u2009", "\u202f")
    kept = [
        *[(f"up one{blank}percent", "up 1%") for blank in blanks],
        *[(f"up one per{blank}cent", "up 1%") for blank in blanks],
        *[(f"up point one{blank}per{blank}cent", "up 0.1%") for blank in blanks],
        *[(f"it costs one{blank}dollar", "it costs $1") for blank in blanks],
        *[(f"up .5{blank}percent", "up 0.5%") for blank in blanks],
        ("up one per-cent", "up 1%"),
        # A dash parts "per" from "cent", as it parts a number from its unit.
        ("one per - cent", "per - cent"),
    ]
    diffs = [verify_numbers(before, after) for before, after in kept]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(kept)

    units = [f"one{blank}percent" for blank in blanks]
    units += [f"one per{blank}cent" for blank in (*blanks, "-", "\u2011")]
    lost = [verify_numbers(f"up {spoken}", "up 1") for spoken in units]
    assert [(diff.missing, diff.added) for diff in lost] == [(["1%"], ["1"])] * len(units)


def test_a_hyphenated_price_dropped_from_a_list_is_no_false_start() -> None:
    # "1-dollar" is said whole, so it is not the start of the "1.50" after it.
    listed = "We sell 1-dollar, 1.50-dollar and 2-dollar stamps"
    rows: list[tuple[str, str, list[str]]] = [
        (listed, "We sell 1.50-dollar and 2-dollar stamps", ["$1"]),
        ("a one-dollar, 1.50-dollar or 2-dollar stamp", "a $1.50 or $2 stamp", ["$1"]),
        ("a 5\u2011dollar 500-dollar pair", "a $500 pair", ["$5"]),
        (listed, "We sell $1, $1.50 and $2 stamps", []),
        # A repeat is still a stutter, and "minus" between two prices no sign.
        ("a two-dollar, two-dollar bill", "a $2 bill", []),
        ("the five-dollar minus three-dollar deal", "the $5 minus $3 deal", []),
    ]
    diffs = [verify_numbers(before, after) for before, after, _ in rows]
    assert [(diff.missing, diff.reduced, diff.added) for diff in diffs] == [
        (missing, [], []) for _, _, missing in rows
    ]


def test_a_price_dropped_from_before_a_longer_one_word_price_is_reported() -> None:
    # The longer price is one word, so what comes before it is no start of it.
    rows = [
        ("It costs 5 dollars, 500-dollar fees apply", "It costs little, 500-dollar fees apply"),
        ("$5, 500-dollar and 600-dollar fees", "500-dollar and 600-dollar fees"),
        ("5\u00a0dollar, 500\u00a0dollar fees", "500\u00a0dollar fees"),
    ]
    diffs = [verify_numbers(before, after) for before, after in rows]
    assert [(diff.missing, diff.added) for diff in diffs] == [(["$5"], [])] * len(rows)

    # A price said with plain blanks can be a start of the longer one, and a range is no unit.
    folded = [
        ("ten dollars, ten thousand dollars a month", "$10,000 a month"),
        ("$1, $100-$200 a month", "$100-$200 a month"),
    ]
    diffs = [verify_numbers(before, after) for before, after in folded]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(folded)


def test_a_dollar_amount_after_a_price_point_is_whole() -> None:
    pairs = [
        ("at that price point one dollar matters", "At that price point, $1 matters"),
        ("at this price point five dollars is a lot", "At this price point, $5 is a lot"),
        ("at a price point five thousand dollars lower", "at a price point $5,000 lower"),
        # Before a percent word it is still the decimal.
        ("they cut the price point one per cent", "they cut the price 0.1%"),
        ("they cut the price point five percent", "they cut the price 0.5%"),
    ]
    diffs = [verify_numbers(before, after) for before, after in pairs]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(pairs)


def test_an_underscore_in_the_text_is_no_mark_of_a_price() -> None:
    rows: list[tuple[str, str, list[str], list[str], list[str]]] = [
        ("Set it to 1_000", "Set it to 1_000_000", [], [], ["000"]),
        ("score 5_5 today", "score 5 today", [], ["5"], []),
        ("5, 500_watt motors", "500_watt motors", [], [], []),
        ("pin 10_ minus 5", "pin 10_ -5", [], [], []),
        # Nor is the character that does mark one, should the text hold it.
        ("1\ufdd0000", "1\ufdd0000\ufdd0000", [], [], ["000"]),
        ("5, 500\ufdd0 watts", "500\ufdd0 watts", [], [], []),
    ]
    diffs = [verify_numbers(before, after) for before, after, *_ in rows]
    assert [(diff.missing, diff.reduced, diff.added) for diff in diffs] == [
        (missing, reduced, added) for _, _, missing, reduced, added in rows
    ]


def test_a_spoken_sign_joins_its_amount_across_any_blank_or_hyphen() -> None:
    blanks = ("\t", "\u00a0", "\u2009", "\u202f", " \u00a0")
    kept = [
        *[(f"it was minus{blank}one{blank}percent", "it was -1%") for blank in blanks],
        *[(f"it was negative{blank}five dollars", "it was -$5") for blank in blanks],
        ("negative\u2011one\u2011percent", "-1%"),
        ("a negative\u2010five-dollar change", "a -$5 change"),
        ("a minus-two\u2011percent change", "a -2% change"),
        # After an amount or in a tolerance "minus" is still no sign.
        *[(f"ten{blank}minus{blank}five dollars", "10 minus $5") for blank in blanks],
        *[(f"5%{blank}minus{blank}3%", "5% minus 3%") for blank in blanks],
        *[(f"plus{blank}or{blank}minus{blank}5%", "plus or minus 5%") for blank in blanks],
        *[(f"plus{blank}minus{blank}five percent", "plus minus 5%") for blank in blanks],
        ("the five-dollar\u00a0minus\u00a0three-dollar deal", "the $5 minus $3 deal"),
    ]
    diffs = [verify_numbers(before, after) for before, after in kept]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(kept)

    signs = [f"minus{blank}one{blank}percent" for blank in blanks]
    signs += ["negative\u2011one\u2011percent", "minus\u2010one percent"]
    lost = [verify_numbers(f"it was {spoken}", "it was 1%") for spoken in signs]
    assert [(diff.missing, diff.added) for diff in lost] == [(["-1%"], ["1%"])] * len(signs)


def test_a_number_before_a_percentage_one_digit_longer_is_its_own_value() -> None:
    units = ("-percent", "\u2011percent", "-per cent", " percent", " per cent", "%")
    rows = [
        *[(f"On day 2, 20{unit} discounts begin.", f"20{unit} discounts begin.") for unit in units],
        ("two, twenty five percent of them", "25% of them"),
    ]
    diffs = [verify_numbers(before, after) for before, after in rows]
    assert [(diff.missing, diff.added) for diff in diffs] == [(["2"], [])] * len(rows)

    # Two characters longer without the sign, it is the value a false start began.
    folded = [
        *[(f"five, five hundred{unit} more", f"500{unit} more") for unit in units[:-1]],
        ("two, two point five percent", "2.5%"),
        ("On day 2, 20% discounts begin.", "On day 2, 20-percent discounts begin."),
    ]
    diffs = [verify_numbers(before, after) for before, after in folded]
    assert [(diff.missing, diff.added) for diff in diffs] == [([], [])] * len(folded)


def test_a_dollar_amount_after_a_point_that_may_be_a_noun_reads_as_no_decimal() -> None:
    rows: list[tuple[str, str, list[str], list[str]]] = [
        ("For each basis point one dollar is due", "For each basis point, $1 is due", [], []),
        ("each basis point five dollars more", "each basis point, $0.50 more", ["$5"], ["$0.5"]),
        ("each basis point one dollar more", "each basis point, $0.10 more", ["$1"], ["$0.1"]),
        # A dash parts the number from the noun before it, whatever the unit.
        ("Last point - one dollar is enough", "Last point, $1 is enough", [], []),
        ("Last point - one dollar is enough", "Last point, $0.10", ["$1"], ["$0.1"]),
        ("Last point - five per cent is enough", "Last point, 5% is enough", [], []),
        ("Last point - five percent is enough", "Last point, 5% is enough", [], []),
        # Any other word may make a noun of it: the number is whole, and a "one" uncounted.
        ("the breaking point five dollars", "the breaking point, $5", [], []),
        ("the breaking point five dollars", "the breaking point, $0.50", ["$5"], ["$0.5"]),
        ("the breaking point one dollar", "the breaking point, $0.10", [], ["$0.1"]),
        ("tipping point oh one dollars", "tipping $1", [], ["$1"]),
        # Where no noun can stand, or after a break, "point" opens a decimal.
        ("The rate is point one dollars a mile", "The rate is $0.10 a mile", [], []),
        ("it costs point oh five dollars", "it costs $0.05", [], []),
        ("it's point five dollars a mile", "it's $0.50 a mile", [], []),
        ("it\u2019s point five dollars a mile", "it\u2019s $5 a mile", ["$0.5"], ["$5"]),
        ("the seller's point five dollars", "the seller's point, $5", [], []),
        ("from point five to point six dollars", "from point 5 to $0.60", [], []),
        ("the rate, point five dollars", "the rate - point five dollars", [], []),
    ]
    diffs = [verify_numbers(before, after) for before, after, _, _ in rows]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in rows
    ]


def test_a_dash_before_thousand_ends_the_decimal() -> None:
    rows: list[tuple[str, str, list[str], list[str]]] = [
        ("point five - thousand dollars later", "five thousand dollars later", [], []),
        ("point five - thousand dollars later", "point, $5,000 later", [], []),
        ("point five - thousand per cent more", "point, 5,000% more", [], []),
        ("point five - thousand dollars later", "$500 later", ["$5000"], ["$500"]),
        ("point five thousand dollars", "$500", [], []),
    ]
    diffs = [verify_numbers(before, after) for before, after, _, _ in rows]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in rows
    ]


def test_a_thousand_percent_after_a_point_reads_alike_in_both_spellings() -> None:
    spoken = "the price point five thousand"
    rows: list[tuple[str, str, list[str], list[str]]] = [
        (f"{spoken} per cent fell", f"{spoken} percent fell", [], []),
        (f"{spoken} percent fell", "the price point, 5,000%, fell", [], []),
        (f"{spoken} per cent fell", "the price point, 5,000%, fell", [], []),
        (f"{spoken} per cent fell", "the price 500% fell", ["5000%"], ["500%"]),
        ("by point five thousand per cent", "by 500%", [], []),
        ("by point five thousand percent", "by 500%", [], []),
    ]
    diffs = [verify_numbers(before, after) for before, after, _, _ in rows]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in rows
    ]


def test_a_price_written_with_no_zero_after_its_sign_matches_either_way_it_was_said() -> None:
    rows: list[tuple[str, str, list[str], list[str]]] = [
        ("Pay a .50-dollar fee", "Pay a $.50 fee", [], []),
        ("Pay a .50 dollar fee", "Pay a $ .50 fee", [], []),
        ("it is point five dollars", "it is $.50", [], []),
        ("a $.50 fee", "a $0.50 fee", [], []),
        ("a \u20ac0.50 fee", "a \u20ac.50 fee", [], []),
        # "fifty cents" is a 50 with no unit, and "$.50" is how it is written.
        ("it is fifty cents", "it is $.50", [], []),
        ("fifty cents for 7 of them", "$.50 for them", ["7"], []),
        ("a .50-dollar fee", "a $.05 fee", ["$0.5"], ["$0.05"]),
        ("a $.50 fee", "a $50 fee", ["$0.5"], ["$50"]),
        ("a fifty dollar fee", "a $.50 fee", ["$50"], ["$0.5"]),
    ]
    diffs = [verify_numbers(before, after) for before, after, _, _ in rows]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in rows
    ]


def test_a_dollar_amount_after_a_point_named_by_two_words_reads_as_no_decimal() -> None:
    nouns = ("pick-up", "break down", "cross-over", "turn around", "negative", "minus")
    rows: list[tuple[str, str, list[str], list[str]]] = [
        *[(f"the {noun} point five dollars", f"the {noun} point, $5", [], []) for noun in nouns],
        *[(f"{noun} point one dollar", f"{noun} point, $0.10", [], ["$0.1"]) for noun in nouns],
        ("they spent point five dollars", "they spent $0.50", [], []),
        ("the tag says point five dollars", "the tag says $5", ["$0.5"], ["$5"]),
    ]
    diffs = [verify_numbers(before, after) for before, after, _, _ in rows]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in rows
    ]


def test_a_long_run_of_no_break_spaces_is_read_in_linear_time() -> None:
    def seconds(blank: str) -> float:
        text = f"up{blank * 8_000}one percent"
        took: list[float] = []
        for _ in range(3):
            # The thread's own time, which a busy host does not add to.
            started = time.thread_time()
            spoken_values(text)
            took.append(time.thread_time() - started)
        return min(took)

    # A search that starts again at every blank takes several hundred times the plain run.
    plain = seconds(" ")
    for blank in ("\u00a0", "\u2009", " \u00a0"):
        assert seconds(blank) < 50 * plain, ascii(blank)
