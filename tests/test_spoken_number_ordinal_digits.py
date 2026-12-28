from __future__ import annotations

from pathlib import Path

from scribe.cleanup import NumberDiff, chunk_turns, spoken_values, verify_numbers
from scribe.schema import Turn


def test_an_ordinal_written_in_digits_is_the_one_said_in_words() -> None:
    # One text has the ordinal in words and the other in digits: no difference, either way.
    same = [
        ("the tenth loan", "the 10th loan"),
        ("the 10th loan", "the tenth loan"),
        ("the twenty first century", "the 21st century"),
        ("October tenth", "October 10"),
        ("October 10", "October tenth"),
        ("October tenth", "October 10th"),
        ("on May tenth.", "on May 10."),
        ("the tenth loan", "the 10TH loan"),
    ]
    # A number left beside the ordinal is still checked, a day before its repeat included.
    beside = [
        ("October tenth ten-year loans", "October 10, 10-year loans"),
        ("October tenth, 2026", "October 10, 2026"),
        ("October ten, the tenth loan", "October 10, the loan"),
        ("the tenth loan and the 10th fee", "the tenth loan and the 10th fee"),
    ]
    # A changed or invented ordinal, and digits that are no ordinal or day, are still reported.
    added = {
        ("the tenth loan", "the 11th loan"): "11",
        ("the loan", "the 10th loan"): "10",
        ("the tenth", "May 10%"): "10%",
        ("the tenth", "May 10 %"): "10%",
        ("the tenth", "May 10-year"): "10",
        ("the tenth", "May 10:30"): "10:30",
        ("the tenth", "May 10.5"): "10.5",
        ("the tenth", "May 10,500"): "10500",
        ("the tenth", "may 10"): "10",
        ("the tenth", "Room 10"): "10",
        ("the tenth", "the 1,010th"): "1010",
        ("the tenth", "the 1.10th"): "1.10",
        ("the tenth", "the $10th"): "$10",
        ("the tenth", "the $ 10th"): "$10",
        ("the tenth", "minus 10th"): "-10",
        ("the tenth", "1-10th"): "1",
        ("5 and the tenth", "5/10th"): "10",
        ("the tenth", "May 10\u2010year"): "10",
        ("the tenth", "May 10\u2011year"): "10",
        ("the tenth", "the 10ths"): "10",
    }

    assert [verify_numbers(*pair) for pair in same] == [NumberDiff(checked=0)] * len(same)
    assert [verify_numbers(*pair) for pair in beside] == [NumberDiff(checked=1)] * len(beside)
    assert [verify_numbers(*pair).added for pair in added] == [[value] for value in added.values()]


def test_the_readme_says_an_ordinal_in_digits_is_no_difference() -> None:
    text = " ".join((Path(__file__).parent.parent / "README.md").read_text().split())

    assert (
        "An ordinal from 1st to 99th that one side has in words and the other in digits, "
        'as "tenth" and "10th" or "October tenth" and "October 10", is no difference.'
    ) in text


def test_a_percent_amount_or_time_is_no_ordinal() -> None:
    # A copy-edit can write a no-break space before "%" or after a currency sign.
    added = {
        ("the tenth", "May 10\u00a0%"): "10",
        ("the tenth", "the $\u00a010th"): "10",
        ("the tenth", "at 10:10th"): "10:10",
    }

    assert [verify_numbers(*pair).added for pair in added] == [[value] for value in added.values()]


def test_digits_that_are_no_ordinal_said_in_words_are_still_added() -> None:
    added = {
        ("the tenth loan", "the 10th loan and the 10th fee"): "10",
        ("the tenth", "the 5,10th"): "510",
        ("the tenth", "May 100"): "100",
        ("the tenth", "May 10am"): "10",
        ("the tenth", "LeMay 10"): "10",
    }

    assert [verify_numbers(*pair).added for pair in added] == [[value] for value in added.values()]


def test_the_end_of_a_longer_ordinal_is_not_the_ordinal_in_digits() -> None:
    changed = {
        ("the one hundred and tenth loan", "the 10th loan"): "10",
        ("the one-hundred-tenth loan", "the 10th loan"): "10",
        ("the two hundred and twenty first loan", "the 21st loan"): "21",
        ("the one thousand and first night", "the 1st night"): "1",
        ("the twenty tenth loan", "the 10th loan"): "10",
        ("the one sixty fifth wing", "the 65th wing"): "65",
        ("the one oh first wing", "the 1st wing"): "1",
        ("the two oh first wing", "the 1st wing"): "1",
    }
    # A "hundred" that sizes a quantifier, a "one" that counts and an "oh" that is no zero.
    same = [
        ("a few hundred third-party loans", "a few hundred 3rd-party loans"),
        ("one third-party loan", "one 3rd-party loan"),
        ("oh first we signed", "oh 1st we signed"),
    ]

    assert [verify_numbers(*pair).added for pair in changed] == [[at] for at in changed.values()]
    assert [verify_numbers(*pair[::-1]).missing for pair in changed] == [
        [at] for at in changed.values()
    ]
    assert [verify_numbers(*pair) for pair in same] == [NumberDiff(checked=0)] * len(same)


def test_an_amount_or_a_time_after_a_month_is_no_day() -> None:
    amounts = [
        "May 10\u20ac",
        "May 10 \u20ac",
        "May 10$",
        "May 10\u00a2",
        "May 10 \u00a5",
        "May 10 euros",
        "May 10 Pounds",
        "May 10 cents",
        "May 10 EUR",
        "May 10 basis points",
        "May 10 o'clock",
        "May 10 o\u2019clock",
        "May 10 a.m.",
        "May 10 PM",
        "the \u00a510th",
        "the \u00a5 10th",
    ]
    # An amount of its own after the day, a word that only begins like a unit, and a noun.
    same = [
        ("October tenth five million dollars", "October 10 $5 million"),
        ("October tenth EUR 5 million", "October 10 EUR 5 million"),
        ("October tenth central bank rate", "October 10 central bank rate"),
        ("the October tenth minutes", "the October 10 minutes"),
    ]

    assert [verify_numbers("the tenth", at).added for at in amounts] == [["10"]] * len(amounts)
    assert [verify_numbers(at, "the tenth").missing for at in amounts] == [["10"]] * len(amounts)
    assert [verify_numbers(*pair).added for pair in same] == [[]] * len(same)


def _reports(value: str, texts: list[str], said: str = "We plan for May tenth") -> None:
    """Each text holds a number that `said` has not, whichever of the two is the cleaned one."""
    assert [verify_numbers(said, text).added for text in texts] == [[value]] * len(texts)
    assert [verify_numbers(text, said).missing for text in texts] == [[value]] * len(texts)


def test_a_number_before_a_word_that_does_not_follow_the_ordinal_is_no_day() -> None:
    units = ["US dollars", "U.S. dollars", "Canadian dollars", "Swiss francs", "kroner", "people"]
    _reports("10", [f"We plan for May 10 {unit}" for unit in units])
    # Cleanup keeps the words and their order, less fillers and stutters.
    same = [
        ("On October tenth we met", "On October 10 we met"),
        ("On October tenth, um, you know, we met", "On October 10 we met"),
        ("On October tenth we we met", "On October 10, we met"),
        ("On October tenth. We met", "On October 10 we met"),
        ("On October tenth - we met", "On October 10 we met"),
        ("On October tenth so we met", "On October 10 - we met"),
        ("On October tenth, so we met", "On October 10, we met"),
        ("On October tenth so\n\nWe met", "On October 10\n\nWe met"),
        ("On October tenth so", "On October 10"),
        ("On May tenth US stocks fell", "On May 10 U.S. stocks fell"),
        ("On May tenth follow up calls", "On May 10 follow-up calls"),
        ("On May tenth Swiss francs rose", "On May 10 Swiss francs rose"),
        ("On May tenth third quarter results", "On May 10 3rd quarter results"),
        ("May 10 euros and the tenth loan", "May 10 euros and the 10th loan"),
    ]
    assert [verify_numbers(*pair).added for pair in same] == [[]] * len(same)
    assert [verify_numbers(*pair[::-1]).missing for pair in same] == [[]] * len(same)
    # An amount covers no ordinal that is gone, and an ordinal that is kept covers no amount.
    amounts = [
        ("the 10th loan and the tenth fee", "May 10 euros and the 10th loan"),
        ("the tenth people, May tenth", "the tenth people, May 10 people"),
    ]
    assert [verify_numbers(*pair).added for pair in amounts] == [["10"]] * len(amounts)


def test_a_day_that_the_other_text_has_in_digits_too_is_no_amount() -> None:
    # One ordinal only changes its digits, and another one of the same value its words.
    same = [
        (
            "On May 31st US stocks fell, by October thirty first",
            "On May 31 US stocks fell, by October 31st",
        ),
        ("On May 10, we met, by October tenth", "On May 10 we met, by October 10"),
    ]
    assert [verify_numbers(*pair).added for pair in same] == [[]] * len(same)
    assert [verify_numbers(*pair[::-1]).missing for pair in same] == [[]] * len(same)
    # The amount beside them is still one, also where the other text has the same amount.
    added = [
        ("the 10th loan, the tenth fee", "the 10th loan, the 10th fee, May 10 euros"),
        ("the tenth loan, May 10 euros", "the loan, May 10 euros, and May 10 euros"),
        ("the tenth", "the 10th people, May 10 people"),
        ("the one hundred and tenth people, the tenth loan", "the loan, May 10 people"),
    ]
    assert [verify_numbers(*pair).added for pair in added] == [["10"]] * len(added)


def test_a_time_with_a_blank_inside_am_or_pm_is_no_day() -> None:
    halves = ["p. m.", "a. m.", "P M", "a.\u00a0m."]
    _reports("10", [f"We plan for May 10 {half}" for half in halves])
    _reports("10", ["On May 10 a. m. a meeting began"], "On May tenth a meeting began")


def test_a_percent_sign_after_a_comma_or_blanks_makes_no_day() -> None:
    _reports("10%", ["We plan for May 10, percent", "We plan for May 10, %"])
    _reports("10", ["We plan for May 10 \u00a0%", "We plan for May 10,\u00a0%"])


def test_the_first_group_of_a_number_grouped_by_blanks_is_no_day() -> None:
    said = "On May tenth, 500 tickets were sold"
    blanks = "\u00a0\u2009\u202f"
    _reports("10", [f"On May 10{blank}500 tickets were sold" for blank in blanks], said)
    # A year has four digits, and a plain space groups none.
    same = [
        ("On October tenth, 2026", "On October 10\u00a02026"),
        ("On May tenth, 500 tickets were sold", "On May 10 500 tickets were sold"),
    ]
    assert [verify_numbers(*pair).added for pair in same] == [[]] * len(same)


def test_a_number_with_any_currency_sign_is_no_ordinal() -> None:
    signs = ["\u0e3f", "\u060b", "\u20bf", "\uffe6", "\U0001e2ff"]
    _reports("10", [f"We plan for the {sign}10th" for sign in signs])
    _reports("10", [f"We plan for the {sign}{blank}10th" for sign in signs for blank in " \u00a0"])
    _reports("10", [f"We plan for May 10{blank}{sign}" for sign in signs for blank in ("", " ")])


def test_one_before_an_ordinal_counts_where_the_digits_keep_it() -> None:
    same = [
        ("We hired one tenth-grade teacher", "We hired one 10th-grade teacher"),
        ("We read one nineteenth century novel", "We read one 19th century novel"),
    ]
    assert [verify_numbers(*pair) for pair in same] == [NumberDiff(checked=0)] * len(same)
    assert [verify_numbers(*pair[::-1]) for pair in same] == [NumberDiff(checked=0)] * len(same)
    # An ordinal that both texts have in words covers no other one, and "one tenth" can be 110th.
    _reports(
        "10",
        ["We hired one tenth-grade teacher and a 10th-grade aide"],
        "We hired a tenth-grade teacher and an aide",
    )
    _reports("10", ["the 10th loan"], "the one tenth loan")
    _reports("65", ["the one 65th wing"], "the one sixty fifth wing")
    longer = "the one hundred and tenth loan and the"
    assert verify_numbers(f"{longer} tenth fee", f"{longer} 10th fee").added == []


def test_a_hundred_that_sizes_a_quantifier_ends_no_ordinal_across_any_join() -> None:
    few = [f"A few{join}hundred" for join in (" ", "-", "\u00a0", " \u00a0", "\u2011")]
    same = [(f"{lead} third-party loans", f"{lead} 3rd-party loans") for lead in few]
    assert [verify_numbers(*pair).added for pair in same] == [[]] * len(same)
    _reports(
        "3",
        [f"{lead} third-party loans and 3rd-party fees" for lead in few],
        "A few hundred third-party loans and fees",
    )


def test_a_decimal_scaled_to_a_small_number_is_no_day() -> None:
    _reports("10", ["We plan for May 0.01K", "We plan for May 0.01 thousand"])
    _reports("10", ["We plan for May 0.1 hundred"])
    # Nothing else reads the number in another way.
    assert spoken_values("0.01K minus 5") == "10 minus 5"
    assert spoken_values("5\ufdd15") != "55"
    assert verify_numbers("0.01K, 10 loans", "10 loans") == NumberDiff(checked=1)
    assert verify_numbers("0.1 hundred percent", "10%") == NumberDiff(checked=1)
    assert verify_numbers("0.01K-dollar minus 5", "$10 minus 5") == NumberDiff(checked=2)


def test_a_month_and_its_day_can_have_any_one_line_blank_between() -> None:
    same = [
        (f"On October{blank}{day} we met", "On October 10 we met")
        for blank in ("\u00a0", "\u202f", " \u00a0")
        for day in ("tenth", "10")
    ]
    same += [
        ("On October tenth we met", "On October\u00a010 we met"),
        ("On October tenth we met", "On October \u00a010 we met"),
        ("October\u00a010, the tenth loan", "October 10, the loan"),
    ]
    assert [verify_numbers(*pair).drifted for pair in same] == [False] * len(same)
    _reports("10", ["We met in May\n\n10 of us"], "We met in May\n\ntenth of us")


def test_a_chunk_keeps_a_day_with_its_month() -> None:
    texts = {
        "We meet on October tenth for lunch.": ("tenth", "10"),
        "We meet on October 10 for lunch.": ("10", "tenth"),
        "We may meet October twenty first for lunch.": ("twenty first", "21"),
        "We meet on October ten for the tenth lunch.": ("tenth", "10th"),
    }
    for text, (said, written) in texts.items():
        turn = Turn(speaker="Speaker 1", text=text, start=0.0, end=1.0)
        for size in range(3, 9):
            pieces = [cut.text for chunk in chunk_turns([turn], max_words=size) for cut in chunk]
            cleaned = "\n\n".join(piece.replace(said, written) for piece in pieces)
            assert not verify_numbers(text, cleaned).drifted, pieces


def test_a_word_cut_off_and_said_again_after_a_day_is_a_stutter() -> None:
    same = [
        ("On October tenth w- we met", "On October 10 we met"),
        ("On October tenth W-we met", "On October 10 we met"),
        ("On October tenth th\u2011the, uh, th- the board met", "On October 10 the board met"),
        ("On October tenth we met", "On October 10 w- we met"),
    ]
    assert [verify_numbers(*pair).added for pair in same] == [[]] * len(same)
    assert [verify_numbers(*pair[::-1]).missing for pair in same] == [[]] * len(same)
    # A unit is no start of the word after it, and one with no hyphen is no cut-off word.
    amounts = ["On May 10 m- people left", "On May 10 p people left"]
    _reports("10", amounts, "On May tenth people left")


def test_a_quote_mark_after_a_day_does_not_end_its_phrase() -> None:
    marks = ["'", '"', "\u2019", "\u201d"]
    # The mark can be a foot or an inch, or put the unit in quotes.
    feet = [f"In May 10{mark} boards arrived" for mark in marks]
    quoted = [f"In May 10 {mark}boards arrived" for mark in ("'", '"', "\u2018", "\u201c")]
    _reports("10", [*feet, *quoted], "In May the tenth board arrived")
    same = [
        ('the "October tenth" call', 'the "October 10" call'),
        ("the October tenth call", "the \u201cOctober 10\u201d call"),
        ('He said "October tenth," and we left', 'He said "October 10", we left'),
        ('He said "October tenth"', 'He said "October 10"'),
        ("the October tenth's call", "the October 10's call"),
    ]
    assert [verify_numbers(*pair).added for pair in same] == [[]] * len(same)
    assert [verify_numbers(*pair[::-1]).missing for pair in same] == [[]] * len(same)


def test_a_count_before_an_equal_ordinal_is_no_stutter_of_it() -> None:
    said, written = "we hired third-party auditors", "we hired three 3rd-party auditors"
    # The date is the same in both texts, and its place does not matter.
    pairs = [
        (f"On May 3, {said}", f"On May 3, {written}"),
        (f"{said} on May 3", f"{written} on May 3"),
    ]
    assert [verify_numbers(*pair).added for pair in pairs] == [["3"]] * len(pairs)
    assert [verify_numbers(*pair[::-1]).reduced for pair in pairs] == [["3"]] * len(pairs)
    assert verify_numbers("ten tenth graders", "10 10th graders") == NumberDiff(checked=1)


def test_the_ordinal_put_in_words_is_the_one_before_the_same_word() -> None:
    # "10, 10" reads as a stutter in both texts, so its first number has to stay in digits.
    said = "On May 10, 10 people came to the tenth call"
    written = "On May 10, 10 people came to the 10th call"
    assert verify_numbers(said, written) == NumberDiff(checked=1)
    assert verify_numbers(written, said) == NumberDiff(checked=1)


def test_a_percent_or_currency_sign_in_both_texts_makes_no_day() -> None:
    # "\u2030" is a sign for a rate as "%" is, and a comma does not part it from its number.
    for sign in ("%", "\u00a0%", ", %", "\u2030", "\uff05", "\u20ac", "$"):
        said = f"The May tenth {sign} increase was disputed"
        written = f"The May 10 {sign} increase was disputed"
        assert len(verify_numbers(said, written).added) == 1, sign
        assert len(verify_numbers(written, said).missing) == 1, sign
    # The percentage is none in either text, however it is spaced.
    spaced = "In May 10 % of tenth graders passed", "In May 10% of 10th graders passed"
    assert verify_numbers(*spaced) == NumberDiff(checked=1)
    # A currency sign before a number belongs to that number.
    assert verify_numbers("May tenth $5 fees", "May 10 $5 fees") == NumberDiff(checked=1)


def test_the_next_speaker_does_not_say_the_word_after_a_day() -> None:
    turns = [
        ("a.m.", "Am I too late?"),
        ("euros", "Euros are fine."),
        ("euros", "e- Euros are fine."),
    ]
    for unit, reply in turns:
        for end in (".", "", '."', " ...", " e-"):
            said = f"The deadline is May tenth{end}\n\n{reply}"
            written = f"The deadline is May 10 {unit}.\n\n{reply}"
            assert verify_numbers(said, written).added == ["10"], (said, written)
        for end in (".", '."', "?\u201d"):
            words = f"The deadline is May tenth{end}\n\n{reply}"
            assert verify_numbers(written, words).missing == ["10"], (written, words)
    # A chunk can end between a day and its next word, and then no sentence ends there.
    split = "We meet on October tenth\n\nfor lunch."
    assert verify_numbers("We meet on October 10 for lunch.", split) == NumberDiff(checked=0)


def test_a_number_that_a_dash_joins_to_a_word_is_no_day() -> None:
    sizes = [f"We plan for May 10{dash}year loans" for dash in ("\u2013", "\u2014")]
    _reports("10", sizes)
    beside = verify_numbers("10 people on May tenth", "10 people on May 10\u2013year")
    assert beside.added == ["10"]
    # An en dash there is the hyphen of a size, also before the same word.
    _reports("10", ["In May 10\u2013year loans closed"], "In May the tenth year loans closed")
    # It is the "to" of a range before a month or a weekday, and an em dash is a pause.
    same = [
        ("from May tenth to June fifth", "from May 10\u2013June 5"),
        ("Monday, May tenth to Friday, May twelfth", "Monday, May 10\u2013Friday, May 12"),
        ("On May tenth, we met", "On May 10\u2014we met"),
        ("On May tenth, um, we met", "On May 10 \u2014 we met"),
    ]
    assert [verify_numbers(*pair) for pair in same] == [NumberDiff(checked=0)] * len(same)
    assert [verify_numbers(*pair[::-1]) for pair in same] == [NumberDiff(checked=0)] * len(same)


def test_a_suffix_before_a_sign_or_more_digits_makes_no_ordinal() -> None:
    signs = [
        "%",
        " %",
        ", %",
        "\u2030",
        " \u2030",
        "$",
        " $",
        "\u20ac",
        " \u20ac",
        "\u00b0",
        "\u2033",
    ]
    _reports("10", [f"We plan for the 10th{sign}" for sign in signs], "We plan for the tenth")
    # The digits after it are the end of a decimal, a time or a grouped number.
    for tail in (".5", ":30", ",000"):
        said, written = f"the tenth and {tail[1:]}", f"the 10th{tail}"
        assert verify_numbers(said, written).added == ["10"], written
        assert verify_numbers(written, said).missing == ["10"], written
    same = [
        ("the tenth-grade class", "the 10th-grade class"),
        ("the tenth/eleventh grade", "the 10th/eleventh grade"),
        ("the tenth, eleventh and twelfth", "the 10th, 11th & 12th"),
        ("the tenth to twelfth", "the 10th\u201312th"),
        ("the tenth's fee", "the 10th\u2019s fee"),
        ("by the tenth. (Not the ninth)", "by the 10th. (Not the 9th)"),
    ]
    assert [verify_numbers(*pair) for pair in same] == [NumberDiff(checked=0)] * len(same)
    assert verify_numbers("the tenth $5 fee", "the 10th $5 fee") == NumberDiff(checked=1)


def test_a_chunk_parts_no_amount_to_keep_it_with_a_month() -> None:
    uncut = [
        ("In May 10 million dollars were due.", 3),
        ("In May ten percent left.", 2),
        ("In May 10 % left early.", 2),
        # The day itself is too long for a chunk with its month.
        ("May twenty first was fine.", 2),
        ("We met in May twenty five of us did.", 2),
    ]
    for text, size in uncut:
        turn = Turn(speaker="Speaker 1", text=text, start=0.0, end=1.0)
        pieces = [cut.text for chunk in chunk_turns([turn], max_words=size) for cut in chunk]
        assert not verify_numbers(text, "\n\n".join(pieces)).drifted, pieces


def test_a_comma_put_before_an_amount_leaves_it_an_amount() -> None:
    same = [
        ("In May 10 euros covered the tenth loan.", "In May, 10 euros covered the 10th loan."),
        ("In May 10 a.m. was the tenth call.", "In May, 10 a.m. was the 10th call."),
        # The word after the day is dropped here, and no plain 2 stands before it.
        ("On October 2 so we met for a second.", "On October 2, we met."),
    ]
    assert [verify_numbers(*pair) for pair in same] == [NumberDiff(checked=1)] * len(same)
    assert [verify_numbers(*pair[::-1]).drifted for pair in same] == [False] * len(same)
    # An ordinal nobody said is still added beside the same edit.
    said = "In May 10 euros covered the loan."
    assert verify_numbers(said, "In May, 10 euros covered the 10th loan.").added == ["10"]


def test_a_filler_inside_a_stutter_after_a_day_is_skipped() -> None:
    same = [
        ("On October tenth w- uh, we signed.", "On October 10 we signed."),
        ("On October tenth th- um, th- you know, the board met", "On October 10 the board met"),
        ("On October tenth l- like it was said", "On October 10 it was said"),
    ]
    assert [verify_numbers(*pair) for pair in same] == [NumberDiff(checked=0)] * len(same)
    assert [verify_numbers(*pair[::-1]) for pair in same] == [NumberDiff(checked=0)] * len(same)
    # The word after the filler has to begin with the fragment, and be the same speaker's.
    _reports("10", ["On May 10 m- um, people left"], "On May tenth people left")
    said = "The deadline is May tenth e- um\n\nEuros are fine."
    assert verify_numbers(said, "The deadline is May 10 euros.\n\nEuros are fine.").added == ["10"]


def test_a_dash_before_more_digits_can_end_a_day() -> None:
    same = [
        ("Closed May tenth\u2013twelfth.", "Closed May 10\u201312th."),
        ("Closed May tenth through twelfth.", "Closed May 10\u201312th."),
    ]
    assert [verify_numbers(*pair) for pair in same] == [NumberDiff(checked=0)] * len(same)
    assert [verify_numbers(*pair[::-1]) for pair in same] == [NumberDiff(checked=0)] * len(same)
    paused = "On May tenth, twelve people came", "On May 10\u201412 people came"
    assert verify_numbers(*paused) == NumberDiff(checked=1)
    # Without a suffix the two ends can be an amount or a time of day.
    said = "The call is May tenth, eleven a.m."
    assert verify_numbers(said, "The call is May 10\u201311 a.m.").added == ["10"]
    assert verify_numbers("the tenth, 12 people", "May 10\u201312 people").added == ["10"]


def test_a_reply_says_no_word_after_a_day_that_cleanup_left_without_a_full_stop() -> None:
    said = "The deadline is May 10 a.m.\n\nAm I too late?"
    assert verify_numbers(said, "The deadline is May tenth\n\nAm I too late?").missing == ["10"]


def test_a_count_invented_before_an_ordinal_that_stays_in_digits_is_added() -> None:
    added = [
        ("we have 3rd-party loans", "we have three 3rd-party loans"),
        ("the third party and the 3rd party", "the 3rd party and three 3rd party"),
    ]
    assert [verify_numbers(*pair).added for pair in added] == [["3"]] * len(added)


def test_an_equal_day_before_a_stutter_stays_in_digits_beside_a_changed_word() -> None:
    lead = "On May 10, 10 people"
    same = [
        # A replaced name follows the ordinal, or an ordinal with the same next word is unchanged.
        (f"{lead} saw the tenth Ackmee show", f"{lead} saw the 10th Acme show"),
        (
            f"{lead} paid the 10th loan and the tenth loan",
            f"{lead} paid the 10th loan and the 10th loan",
        ),
    ]
    assert [verify_numbers(*pair).drifted for pair in same] == [False] * len(same)


def test_more_joins_after_an_ordinal_in_digits_are_no_difference() -> None:
    same = [
        ("from May tenth to June fifth", "from May 10\u2014June 5"),
        ("tenth plus graders", "10th+ graders"),
        ("the tenth\u2011grade class", "the 10th\u2011grade class"),
        ("the tenth\u2010grade class", "the 10th\u2010grade class"),
    ]
    assert [verify_numbers(*pair) for pair in same] == [NumberDiff(checked=0)] * len(same)


def test_a_chunk_ends_between_a_month_and_an_amount_but_not_a_day_in_digits() -> None:
    def cut(text: str, size: int) -> list[str]:
        turn = Turn(speaker="Speaker 1", text=text, start=0.0, end=1.0)
        return [piece.text for chunk in chunk_turns([turn], max_words=size) for piece in chunk]

    owed = "In May 10 million dollars were due."
    assert cut(owed, 3) == ["In May", "10 million dollars", "were due."]
    text = "We closed on October 10, the tenth loan."
    for size in range(2, 9):
        cleaned = "\n\n".join(cut(text, size)).replace("tenth", "10th")
        assert not verify_numbers(text, cleaned).drifted, cleaned


def test_a_sentence_that_ends_with_a_day_ends_a_turn_beside_a_chunk_cut() -> None:
    said = "The deadline is May 10 a.m.\n\nAm I too late or too early?"
    for end in (".", '."', "?\u201d "):
        written = f"The deadline is May tenth{end}\n\nAm I too late\n\nor too early?"
        assert verify_numbers(said, written).missing == ["10"], written
