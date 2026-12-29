"""A count equal to the size in the measure after it is no stutter."""

from __future__ import annotations

import time
from pathlib import Path

from scribe.cleanup import CleanupRequest, clean, strip_speaker_labels, verify_numbers
from scribe.schema import Turn
from tests.cleanup_fakes import FakeBackend

_README = Path(__file__).resolve().parent.parent / "README.md"
# Not "dollar": the amount fold reads it into its number ("$5") before this check.
_MEASURE_WORDS = ("day", "week", "month", "year", "page", "mile", "foot")


def test_a_count_equal_to_the_measure_after_it_is_no_stutter() -> None:
    lost = [
        ("ten ten-year loans", "10-year loans", "10"),
        ("five five page reports", "5-page reports", "5"),
        ("five five\u00a0Page reports", "5-page reports", "5"),
        *((f"five five-{word} plans", f"5-{word} plans", "5") for word in _MEASURE_WORDS),
    ]
    invented = [("five page reports", "five 5-page reports", "5")]
    same = [
        # Faithful rewrites: cleanup writes the count as a digit or adds the hyphen.
        ("ten ten-year loans", "10 10-year loans"),
        ("five five page reports", "five 5-page reports"),
        # Repeats that are still stutters.
        ("six, six, six", "6"),
        ("six, six, page two", "6, page 2"),
        ("six, six days", "6 days"),
    ]
    rows = [(before, after) for before, after, _ in lost + invented] + same
    diffs = [verify_numbers(before, after) for before, after in rows]
    assert [(diff.missing, diff.reduced, diff.added) for diff in diffs] == (
        [([], [value], []) for _, _, value in lost]
        + [([], [], [value]) for _, _, value in invented]
        + [([], [], [])] * len(same)
    )


def test_readme_says_a_count_before_its_measure_is_no_repeat() -> None:
    assert (
        "A number said twice running counts once, as a stutter, unless the second is the "
        'size in a measure: "ten ten-year loans" cleaned to "10-year loans" lists 10 there.'
    ) in " ".join(_README.read_text(encoding="utf-8").split())


def test_a_repeat_that_only_cleanup_ties_to_its_measure_is_not_added() -> None:
    faithful = [
        ("five five, uh, page reports", "five five-page reports"),
        ("three three er month terms", "three 3-month terms"),
        ("fifty fifty, like, mile runs", "fifty fifty-mile runs"),
        ("five five, page reports", "five five-page reports"),
        ("five five - page reports", "five five-page reports"),
        ("five five\npage reports", "five five-page reports"),
        ("five five p- page reports", "five five-page reports"),
        ("two two years old kids", "two two-year-old kids"),
        ("for 2024, 2024, year end results", "for 2024, 2024 year end results"),
    ]
    diffs = {row: verify_numbers(*row) for row in faithful}
    assert {row: diff.added for row, diff in diffs.items() if diff.drifted} == {}
    invented = [
        # More copies than were said, listed in the order of the cleaned text.
        ("five, five reports of a page", "five five-page reports, five more", ["5"]),
        ("five page reports", "five 5-page reports, nine", ["5", "9"]),
        # A stutter that no measure follows does not cover for a new number.
        ("We hired five, five people, half remote.", "We hired five people, five remote.", ["5"]),
    ]
    assert [verify_numbers(*row[:2]).added for row in invented] == [row[2] for row in invented]


def test_a_repeat_before_a_bare_word_that_is_no_measure_is_a_stutter() -> None:
    stutters = [
        # A calendar year before the bare word.
        ("By the twenty twenty, twenty twenty year end we grew.", "By the 2020 year end we grew."),
        ("in twenty twenty, twenty twenty year over year growth", "in 2020 year over year growth"),
        ("in 2024, 2024 year to date", "in 2024 year to date"),
        ("since 1998 1998 month end", "since 1998 month end"),
        # A word that opens a comparison of periods.
        ("up five, five year over year", "up 5 year over year"),
        ("up five, five week-on-week", "up 5 week-on-week"),
        ("we closed ten, ten month to date", "we closed 10 month to date"),
    ]
    assert {row: diff for row in stutters if (diff := verify_numbers(*row)).reduced} == {}
    lost = [
        ("two thousand, two thousand-year-old trees", "2000-year-old trees", "2000"),
        ("2024 2024\u2010page reports", "2024\u2010page reports", "2024"),
        ("2024 2024\u2011page reports", "2024\u2011page reports", "2024"),
        ("2100 2100 day streaks", "2100 day streaks", "2100"),
        ("five five day on call shifts", "5 day on call shifts", "5"),
    ]
    assert [verify_numbers(*row[:2]).reduced for row in lost] == [[row[2]] for row in lost]


def test_a_count_lost_before_a_filler_and_its_measure_is_reduced() -> None:
    fillers = ("um", "uh", "er", "like", "you know", "I mean", "uh, you know", "um um")
    lost = [
        ("We printed five five uh page reports.", "We printed five page reports."),
        ("five five, uh, page reports", "5-page reports"),
        *((f"five five {filler} page reports", "five page reports") for filler in fillers),
        *((f"five five, {filler}, page reports", "five page reports") for filler in fillers),
    ]
    assert {row: verify_numbers(*row).reduced for row in lost} == {row: ["5"] for row in lost}
    same = [
        ("five five, uh, page reports", "five five-page reports"),
        # Repeats that are still stutters: no measure follows the filler.
        ("six, six, uh, page two", "6, page 2"),
        ("six six, um, day one", "6, day one"),
        ("in 2024, 2024, uh, year end results", "in 2024 year end results"),
        ("in 2024 2024 uh year end results", "in 2024 year end results"),
        ("up five, five, uh, year over year", "up 5 year over year"),
        ("six, six, uh, people a day", "6 people a day"),
        ("at six, six, page the doctor", "at 6, page the doctor"),
    ]
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}


def test_readme_names_the_measures_a_count_is_kept_before() -> None:
    *words, last = _MEASURE_WORDS
    assert (
        f"The measures the check knows are {', '.join(words)} and {last}: in "
        '"ten ten-minute calls" the repeat still counts once.'
    ) in " ".join(_README.read_text(encoding="utf-8").split())
    known = {
        word
        for word in (*_MEASURE_WORDS, "minute", "hour", "inch", "pound")
        if verify_numbers(f"ten ten-{word} plans", f"10-{word} plans").reduced
    }
    assert known == set(_MEASURE_WORDS)


def test_a_count_that_cleanup_keeps_apart_from_its_measure_is_not_reduced() -> None:
    kept = [
        ("five five, uh, page reports", "five five, page reports"),
        ("five five uh page reports", "five five\npage reports"),
        ("two two-year-old kids", "two, two years old kids"),
        ("three three-foot boards", "three, three feet long boards"),
        ("two thousand, two thousand-year-old trees", "2000, 2000 year old trees"),
        # The last "five" is a false start of the 500, no lost count.
        ("five five uh page reports, five, five hundred", "five five, page reports, 500"),
    ]
    assert {row: diff for row in kept if (diff := verify_numbers(*row)).reduced} == {}


def test_a_stutter_elsewhere_hides_no_lost_or_invented_count() -> None:
    lost = verify_numbers("fifty fifty-page reports, split fifty fifty", "50-page reports, 50/50")
    assert (lost.missing, lost.reduced, lost.added) == ([], ["50"], [])
    new = verify_numbers("a fifty page report, split fifty fifty", "fifty 50-page reports, 50/50")
    assert (new.missing, new.reduced, new.added) == ([], [], ["50"])


def test_a_count_in_the_range_of_years_is_kept_before_its_measure() -> None:
    counts = {
        "two thousand two thousand": "2000",
        "two thousand, two thousand": "2000",
        "2000 2,000": "2000",
        "2,000 2000": "2000",
        "nineteen hundred nineteen hundred": "1900",
    }
    lost = {
        (f"We sold {pair} {noun}.", f"We sold {size}-{noun}."): size
        for pair, size in counts.items()
        for noun in ("page books", "mile passes", "foot cables", "year old trees")
    }
    # A digit group makes it a quantity, no year.
    lost["2000 2,000 day passes", "2000 day passes"] = "2000"
    lost["2,000 2000 day passes", "2000 day passes"] = "2000"
    lost["in 2020 2020-page books", "in 2020-page books"] = "2020"
    assert {row: verify_numbers(*row).reduced for row in lost} == {
        row: [size] for row, size in lost.items()
    }
    stutters = [
        ("in twenty twenty, twenty twenty page views rose", "in 2020 page views rose"),
        ("In May 2020, 2020 page views rose", "In May 2020 page views rose"),
        ("since 1998 1998, uh, foot traffic fell", "since 1998 foot traffic fell"),
        ("in 2020, 2020, 2020 page views rose", "in 2020 page views rose"),
        ("our 2020, 2020, 2020 year end", "our 2020 year end"),
        ("the 2024, 2024, uh, month end", "the 2024 month end"),
        # Cleanup can still tie the repeat to the word after it.
        ("two thousand two thousand day passes", "2000 2000-day passes"),
        ("in 2020, 2020 page views", "in 2020 2020-page views"),
    ]
    diffs = {row: verify_numbers(*row) for row in stutters}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}


def test_a_measure_word_that_sizes_nothing_leaves_a_stutter() -> None:
    tails = [
        "page the doctor",
        "page a nurse",
        "page Dr. Lee",
        "page Ms. Lee",
        "page us",
        "page everyone",
        "day of rest",
        "foot the bill",
        "page number two",
        "page number one",
        "page numbers two and three",
        "page no. 2",
        "page #2",
        "page two",
        "page two. We left",
        "day one",
        "day by day",
        "year after year",
    ]
    same = [
        (f"At six{comma} six{gap}{tail}.", f"At 6{end}{tail}.")
        for tail in tails
        for comma in ("", ",")
        for gap, end in ((" ", " "), (" uh ", " "), (", uh, ", ", "))
    ]
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}
    # Nothing tells that "page Kim" is no measure; a copy elsewhere is new all the same.
    invented = [
        (f"{before} Send nurses.", f"{after} Send 6 nurses.")
        for before, after in [
            *same,
            ("At six, six, uh, page Kim.", "At 6, page Kim."),
            ("six six-day trips, at six, six page two.", "six 6 day trips, at 6, page two."),
        ]
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["6"] for row in invented}
    jobs = "two thousand two thousand-month jobs.", "2000 2000 month jobs. Send 2000 nurses."
    assert verify_numbers(*jobs).added == ["2000"]
    lost = [
        ("three three day a week jobs", "3 day a week jobs", "3"),
        ("three three-day every other week shifts", "3-day every other week shifts", "3"),
        ("five five year US bonds", "5 year US bonds", "5"),
        ("five five page IT and MS Word manuals", "5 page IT and MS Word manuals", "5"),
        ("five five page MS Word manuals", "5 page MS Word manuals", "5"),
        ("three three day two person trips", "3 day 2 person trips", "3"),
    ]
    assert {row: verify_numbers(*row[:2]).reduced for row in lost} == {
        row: [row[2]] for row in lost
    }


def test_a_measure_word_of_another_phrase_hides_no_lost_or_invented_count() -> None:
    apart = [
        ".\n\nHave a nice day.",
        ".\n\nPage reports are due.",
        " every day",
        ", every single, uh, day",
        ", day by day",
        ". Have a nice day.",
    ]
    lost = [
        row
        for end in apart
        for row in (
            (f"fifty fifty-page reports, split fifty fifty{end}", f"50-page reports, 50/50{end}"),
            (f"fifty fifty-page reports for fifty, fifty{end}", f"50-page reports for 50{end}"),
        )
    ]
    # Here the repeat could be tied to "page", but both texts keep it apart.
    due = ". Page reports are due."
    lost.append((f"fifty fifty-page reports, 50/50{due}", f"50-page reports, 50/50{due}"))
    diffs = {row: verify_numbers(*row) for row in lost}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == {
        row: ([], ["50"], []) for row in lost
    }
    invented = [
        row
        for end in apart
        for row in (
            (f"a fifty page report, split fifty fifty{end}", f"fifty 50-page reports, 50/50{end}"),
            (f"a fifty page report for fifty, fifty{end}", f"fifty 50-page reports for 50{end}"),
        )
    ]
    invented += [
        (f"a fifty page report, 50/50{due}", f"fifty 50-page reports, 50/50{due}"),
        ("a fifty page report for 50, 50 sort of every day", "50 50-page reports for 50 every day"),
    ]
    diffs = {row: verify_numbers(*row) for row in invented}
    assert {row: (diff.missing, diff.reduced, diff.added) for row, diff in diffs.items()} == {
        row: ([], [], ["50"]) for row in invented
    }
    # Words that cleanup took out before the measure word are no phrase of their own.
    faithful = [
        ("five five, let's see, page reports", "five five-page reports"),
        ("five five uhm page reports, uh, every day", "five five-page reports every day"),
        ("five five. Page reports", "five five-page reports"),
        ("six six-page reports, six, six a day", "six 6-page reports, 6 a day"),
        ("five uh five page reports", "five five page reports"),
        ("We need five five-page reports.", "We need five. Five-page reports."),
    ]
    diffs = {row: verify_numbers(*row) for row in faithful}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}


def test_a_count_lost_before_a_filler_and_two_measures_is_reduced() -> None:
    lost = [
        ("We booked three three, uh, day two-night trips.", "We booked 3-day 2-night trips."),
        ("three three um day two\u2011night trips", "3-day 2-night trips"),
        ("three three, uh, day one-night trips", "3-day one-night trips"),
        ("three three, uh, week 12-class courses", "3-week 12-class courses"),
    ]
    assert {row: verify_numbers(*row).reduced for row in lost} == {row: ["3"] for row in lost}
    same = [
        ("six, six, uh, page 12-13", "6, page 12-13"),
        ("six, six, uh, page 12", "6, page 12"),
        ("three three day two - person trips", "three 3-day two-person trips"),
    ]
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}


def test_the_same_words_elsewhere_make_no_faithful_cleanup_an_added_count() -> None:
    faithful = [
        ("Turn the page. Five five, the, page reports.", "Turn the page. Five five-page reports."),
        ("Uhm page two. Six six uhm page reports.", "Uhm page two. Six 6-page reports."),
    ]
    diffs = {row: verify_numbers(*row) for row in faithful}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}


def test_a_cut_between_chunks_parts_no_repeat_from_its_measure() -> None:
    # The count, its measure and any word between them fit the ceiling.
    texts = [
        ("We need five five page reports.", 3),
        ("We need five five, uh, page reports today.", 4),
        ("We need five five-page reports.", 3),
        ("At six, six page the doctor right away.", 3),
        ("See section six, six page two for details.", 3),
    ]
    for text, fewest in texts:
        for max_words in range(fewest, 8):
            request = CleanupRequest(turns=[Turn(speaker="A", start=0, end=1, text=text)])
            cleaned = clean(request, FakeBackend(), max_words=max_words).text
            diff = verify_numbers(text, strip_speaker_labels(cleaned, ["A"]))
            found = (diff.missing, diff.reduced, diff.added)
            assert (text, max_words, found) == (text, max_words, ([], [], []))


def test_a_letter_or_name_after_the_measure_word_keeps_the_size() -> None:
    nouns = ["year A-rated bonds", "day A/B tests", "year the-works plans", "page A and B forms"]
    nouns += ["day The Hague trips", "mile of-road runs"]
    lost = [
        (f"We sold five five {noun}.", f"We sold 5{join}{noun}.") for noun in nouns for join in "- "
    ]
    assert {row: verify_numbers(*row).reduced for row in lost} == {row: ["5"] for row in lost}
    same = [(f"We sold five five {noun}.", f"We sold 5 5-{noun}.") for noun in nouns]
    same += [("At five, five page a nurse.", "At 5 page a nurse.")]
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}


def test_a_numbered_reference_inside_a_sentence_leaves_a_stutter() -> None:
    tails = ["for details", "and page three", "shows the plan", "today", "- see below", "of it"]
    same = [
        (f"See section six, six {word} {number} {tail}.", f"See section 6, {word} {number} {tail}.")
        for tail in tails
        for word, number in (("page", "two"), ("day", "one"), ("week", "12"))
    ]
    # A hyphen in either text shows that the number sizes the word after it.
    same.append(("three three day two meal plans", "three 3-day 2-meal plans"))
    same.append(("three three-day two-meal plans", "three 3 day 2 meal plans"))
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}
    lost = [
        ("three three day two meal plans", "3-day 2-meal plans", "3"),
        ("three three day one meal plans", "3-day 1-meal plans", "3"),
        ("three three day two night trips", "3 day 2 night trips", "3"),
        ("three three day two-meal plans", "3 day 2-meal plans", "3"),
        ("five five year 3% notes", "5 year 3% notes", "5"),
    ]
    assert {row: verify_numbers(*row[:2]).reduced for row in lost} == {
        row: [row[2]] for row in lost
    }


def test_a_filler_before_two_measures_with_no_hyphen_hides_no_lost_count() -> None:
    lost = [
        (f"We booked three three{filler}day two {noun}.", f"We booked {cleaned}.")
        for filler in (", uh, ", " um ", ", you know, ")
        for noun, cleaned in (
            ("night trips", "3-day 2-night trips"),
            ("night trips", "3 day 2 night trips"),
            ("person trips", "3-day two-person trips"),
            ("meal plans", "3-day 2-meal plans"),
        )
    ]
    assert {row: verify_numbers(*row).reduced for row in lost} == {row: ["3"] for row in lost}
    same = [
        ("See six, six, uh, page two for details.", "See 6, page 2 for details."),
        ("three three, uh, day two night trips", "three 3-day 2-night trips"),
    ]
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}


def test_a_stutter_before_a_reference_hides_no_invented_count_of_another_turn() -> None:
    stutters = [
        ("See chapter five, five, page two.", "See chapter 5, page 2."),
        ("See chapter five, five, pages two and three.", "See chapter 5, pages 2 and 3."),
        ("See chapter five, five, see page two.", "See chapter 5, see page 2."),
        ("At five, five, page Kim.", "At 5, page Kim."),
        ("At five, five, we page Kim.", "At 5 we page Kim."),
        ("For five, five people, a page.", "For 5 people, a page."),
    ]
    invented = [
        (f"{said}\n\nFive-page summaries are due.", f"{kept}\n\nFive 5-page summaries are due.")
        for said, kept in stutters
    ]
    diffs = {row: verify_numbers(*row) for row in invented}
    assert {row: (diff.missing, diff.reduced, diff.added[-1:]) for row, diff in diffs.items()} == {
        row: ([], [], ["5"]) for row in invented
    }
    # The other text ties the number to one measure, so one repeat can be its count.
    two = "We need five five, page reports. At five, five, page Kim."
    assert verify_numbers(two, "We need 5 5-page reports. At 5, page Kim.").added == []
    assert verify_numbers(two, "We need 5 5-page reports. At 5, page Kim. Send 5.").added == ["5"]


def test_a_count_of_two_thousand_is_no_calendar_year() -> None:
    lost = {
        (f"{start} {pair} {noun}.", f"{start} {size}{join}{noun}."): size
        for pair, size in (
            ("two thousand two thousand", "2000"),
            ("nineteen hundred, nineteen hundred", "1900"),
        )
        for start in ("They fit in", "We sold", "After")
        for noun in ("page binders", "day passes", "year leases", "mile trips", "month plans")
        for join in "- "
    }
    # The hyphen that cleanup writes tells a size in the range of years from a year.
    lost["They fit in 2020 2020 page binders.", "They fit in 2020-page binders."] = "2020"
    lost["We sold 1950, 1950, uh, day passes.", "We sold 1950-day passes."] = "1950"
    lost["since 2020 2020 year old trees", "since 2020-year-old trees"] = "2020"
    assert {row: verify_numbers(*row).reduced for row in lost} == {
        row: [size] for row, size in lost.items()
    }
    stutters = [
        ("by the two thousand, two thousand year end", "by the 2000 year end"),
        ("our 2024, 2024 year plan", "our 2024 year plan"),
        ("in 2020, 2020 page views; a 2020 page book", "in 2020 page views; a 2020-page book"),
    ]
    diffs = {row: verify_numbers(*row) for row in stutters}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}
    invented = "in 2020, 2020 page views", "in 2020 page views. A 2020-page book is due."
    assert verify_numbers(*invented).added == ["2020"]


def test_a_hyphen_before_a_comparison_of_periods_leaves_a_stutter() -> None:
    stutters = [
        ("up five, five-year over year", "up 5 year over year"),
        ("we closed ten, ten-month to date", "we closed 10 month to date"),
        ("in 2024, 2024-year to date", "in 2024 year to date"),
        ("three three-day-to-day shifts", "3 day-to-day shifts"),
        ("up five, five year over year", "up 5-year over year"),
        ("up five, five\u2011week\u2011on\u2011week", "up 5 week on week"),
    ]
    diffs = {row: verify_numbers(*row) for row in stutters}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}
    lost = [
        ("three three-day every day shifts", "3-day every day shifts", "3"),
        ("five five-year year-over-year plans", "5-year year-over-year plans", "5"),
    ]
    assert {row: verify_numbers(*row[:2]).reduced for row in lost} == {
        row: [row[2]] for row in lost
    }


def test_a_hyphen_to_the_measure_shows_a_size_before_another_number() -> None:
    nouns = ["year 2024 bonds", "day two dog walks", "day 24/7 passes", "year the Fed bonds"]
    lost = [(f"We sold five five {noun}.", f"We sold 5-{noun}.") for noun in nouns]
    assert {row: verify_numbers(*row).reduced for row in lost} == {row: ["5"] for row in lost}
    same = [(f"We sold five five {noun}.", f"We sold 5 5-{noun}.") for noun in nouns]
    same += [(f"We sold five five-{noun}.", f"We sold 5 5 {noun}.") for noun in nouns]
    same += [(f"We sold five five uhm {noun}.", f"We sold 5 5-{noun}.") for noun in nouns]
    # The word the hyphen joins has to be next to the repeat to make it a size.
    said = "A five, let me see, day trip. At five, five people came every day."
    same.append((said, "A 5-day trip. At 5 people came every day."))
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}
    # The hyphen has to be new: here the size comes from words said in another turn.
    invented = [
        (f"{said}\n\n{pages} are due.", f"{kept}\n\nFive 5-page summaries are due.")
        for said, kept in (
            ("See chapter five, five page two.", "See chapter 5, page 2."),
            ("At five, five page the doctor.", "At 5 page the doctor."),
        )
        for pages in ("Summaries of five pages", "Five-page summaries")
    ]
    invented.append(("At five, five page Kim.", "At 5, page Kim. Write a 5-page memo."))
    # One new tie stands for one repeat, so the second stutter covers no new count.
    said = "We need five five, page reports. At five, five, page Kim. A five page memo."
    invented.append((said, "We need 5 5-page reports. At 5, page Kim. Five 5-page memos."))
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["5"] for row in invented}


def test_a_kept_count_and_a_stutter_before_two_measures_report_nothing() -> None:
    # Cleanup drops the hyphen of the count, and ties the stutter to the word after it.
    count = "We sold five five-year 2024 bonds.", "We sold 5 5 year 2024 bonds."
    stutters = [
        ("Five, five, page reports are due.", "5 page reports are due."),
        ("At five, five, page Kim.", "At 5 page Kim."),
        ("For five, five, day passes.", "For 5 day passes."),
    ]
    same = [(f"{count[0]} {said}", f"{count[1]} {kept}") for said, kept in stutters]
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}
    # The count is still listed when cleanup drops it.
    lost = [(f"{count[0]} {said}", f"We sold 5-year 2024 bonds. {kept}") for said, kept in stutters]
    assert {row: verify_numbers(*row).reduced for row in lost} == {row: ["5"] for row in lost}


def test_a_hyphen_added_to_a_single_number_makes_no_stutter_elsewhere_a_size() -> None:
    same = [
        ("A five year 2024 bond. At five, five years in.", "A 5-year 2024 bond. At 5 years in."),
        ("Six, six day two. A six day 24/7 pass.", "6, day 2. A 6-day 24/7 pass."),
        ("A six day 24/7 pass. Six, six, uh, day two.", "A 6-day 24/7 pass. 6, day 2."),
        ("A five page the-works memo. Five, five pages.", "A 5-page the-works memo. 5 pages."),
        ("A five uh year 2024 bond. At five, five years in.", "A 5-year 2024 bond. At 5 years in."),
        # The hyphen that cleanup drops shows no new size either.
        ("A five-year 2024 bond. At five, five years in.", "A 5 year 2024 bond. At 5, 5 years in."),
    ]
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}


def test_a_count_is_compared_with_the_same_phrase_of_the_other_text() -> None:
    same = [
        # Cleanup drops the hyphen of one phrase and ties the count of another to its measure.
        (
            "A five-page 2024 memo. We sold five five page 2024 bonds.",
            "A 5 page 2024 memo. We sold 5 5-page 2024 bonds.",
        ),
        (
            "We sold five, five page US bonds. A five-page 2024 memo.",
            "We sold 5 5-page US bonds. A 5 page 2024 memo.",
        ),
        (
            "A five-page 2024 memo. We sold five five, page US bonds.",
            "A 5 page 2024 memo. We sold 5 5 page US bonds.",
        ),
        (
            "A five-year 2024 note. We sold five five, uh, year the Fed bonds.",
            "A 5 year 2024 note. We sold 5 5-year the Fed bonds.",
        ),
    ]
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}
    # The same words with a stutter in the first phrase: the count of the second is new.
    invented = [
        (
            "At five, five page 2024. A five-page 2024 memo.",
            "At 5 page 2024. Five 5-page 2024 memos.",
        ),
        (
            "A five-page 2024 memo. At five, five page 2024.",
            "Five 5-page 2024 memos. At 5 page 2024.",
        ),
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["5"] for row in invented}


def test_a_comma_that_cleanup_puts_before_a_measure_word_hides_no_lost_count() -> None:
    bonds = "We sold five five year 2024 bonds. A five year 2024 note.", "A 5 year 2024 note."
    lost = [
        (f"{bonds[0]} {said}", f"We sold 5-year 2024 bonds. {bonds[1]} {kept}")
        for said, kept in (
            ("At five, five years in.", "At 5, years in."),
            ("For five, five, uh, years.", "For 5, years."),
        )
    ]
    # A stutter that cleanup keeps is no size, so it does not stand for the lost count.
    lost.append(
        ("At five five years in. We sold five five-year plans.", "At 5, 5 years in. 5 year plans.")
    )
    assert {row: verify_numbers(*row).reduced for row in lost} == {row: ["5"] for row in lost}
    kept_count = "At five, five, pages came. We sold five, five-page 2024 memos."
    invented = "At 5 pages came. We sold 5 5 page 2024 memos. Send 5 nurses."
    assert verify_numbers(kept_count, invented).added == ["5"]


def test_a_measure_word_that_cleanup_drops_leaves_the_ties_to_count() -> None:
    # The dropped "the day" is the first measure word after a number, so no phrases pair up.
    same = [
        ("We need five five, the day, page reports.", "We need five 5-page reports."),
        (
            "At five, five page Dr. Lee. A five, the day, page memo.",
            "At 5 page Dr. Lee. 5 page memo.",
        ),
        # Commas on both sides are those of a stutter, also where cleanup ties the word.
        ("We need a five, five, page report.", "We need a 5-page report."),
    ]
    diffs = {row: verify_numbers(*row) for row in same}
    assert {row: diff for row, diff in diffs.items() if diff.reduced or diff.drifted} == {}
    met = "At five, five, the day we page Kim. A five page memo."
    invented = [
        (met, "At 5 we page Kim. Five 5-page memos."),
        (
            f"We need five five, the day, page reports. {met}",
            "We need 5 5-page reports. At 5 we page Kim. Five 5-page memos.",
        ),
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["5"] for row in invented}


def test_a_sentence_end_between_a_count_and_its_equal_size_adds_no_number() -> None:
    faithful = [
        ("Meet at five five page reports are due.", "Meet at 5. 5-page reports are due."),
        ("Is it five five page reports are due.", "Is it 5? 5-page reports are due."),
        ("They want six six month plans are out.", "They want 6. Six-month plans are out."),
        ("See five five page reports now.", "See 5! 5-page reports now."),
    ]
    drifted = {row: verify_numbers(*row) for row in faithful}
    assert {row: diff.added for row, diff in drifted.items() if diff.drifted} == {}
    invented = [
        # One number was said, or fewer pairs than the cleaned text has.
        ("Meet at five page reports are due.", "Meet at 5. 5-page reports are due.", ["5"]),
        (
            "Meet at five five page reports are due.",
            "Meet at 5. 5-page reports are due. Bring 5.",
            ["5"],
        ),
        # A stutter covers no new number of a later sentence.
        ("At six, six, page Kim.", "At 6, page Kim. Send 6 nurses.", ["6"]),
        ("At six, six, page Kim.", "At 6. 6-day passes, page Kim.", ["6"]),
        # No hyphen shows the size, or what parts the two is no sentence end.
        ("Meet at five five page reports.", "Meet at 5. 5 page reports.", ["5"]),
        ("Meet at five five page reports.", "Meet at 5; 5-page reports.", ["5"]),
        # The spoken repeat does not stand next to the same measure word.
        ("We need five five, the day, page reports.", "We need 5. 5-page reports.", ["5"]),
        ("They want six six day passes.", "They want 6. 6-page passes.", ["6"]),
        # The value next to the measure word is no repeat, and the repeat is elsewhere.
        (
            "We need five five, the day, page reports and five page binders.",
            "We need 5. 5-page reports and 5-page binders.",
            ["5"],
        ),
        # With no blank after the sentence end, a comma would make one number of the two.
        ("Is it five five page reports?", "Is it 5?5-page reports?", ["5"]),
    ]
    assert [verify_numbers(*row[:2]).added for row in invented] == [row[2] for row in invented]
    # A sentence end between two values stays, so the first is no false start of the second.
    parted = verify_numbers(
        "Dial 1. Then dial 1. We want 100 100 page reports.", "Dial 1. 100-page reports."
    )
    assert (parted.missing, parted.reduced) == ([], ["1", "100"])
    # A sentence end that was spoken parts two values, so one of them is still lost.
    assert verify_numbers(
        "Meet at five. Five page reports.", "Meet at 5-page reports."
    ).reduced == ["5"]


def test_readme_says_a_sentence_end_before_a_size_adds_no_number() -> None:
    assert (
        "A sentence end that cleanup puts between a count and its equal size adds no number "
        'where a hyphen ties the size: "five five page reports" cleaned to "5. 5-page reports".'
    ) in " ".join(_README.read_text(encoding="utf-8").split())


def test_a_stutter_elsewhere_adds_no_count_before_an_equal_size() -> None:
    forms = "We have a 6-page memo. Then we need 6. 6-page forms."
    invented = [
        ("We have a six, six page memo. Then we need six page forms.", forms),
        ("We have a six, six, six page memo. Then we need six page forms.", forms),
        (
            "We need six page reports and six six page memos.",
            "We need 6. 6-page reports, 6-page memos.",
        ),
        # The second six was not said next to the measure word.
        ("We have a six, six page memo. Then we need forms for six.", forms),
        # Cleanup dropped a phrase, and one of those said has no count.
        (
            "See six six page forms, six six page memos and a six page card.",
            "See 6. 6-page forms and a 6. 6-page card.",
        ),
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["6"] for row in invented}
    faithful = [
        ("See six six page forms and a six page memo.", "See 6. 6-page forms and a 6-page memo."),
        ("See a six page memo and six six page forms.", "See a 6-page memo and 6. 6-page forms."),
        # Cleanup dropped a phrase, and each one said has the count.
        (
            "See six six page forms, six six page memos, six six page cards.",
            "See 6. 6-page forms. 6. 6-page cards.",
        ),
    ]
    assert {row: diff for row in faithful if (diff := verify_numbers(*row)).drifted} == {}


def test_a_stutter_of_another_speaker_adds_no_count_before_an_equal_size() -> None:
    due = "Meet at 6. 6-page forms are due."
    invented = [
        (
            "At six, six page the doctor.\n\nMeet at six. Forms are due.",
            f"At 6, page the doctor.\n\n{due}",
        ),
        (
            "At six, six page the doctor. Meet at six. Forms are due.",
            f"At 6, page the doctor. {due}",
        ),
        ("Get six, six page forms.\n\nMeet at six. Forms are due.", f"Get 6, page forms.\n\n{due}"),
        # Cleanup dropped the stutter, and no number was said in the other place.
        (
            "At six, six page the doctor. Forms are due.",
            "Page the doctor. 6. 6-page forms are due.",
        ),
        # A pair that was said makes no room for one that was not.
        (
            "Send six men. Get six six page forms. Meet at six. Cards are due.",
            "Send men. Get 6. 6-page forms. Meet at 6. 6-page cards are due.",
        ),
        # The stutter in the place of the second pair stands before no measure word.
        (
            "Send six six day passes. At six, six, page Kim. Get six six day passes.",
            "Send 6. 6-day passes. At 6. 6-day passes, page Kim. Get passes.",
        ),
        # The pair was said, and only the last number is new.
        (
            "Get six six page forms. Send six men.",
            "Get 6. 6-page forms. Send 6 men. Bring 6.",
        ),
        # Two values that were said apart are no repeat, or the new number would be hidden.
        (
            "Meet at six. Six page forms are due. Get six six page cards.",
            "Meet at 6. 6-page forms are due. Get 6-page cards. Bring 6.",
        ),
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["6"] for row in invented}
    faithful = [
        # A pair said as two values stays apart beside one said as a repeat.
        (
            "Meet at six. Six page forms are due. Then six six page cards.",
            "Meet at 6. 6-page forms are due. Then 6. 6-page cards.",
        ),
        ("I saw six six year old kids.", "I saw 6. 6-year-old kids."),
        # Cleanup writes the two values around a filler as one number.
        (
            "I saw six, um, six men. Get six six page forms. Send six six page cards.",
            "I saw 6 men. Get 6. 6-page forms. Send 6. 6-page cards.",
        ),
    ]
    assert {row: diff for row in faithful if (diff := verify_numbers(*row)).drifted} == {}


def test_many_dropped_places_do_not_slow_the_search_for_a_count_and_its_size() -> None:
    def seconds(pair: str) -> float:
        before, after = (
            "Get five five page forms now. " * 1200,
            f"Get {pair}-page forms now. " * 600,
        )
        # The thread's own time, which a busy host does not add to.
        started = time.thread_time()
        assert not verify_numbers(before, after).drifted
        return time.thread_time() - started

    # Reading each spoken place again for each cleaned pair takes several times the plain run.
    assert seconds("5. 5") < 2.5 * seconds("5, 5")


def test_a_copy_too_many_before_the_sentence_end_is_added() -> None:
    said = "Meet at five five page reports."
    invented = [
        (said, "Meet at 5, 5. 5-page reports."),
        (said, "Meet at 5/5. 5-page reports."),
        (said.replace("five five", "five five five"), "Meet at 5, 5, 5. 5-page reports."),
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["5"] for row in invented}
    kept = verify_numbers(
        said.replace("five five", "five five five"), "Meet at 5, 5. 5-page reports."
    )
    assert not kept.drifted


def test_a_comma_in_another_place_leaves_a_count_and_its_equal_size() -> None:
    said, kept = "Meet at five five page reports are due.", "Meet at 5. 5-page reports are due."
    faithful = [
        (f"At five page the doctor.\n\n{said}", f"At 5, page the doctor.\n\n{kept}"),
        (f"{said}\n\nAt five page the doctor.", f"{kept}\n\nAt 5, page the doctor."),
        (f"At five, uh, five page the doctor. {said}", f"At 5, page the doctor. {kept}"),
    ]
    assert {row: diff for row in faithful if (diff := verify_numbers(*row)).drifted} == {}


def test_an_extra_number_elsewhere_is_added_beside_a_count_and_its_size() -> None:
    said, kept = "We need five five page reports.", "We need 5. 5-page reports."
    invented = [
        (f"{said}\n\nThe rating was five.", f"{kept}\n\nThe rating was 5/5."),
        (f"{said} We need five five day passes.", f"{kept} We need 5, 5, 5-day passes."),
        # The number that cleanup dropped does not stand for the new one.
        (f"Send five men. {said}", f"Send men. {kept} Bring 5."),
        (f"Send five. At five, five men came. {said}", f"Send. At 5. 5 men came. {kept}"),
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["5"] for row in invented}


def test_a_count_and_its_size_stand_for_none_of_another_speaker() -> None:
    said, due = "Get five five page reports.", "Page reports are due. Send copies."
    invented = [
        (f"{said}\n\nGet page reports.", "Get page reports.\n\nGet 5. 5-page reports."),
        (
            f"{said}\n\nMeet at five. {due}",
            "Get page reports.\n\nMeet at 5. 5-page reports are due. Send 5 copies.",
        ),
        ("We want five five page\n\nmemos are due.", "We want\n\n5. 5-page memos are due."),
        # The turns do not pair up, or cleanup moved the two within a turn.
        (f"{said}\n\nGet page reports.\n\nUm.", "Get page reports.\n\nGet 5. 5-page reports."),
        (f"{said} Reports are due.", "Get reports. 5. 5-page reports are due."),
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["5"] for row in invented}
    # A turn of fillers alone leaves no turn.
    emptied = verify_numbers(f"Um.\n\n{said}", "Get 5. 5-page reports.")
    assert not emptied.drifted


def test_a_stutter_that_ends_a_sentence_makes_no_size_in_the_next_one() -> None:
    invented = [
        (
            "We have five, five days. Passes expire tomorrow.",
            "We have 5. 5-day passes expire tomorrow.",
        ),
        ("We have five, five days passes expire.", "We have 5. 5-day passes expire."),
        ("He is five, five foot. Boards are due.", "He is 5. 5-foot boards are due."),
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["5"] for row in invented}
    kept_end = verify_numbers(
        "Read five five page. Reports are due.", "Read 5. 5-page. Reports are due."
    )
    assert not kept_end.drifted


def test_a_corrected_word_after_the_measure_leaves_a_count_and_its_size() -> None:
    faithful = [
        ("We need five five page ackme reports.", "We need 5. 5-page Acme reports."),
        ("We need five five page reports.", "We need 5. 5-page report."),
    ]
    assert {row: diff for row in faithful if (diff := verify_numbers(*row)).drifted} == {}
    invented = [
        # A word added is no correction, nor is one in the place of another phrase.
        ("We need five five page reports.", "We need 5. 5-page annual reports."),
        ("At five, five page the doctor. Forms are due.", "At 5. 5-page blue forms are due."),
        # The new word is one of a phrase that cleanup dropped.
        ("Get five five page memos and the forms.", "Get 5. 5-page forms."),
        (
            "Get five five page cards. See five page forms. Then five five page memos.",
            "Get 5. 5-page cards. See 5. 5-page forms.",
        ),
    ]
    assert {row: verify_numbers(*row).added for row in invented} == {row: ["5"] for row in invented}


def test_a_stutter_on_the_measure_word_leaves_a_count_and_its_size() -> None:
    said, kept = "We need five five page reports.", "We need 5. 5-page reports."
    faithful = [
        (
            f"{said}\n\nMeet at five. Five d- day passes are due.",
            f"{kept}\n\nMeet at 5. 5-day passes are due.",
        ),
        ("We need five five p- page reports.", kept),
        ("We need five five page, page reports.", kept),
        ("We need five five, um, page kind of reports.", kept),
        # Two values said apart, with no size, stay apart.
        (f"At five. Five men came. {said}", f"At 5. 5 men came. {kept}"),
    ]
    assert {row: diff for row in faithful if (diff := verify_numbers(*row)).drifted} == {}


def test_a_dropped_number_leaves_each_count_and_its_equal_size() -> None:
    dropped = [
        ("See six six page forms.", "Bring six men. See six six page cards."),
        ("See six six page forms.", "See six six day passes. See six six page cards."),
        ("Ship six page memos. See six six page forms.", "See six six page cards."),
    ]
    diffs = [
        verify_numbers(" ".join(said), "See 6. 6-page forms. See 6. 6-page cards.")
        for said in dropped
    ]
    assert [(diff.missing, diff.reduced, diff.added) for diff in diffs] == [([], ["6"], [])] * 3


def test_a_corrected_name_before_a_count_and_its_size_adds_no_number() -> None:
    faithful = [
        ("For aws five five page memos.", "For Amazon Web Services 5. 5-page memos."),
        # The name is also said later, as it is written.
        ("Send ackme five five page memos on Acme.", "Send Acme 5. 5-page memos on Acme."),
    ]
    assert {row: diff for row in faithful if (diff := verify_numbers(*row)).drifted} == {}
    # Words said after the two stand before them, so cleanup moved the two.
    moved = [
        ("At five, five page forms. Forms are due.", "Page forms. 5. 5-page forms are due."),
        ("Get five five page forms. Then we call Kim.", "Get. Then we call Kim 5. 5-page forms."),
    ]
    assert {row: verify_numbers(*row).added for row in moved} == {row: ["5"] for row in moved}
