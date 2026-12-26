"""A "point" after "is up" or "went down" opens a decimal dollar amount."""

from __future__ import annotations

from scribe.cleanup import verify_numbers
from scribe.spoken_numbers import digitize

_VERBS = (
    *("is", "are", "was", "were", "be", "been", "being"),
    *("go", "goes", "going", "gone", "went", "Is", "WENT"),
    *("it's", "that's", "there's", "it\u2019s", "they're", "they\u2019re"),
)


def test_a_dollar_amount_after_is_up_or_went_down_point_is_a_decimal() -> None:
    cleaned: list[tuple[str, str, list[str], list[str]]] = [
        ("it is up point five dollars", "it is up $0.50", [], []),
        ("it is up point five dollars", "it is up $5", ["$0.5"], ["$5"]),
        ("it went down point five bucks", "it went down $0.50", [], []),
        ("it went down point one dollar", "it went down $0.10", [], []),
    ]
    diffs = [verify_numbers(before, after) for before, after, _, _ in cleaned]
    assert [(diff.missing, diff.added) for diff in diffs] == [
        (missing, added) for _, _, missing, added in cleaned
    ]

    spoken = [f"{verb} {way} point five dollars" for verb in _VERBS for way in ("up", "Down")]
    assert [digitize(text) for text in spoken] == [
        f"{verb} {way} 0.5 dollars" for verb in _VERBS for way in ("up", "Down")
    ]

    # After any other word, or none, "up point" may be a noun and the amount stays whole.
    for lead in (
        "",
        "pick ",
        "drop ",
        "moved ",
        "is now ",
        "is. ",
        "is, ",
        "is - ",
        "his ",
        "Jess's ",
        "the re ",
    ):
        for way in ("up", "down"):
            text = f"{lead}{way} point five dollars"
            assert digitize(text) == f"{lead}{way} point 5 dollars"

    documented = " ".join((digitize.__doc__ or "").split())
    assert '"up" or "down" right after a form of "be" or "go"' in documented


def test_a_dollar_amount_after_i_am_up_or_down_point_is_a_decimal() -> None:
    for lead in ("I am", "I'm", "i\u2019m", "I AM"):
        for way in ("up", "Down"):
            spoken = f"{lead} {way} point five dollars"
            assert digitize(spoken) == f"{lead} {way} 0.5 dollars"
            for cleaned, missing, added in (("$0.50", [], []), ("$5", ["$0.5"], ["$5"])):
                diff = verify_numbers(spoken, f"{lead} {way} {cleaned}")
                assert (diff.missing, diff.added) == (missing, added)

    # "ma'am" and "ma'm" end in the same letters and are no form of "be".
    for lead in ("ma'am", "ma\u2019am", "ma'm", "ma\u2019m", "the m"):
        assert digitize(f"{lead} up point five dollars") == f"{lead} up point 5 dollars"


def test_a_time_of_day_or_the_tail_of_a_word_before_up_or_down_point_is_no_verb() -> None:
    times = ("at 9am", "at 11:30AM", "at 9 am", "in the am", "AM")
    tails = ("ma\u2018am", "the 4go", "Jos\u00e9is", "the Shi'is", "the Shi\u2019is")
    for lead in (*times, *tails):
        for way in ("up", "Down"):
            spoken = f"{lead} {way} point five dollars"
            assert digitize(spoken) == f"{lead} {way} point 5 dollars"
            for cleaned, missing, added in (("$5", [], []), ("$0.50", ["$5"], ["$0.5"])):
                diff = verify_numbers(spoken, f"{lead} {way} {cleaned}")
                assert (diff.missing, diff.added) == (missing, added)

    # A quotation mark before a verb leaves it a whole word, and any blanks may follow "I".
    for lead in ("'is", "\u2018went", "at 9 I am", "I  am", "I\u00a0am"):
        assert digitize(f"{lead} up point five dollars") == f"{lead} up 0.5 dollars"


def test_the_tail_of_an_accented_or_marked_word_before_up_or_down_point_is_no_verb() -> None:
    joined = ("Jose\u0301is", "Shi\u0301'is", "x`is", "a__is", "main.go", "kit's", "Jose\u0301it's")
    apart = ("it\u2026is", "it...is", "so,is", "it\u2014is", "(is", "*is")
    for leads, amount in ((joined, "point 5"), (apart, "0.5")):
        for lead in leads:
            assert digitize(f"{lead} up point five dollars") == f"{lead} up {amount} dollars"
    diff = verify_numbers("Jose\u0301is up point five dollars", "Jose\u0301is up $0.50")
    assert (diff.missing, diff.added) == (["$5"], ["$0.5"])


def test_an_am_after_the_tail_of_a_word_that_ends_in_i_is_no_verb() -> None:
    leads = ("4i AM", "Loi\u0308i am", *(f"Hawai{mark}i AM" for mark in "'`.\u2018\u2019\u2032"))
    for lead in leads:
        spoken = f"{lead} down point five dollars"
        assert digitize(spoken) == f"{lead} down point 5 dollars"
        diff = verify_numbers(spoken, f"{lead} down $0.50")
        assert (diff.missing, diff.added) == (["$5"], ["$0.5"])
    for lead in ("I-I am", "well\u2026I am", "'I am"):
        assert digitize(f"{lead} down point five dollars") == f"{lead} down 0.5 dollars"


def test_a_thousand_percent_after_is_up_point_keeps_the_whole_reading() -> None:
    for joined in ("thousand percent", "thousand per cent", "-thousand percent"):
        spoken = f"it is up point five {joined}".replace(" -", "-")
        assert digitize(spoken) == f"it is up point 5000 {joined.split('thousand ')[1]}"
        for cleaned, missing, added in (("5,000%", [], []), ("500%", ["5000%"], ["500%"])):
            diff = verify_numbers(spoken, f"it is up {cleaned}")
            assert (diff.missing, diff.added) == (missing, added)
    # Any other lead, and a percent word right after the decimal, still open one.
    assert digitize("it is point five thousand percent") == "it is 0.5 thousand percent"
    assert digitize("it is up point five percent") == "it is up 0.5 percent"


def test_a_hyphen_before_thousand_after_is_up_point_keeps_the_scale_and_the_dollars() -> None:
    for spoken in ("five-thousand dollars", "five\u2011thousand-dollar", "five thousand dollars"):
        for cleaned, missing, added in (
            ("$500", [], []),
            ("0.5", ["$500"], ["0.5"]),
            ("500%", ["$500"], ["500%"]),
            ("$5,000", ["$500"], ["$5000"]),
        ):
            diff = verify_numbers(f"it is up point {spoken}", f"it is up {cleaned}")
            assert (diff.missing, diff.added) == (missing, added)


def test_a_closing_bracket_or_quotation_mark_before_a_verb_leaves_it_a_whole_word() -> None:
    for lead in ("[00:01]it's", "[00:01]is", "(Ana)I'm", "[00:01]I am", "\u201cAna\u201dis"):
        assert digitize(f"{lead} up point five dollars") == f"{lead} up 0.5 dollars"
