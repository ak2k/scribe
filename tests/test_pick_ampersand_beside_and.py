"""The pick: an "&" inside a word reads as "and" where another "and" stands beside the name."""

from __future__ import annotations

from scribe.pick import find_spots, spot_contexts, unheard
from scribe.schema import Word


def _said(text: str, start: float = 0.0, step: float = 1.0) -> list[Word]:
    """One word every `step` seconds from `start`, each 0.4 of a step long."""
    return [
        Word(text=word, start=start + index * step, end=start + (index + 0.4) * step, speaker=0)
        for index, word in enumerate(text.split())
    ]


def _readings(said: str, heard: str) -> list[tuple[str, str]]:
    return _spots(_said(said), _said(heard))


def _spots(one: list[Word], other: list[Word]) -> list[tuple[str, str]]:
    return [
        (
            " ".join(one[at].text for at in spot.transcript),
            " ".join(other[at].text for at in spot.reference),
        )
        for spot in find_spots(one, other)
    ]


def test_an_ampersand_reads_as_and_beside_another_and() -> None:
    cases: dict[str, tuple[str, str, list[tuple[str, str]]]] = {
        "and before": ("lunch and R&D sat down", "lunch and R and D sat down", []),
        "and after": ("lunch with R&D and sat down", "lunch with R and D and sat down", []),
        "and both sides": ("lunch and M&A and sat down", "lunch and M and A and sat down", []),
        # The other transcript has only a part of the name, so it stays a spot.
        "part of the name": ("lunch with AT&T today", "lunch with AT today", [("AT&T", "AT")]),
        "part, and after": ("with AT&T and sat", "with AT and sat", [("AT&T", "AT")]),
    }
    expected = {name: (spots, [(b, a) for a, b in spots]) for name, (_, _, spots) in cases.items()}
    found = {
        name: (_readings(said, heard), _readings(heard, said))
        for name, (said, heard, _) in cases.items()
    }

    assert found == expected
    # A name both sides write with "&" stays one token beside a spot.
    contexts = spot_contexts(_said("with R&D sad down"), _said("with R&D sat down"))
    assert list(contexts.values()) == [(["with", "rd"], ["down"])]


def test_a_name_heard_in_part_beside_its_own_first_word_is_a_spot_either_way() -> None:
    cases = {
        "word before": (
            _said("sales and R&D at AT&T today"),
            _said("sales and R and D at AT today"),
        ),
        "two words before": (_said("the R and R&D today"), _said("the R and R and today", 2.0)),
        # The word after the name is nearer in time to the "AT" than to its own copy.
        "word after": (_said("AT&T at home"), _said("AT at home", 1.0)),
        # The name said twice, the second time heard in part.
        "the name before": (_said("with AT&T AT today"), _said("with AT&T AT&T today", 2.0)),
    }
    expected = {
        "word before": [("AT&T", "AT")],
        "two words before": [("R&D", "R and")],
        "word after": [("AT&T", "AT")],
        "the name before": [("AT", "AT&T")],
    }

    assert {name: _spots(one, other) for name, (one, other) in cases.items()} == expected
    assert {name: _spots(other, one) for name, (one, other) in cases.items()} == {
        name: [(heard, said) for said, heard in spots] for name, spots in expected.items()
    }


def test_a_name_both_sides_write_with_an_ampersand_joins_the_spots_around_it() -> None:
    said, heard = _said("R&D and one AT&T line"), _said("R and D and two AT&T lines")

    assert _spots(said, heard) == [("one AT&T line", "two AT&T lines")]
    assert _spots(heard, said) == [("two AT&T lines", "one AT&T line")]


def test_a_name_said_three_times_is_no_spot_where_one_side_writes_it_apart() -> None:
    said = _said("sales and R and D and R&D and R and D today", step=0.25)
    heard = _said("sales and R&D and R&D and R&D today", start=0.5, step=0.25)

    assert _spots(said, heard) == []
    assert _spots(heard, said) == []


def test_a_name_is_no_spot_against_a_word_said_after_a_long_pause() -> None:
    # The "at" said a minute before is another word, so "AT&T" was heard on one side only.
    said = [*_said("we looked"), *_said("at AT&T today", 60.0)]
    heard = [*_said("we looked at"), *_said("at", 60.0), *_said("today", 62.0)]

    assert _spots(said, heard) == []
    assert _spots(heard, said) == []


def test_a_name_both_sides_write_with_an_ampersand_moves_no_other_name() -> None:
    said = _said("R and D R&D and R and D R&D", step=0.5)
    heard = _said("R&D R and D and R&D R&D", start=2.0, step=0.5)

    assert _spots(said, heard) == []
    assert _spots(heard, said) == []


def test_a_name_left_out_once_is_looked_at_again_with_a_name_unmatched_later() -> None:
    said = _said("R&D and R&D R&D and R&D and R&D", step=0.5)
    heard = _said("R and D and R and D R&D and R and D and R and D", start=2.0, step=0.5)

    assert _spots(said, heard) == []
    assert _spots(heard, said) == []


def test_a_name_heard_in_part_beside_a_filler_or_another_word_is_a_spot_either_way() -> None:
    said = _said("sales and R&D at AT&T today")
    cases = {
        "filler": (said, _said("sales and R and D at uh AT today"), ("AT&T", "uh AT")),
        "another word": (said, _said("sales and R and D at the AT today"), ("AT&T", "the AT")),
        "filler, late": (_said("AT&T at home"), _said("AT uh at home", 1.0), ("AT&T", "AT uh")),
    }

    for name, (one, other, (whole, part)) in cases.items():
        assert _spots(one, other) == [(whole, part)], name
        assert _spots(other, one) == [(part, whole)], name


def test_a_name_heard_in_part_a_second_late_is_a_spot_as_it_is_in_time() -> None:
    said = _said("at AT&T home")

    for late in (0.0, 1.0):
        heard = _said("AT at home", late)
        assert _spots(said, heard) == [("AT&T", "at")], late
        assert _spots(heard, said) == [("at", "AT&T")], late


def test_a_name_is_no_spot_against_a_word_said_long_before_it() -> None:
    # The first "at" can pair with the one at 3 s, but the second was said 57 s before "AT&T".
    said = [*_said("we looked at at"), *_said("today", 73.0)]
    heard = [*_said("we looked"), *_said("at", 3.0), *_said("AT&T called today", 60.0)]

    assert _spots(said, heard) == []
    assert _spots(heard, said) == []
    # Only the name counts, not a word said long after it.
    said = [*_said("sales and R&D at AT&T called"), *_said("back today", 14.0)]
    heard = [*_said("sales and R and D at AT"), *_said("today", 15.0)]
    assert _spots(said, heard) == [("AT&T called back", "AT")]


def test_a_repeated_and_is_no_part_of_a_name() -> None:
    said = [*_said("we spoke and and"), *_said("left", 10.0)]
    heard = [*_said("we spoke"), *_said("and the R&D team", 3.0), *_said("left", 10.0)]

    assert _spots(said, heard) == []
    assert _spots(heard, said) == []
    assert unheard(said, heard) == [(4.0, 6.4, "the R&D team")]


def test_a_name_that_matches_the_start_of_a_longer_word_stays_a_spot() -> None:
    said = _said("sales and AT&T today", step=0.3)
    heard = _said("sales and AT and T-Mobile today", step=0.3)

    assert _spots(said, heard) == [("AT&T", "T-Mobile")]
    assert _spots(heard, said) == [("T-Mobile", "AT&T")]
    # Here the rest of the longer word matches too.
    assert _spots(_said("and R&D heavy", step=0.3), _said("and R and D-heavy", step=0.3)) == []


def test_a_part_of_a_name_may_be_long_but_not_an_unheard_stretch() -> None:
    fillers = _said("sales and R and D at uh you know AT today")
    longer = _said("AT&T&Co at home"), _said("AT and T at home", 1.0)

    assert _spots(_said("sales and R&D at AT&T today"), fillers) == [("AT&T", "uh you know AT")]
    assert _spots(*longer) == [("AT&T&Co", "AT and T")]
    # "at" is in the name, but the words before it were heard on one side only.
    said, heard = _said("we met at AT&T today"), _said("we met at the new office at today", 1.0)
    assert _spots(said, heard) == []
    assert unheard(said, heard) == [(3.0, 6.4, "at the new office")]


def test_a_filler_of_two_words_counts_for_nothing_after_the_part_of_a_name_either() -> None:
    said, heard = _said("AT&T at home"), _said("AT you know at home", 1.0)

    assert _spots(said, heard) == [("AT&T", "AT you know")]
    assert _spots(heard, said) == [("AT you know", "AT&T")]


def test_a_name_heard_in_part_is_the_spot_where_the_other_side_misses_a_word_near_it() -> None:
    cases = {
        # The "at" both sides have pairs with "AT", and "was" with the other "at".
        "word before": (_said("she was at AT&T today"), _said("she at AT today")),
        "two words before": (_said("she was really at AT&T today"), _said("she at AT today")),
        "word after, late": (_said("AT&T at the home"), _said("AT at home", 1.0)),
    }

    found = {
        name: (_spots(said, heard), _spots(heard, said)) for name, (said, heard) in cases.items()
    }

    assert found == {name: ([("AT&T", "AT")], [("AT", "AT&T")]) for name in cases}
    # Each name is tried, though a step added for one moves the steps after it.
    said = _said("she was at AT&T today and he was at AT&T too")
    heard = _said("she at AT today and he at AT too")
    assert _spots(said, heard) == [("AT&T", "AT"), ("AT&T", "AT")]
    assert _spots(heard, said) == [("AT", "AT&T"), ("AT", "AT&T")]
    # A name both sides write is one token again on both sides before words are paired anew.
    said, heard = _said("AT R&D at AT&T R&D"), _said("R&D at AT R&D")
    assert _spots(said, heard) == [("AT&T", "AT")]
    assert _spots(heard, said) == [("AT", "AT&T")]
    # The reference's tokens move with its words, for the tries that follow.
    said, heard = _said("R&D AT&T at AT&T"), _said("sales R&D AT at", 1.0)
    assert _spots(said, heard) == [("AT&T", "AT")]
    assert _spots(heard, said) == [("AT", "AT&T")]


def test_a_name_said_twice_stays_beside_the_part_of_it_written_as_in_the_name() -> None:
    cases = {
        # Each "at" is the word both sides heard. Only the "AT" is a part of the name.
        "first name missed": (
            _said("we use AT&T at AT&T today"),
            [*_said("we use"), *_said("at AT today", 3.0)],
        ),
        "first name missed, no word before": (_said("AT&T at AT&T today"), _said("at AT today", 1)),
        "first name heard": (
            _said("we AT&T AT&T at AT&T we"),
            [*_said("we AT&T"), *_said("at AT we", 3.0)],
        ),
        "word before missed, late": (_said("AT&T AT&T today", 2.0), _said("at AT&T AT today")),
        "written apart after": (_said("AT&T AT&T today"), _said("AT AT&T AT and T today")),
        # The "at" of the other side is beside the second name until the words are paired anew.
        "second name missed": (_said("AT&T at AT&T"), _said("AT at", 1.0)),
    }

    found = {
        name: (_spots(said, heard), _spots(heard, said)) for name, (said, heard) in cases.items()
    }

    assert found == {name: ([("AT&T", "AT")], [("AT", "AT&T")]) for name in cases}
    # One "AT" is the part of one name only, so two names in a run need two of them.
    said, heard = _said("AT&T AT&T at AT&T"), _said("AT AT at")
    assert _spots(said, heard) == [("AT&T AT&T", "AT AT")]
    assert _spots(heard, said) == [("AT AT", "AT&T AT&T")]
    # Of two names in a run, one may go to another part where the other keeps its own.
    said, heard = _said("at AT&T AT AT AT&T AT&T"), _said("at AT AT AT AT", 1.0)
    assert _spots(said, heard) == [("AT&T", "AT"), ("AT&T AT&T", "AT")]
    assert _spots(heard, said) == [("AT", "AT&T"), ("AT", "AT&T AT&T")]


def test_a_word_counts_as_the_part_of_one_name_and_a_name_as_having_one_part() -> None:
    cases = {
        # "T-Mobile" is two tokens and one word, so the second name needs the "AT".
        "a word of two tokens": (
            _said("AT&T AT&T at AT&T"),
            _said("T-Mobile AT at"),
            ("AT&T AT&T", "T-Mobile AT"),
        ),
        "a name in two parts": (
            _said("Sales&Marketing AT&T AT&T at AT&T", 1.0),
            _said("Sales Marketing AT AT at"),
            ("Sales&Marketing AT&T AT&T", "Sales Marketing AT AT"),
        ),
        # Its "AT" and its "R" lie on either side of the "at", and are one word all the same.
        "a word around the word both heard": (
            _said("AT&T at AT&T at"),
            _said("AT-at-R at", 3.0),
            ("at AT&T", "AT-at-R"),
        ),
        # The first "AT" is no second part of the last name.
        "each name with its part": (
            _said("AT&T at AT&T"),
            [*_said("AT"), *_said("AT at", 2.0)],
            ("AT&T at AT&T", "AT AT at"),
        ),
        "a name on each side": (
            _said("AT AT AT AT&T"),
            _said("AT AT&T AT", 1.0),
            ("AT AT&T", "AT&T AT"),
        ),
        # An "at" is no part of an "at": only a name has parts.
        "the same word on both sides": (
            [*_said("at R&D", 1.0), *_said("at", 4.0)],
            [*_said("the at", 1.0), *_said("at r", 5.0)],
            ("R&D at", "r"),
        ),
    }

    found = {
        name: (_spots(said, heard), _spots(heard, said)) for name, (said, heard, _) in cases.items()
    }

    assert found == {
        name: ([(whole, part)], [(part, whole)]) for name, (_, _, (whole, part)) in cases.items()
    }


def test_a_name_is_tried_again_once_the_name_before_it_is_beside_the_word_both_heard() -> None:
    cases = {
        # The first repair leaves an "at" beside the first name, and the "AT" to the last.
        "name said twice": (_said("she was at AT&T at AT&T today"), _said("she at at AT today")),
        "name said three times": (
            _said("she was at AT&T at AT&T at AT&T today"),
            _said("she at at at AT today"),
        ),
        "word after missed, late": (
            _said("AT&T at AT&T at the office"),
            _said("AT at at office", 2.0),
        ),
        # A name that has its part keeps it: another name with no part is no better place.
        "each name as good": (
            _said("AT&T AT&T at AT&T at AT&T"),
            [*_said("AT&T AT"), *_said("AT AT", 3.0, 2.0)],
        ),
    }

    found = {
        name: (_spots(said, heard), _spots(heard, said)) for name, (said, heard) in cases.items()
    }

    assert found == {name: ([("AT&T", "AT")], [("AT", "AT&T")]) for name in cases}


def test_a_name_missed_takes_no_word_from_the_name_that_has_it_as_its_part() -> None:
    late = _said("we use")
    cases = {
        # The first name is missed, and the words of the other side are at the times of the last
        # three words of this one, so "at" is "at" however the names and the part are written.
        "name in lower case": ("we use at&t at AT&T today", "at AT today"),
        "part in lower case": ("we use AT&T at AT&T today", "at at today"),
        "part with a capital": ("we use AT&T at AT&T today", "at At today"),
        "name of single letters": ("we use q&a a Q&A today", "a A today"),
    }

    found = {
        name: [
            (spot.transcript, spot.reference)
            for spot in (
                *find_spots(_said(said), [*late, *_said(heard, 3.0)]),
                *find_spots([*late, *_said(heard, 3.0)], _said(said)),
            )
        ]
        for name, (said, heard) in cases.items()
    }

    second, part = range(4, 5), range(3, 4)
    assert found == {name: [(second, part), (part, second)] for name in cases}
    # A name with no part beside it still gets one, though it is written as another word.
    said, heard = _said("she was at AT&T today"), _said("she at at today")
    assert _spots(said, heard) == [("AT&T", "at")]
    assert _spots(heard, said) == [("at", "AT&T")]
    # Two names beside one "AT" are both asked about, so neither takes the "at".
    said, heard = _said("AT at AT"), _said("at AT&T AT&T", 2.0)
    assert _spots(said, heard) == [("AT", "AT&T AT&T")]
    assert _spots(heard, said) == [("AT&T AT&T", "AT")]


def test_a_part_said_twice_is_the_spot_without_the_word_both_heard_after_it() -> None:
    cases = {
        # Either "AT" or "at" can be the word both heard; only the "at" is written as it is.
        "a second late": (_said("AT&T at the home"), _said("AT AT at home", 1.0), "AT AT"),
        "two seconds late": (_said("AT&T at the home"), _said("AT AT at home", 2.0), "AT AT"),
        # An "AT" both sides heard is no part of the name before it.
        "the part heard too": (_said("AT&T AT"), _said("at AT at", 1.0), "at"),
    }

    found = {
        name: (_spots(said, heard), _spots(heard, said)) for name, (said, heard, _) in cases.items()
    }

    assert found == {
        name: ([("AT&T", part)], [(part, "AT&T")]) for name, (_, _, part) in cases.items()
    }


def test_a_part_stays_with_the_name_it_is_beside_where_another_name_is_no_better_place() -> None:
    cases = {
        # The first name could have the "at" after it, and the last one would lose the "AT".
        "a name farther off": (
            _said("at AT&T at the AT&T at"),
            [*_said("at at", 1.0, 2.0), *_said("AT at", 5.0)],
            ("the AT&T", "AT"),
        ),
        # The "AT" after the first name was heard on both sides.
        "the part heard too": (
            _said("the at&t AT AT&T at"),
            [*_said("the At AT"), *_said("AT", 4.0)],
            ("at&t", "At"),
        ),
        # Two names beside one "AT" are one spot, as the first name with its own is.
        "two names in a run": (
            _said("we AT&T at AT&T AT&T we"),
            [*_said("we AT AT"), *_said("we", 5.0)],
            ("AT&T", "AT"),
        ),
    }

    found = {
        name: (_spots(said, heard), _spots(heard, said)) for name, (said, heard, _) in cases.items()
    }

    assert found == {
        name: ([(whole, part)], [(part, whole)]) for name, (_, _, (whole, part)) in cases.items()
    }
    # Where both names have a part each, one repair makes room for the other.
    said, heard = _said("at AT&T at AT&T", 1.0), _said("at AT at AT")
    assert _spots(said, heard) == [("AT&T at AT&T", "AT at AT")]
    assert _spots(heard, said) == [("AT at AT", "AT&T at AT&T")]
