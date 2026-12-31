"""The pick: where xAI's and Parakeet's words disagree, and which reading is kept there."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scribe.pick import RESTORED_ADD, Spot, alike, find_spots, restored
from scribe.schema import Word
from scribe.vote import TOLERANCE_S, align_words
from tests.pick_fakes import heard_early_at_an_edge, heard_late


def _said(*texts: str, speaker: int | None = 0) -> list[Word]:
    """One word a second, each 0.4 s long."""
    return [
        Word(text=text, start=float(index), end=index + 0.4, speaker=speaker)
        for index, text in enumerate(texts)
    ]


def _timed(*said: tuple[str, float, float]) -> list[Word]:
    return [Word(text=text, start=start, end=end, speaker=0) for text, start, end in said]


def test_align_words_names_the_word_each_step_consumes_a_token_of() -> None:
    backbone = _timed(("the", 0.0, 0.4), ("ice-cream", 1.0, 1.8), ("truck", 4.0, 4.4))
    hypothesis = _timed(
        ("the", 0.0, 0.4), ("ice", 1.0, 1.3), ("scream", 1.4, 1.8), ("big", 2.5, 2.9)
    )

    assert align_words(backbone, hypothesis) == [
        ("match", 0, 0),
        ("match", 1, 1),
        ("sub", 1, 2),
        ("ins", None, 3),
        ("del", 2, None),
    ]


def test_equal_readings_hold_no_spot() -> None:
    words = _said("the", "cat", "sat")

    assert find_spots(words, words) == []


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        # A contraction, spelled out or not.
        (
            _timed(("it's", 0.0, 0.4), ("fine", 1.0, 1.4)),
            _timed(("it", 0.0, 0.2), ("is", 0.2, 0.4), ("fine", 1.0, 1.4)),
        ),
        (_said("yeah", "sure"), _said("yes", "sure")),
        # A number, in words or digits, and a percent sign.
        (
            _timed(("twenty", 0.0, 0.4), ("five", 0.5, 0.9), ("people", 1.0, 1.4)),
            _timed(("25", 0.0, 0.9), ("people", 1.0, 1.4)),
        ),
        (_timed(("5%", 0.0, 0.8)), _timed(("five", 0.0, 0.4), ("percent", 0.4, 0.8))),
        # A filler beside the same word.
        (_timed(("oh", 0.0, 0.2), ("okay", 0.3, 0.6)), _timed(("ok", 0.0, 0.6))),
        # A repeat that the neighboring words make the same.
        (_said("that", "that", "is"), _said("that", "is", "is")),
        # The same words spaced differently, or accented.
        (_timed(("every", 0.0, 0.4), ("day", 0.4, 0.8)), _timed(("everyday", 0.0, 0.8))),
        (_said("café"), _said("cafe")),
        # An ordinal in digits or in words.
        (_said("the", "1st", "quarter"), _said("the", "first", "quarter")),
    ],
    ids=[
        "contraction",
        "yeah",
        "number",
        "percent",
        "filler",
        "repeat",
        "spacing",
        "accent",
        "ordinal",
    ],
)
def test_a_difference_in_form_alone_is_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


def test_an_ampersand_inside_a_name_reads_as_and() -> None:
    cases = [
        ("AT&T", "AT and T", 0),
        ("R&D", "R and D", 0),
        ("S&P 500", "S and P 500", 0),
        ("M&A,", "m and a", 0),
        # Without an "and" the letters alone are compared.
        ("AT&T", "ATT", 0),
        ("AT&T", "AT & T", 0),
        ("AT&T", "A T T", 0),
        ("R&D", "R or D", 1),
        # An "&" that is not inside a word is left as it is.
        ("R& D", "Rand D", 1),
    ]
    found: list[tuple[str, str, int]] = []
    for said, heard, _ in cases:
        one, other = (_said("the", *text.split(), "team", "today") for text in (said, heard))
        spots = find_spots(one, other)
        assert len(find_spots(other, one)) == len(spots)
        found.append((said, heard, len(spots)))
    assert found == cases


def test_a_title_or_versus_written_short_is_no_spot() -> None:
    cases = [
        ("Mr. Kim", "Mister Kim", 0),
        ("Dr. Kim", "doctor Kim", 0),
        ("us vs. them", "us versus them", 0),
        ("mr kim", "mister kim", 0),
        ("dr kim", "doctor kim", 0),
        ("Vs. them", "versus them", 0),
        # What is no spot with the short form as written stays none.
        ("vs code", "vscode", 0),
        ("DrKim", "Dr. Kim", 0),
        # Another title, another word and an acronym are no such short form.
        ("Mr. Kim", "Mrs. Kim", 1),
        ("Dr. Kim", "Drive Kim", 1),
        ("VS Code", "versus code", 1),
        # Nor is one inside a longer word.
        ("DrKim", "Doctor Kim", 1),
        ("TVs work", "T versus work", 1),
    ]
    found: list[tuple[str, str, int]] = []
    for said, heard, _ in cases:
        one, other = (_said("so", *text.split(), "now", "today") for text in (said, heard))
        spots = find_spots(one, other)
        assert len(find_spots(other, one)) == len(spots)
        found.append((said, heard, len(spots)))
    assert found == cases


def test_an_all_capital_short_form_beside_a_spot_is_not_written_out() -> None:
    cases = [
        # The matched "VS" is not the "versus" said next to it, so that word is no repeat.
        ("use VS versus JetBrains", "use VS Jet Brains", 1),
        ("every day versus VS", "everyday VS", 1),
        ("the DR doctor every day", "the DR everyday", 1),
        ("the MR mister every day", "the MR everyday", 1),
        # Beside a matched short form, one in a reading is still written out.
        ("the Dr. Dr. Kim", "the Dr. doctor Kim", 0),
        ("VS vs. Code", "VS versus Code", 0),
    ]
    found: list[tuple[str, str, int]] = []
    for said, heard, _ in cases:
        one, other = (_said("so", *text.split(), "now", "today") for text in (said, heard))
        spots = find_spots(one, other)
        assert len(find_spots(other, one)) == len(spots)
        found.append((said, heard, len(spots)))
    assert found == cases


def test_a_short_form_repeated_across_a_spots_edge_is_no_spot() -> None:
    cases = [
        ("Dr. doctor Kim", "Dr. Kim Kim", 0),
        ("Mr. mister Kim", "Mr. Kim Kim", 0),
        ("us versus vs. them", "us us vs. them", 0),
        ("Dr.-Kim doctor Kim every day", "Dr.-Kim everyday", 0),
        # Nor is one said twice beside another title, with the second copy in capitals.
        ("Mr. MR. doctor Kim", "Mr. Dr. Kim", 0),
        # In capitals or with a point in it on either side, the matched one is not written out.
        ("the DR. doctor every day", "the Dr. everyday", 1),
        ("use vs versus every day", "use VS everyday", 1),
        ("every day mister Mr.", "everyday M.R.", 1),
        ("VS-Code versus Code every day", "VS-Code everyday", 1),
        ("the S&DR doctor every day", "the S and Dr. everyday", 1),
    ]
    found: list[tuple[str, str, int]] = []
    for said, heard, _ in cases:
        one, other = (_said("so", *text.split(), "now", "today") for text in (said, heard))
        spots = find_spots(one, other)
        assert len(find_spots(other, one)) == len(spots)
        found.append((said, heard, len(spots)))
    assert found == cases


def test_a_matched_name_with_an_ampersand_is_not_written_out() -> None:
    # "V&S" is one token, "vs", and no "versus" that the one said beside it repeats.
    for name, word in (("V&S", "versus"), ("D&R", "doctor"), ("m&r", "mister")):
        for said, heard in (
            (f"{name} {word} every day", f"{name} everyday"),
            (f"every day {word} {name}", f"everyday {name}"),
        ):
            one, other = (_said("so", *text.split(), "now", "today") for text in (said, heard))
            found = len(find_spots(one, other)), len(find_spots(other, one))
            assert (said, *found) == (said, 1, 1)


def test_each_short_form_in_one_hyphenated_word_is_read_by_its_own_letters() -> None:
    # Only the copy beside the "versus" said decides whether that word is a repeat.
    for name, spots in (("VS-vs.", 0), ("vs.-VS", 1), ("VS-VS", 1), ("V&S-vs.", 0), ("vs.-V&S", 1)):
        one = _said("so", name, "versus", "every", "day", "now", "today")
        other = _said("so", name, "everyday", "now", "today")
        found = len(find_spots(one, other)), len(find_spots(other, one))
        assert (name, *found) == (name, spots, spots)
    # A name one side writes apart takes a step for each of its words.
    one = _said("so", "V&S-vs.", "versus", "every", "day", "now", "today")
    other = _said("so", "V", "and", "S", "vs.", "everyday", "now", "today")
    assert not find_spots(one, other)
    assert not find_spots(other, one)


def test_the_docs_name_the_short_forms_that_make_no_spot() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert (
        '"Mr.", "Dr." and "vs.", with or without the point, against "mister", "doctor" and '
        '"versus" make no spot either; all in capitals they are other words '
        '("VS Code" against "versus code").'
    ) in " ".join(readme.split())
    assert (
        '"Mr", "Dr" or "vs", not all in capitals, against "mister", "doctor" or "versus"'
    ) in " ".join((find_spots.__doc__ or "").split())


def test_the_same_words_in_another_order_are_a_spot() -> None:
    transcript = _said("John", "fired", "Mary", "yesterday")
    reference = _said("Mary", "fired", "John", "yesterday")

    assert find_spots(transcript, reference) == [Spot(range(3), range(3))]


def test_a_word_said_a_different_number_of_times_is_a_spot() -> None:
    transcript = _said("we", "can", "we", "go")
    reference = _said("we", "can", "can", "go")

    assert find_spots(transcript, reference) == [Spot(range(2, 3), range(2, 3))]


@pytest.mark.parametrize(
    ("said", "heard"),
    [
        (("the", "root", "cause", "is"), ("the", "root", "because", "is")),
        (("we", "ask", "Em", "now"), ("we", "ask", "them", "now")),
        (("the", "section", "K", "says"), ("the", "section", "okay", "says")),
    ],
    ids=["cause", "em", "k"],
)
def test_a_word_a_contraction_is_also_written_as_is_a_spot(
    said: tuple[str, ...], heard: tuple[str, ...]
) -> None:
    # With no apostrophe these are words, not the contractions they also spell.
    assert find_spots(_said(*said), _said(*heard)) == [Spot(range(2, 3), range(2, 3))]


@pytest.mark.parametrize(
    ("word", "clipped"),
    [("Em", "\u2019em"), ("cause", "'cause"), ("cos", "'cos")],
    ids=["em", "cause", "cos"],
)
def test_a_word_against_its_clipped_spelling_is_a_spot(word: str, clipped: str) -> None:
    spot = [Spot(range(1, 2), range(1, 2))]

    assert find_spots(_said("ask", word, "now"), _said("ask", clipped, "now")) == spot
    assert find_spots(_said("ask", clipped, "now"), _said("ask", word, "now")) == spot


@pytest.mark.parametrize(
    ("said", "heard"),
    [
        ("'cause", "because"),
        ("\u2019cause", "because"),
        ("'cos", "because"),
        ("'Em", "them"),
        ("'til", "until"),
        ("''cause", "'because"),
        ("'\u2019em", "'them"),
        ("\u2018cause", "because"),
    ],
    ids=["cause", "curly", "cos", "em", "til", "quoted", "quoted-curly", "left-quote"],
)
def test_a_contraction_written_with_its_apostrophe_is_no_spot(said: str, heard: str) -> None:
    assert find_spots(_said("so", said, "now"), _said("so", heard, "now")) == []


# Unicode case folding reads a dotless i, a dotted capital I and a long s as ASCII letters.
@pytest.mark.parametrize(
    ("said", "heard"),
    [
        ("'t\u0131l", "until"),
        ("'T\u0130L", "until"),
        ("'cau\u017fe", "because"),
        ("'co\u017f", "because"),
    ],
    ids=["dotless-i", "dotted-capital-i", "long-s-cause", "long-s-cos"],
)
def test_a_contraction_spelled_with_a_non_ascii_letter_is_a_spot(said: str, heard: str) -> None:
    spots = find_spots(_said("so", said, "now"), _said("so", heard, "now"))

    assert spots == [Spot(range(1, 2), range(1, 2))]


# Parakeet writes some punctuation as a word, an apostrophe among it.
@pytest.mark.parametrize(
    ("heard", "spots"), [("them", []), ("Em", [Spot(range(2, 3), range(1, 2))])], ids=["them", "em"]
)
def test_an_apostrophe_written_as_a_word_clips_the_word_after_it(
    heard: str, spots: list[Spot]
) -> None:
    said = _timed(("get", 0.0, 0.4), ("\u2019", 1.0, 1.0), ("em", 1.0, 1.4), ("now", 2.0, 2.4))
    other = _timed(("get", 0.0, 0.4), (heard, 1.0, 1.4), ("now", 2.0, 2.4))

    assert find_spots(said, other) == spots
    assert find_spots(other, said) == [Spot(spot.reference, spot.transcript) for spot in spots]


@pytest.mark.parametrize(
    ("said", "heard"),
    [("'em's", "them"), ("\u2019em\u2019s", "them"), ("'cause's", "because")],
    ids=["em", "curly", "cause"],
)
def test_a_clip_with_a_clitic_after_it_is_one_word(said: str, heard: str) -> None:
    spots = find_spots(_said("see", said, "leave"), _said("see", heard, "leave"))

    assert spots == [Spot(range(1, 2), range(1, 2))]


@pytest.mark.parametrize(
    ("opening", "apostrophe", "closing"),
    [("'", "'", "'"), ("\u2018", "\u2019", "\u2019")],
    ids=["straight", "curly"],
)
def test_a_word_in_quotes_is_no_clip(opening: str, apostrophe: str, closing: str) -> None:
    def spots(heard: str, *said: str) -> list[Spot]:
        return find_spots(_said("spell", *said, "again"), _said("spell", heard, "again"))

    assert spots("Em", f"{opening}Em{closing}") == []
    assert spots("them", f"{opening}Em{closing}") == [Spot(range(1, 2), range(1, 2))]
    assert spots("them", opening, "Em", closing) == [Spot(range(2, 3), range(1, 2))]
    # One quote more before the word than after it is its apostrophe.
    assert spots("them", f"{opening}{apostrophe}em{closing}") == []


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        (_said("so", "um", "we"), _said("so", "and", "we")),
        (_said("so", "you know", "we"), _said("so", "and", "we")),
    ],
    ids=["um", "you-know"],
)
def test_a_side_of_only_fillers_is_no_spot(transcript: list[Word], reference: list[Word]) -> None:
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


@pytest.mark.parametrize(
    ("said", "heard"),
    [
        (("so", "I", "like", "cats"), ("so", "I", "hate", "cats")),
        (("it", "was", "like", "big"), ("it", "was", "light", "big")),
    ],
    ids=["hate", "light"],
)
def test_like_alone_against_another_word_is_a_spot(
    said: tuple[str, ...], heard: tuple[str, ...]
) -> None:
    assert find_spots(_said(*said), _said(*heard)) == [Spot(range(2, 3), range(2, 3))]


def test_like_beside_the_same_words_is_still_no_spot() -> None:
    transcript = _timed(
        ("so", 0.0, 0.4),
        ("like,", 1.0, 1.3),
        ("yeah,", 1.4, 1.8),
        ("you", 2.0, 2.2),
        ("know", 2.2, 2.4),
    )
    reference = _timed(("so", 0.0, 0.4), ("yes,", 1.4, 1.8), ("you", 2.0, 2.2), ("know", 2.2, 2.4))

    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


def test_the_same_letters_split_at_another_word_boundary_are_a_spot() -> None:
    transcript = _said("it", "is", "an", "ice", "day")
    reference = _said("it", "is", "a", "nice", "day")

    assert find_spots(transcript, reference) == [Spot(range(2, 4), range(2, 4))]


def test_one_word_written_apart_among_the_same_words_is_still_no_spot() -> None:
    apart = _timed(
        ("we", 0.0, 0.4),
        ("meet", 0.5, 0.9),
        ("every", 1.0, 1.3),
        ("day", 1.3, 1.6),
        ("here", 2.0, 2.4),
    )
    joined = _timed(
        ("we", 0.0, 0.4), ("meet", 0.5, 0.9), ("everyday", 1.0, 1.6), ("here", 2.0, 2.4)
    )

    assert find_spots(apart, joined) == []
    assert find_spots(joined, apart) == []


def test_a_word_split_off_as_an_article_is_a_spot() -> None:
    joined = _said("my", "therapist", "called")
    apart = _timed(("my", 0.0, 0.4), ("the", 1.0, 1.2), ("rapist", 1.2, 1.4), ("called", 2.0, 2.4))

    assert find_spots(joined, apart) == [Spot(range(1, 2), range(1, 3))]


@pytest.mark.parametrize(
    ("before", "word", "article", "rest", "after"),
    [("kept", "apart", "a", "part", "today"), ("met", "another", "an", "other", "friend")],
    ids=["a-part", "an-other"],
)
def test_a_word_split_off_as_a_or_an_is_a_spot(
    before: str, word: str, article: str, rest: str, after: str
) -> None:
    joined = _said(before, word, after)
    apart = _timed((before, 0.0, 0.4), (article, 1.0, 1.2), (rest, 1.2, 1.4), (after, 2.0, 2.4))

    assert find_spots(joined, apart) == [Spot(range(1, 2), range(1, 3))]


def test_a_spot_holds_exactly_the_words_that_differ() -> None:
    transcript = _said("the", "cat", "sat", "on", "the", "mat")
    reference = _said("the", "hat", "sat", "on", "the", "mat")

    assert find_spots(transcript, reference) == [Spot(range(1, 2), range(1, 2))]


def test_differences_one_matched_word_apart_are_one_spot() -> None:
    transcript = _said("we", "saw", "the", "cat")
    reference = _said("he", "saw", "a", "cat")

    assert find_spots(transcript, reference) == [Spot(range(3), range(3))]


def test_differences_two_matched_words_apart_are_two_spots() -> None:
    transcript = _said("a", "cat", "sat", "on", "mat")
    reference = _said("a", "hat", "sat", "on", "bat")

    assert find_spots(transcript, reference) == [
        Spot(range(1, 2), range(1, 2)),
        Spot(range(4, 5), range(4, 5)),
    ]


def test_a_word_a_spot_takes_part_of_is_taken_whole_on_either_side() -> None:
    joined = _timed(("the", 0.0, 0.4), ("ice-cream", 1.0, 1.8), ("truck", 2.0, 2.4))
    split = _timed(("the", 0.0, 0.4), ("ice", 1.0, 1.3), ("scream", 1.4, 1.8), ("truck", 2.0, 2.4))

    assert find_spots(joined, split) == [Spot(range(1, 2), range(1, 3))]
    assert find_spots(split, joined) == [Spot(range(1, 3), range(1, 2))]


def test_spots_a_whole_word_brings_one_step_apart_are_one_spot() -> None:
    transcript = _timed(
        ("we", 0.0, 0.4), ("big-cat", 1.0, 1.8), ("sat", 2.0, 2.4), ("down", 3.0, 3.4)
    )
    reference = _timed(
        ("we", 0.0, 0.4),
        ("pig", 1.0, 1.3),
        ("cat", 1.4, 1.8),
        ("sat", 2.0, 2.4),
        ("town", 3.0, 3.4),
    )

    assert find_spots(transcript, reference) == [Spot(range(1, 4), range(1, 5))]


@pytest.mark.parametrize(
    ("said", "heard"),
    [
        (("мы", "видели", "кота", "вчера"), ("мы", "видели", "кита", "вчера")),
        (("είδαμε", "τη", "γάτα", "χθες"), ("είδαμε", "τη", "μάτα", "χθες")),
    ],
    ids=["cyrillic", "greek"],
)
def test_readings_in_another_script_that_differ_are_a_spot(
    said: tuple[str, ...], heard: tuple[str, ...]
) -> None:
    assert find_spots(_said(*said), _said(*heard)) == [Spot(range(2, 3), range(2, 3))]


@pytest.mark.parametrize(
    ("said", "heard"),
    [
        (("please", "do", "not", "note", "that"), ("please", "do", "no", "note", "that")),
        (("we", "read", "his", "history", "today"), ("we", "read", "hi", "history", "today")),
        (("we", "go", "now", "nowhere", "fast"), ("we", "go", "no", "nowhere", "fast")),
        # Neither reading begins the next word.
        (("we", "do", "not", "go", "there"), ("we", "do", "no", "go", "there")),
    ],
    ids=["not-note", "his-history", "now-nowhere", "not-go"],
)
def test_readings_that_each_begin_the_matched_word_after_them_are_a_spot(
    said: tuple[str, ...], heard: tuple[str, ...]
) -> None:
    assert find_spots(_said(*said), _said(*heard)) == [Spot(range(2, 3), range(2, 3))]


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        # "that" said twice, once in the spot and once in the matched word before it.
        (
            _timed(("so", 0.0, 0.4), ("that", 1.0, 1.4), ("that", 2.0, 2.4), ("is", 3.0, 3.4)),
            _timed(("so", 0.0, 0.4), ("that", 1.0, 1.4), ("is", 2.0, 2.4), ("is", 3.0, 3.4)),
        ),
        # A false start that is the spot's first word, of the word after it in the spot.
        (
            _timed(("so", 0.0, 0.4), ("th", 1.0, 1.1), ("that's", 1.2, 1.6), ("fine", 2.0, 2.4)),
            _timed(("so", 0.0, 0.4), ("that", 1.0, 1.3), ("is", 1.3, 1.6), ("fine", 2.0, 2.4)),
        ),
    ],
    ids=["repeat", "false-start"],
)
def test_a_stutter_at_a_spots_edge_is_still_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        # A contraction said twice: "dunno" is three tokens.
        (_said("I", "dunno", "dunno", "why"), _said("I", "I", "dunno", "why")),
        (_said("I", "dunno", "dunno", "why"), _said("I", "dunno", "why", "why")),
        (_said("I", "dunno", "um", "dunno", "why"), _said("I", "I", "dunno", "why")),
        # A repeated pair that holds a contraction.
        (_said("I'm", "fine", "I'm", "fine", "today"), _said("I'm", "fine", "today", "today")),
        (_said("so", "it", "is", "fine"), _said("so", "it's", "fine", "it's", "fine")),
    ],
    ids=["word", "word-before-a-repeat", "filler-between", "pair", "pair-spelled-out"],
)
def test_a_repeat_of_a_contraction_is_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


def test_a_repeat_of_a_contraction_reads_alike() -> None:
    assert alike(["dunno", "dunno"], ["dunno"], ["i"], ["why"])
    assert alike(["I'm", "fine", "I'm", "fine"], ["I'm", "fine"], ["so"], ["today"])


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        (_said("dunno", "dunno"), _said("don't", "know", "dunno")),
        (_said("I", "do", "not", "know", "dunno", "why"), _said("I", "dunno", "dunno", "why")),
    ],
    ids=["contracted-then-not", "spelled-out-then-contracted"],
)
def test_a_repeat_written_two_ways_is_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        (_said("pl-please", "please"), _said("ple-please", "please")),
        (_said("so", "pl-please", "please", "go"), _said("so", "ple-please", "please", "go")),
    ],
    ids=["at-the-start", "between-words"],
)
def test_false_starts_before_a_matched_repeat_are_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        (_said("José", "Jose"), _said("Jose", "Jose")),
        (_said("José", "José"), _said("Jose", "José")),
        (_said("we", "saw", "José", "Jose", "there"), _said("we", "saw", "Jose", "Jose", "there")),
    ],
    ids=["first-accented", "last-accented", "between-words"],
)
def test_a_repeat_with_one_copy_accented_is_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


def test_a_repeated_pair_holding_a_percent_is_no_spot() -> None:
    # "5%" reads as two tokens, so the pair is three.
    transcript = _said("fine", "said", "that", "go", "five", "percent")
    reference = _said("fine", "said", "that", "go", "5%", "go", "5%")

    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


def test_clauses_said_in_another_order_are_a_spot() -> None:
    # The accents widen the spot to all three clauses, and each side says one twice.
    accented = "José called María today.", "María called José today."
    plain = "Jose called Maria today.", "Maria called Jose today."
    transcript = _said(*" ".join([accented[0], *accented]).split())
    reference = _said(*" ".join([*plain, plain[1]]).split())

    assert find_spots(transcript, reference) == [Spot(range(11), range(11))]
    assert find_spots(reference, transcript) == [Spot(range(11), range(11))]


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        (
            _said("we", "can", "cancel", "now", "now"),
            _said("we", "can", "we", "can", "cancel", "now"),
        ),
        (_said("on", "not", "note", "it", "is"), _said("on", "not", "on", "not", "note", "it's")),
    ],
    ids=["pair", "pair-of-a-false-start"],
)
def test_a_repeat_before_a_false_start_is_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


def test_runs_one_long_word_joins_are_one_spot() -> None:
    # Two runs, each widened to the whole of one four-token word, overlap.
    transcript = _timed(("go", 0.0, 0.3), ("alpha-beta-gamma-delta", 1.0, 1.8), ("now", 3.0, 3.3))
    reference = _timed(
        ("go", 0.0, 0.3),
        ("zeta", 1.0, 1.1),
        ("beta", 1.2, 1.3),
        ("gamma", 1.4, 1.5),
        ("eta", 1.6, 1.8),
        ("now", 3.0, 3.3),
    )

    assert find_spots(transcript, reference) == [Spot(range(1, 2), range(1, 5))]


def test_a_word_only_one_side_heard_is_the_fills_not_a_spot() -> None:
    assert (
        find_spots(_said("the", "big", "cat"), _timed(("the", 0.0, 0.4), ("cat", 2.0, 2.4))) == []
    )
    assert (
        find_spots(_timed(("the", 0.0, 0.4), ("cat", 2.0, 2.4)), _said("the", "big", "cat")) == []
    )


def test_a_word_only_one_side_heard_one_matched_word_from_a_spot_stays_out_of_it() -> None:
    lovely = _said("please", "lovely", "cat", "sat")
    plain = _timed(("please", 0.0, 0.4), ("cat", 2.0, 2.4), ("slept", 3.0, 3.4))

    assert find_spots(lovely, plain) == [Spot(range(3, 4), range(2, 3))]
    assert find_spots(plain, lovely) == [Spot(range(2, 3), range(3, 4))]


def test_a_word_only_one_side_heard_between_two_widened_spots_stays_out_of_them() -> None:
    # Each spot widens to a whole hyphenated word, which leaves "lovely" one step from both.
    said = _timed(("big-cat", 0.0, 0.8), ("lovely", 1.0, 1.4), ("hat-sat", 2.0, 2.8))
    heard = _timed(("pig", 0.0, 0.3), ("cat", 0.4, 0.8), ("hat", 2.0, 2.3), ("sad", 2.4, 2.8))

    assert find_spots(said, heard) == [Spot(range(1), range(2)), Spot(range(2, 3), range(2, 4))]


@pytest.mark.parametrize("lag", [0.8, 3.0, 5.5])
def test_one_word_heard_otherwise_among_words_heard_late_is_a_spot_of_that_word(lag: float) -> None:
    said, heard = heard_late(lag)

    assert find_spots(said, heard) == [Spot(range(6, 7), range(6, 7))]


def test_words_heard_early_beside_a_word_heard_otherwise_stay_out_of_its_spot() -> None:
    said, heard = heard_early_at_an_edge()

    assert find_spots(said, heard) == [Spot(range(10, 11), range(10, 11))]


def test_a_word_is_paired_with_the_same_word_near_it_not_one_said_later() -> None:
    # Pairing the reference's "the" with the transcript's second one costs as
    # many edits, and would ask about "cat" where the reference heard "the cap".
    said = _said("so", "the", "dog", "ran", "the", "cat")
    heard = _said("so", "the", "cap")

    assert find_spots(said, heard) == [Spot(range(2, 6), range(2, 3))]


_VOCAB = [
    *["the", "cat", "hat", "um", "it's", "it is", "twenty", "20", "sat", "e-mail", "Cat,", ""],
    "cat-the-hat-sat",
]


@st.composite
def _pairs(draw: st.DrawFn) -> tuple[list[Word], list[Word]]:
    def said(texts: list[str], offset: float) -> list[Word]:
        return [
            Word(text=text, start=index * 0.5 + offset, end=index * 0.5 + offset + 0.4, speaker=0)
            for index, text in enumerate(texts)
        ]

    return (
        said(draw(st.lists(st.sampled_from(_VOCAB), max_size=12)), 0.0),
        said(
            draw(st.lists(st.sampled_from(_VOCAB), max_size=12)), draw(st.sampled_from([0.0, 0.2]))
        ),
    )


@given(_pairs())
def test_spots_are_disjoint_ordered_and_hold_words_on_both_sides(
    pair: tuple[list[Word], list[Word]],
) -> None:
    transcript, reference = pair

    spots = find_spots(transcript, reference)

    for spot in spots:
        assert spot.transcript and spot.reference
        assert spot.transcript.stop <= len(transcript)
        assert spot.reference.stop <= len(reference)
    for before, after in pairwise(spots):
        assert before.transcript.stop <= after.transcript.start
        assert before.reference.stop <= after.reference.start


@given(st.lists(st.sampled_from(_VOCAB), max_size=12))
def test_a_transcript_against_itself_holds_no_spot(texts: list[str]) -> None:
    words = _said(*texts)

    assert find_spots(words, words) == []


def _late(words: list[Word], lag: float) -> list[Word]:
    return [
        Word(text=word.text, start=word.start + lag, end=word.end + lag, speaker=word.speaker)
        for word in words
    ]


@given(st.lists(st.sampled_from(_VOCAB), max_size=12), st.sampled_from([0.8, 2.0, 5.0]))
def test_a_transcript_against_itself_heard_late_holds_no_spot(texts: list[str], lag: float) -> None:
    words = _said(*texts)

    assert find_spots(words, _late(words, lag)) == []


@given(_pairs(), st.sampled_from([0.0, 0.8, 3.0]))
def test_the_picks_alignment_substitutes_only_words_within_tolerance(
    pair: tuple[list[Word], list[Word]], lag: float
) -> None:
    said, heard = pair[0], _late(pair[1], lag)

    for kind, mine, theirs in align_words(said, heard, far_matches=True):
        if kind == "sub":
            assert mine is not None and theirs is not None
            first, second = said[mine], heard[theirs]
            assert max(first.start - second.end, second.start - first.end) <= TOLERANCE_S


# A number said in words is that many words of speech the transcript dropped.
def test_the_restore_counts_a_spelled_out_number_word_by_word() -> None:
    passage = ["and", "we", "paid", "one", "hundred", "twenty", "five", "thousand"]
    passage += ["dollars", "for", "it"]
    said, heard = _said("so", "it", "yes"), _said("so", *passage, "yes")

    assert len(passage) - 1 == RESTORED_ADD
    assert restored(said, heard, Spot(range(1, 2), range(1, 1 + len(passage))))


# "to" before "tomorrow" and "on" before "only" are words said, though the comparison folds them.
def test_the_restore_counts_a_word_that_begins_the_next_one() -> None:
    passage = ["we", "need", "to", "tomorrow", "morning", "and", "on", "only", "three", "pm"]
    passage += ["today"]
    said, heard = _said("so", "it", "yes"), _said("so", *passage, "yes")

    assert len(passage) - 1 == RESTORED_ADD
    assert restored(said, heard, Spot(range(1, 2), range(1, 1 + len(passage))))


# Ten contractions are twenty words as said, but no more spoken words than the ten they replace.
def test_a_reference_of_as_many_spoken_words_is_not_restored_though_it_says_ten_more() -> None:
    mine = "we went to see the old mill by the river"
    theirs = "i'm you're he's she's we're they're isn't can't won't don't"
    said, heard = _said("so", *mine.split(), "yes"), _said("so", *theirs.split(), "yes")

    assert not restored(said, heard, Spot(range(1, 11), range(1, 11)))


# Each passage's own word count decides it the other way.
@pytest.mark.parametrize(
    ("passage", "put_in"),
    [
        ("uh um er ah eh hmm hm mm like oh erm dogs", False),
        ("we we went went to to the the old old mill mill", False),
        ("i won't and you can't but we don't wait", True),
    ],
    ids=["fillers-add-none", "a-word-said-twice-running-adds-one", "a-contraction-adds-its-words"],
)
def test_the_restore_counts_a_dropped_passage_as_said(passage: str, put_in: bool) -> None:
    words = passage.split()
    said, heard = _said("so", "it", "yes"), _said("so", *words, "yes")

    assert (len(words) - 1 >= RESTORED_ADD) is not put_in
    assert restored(said, heard, Spot(range(1, 2), range(1, 1 + len(words)))) is put_in


# Each passage is RESTORED_ADD words as said, its repeat and fillers aside: one word short.
@pytest.mark.parametrize(
    "passage",
    [
        "dunno dunno we paid five hundred dollars in total",
        "dunno um dunno we paid five hundred dollars in total",
        "we paid you um know exactly five hundred dollars for the old car",
        "we paid you you know exactly five hundred dollars for this old car",
        "dunno you um know dunno we paid five hundred dollars in total",
        "we paid ya know exactly five hundred dollars for the old car",
        "we found the root cause because the old car broke down",
    ],
    ids=[
        "a-contraction-said-twice-running",
        "a-contraction-said-twice-around-a-filler",
        "a-filler-inside-a-filler-pair",
        "a-word-repeated-inside-a-filler-pair",
        "a-filler-pair-split-between-a-repeated-contraction",
        "a-filler-pair-written-ya-know",
        "a-clip-written-bare-beside-its-expansion",
    ],
)
def test_the_restore_counts_no_repeat_or_filler_in_a_passage(passage: str) -> None:
    words, said = passage.split(), _said("so", "it", "yes")
    heard, more = _said("so", *words, "yes"), _said("so", *words, "today", "yes")

    assert not restored(said, heard, Spot(range(1, 2), range(1, len(words) + 1)))
    assert restored(said, more, Spot(range(1, 2), range(1, len(words) + 2)))


# Nine words and a contraction beside its expansion: RESTORED_ADD words as said, one short.
@pytest.mark.parametrize(
    ("clipped", "spelled"),
    [
        ("'cause", "because"),
        ("because", "\u2019cause"),
        ("'cos", "because"),
        ("'Em", "them"),
        ("'til", "until"),
    ],
    ids=["cause", "curly-after", "cos", "em", "til"],
)
def test_the_restore_counts_a_contraction_beside_its_expansion_once(
    clipped: str, spelled: str
) -> None:
    words = ["we", "sold", "it", clipped, spelled, "the", "old", "car", "broke", "down", "again"]
    said = _said("so", "it", "yes")
    heard, more = _said("so", *words, "yes"), _said("so", *words, "today", "yes")

    assert not restored(said, heard, Spot(range(1, 2), range(1, len(words) + 1)))
    assert restored(said, more, Spot(range(1, 2), range(1, len(words) + 2)))


# The spot starts after the first "we", so the reference's reading opens with its repeat.
def test_the_restore_counts_a_word_repeated_across_the_spots_edge_as_none() -> None:
    passage = ["we", "paid", "exactly", "five", "hundred", "dollars", "for", "the", "old", "red"]
    passage += ["car"]
    said, heard = _said("we", "left"), _said("we", *passage)
    spot = Spot(range(1, 2), range(1, 1 + len(passage)))

    assert find_spots(said, heard) == [spot]
    assert len(passage) - 1 == RESTORED_ADD
    assert not restored(said, heard, spot)


@pytest.mark.parametrize(
    "hyphen", ["-", "\u2010", "\u2011"], ids=["hyphen", "unicode-hyphen", "no-break-hyphen"]
)
def test_the_restore_counts_a_number_joined_by_any_hyphen_word_by_word(hyphen: str) -> None:
    passage = ["we", "paid", f"twenty{hyphen}five", "dollars", "at", "the", "new", "store"]
    passage += ["on", "tuesday"]
    said, heard = _said("so", "it", "yes"), _said("so", *passage, "yes")

    assert restored(said, heard, Spot(range(1, 2), range(1, 1 + len(passage))))


# On its own "oh" is a filler; in a time or a year it is a zero, a number word.
@pytest.mark.parametrize(
    "passage",
    [
        "we met at six oh five before the train left town",
        "she was born in nineteen oh five in a small town",
        "we open at five oh five on the first monday morning",
    ],
    ids=["a-time", "a-year", "a-time-whose-digits-repeat"],
)
def test_the_restore_counts_an_oh_said_as_a_zero(passage: str) -> None:
    words = passage.split()
    said, heard = _said("so", "it", "yes"), _said("so", *words, "yes")

    assert len(words) - 1 == RESTORED_ADD
    assert restored(said, heard, Spot(range(1, 2), range(1, 1 + len(words))))


# An "oh" is a zero only where the number reader reads that one into a number.
@pytest.mark.parametrize(
    ("passage", "after", "put_in"),
    [
        ("we met at six oh five oh, before the train left town", "yes", True),
        ("we left at six. Oh, five men followed us back home", "yes", False),
        ("we met before the train left town at six oh five", "oh well", True),
    ],
    ids=["a-filler-oh-after-the-time", "an-oh-after-a-full-stop", "a-filler-oh-the-next-word"],
)
def test_the_restore_reads_an_oh_as_a_zero_where_the_number_reader_does(
    passage: str, after: str, put_in: bool
) -> None:
    words = passage.split()
    said, heard = _said("so", "it", *after.split()), _said("so", *words, *after.split())

    assert restored(said, heard, Spot(range(1, 2), range(1, 1 + len(words)))) is put_in


# "you know" after the matched "we" holds no word, so the reference's "we" still repeats it.
def test_the_restore_sees_a_repeat_across_the_spots_edge_past_a_filler_pair() -> None:
    passage = ["we", "paid", "exactly", "five", "hundred", "dollars", "for", "the", "old", "red"]
    passage += ["car"]
    said, heard = _said("we", "you", "know", "left"), _said("we", "you", "know", *passage)
    spot = Spot(range(3, 4), range(3, 3 + len(passage)))

    assert find_spots(said, heard) == [spot]
    assert not restored(said, heard, spot)


# Only the spot's own words count: what a matched word becomes on one side adds none.
@pytest.mark.parametrize(
    ("mine", "theirs", "spot", "put_in"),
    [
        (
            "i mean",
            "i called the local office to get a new appointment",
            Spot(range(1, 2), range(1, 10)),
            False,
        ),
        (
            "pad six oh hello yes",
            "pad six oh five dollars and twenty more for that old red car yes",
            Spot(range(3, 4), range(3, 13)),
            False,
        ),
        (
            "you left yes",
            "you know we paid exactly five hundred dollars for that old red car yes",
            Spot(range(1, 2), range(1, 13)),
            True,
        ),
    ],
    ids=[
        "a-matched-word-closing-a-filler-pair",
        "a-matched-oh-the-reference-reads-as-a-zero",
        "a-matched-word-opening-a-filler-pair",
    ],
)
def test_the_restore_counts_only_the_spots_own_words(
    mine: str, theirs: str, spot: Spot, put_in: bool
) -> None:
    said, heard = _said(*mine.split()), _said(*theirs.split())

    assert restored(said, heard, spot) is put_in


def test_the_readme_says_the_restore_counts_a_spelled_out_number_word_by_word() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        "counted as said (a spelled-out number word by word), fillers and repeats aside"
        in " ".join(readme.split())
    )


def test_the_docs_say_an_ampersand_inside_a_word_reads_as_and() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        'An "&" inside a word ("AT&T") where the other transcript has "and" makes no spot.'
        in " ".join(readme.split())
    )
    assert '("AT&T", "AT and T")' in " ".join((find_spots.__doc__ or "").split())


def test_the_readme_says_which_ampersand_pairs_are_still_spots() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        'makes no spot. A name written with points ("A.T.&T." against "A.T. and T.") or with an '
        '"A" apart ("AT&T" against "A T and T") can still be a spot. Beside another "and", so can '
        'a name with a hyphen ("R&D-heavy" against "R and D heavy") and any the other transcript '
        'does not have as exactly the same words, such as with a filler inside it ("R&D" against '
        '"R uh and D") or its letters apart ("PG&E" against "P G and E").'
        in " ".join(readme.split())
    )
    pairs = [
        ("A.T.&T.", "A.T. and T."),
        ("AT&T", "A T and T"),
        ("R&D-heavy", "R and D heavy"),
        ("R&D", "R uh and D"),
        ("PG&E", "P G and E"),
    ]
    for name, words in pairs:
        # The word left out puts the reference 1 s late.
        late = _said("so", "lunch", "and", *words.split(), "sat", "down")[1:]
        assert find_spots(_said("lunch", "and", name, "sat", "down"), late), name


def test_a_contraction_beside_a_repeated_word_is_no_spot() -> None:
    # "not" of "don't" is no false start of "note": it is a part of one written word, so only
    # the repeat of "note" differs, and a word said twice is no spot.
    transcript = _said("dunno", "John", "mat", "do", "not", "note", "dunno", "it", "today")
    reference = _said("dunno", "John", "mat", "don't", "note", "note", "dunno", "it", "today")

    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []
    # Once the repeat folds, "pl" is still a whole written word and a false start of "please".
    assert alike(["don't", "don't", "pl", "please"], ["don't", "please"], ["so"], ["go"])


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        (_said("so", "don't", "note", "go", "go"), _said("so", "do", "not", "note", "go")),
        (_said("so", "isn't", "note", "fine", "fine"), _said("so", "is", "not", "note", "fine")),
        (_said("so", "kinda", "often", "then", "then"), _said("so", "kind", "of", "often", "then")),
        (_said("so", "gonna", "tomorrow", "a", "a"), _said("so", "going", "to", "tomorrow", "a")),
    ],
    ids=["not", "is-not", "of", "to"],
)
def test_a_contraction_before_a_word_it_begins_then_a_repeat_is_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    # Both spots hold the repeat's first copy, so "not" folding into "note" on one side only
    # would make the same words differ.
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        (
            _said("dunno", "John", "mat", "do", "not", "note", "note", "dunno", "it", "today"),
            _said("dunno", "John", "mat", "don't", "note", "dunno", "it", "today"),
        ),
        (_said("so", "kind", "of", "often", "often", "go"), _said("so", "kinda", "often", "go")),
    ],
    ids=["not", "of"],
)
def test_the_spelled_out_side_saying_the_next_word_twice_is_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    # Only the spelled-out spot holds the repeat's first copy, so "not" folding into "note" there
    # would make the same words differ.
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        (_said("so", "to-today", "go"), _said("so", "tod-today", "go")),
        (_said("so", "me-meeting", "go"), _said("so", "mee-meeting", "go")),
        (_said("I", "have", "to-today", "go"), _said("I", "have", "tod-today", "go")),
        (
            _said("so", "don't", "note", "to-today", "go", "go"),
            _said("so", "do", "not", "note", "tod-today", "go"),
        ),
    ],
    ids=["to", "me", "have-to", "beside-dont"],
)
def test_a_false_start_of_a_word_a_contraction_ends_with_is_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    # "to" ends "gonna" and "hafta" read out, yet before "today" it is a false start as "tod" is,
    # and beside it "do not" and "don't" still fold alike.
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


@pytest.mark.parametrize(
    ("transcript", "reference"),
    [
        (
            _said("I", "didn't", "notice", "we", "have", "to-tomatoes"),
            _said("I", "did", "not", "notice", "we've", "tom-tomatoes"),
        ),
        (
            _said("so", "don't", "note", "we", "have", "to-today", "ok"),
            _said("so", "do", "not", "note", "we've", "tod-today", "ok"),
        ),
    ],
    ids=["didnt-weve", "dont-weve"],
)
def test_contractions_written_out_on_the_other_side_beside_a_false_start_are_no_spot(
    transcript: list[Word], reference: list[Word]
) -> None:
    # "did not" reads as "didn't" and "we have" as "we've", yet "to" after "have" is a false start
    # of "tomatoes" as "tom" is: neither side holds "hafta".
    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


def test_a_word_said_twice_inside_a_written_out_contraction_is_no_spot() -> None:
    # Once "not not" folds, "do not know" reads as "dunno", so "know" is no false start of
    # "Knowles" on either side.
    transcript = _said("I", "dunno", "Knowles", "personally", "personally")
    reference = _said("I", "do", "not", "not", "know", "Knowles", "personally")

    assert find_spots(transcript, reference) == []
    assert find_spots(reference, transcript) == []


def test_a_compound_repeated_beside_its_split_form_is_no_spot() -> None:
    # "every day" said running with "everyday" is the word said twice, one copy written apart.
    rows = [
        (
            "day after day everyday everyday every week",
            "day after day every day everyday every week",
        ),
        ("I go everyday everyday now", "I go every day everyday now"),
        ("I go everyday everyday now", "I go everyday every day now"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]

    assert spots == [[], [], []]


def test_a_word_beside_its_article_split_form_is_not_said_twice() -> None:
    # "the rapist" is not "therapist" written apart, so saying it beside "therapist" is no repeat.
    assert not alike(["therapist", "the", "rapist"], ["therapist"], ["saw"], ["now"])


def test_an_acronym_against_its_letters_said_one_at_a_time_is_no_spot() -> None:
    # Spelled out, "LLM" repeats a letter and "API" starts with the letter "a"; neither is a
    # word said twice or split off as an article.
    rows = [
        ("we run the LLM here", "we run the L L M here"),
        ("we call the API here", "we call the A P I here"),
        ("we host on AWS now", "we host on A W S now"),
        ("we write the SSS file", "we write the S S S file"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert (spots, back) == ([[], [], [], []], [[], [], [], []])


def test_the_article_a_before_a_letter_against_the_word_they_spell_is_a_spot() -> None:
    # "a D" can be the article and a grade, so it is not "ad" spelled out letter by letter.
    rows = [
        ("I got a D on it", "I got ad on it"),
        ("it fits to a T now", "it fits to at now"),
        ("she is a B student", "she is ab student"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert ([len(found) for found in spots], [len(found) for found in back]) == (
        [1, 1, 1],
        [1, 1, 1],
    )


def test_an_acronym_against_its_letters_in_lower_case_is_no_spot() -> None:
    # Case is folded, so "a" among lower-case letters is a letter, not the article.
    rows = [("we say API here", "we say a p i here"), ("we add RAM now", "we add r a m now")]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert (spots, back) == ([[], []], [[], []])


def test_a_capital_a_before_one_letter_against_the_acronym_they_spell_is_no_spot() -> None:
    # Only a lower-case "a" before one letter is the article; "A I" is two letters of "AI".
    rows = [("we use AI here", "we use A I here"), ("buy AA cells now", "buy A A cells now")]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert (spots, back) == ([[], []], [[], []])


def test_two_words_each_written_apart_one_matched_word_apart_are_no_spot() -> None:
    # Each respacing alone is no spot; merged into one spot, they are still no disagreement.
    rows = [
        ("we weigh overweight underweight now", "we weigh over-weight under-weight now"),
        ("we meet everyday weekend too", "we meet every day week end too"),
        ("use the Nixflake, the Nixflake here", "use the Nix flake, the Nix flake here"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert (spots, back) == ([[], [], []], [[], [], []])


def test_a_modal_have_or_will_contraction_against_its_expansion_is_no_spot() -> None:
    # Each reads one way only, unlike "he'd" or "she's".
    pairs = [
        ("should've", "should have"),
        ("could've", "could have"),
        ("would've", "would have"),
        ("might've", "might have"),
        ("must've", "must have"),
        ("mustn't", "must not"),
        ("who'll", "who will"),
        ("there'll", "there will"),
        ("needn't", "need not"),
        ("shan't", "shall not"),
        ("mightn't", "might not"),
        ("what'll", "what will"),
        ("this'll", "this will"),
    ]
    found = [
        (
            contraction,
            find_spots(_said("we", contraction, "gone"), _said("we", *expansion.split(), "gone")),
        )
        for contraction, expansion in pairs
    ]

    assert found == [(contraction, []) for contraction, _ in pairs]


def test_a_percent_sign_written_as_a_word_against_percent_is_no_spot() -> None:
    # Parakeet writes some "%" apart; a spot that left it out would drop or double it when picked.
    pairs = [
        (_said("we", "are", "5", "%", "up"), _said("we", "are", "five", "percent", "up")),
        (_said("ninety", "nine", "percent", "sure"), _said("99", "%", "sure")),
    ]
    found = [find_spots(said, heard) + find_spots(heard, said) for said, heard in pairs]

    assert found == [[], []]


def test_a_percent_sign_written_as_a_word_against_one_on_its_number_stays_out_of_a_spot() -> None:
    # A spot that held the "%" written apart, against "5%", would drop or double it when picked.
    apart = _timed(("grew", 0.0, 0.4), ("5", 0.5, 0.8), ("%", 0.8, 1.2), ("up", 1.3, 1.6))
    joined = _timed(("grew", 0.0, 0.4), ("5%", 0.5, 1.2), ("down", 1.3, 1.6))
    spaced = _timed(
        ("grew", 0.0, 0.4), ("5", 0.5, 0.8), ("%", 0.8, 1.2), ("to", 1.3, 1.5), ("day", 1.5, 1.8)
    )
    whole = _timed(("grew", 0.0, 0.4), ("5%", 0.5, 1.2), ("today", 1.3, 1.8))

    found = [
        find_spots(apart, joined),
        find_spots(joined, apart),
        find_spots(spaced, whole) + find_spots(whole, spaced),
    ]

    assert found == [[Spot(range(3, 4), range(2, 3))], [Spot(range(2, 3), range(3, 4))], []]


def test_a_percent_sign_written_as_a_word_with_punctuation_against_percent_is_no_spot() -> None:
    # Parakeet joins a following comma or point onto the word before it, the "%" too.
    pairs = [
        (_said("we", "are", "5", "%.", "Up"), _said("we", "are", "five", "percent.", "Up")),
        (_said("we", "are", "five", "percent,", "up"), _said("we", "are", "5", "%,", "up")),
    ]
    found = [find_spots(said, heard) + find_spots(heard, said) for said, heard in pairs]

    assert found == [[], []]


def test_a_percent_sign_on_its_number_neither_widens_nor_splits_a_spot() -> None:
    # A "%" on its number is no word of its own: against a number without one it stays out of the
    # spot beside it, and it parts no two differences one word apart.
    rows = [
        ("sales rose 5% today", "sales rose 5 yesterday"),
        ("added 5% tax", "removed 5% discount"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    expected = [[Spot(range(3, 4), range(3, 4))], [Spot(range(3), range(3))]]
    assert (spots, back) == (expected, expected)


@pytest.mark.parametrize(
    ("transcript", "reference", "spot"),
    [
        (
            _said("rose", "5", "%", "today"),
            _said("rose", "5", "yesterday"),
            Spot(range(3, 4), range(2, 3)),
        ),
        (_said("type", "%%", "here"), _said("type", "there"), Spot(range(2, 3), range(1, 2))),
        (
            _said("grew", "5", "\u2019", "%", "up"),
            _said("grew", "5%", "down"),
            Spot(range(4, 5), range(2, 3)),
        ),
        (
            _said("rates", "5", "%,", "7", "%", "today"),
            _said("rates", "5%,", "7%", "yesterday"),
            Spot(range(5, 6), range(3, 4)),
        ),
        (
            _said("from", "5%", "to", "5", "flat"),
            _said("from", "5", "to", "5", "%", "down"),
            Spot(range(4, 5), range(5, 6)),
        ),
        (
            _said("added", "5%", "tax"),
            _said("removed", "5", "%", "discount"),
            Spot(range(3), range(4)),
        ),
    ],
    ids=["lacking", "double", "quote-between", "two-rates", "other-copy", "two-spots"],
)
def test_a_percent_sign_written_as_a_word_matched_nowhere_stays_out_of_a_spot(
    transcript: list[Word], reference: list[Word], spot: Spot
) -> None:
    # In a spot, a "%" the other side has nowhere would be dropped or doubled when picked.
    found = (find_spots(transcript, reference), find_spots(reference, transcript))

    assert found == ([spot], [Spot(spot.reference, spot.transcript)])


def test_an_ordinal_past_tenth_in_digits_or_words_is_no_spot() -> None:
    pairs = [
        (("12th",), ("twelfth",)),
        (("21st",), ("twenty", "first")),
        (("33rd",), ("thirty", "third")),
    ]
    found = [
        find_spots(_said("the", *digits, "of", "May"), _said("the", *words, "of", "May"))
        + find_spots(_said("the", *words, "of", "May"), _said("the", *digits, "of", "May"))
        for digits, words in pairs
    ]

    assert found == [[], [], []]


def test_each_ordinal_through_99th_in_digits_against_its_words_is_no_spot() -> None:
    # fmt: off
    to_19 = (
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
        "seventeenth", "eighteenth", "nineteenth",
    )
    # fmt: on
    in_words = [[word] for word in to_19] + [
        words
        for stem in ("twent", "thirt", "fort", "fift", "sixt", "sevent", "eight", "ninet")
        for words in ([f"{stem}ieth"], *([f"{stem}y", one] for one in to_19[:9]))
    ]
    # An ordinal in digits ends in the last two letters of its words: "21st", "twenty first".
    spotted = [
        (digits, words)
        for number, words in enumerate(in_words, start=1)
        for digits in [f"{number}{words[-1][-2:]}"]
        if find_spots(_said("the", digits, "day"), _said("the", *words, "day"))
        or find_spots(_said("the", *words, "day"), _said("the", digits, "day"))
    ]

    assert (len(in_words), spotted) == (99, [])


def test_an_ordinal_after_a_count_in_digits_or_words_is_no_spot() -> None:
    # A count stays a word before an ordinal in words ("two twelfth"), not before one in digits.
    rows = [
        ("the two 12th graders", "the two twelfth graders"),
        ("we hung two 21st century painters", "we hung two twenty first century painters"),
        ("those three 1st places", "those three first places"),
        ("the two 12th graders", "the 2 twelfth graders"),
        ("the 2 12th graders", "the two twelfth graders"),
        ("the 2 21st graders", "the two twenty first graders"),
        ("the 2 21st graders", "the two Twenty-First graders"),
        ("we saw 21 3rd graders", "we saw twenty one third graders"),
        ("we hung two 21st century painters", "we hung two twenty second century painters"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert (spots, back) == (
        [*[[]] * 8, [Spot(range(3, 4), range(3, 5))]],
        [*[[]] * 8, [Spot(range(3, 5), range(3, 4))]],
    )


def test_an_ordinal_in_digits_after_a_count_against_a_time_or_year_is_a_spot() -> None:
    # "two 21st" is said "two twenty first", which also reads as the time "2:20 first": in words
    # alone it reads either way.
    rows = [
        ("the two 21st graders", "the 2:20 first graders"),
        ("the twenty 22nd regiment", "the 2020 second regiment"),
        ("the twenty 21st-place finishers", "the two thousand twenty um first-place finishers"),
        ("the two twenty first graders", "the 2:20 1st graders"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert (spots, back) == (
        [
            [Spot(range(1, 3), range(1, 3))],
            [Spot(range(1, 3), range(1, 3))],
            [Spot(range(1, 3), range(1, 6))],
            [],
        ],
        [
            [Spot(range(1, 3), range(1, 3))],
            [Spot(range(1, 3), range(1, 3))],
            [Spot(range(1, 6), range(1, 3))],
            [],
        ],
    )


def test_a_hyphenated_false_start_after_a_spelled_out_contraction_is_a_spot() -> None:
    # "not-" begins "notice": each transcript says "I do notice", each reference "I do not notice".
    for transcript, reference in [
        (_said("I", "do", "not-notice", "notice", "it"), _said("I", "I", "don't", "notice", "it")),
        (_said("so", "I", "do", "not-notice", "it"), _said("so", "I", "don't", "notice", "it")),
    ]:
        assert find_spots(transcript, reference) != []
        assert find_spots(reference, transcript) != []


def test_a_hyphenated_false_start_in_a_spelled_out_contraction_after_a_repeat_is_a_spot() -> None:
    # The repeat before the run folds first: the mark must stay on "not", not shift to "notice".
    rows = [
        ("I I do not-notice it", "I don't notice it"),
        ("so so I do not-notice it", "so I don't notice it"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert ([len(found) for found in spots], [len(found) for found in back]) == ([1, 1], [1, 1])


def test_a_hyphenated_false_start_in_a_spelled_out_contraction_after_a_filler_is_a_spot() -> None:
    # The fillers before the run go before it is read: the mark must stay on "not".
    rows = [
        ("I um do not-notice it", "I don't notice it"),
        ("I um uh do not-notice it", "I don't notice it"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert ([len(found) for found in spots], [len(found) for found in back]) == ([1, 1], [1, 1])


def test_a_hyphen_in_a_spelled_out_contraction_leaves_its_other_parts_held() -> None:
    # Only "kind" is written before the "-": "of" stays the part of "kinda", no false start.
    rows = [
        ("I am kind-of offended", "I am kinda off-offended"),
        ("I am sort-of offended", "I am sorta off-offended"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert (spots, back) == ([[], []], [[], []])


def test_a_hyphen_before_a_filler_or_repeat_in_a_spelled_out_contraction_is_no_spot() -> None:
    # The token after "not-" goes, so "not" begins no later word: it stays the part of "don't".
    rows = [
        ("I do not-uh notice notice it", "I don't notice it"),
        ("I do not-not notice notice it", "I don't notice it"),
    ]

    spots = [find_spots(_said(*one.split()), _said(*other.split())) for one, other in rows]
    back = [find_spots(_said(*other.split()), _said(*one.split())) for one, other in rows]

    assert (spots, back) == ([[], []], [[], []])
