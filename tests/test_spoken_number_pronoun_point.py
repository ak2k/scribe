"""A "point" after "she's" or "what's up" opens a decimal dollar amount."""

from __future__ import annotations

from scribe.cleanup import verify_numbers
from scribe.spoken_numbers import digitize

_WORDS = ("he", "she", "who", "what", "here", "where", "She", "WHERE")


def test_a_dollar_amount_after_a_pronoun_with_is_and_point_is_a_decimal() -> None:
    leads = [f"{word}{mark}s" for word in _WORDS for mark in ("'", "\u2019")]
    spoken = [f"{lead}{way} point five dollars" for lead in leads for way in ("", " up", " Down")]
    assert [digitize(text) for text in spoken] == [
        f"{lead}{way} 0.5 dollars" for lead in leads for way in ("", " up", " Down")
    ]

    for way in ("", " up", " down"):
        before = f"she's{way} point five dollars"
        for after, missing, added in (("$0.50", [], []), ("$5", ["$0.5"], ["$5"])):
            diff = verify_numbers(before, f"she's{way} {after}")
            assert (diff.missing, diff.added) == (missing, added)

    # Another word's "'s" may be a possessive, and one of the six ending a longer word
    # is another word, so the amount stays whole.
    for lead in ("Jess's", "the dog's", "everyone's", "everywhere's", "ashe's", "somewhere's"):
        for way in ("", " up", " down"):
            text = f"{lead}{way} point five dollars"
            assert digitize(text) == f"{lead}{way} point 5 dollars"

    # A period joins the word to the one before it, so it is no verb before "up".
    for lead in ("x.she's", "main.what\u2019s"):
        for way in ("up", "down"):
            text = f"{lead} {way} point five dollars"
            assert digitize(text) == f"{lead} {way} point 5 dollars"
