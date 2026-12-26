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
