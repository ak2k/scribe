"""The pick: an "&" inside a word reads as "and" where another "and" stands beside the name."""

from __future__ import annotations

from scribe.pick import find_spots, spot_contexts
from scribe.schema import Word


def _said(text: str) -> list[Word]:
    """One word a second, each 0.4 s long."""
    return [
        Word(text=word, start=float(index), end=index + 0.4, speaker=0)
        for index, word in enumerate(text.split())
    ]


def _readings(said: str, heard: str) -> list[tuple[str, str]]:
    one, other = _said(said), _said(heard)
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
