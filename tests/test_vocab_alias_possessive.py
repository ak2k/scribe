"""An alias rewrites the possessive of what it hears, as snapping does for a term."""

from __future__ import annotations

from pathlib import Path

from scribe.vocab import Alias, Edit, Vocab, deliver


def test_an_alias_rewrites_the_possessive_of_what_it_hears() -> None:
    vocab = Vocab(
        terms=(),
        aliases=(
            Alias(heard="herder", written="herdr"),
            Alias(heard="clawed code", written="Claude Code"),
            Alias(heard="furby's", written="virby"),
            Alias(heard="furby", written="Furby"),
            Alias(heard=".env", written="dotenv"),
        ),
    )

    for mark in ("'", "\u2019"):
        heard = f"open Herder{mark}s, then clawed code{mark}s logs"
        words, edits = deliver(heard.split(), vocab)

        assert " ".join(words) == f"open herdr{mark}s, then Claude Code{mark}s logs"
        assert edits == [
            Edit(rule="alias", before=f"Herder{mark}s,", after=f"herdr{mark}s,"),
            Edit(rule="alias", before=f"clawed code{mark}s", after=f"Claude Code{mark}s"),
        ]

    # An alias that itself hears a possessive is matched whole first.
    assert deliver(["furby's"], vocab)[0] == ["virby"]
    # A plain plural is another word, and an "'s" heard apart stays apart.
    assert deliver(["two", "herders"], vocab) == (["two", "herders"], [])
    assert deliver(["herder", "'s"], vocab)[0] == ["herdr", "'s"]
    # Only a lowercase "'s" counts, as for snapping.
    assert deliver(["HERDER'S"], vocab) == (["HERDER'S"], [])
    # Leading punctuation is kept, and an alias heard with it still needs it.
    assert deliver(["(herder's)"], vocab)[0] == ["(herdr's)"]
    assert deliver([".env's"], vocab)[0] == ["dotenv's"]
    assert deliver(["env's"], vocab) == (["env's"], [])


def test_the_readme_says_an_alias_rewrites_a_possessive() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        'An alias does the same: with `herder => herdr`, "herder\'s" comes back as "herdr\'s".'
    ) in " ".join(readme.split())
