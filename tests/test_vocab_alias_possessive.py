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


def test_an_alias_written_with_a_possessive_gains_no_second_one() -> None:
    vocab = Vocab(
        terms=(),
        aliases=(
            Alias(heard="mcdonald", written="McDonald's"),
            Alias(heard="trader joe", written="Trader Joe\u2019s"),
            Alias(heard="arby", written="(Arby's)"),
            Alias(heard="wendy", written="WENDY'S"),
            Alias(heard="joe", written="Joe's Diner"),
        ),
    )

    # Already as the alias writes it, so there is no edit to report.
    assert deliver(["at", "McDonald's."], vocab) == (["at", "McDonald's."], [])
    # The name comes back as written, whichever apostrophe was heard.
    assert deliver(["mcdonald\u2019s,"], vocab)[0] == ["McDonald's,"]
    assert deliver(["trader", "joe's"], vocab)[0] == ["Trader", "Joe\u2019s"]
    assert deliver(["arby's!"], vocab)[0] == ["(Arby's)!"]
    assert deliver(["wendy's"], vocab)[0] == ["WENDY'S"]
    # One inside the written side does not end it.
    assert deliver(["joe's"], vocab)[0] == ["Joe's", "Diner's"]
