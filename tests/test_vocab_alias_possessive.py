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
    # Otherwise the name comes back as the alias writes it.
    assert deliver(["mcdonald's,"], vocab)[0] == ["McDonald's,"]
    assert deliver(["trader", "joe\u2019s"], vocab)[0] == ["Trader", "Joe\u2019s"]
    assert deliver(["arby's!"], vocab)[0] == ["(Arby's)!"]
    assert deliver(["wendy's"], vocab)[0] == ["WENDY'S"]
    # One inside the written side does not end it.
    assert deliver(["joe's"], vocab)[0] == ["Joe's", "Diner's"]


def test_a_possessive_the_alias_writes_takes_the_apostrophe_heard() -> None:
    for heard, other in (("'", "\u2019"), ("\u2019", "'")):
        vocab = Vocab(
            terms=(),
            aliases=(
                Alias(heard="mcdonald", written=f"McDonald{other}s"),
                Alias(heard="arby", written=f"(Arby{other}s)"),
                Alias(heard="wendy", written=f"WENDY{other}S"),
                Alias(heard="o'brien", written=f"Pat O{other}Brien{other}s"),
                Alias(heard="ipek", written=f"\u0130pek{other}s"),
            ),
        )

        # Already right but for the apostrophe, which is the speaker's: no edit to report.
        name = ["at", f"McDonald{heard}s,"]
        assert deliver(name, vocab) == (name, [])
        # Everything else is as the alias writes it: punctuation, capitals, an earlier apostrophe.
        assert deliver([f"arby{heard}s!"], vocab)[0] == [f"(Arby{heard}s)!"]
        assert deliver([f"wendy{heard}s"], vocab)[0] == [f"WENDY{heard}S"]
        assert deliver([f"o'brien{heard}s"], vocab)[0] == ["Pat", f"O{other}Brien{heard}s"]
        # Lowercasing this capital makes the word longer.
        assert deliver([f"ipek{heard}s"], vocab)[0] == [f"\u0130pek{heard}s"]
        # With no possessive heard, the alias's own apostrophe stands.
        assert deliver(["mcdonald"], vocab)[0] == [f"McDonald{other}s"]


def test_a_possessive_quoted_apart_from_the_name_stays_where_it_was_heard() -> None:
    vocab = Vocab(
        terms=(),
        aliases=(
            Alias(heard="mcdonald", written="McDonald's"),
            Alias(heard="herder", written="herdr"),
            Alias(heard="c ++", written="C++"),
        ),
    )

    # A word of its own is no part of the name before it.
    for quoted in ("\u201c\u2019s\u201d", "('s)", '"\'s"', "-'s"):
        for heard, written in (("mcdonald", "McDonald's"), ("herder", "herdr")):
            assert deliver(["the", heard, quoted, "sign"], vocab) == (
                ["the", written, quoted, "sign"],
                [Edit(rule="alias", before=heard, after=written)],
            )
    # In the same word, the alias's own "'s" gives way to the one heard.
    assert deliver(["mcdonald('s)"], vocab)[0] == ["McDonald('s)"]
    assert deliver(['"mcdonald"\'s,'], vocab)[0] == ['"McDonald"\'s,']
    assert deliver(['"herder"\'s'], vocab)[0] == ['"herdr"\'s']
    # Punctuation the alias hears is part of the name, even as a word of its own.
    assert deliver(["c", "++'s"], vocab)[0] == ["C++'s"]


def test_a_phrase_the_alias_writes_is_not_written_into_itself() -> None:
    vocab = Vocab(
        terms=(),
        aliases=(
            Alias(heard="joe", written="Joe's Diner"),
            Alias(heard="arbee", written="Arby\u2019s & Sons"),
            Alias(heard="o'brien", written="Pat O'Brien's"),
            Alias(heard="trader jo", written="Big Trader Joe's"),
            Alias(heard="jo", written="Josephine"),
            Alias(heard="the old mac donald", written="The Old Mac Donald's Farm"),
            Alias(heard="levi", written="Levi's Men's Store"),
            Alias(heard="mark", written="Mark Cook"),
        ),
    )

    # A word beside the "'s" is the one the alias writes there, so the phrase was said in full.
    for said in (
        "Joe's Diner is open",
        "at joe\u2019s diner, then",
        "Joe's Diner's hours",
        "-- Joe's DINER\u2019S hours",
        "arbee's & sons",
        "Pat O'Brien's bar",
        "(Pat O'Brien\u2019s)",
        "big trader jo's",
        "the old mac donald's farm",
        "Levi's Men's Store",
    ):
        assert deliver(said.split(), vocab) == (said.split(), [])
    # Any other word beside it leaves a possessive of the name alone.
    assert deliver(["at", "joe's", "house"], vocab)[0] == ["at", "Joe's", "Diner's", "house"]
    assert deliver(["the", "o'brien's", "Pat"], vocab)[0] == ["the", "Pat", "O'Brien's", "Pat"]
    assert deliver(["arbee's", "-", "sons"], vocab)[0] == [
        "Arby\u2019s",
        "&",
        "Sons's",
        "-",
        "sons",
    ]
    # An alias that writes no possessive has none for the one heard to be.
    assert deliver(["mark's", "cook"], vocab)[0] == ["Mark", "Cook's", "cook"]
