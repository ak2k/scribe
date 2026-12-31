"""The terms hook reads a markdown link to a file as its text and its target."""

from __future__ import annotations

from pathlib import Path

from scribe.session_terms import extract_terms


def test_a_markdown_link_to_a_file_gives_its_text_and_its_target() -> None:
    assert extract_terms("see [cli.py](src/scribe/cli.py) and [the notes](docs/notes.md).") == [
        "cli.py",
        "cli.py",
        "src/scribe/cli.py",
        "notes.md",
        "docs/notes.md",
    ]
    # Each way a target may start.
    targets = (
        *("docs/a.md", "_x/a.md", "~/a.md", "./a.md", "/x/a.md", "<docs/a.md>", "2026/a.md"),
        # A "." alone is enough, and the first letter may be any letter.
        *("a.md", "\u00e9/a.md"),
    )
    for target in targets:
        alone = ["run_hook", *extract_terms(target)]
        assert extract_terms(f"[run_hook]({target})") == alone, target
    # A web target stays no term, so only the file name in the text is one.
    assert extract_terms("[cli.py](https://example.com/a/b.py)") == ["cli.py"]
    # A key in either half is refused, and the other half is kept.
    key = "ghp_" + "a1B2c3D4" * 4
    assert extract_terms(f"[{key}](docs/notes.md)") == ["notes.md", "docs/notes.md"]
    assert extract_terms(f"[cli.py](docs/{key})") == ["cli.py"]
    # "](" in a pattern or in code is no link: the token stays whole and gives no term.
    assert extract_terms("[A-Za-z](?![a-z]) and rows[a_b](n)") == []
    assert extract_terms("cli.py](?x.y) cli.py](n).value") == []
    # The "." or "/" must come before the next blank or bracket.
    for stop in " \u2013\u2014()[]{}<>":
        assert "cli.py" not in extract_terms(f"cli.py](n{stop}x.y"), stop


def test_the_readme_says_how_a_markdown_link_is_read() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        "A markdown link to a file, such as `[notes](docs/notes.md)`, is read as "
        "its text and its target."
    ) in " ".join(readme.split())
