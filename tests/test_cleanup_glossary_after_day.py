"""A name the glossary corrects right after a bare day is the same word to the number check."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, cast

from typer.testing import CliRunner

from scribe.cleanup import verify_numbers
from scribe.cli import app
from scribe.schema import Transcript
from tests.cleanup_fakes import patch_backend

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = "transcript_numbers.turns.json"
runner = CliRunner()


def _cleaned(
    where: Path,
    monkeypatch: pytest.MonkeyPatch,
    said: str,
    written: str,
    glossary: list[str],
) -> tuple[int, object]:
    """Run `scribe cleanup` over one turn; return the exit code and `numbers_added`."""
    where.mkdir()
    staged = where / NUMBERS
    shutil.copy(ROOT / "tests" / "fixtures" / NUMBERS, staged)
    transcript = Transcript.load(staged)
    turn = transcript.turns[0].model_copy(update={"text": said})
    transcript.model_copy(update={"turns": [turn]}).dump(staged)
    patch_backend(monkeypatch, mutate=lambda reply: reply.replace(said, written))
    options = [part for pair in glossary for part in ("--glossary", pair)]

    result = runner.invoke(app, ["cleanup", str(staged), *options])

    sidecar = where / "transcript_numbers.cleanup.json"
    assert sidecar.exists(), result.output
    decoded = cast("dict[str, object]", json.loads(sidecar.read_text(encoding="utf-8")))
    return result.exit_code, decoded["numbers_added"]


def test_a_name_the_glossary_corrects_after_a_bare_day_adds_no_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    same = [
        # The README's own example entry.
        ("On May tenth Ackme signed", "On May 10 Acme signed", ["ackme=Acme"]),
        # Any case, any blanks, after a filler; the longest entry wins.
        (
            "On May tenth, um, ACK \n me signed",
            "On May 10 Acme signed",
            ["ack=Ackley", "Ack Me=Acme"],
        ),
        # The first word of the right side is read as a word of the text is.
        ("On May tenth noo york signed", "On May 10 New York signed", ["noo york=New York"]),
        ("On May tenth Ackme signed", "On May 10 A.C.M.E. signed", ["ackme=A.C.M.E."]),
        # Cleanup left the garble: both texts are read alike.
        ("On May tenth Ackme signed", "On May 10 Ackme signed", ["ackme=Acme"]),
        # A number in an entry is not put into the text.
        ("On May tenth Ackme signed", "On May 10 Acme signed", ["ackme=Acme 365"]),
    ]
    added = [
        # An invented unit.
        ("On May tenth Ackme signed", "On May 10 euros signed", ["ackme=Acme"]),
        # A name the glossary does not hold.
        ("On May tenth Bravco signed", "On May 10 Bravo signed", ["ackme=Acme"]),
        # Whole words only.
        ("On May tenth Ackme signed", "On May 10 Acme signed", ["ack=Acme"]),
        # No chain of entries.
        ("On May tenth Ackme signed", "On May 10 Acme signed", ["ackme=Akme", "akme=Acme"]),
    ]
    rows = same + added

    results = [_cleaned(tmp_path / str(index), monkeypatch, *row) for index, row in enumerate(rows)]

    assert results == [(0, [])] * len(same) + [(3, ["10"])] * len(added)
    # The words of one entry are not looked for across two turns.
    assert verify_numbers(
        "May tenth ack\n\nme too", "May 10 Acme", glossary={"ack me": "Acme"}
    ).added == ["10"]
    # An entry with an empty side is skipped.
    empty_right = verify_numbers("May tenth", "May 10 Ackme", glossary={"Ackme": " "})
    empty_left = verify_numbers("May tenth", "May 10 Acme", glossary={" ": "Acme"})
    assert [empty_right.added, empty_left.added] == [["10"], ["10"]]


def test_the_readme_counts_a_glossary_correction_as_the_same_word() -> None:
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())

    assert (
        "A `--glossary` or `--glossary-file` correction counts as the same word: "
        'with "ackme=Acme", '
        '"May tenth Ackme" cleaned to "May 10 Acme" is no difference. '
        "Only the first word of each right side is compared."
    ) in text


def test_a_glossary_entry_hides_no_amount_after_a_bare_day() -> None:
    amounts = [
        # The sign stays the unit of the number, though the entry has a word for it.
        ("May tenth", "May 10, \u20ac", {"\u20ac": "euros"}),
        # The right side has no word to compare.
        ("May tenth", "May 10 Ackme left", {"ackme": "-"}),
    ]

    diffs = [verify_numbers(said, written, glossary=entry) for said, written, entry in amounts]

    assert [diff.added for diff in diffs] == [["10"], ["10"]]


def test_a_glossary_entry_is_read_in_a_turn_cut_in_chunks() -> None:
    said, written = "May tenth Ackme signed. We left", "May 10 Ackme signed.\n\nWe left"

    assert verify_numbers(said, written, glossary={"ackme": "Acme"}).added == []
