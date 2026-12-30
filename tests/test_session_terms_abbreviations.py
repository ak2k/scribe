"""The terms hook keeps no abbreviation of ordinary prose as a term."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from scribe.session_sources import remote_source
from scribe.session_terms import (
    WINDOW,
    SessionBlock,
    SessionRecord,
    TermCount,
    extract_terms,
    format_block,
    parse_blocks,
    write_merged,
)


def test_an_abbreviation_of_ordinary_prose_is_no_term() -> None:
    prose = (
        "Pick one (e.g. the first), i.e., the oldest. E.g.: call at 9 a.m. or 5 p.m., "
        "by phone and/or mail, before 6 P.M."
    )

    assert extract_terms(prose) == []
    # A short file name and a path of plain words keep their shape and stay terms.
    assert extract_terms("a.md and src/scribe, e.g. x.py") == ["a.md", "src/scribe", "x.py"]


def test_a_merge_leaves_out_an_abbreviation_an_older_hook_stored(tmp_path: Path) -> None:
    now = datetime(2026, 10, 5, 12, tzinfo=UTC)
    older = ("e.g", "I.e", "a.m", "P.M", "And/Or", "a.c")
    stored = [TermCount(term=term, count=1, last_seen=now) for term in older]
    record = SessionRecord(
        session_id="s", cwd="/w", updated=now, ranked=now, entrypoint="cli", terms=stored
    )
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "s.json").write_text(record.model_dump_json(), encoding="utf-8")

    write_merged(tmp_path, now=now)

    merged = parse_blocks((tmp_path / "current.txt").read_text(encoding="utf-8"))
    assert [block.terms for block in merged] == [("a.c",)]


def test_the_readme_names_the_abbreviations_that_are_never_terms() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        'The abbreviations "e.g.", "i.e.", "a.m.", "p.m." and "and/or" are never '
        "terms, in any letter case."
    ) in " ".join(readme.split())


def test_an_abbreviation_before_a_bracket_or_a_slash_is_no_term() -> None:
    assert extract_terms("(e.g.( the first ), i.e.() and 9 a.m.() or P.M.:( x") == []
    assert extract_terms("x/e.g./ a.c() x.h(") == ["x/e.g./", "a.c", "x.h"]


def test_an_abbreviation_in_a_file_an_older_hook_wrote_is_not_sent() -> None:
    now = datetime(2026, 10, 5, 12, tzinfo=UTC)
    terms = ("e.g", "I.e", "a.m.", "P.M", "And/Or", "a.c", "src/e.g")
    text = format_block(SessionBlock("s", now, now + WINDOW, terms, "/w", ()))
    source = remote_source("box-a", runner=lambda _argv, _timeout: text)

    source.refresh(lambda: now)

    assert [block.terms for block in source.live(now)] == [("a.c", "src/e.g")]


def test_a_merge_writes_no_abbreviation_an_older_hook_stored(tmp_path: Path) -> None:
    now = datetime(2026, 10, 5, 12, tzinfo=UTC)
    stored = [TermCount(term=term, count=1, last_seen=now) for term in ("e.g", "And/Or", "a.c")]
    record = SessionRecord(
        session_id="s", cwd="/w", updated=now, ranked=now, entrypoint="cli", terms=stored
    )
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "s.json").write_text(record.model_dump_json(), encoding="utf-8")

    write_merged(tmp_path, now=now)

    # The lines themselves: `parse_blocks` would hide an abbreviation the merge wrote.
    _header, *lines = (tmp_path / "current.txt").read_text(encoding="utf-8").splitlines()
    assert lines == ["a.c"]


def test_no_part_of_an_abbreviation_is_a_term() -> None:
    assert extract_terms("and/or:( x and/or.() y And/Or...( z and/or:12") == []
    assert not {"or.", "or:"} & set(extract_terms("and/or./ x and/or:/"))
    # A longer path that holds one stays, with its file name.
    assert extract_terms("x/and/or and/or.py") == ["x/and/or", "or.py", "and/or.py"]
