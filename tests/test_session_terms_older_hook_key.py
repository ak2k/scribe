"""`parse_blocks` leaves out a key or hash that a hook older than this reader wrote.

PYTEST_DONT_REWRITE: a failing assert prints no operand, so no key reaches a log.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scribe.session_terms import WINDOW, SessionBlock, format_block, parse_blocks
from scribe.xai_stt import MAX_KEYTERM_CHARS


def test_a_key_of_any_refused_shape_in_a_file_an_older_hook_wrote_is_left_out() -> None:
    now = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)
    # Built at run time, so no key-shaped run is in the file.
    mixed_case = "aB3x" * 6
    refused = (
        "hf_" + "AbCd" * 8,
        "ASIA" + "Q7RM" * 4,
        mixed_case,
        f"token:{mixed_case}",
        f"/srv/{mixed_case}/run_hook.py",
        "build-" + "3f9a" * 3,
    )
    # Kept, though the hook itself would write none of the last three.
    kept = ("run_hook.py", "xai-stt", "x", "API", "2fast")
    block = SessionBlock("s", now, now + WINDOW, (*refused, *kept), "/w", ("My tab",))

    (parsed,) = parse_blocks(format_block(block))

    assert parsed.terms == kept


def test_the_readme_says_which_terms_serve_leaves_out_of_a_session_file() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        "From each file it leaves out a term with a hash or key shape that the hook refuses "
        "(a run of 7 or more hex digits in one case, at least one of them 0-9; a run of 20 or "
        "more lower-case letters and digits, at least 3 of them digits; a mixed-case or "
        "capitals-and-digits key; or a known key prefix followed by key material), so a host "
        "with an older hook cannot send one."
    ) in " ".join(readme.split())


def test_a_line_no_keyterm_can_hold_is_left_out_without_a_slow_shape_test() -> None:
    now = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)
    longest = "n" * MAX_KEYTERM_CHARS
    # A corrupt file's line: the hash pattern takes seconds on a digit-free run of a-f this long.
    terms = ("a" * 30_000, longest + "n", longest)
    text = format_block(SessionBlock("s", now, now + WINDOW, terms, "/w", ("My tab",)))

    # CPU time of this thread, so a busy machine cannot fail the test.
    started = time.thread_time()
    (parsed,) = parse_blocks(text)
    took = time.thread_time() - started

    assert took < 1, f"{took} s"
    assert parsed.terms == (longest,)


def test_a_failing_key_test_prints_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse_none(_term: str) -> bool:
        return False

    monkeypatch.setattr("scribe.session_terms._secret_shaped", refuse_none)
    with pytest.raises(AssertionError) as failure:
        test_a_key_of_any_refused_shape_in_a_file_an_older_hook_wrote_is_left_out()

    printed = str(failure.getrepr())
    assert not any(part * 2 in printed for part in ("AbCd", "Q7RM", "aB3x", "3f9a"))
