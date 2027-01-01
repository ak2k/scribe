"""A key that starts with "_" or "-" stays refused behind a label and a mark."""

from __future__ import annotations

from scribe.session_terms import extract_terms


def test_a_mark_before_a_key_that_starts_with_an_underscore_or_hyphen_does_not_hide_it() -> None:
    # Joined from pieces, so that no scanner takes this file to hold a key.
    body = "Zq7" * 8
    for label in ("app.toml:", "web1@"):
        for mark in (".", "~", "+", ".~+"):
            for first in ("_", "-"):
                cited = f"{label}{mark}{first}{body}"
                assert extract_terms(cited) == [], cited
