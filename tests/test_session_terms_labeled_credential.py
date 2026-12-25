"""The terms hook refuses a key-shaped run joined to a label or to a host."""

from __future__ import annotations

from scribe.session_terms import extract_terms


def test_a_credential_after_a_colon_or_before_an_at_sign_is_not_a_term() -> None:
    # Built at run time, so no key-shaped run is in the file.
    key = "Zq7" * 8
    # Its pieces are short, so only the run joined across "/" looks like a key.
    slashed = "/".join(["Zq7Zq7"] * 4)
    text = (
        f"x-api-key:{key} user:{key}@forge.example {key}@forge.example "
        f"token:{slashed} host:keys/{key}/run.py "
        "but src/scribe/cli.py:45 and git@forge.example stay"
    )

    assert extract_terms(text) == ["cli.py:45", "src/scribe/cli.py:45", "git@forge.example"]
