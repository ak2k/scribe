"""The terms hook refuses a Hugging Face token, with or without a digit."""

from __future__ import annotations

import string

from scribe.session_terms import extract_terms


def test_a_hugging_face_token_of_letters_alone_is_not_a_term() -> None:
    # Built at run time, so no token is in the file.
    token = "hf_" + string.ascii_letters[:34]
    assert extract_terms(f"revoke {token} but hf_hub_download stays") == ["hf_hub_download"]

    shortest = "hf_" + string.ascii_letters[:30]
    assert extract_terms(f"revoke {shortest}") == []
    # One letter short, glued to a letter, or an identifier with "_": all stay terms.
    kept = [shortest[:-1], f"s{shortest}", "hf_hub_download_with_retries"]
    assert extract_terms(" ".join(kept)) == kept
