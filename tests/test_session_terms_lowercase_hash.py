"""The terms hook refuses a long run of lower-case letters and digits, such as a store hash."""

from __future__ import annotations

from pathlib import Path

from scribe.session_terms import extract_terms


def test_a_long_run_of_lower_case_letters_and_digits_is_not_a_term() -> None:
    # Built at run time, so no hash-shaped run is in the file.
    store = "k2xg7bqz" * 4
    # 20 characters, 3 of them digits: both floors.
    shortest = "ghij1klmn2" + "pqrs3tvwxy"
    short = shortest[:-1]
    two_digits = "ghij1klmn2" + "pqrswtvwxy"
    capital_first = "cfg.Q" + shortest
    capital_last = "cfg." + shortest + "Q"
    text = (
        f"{store} /nix/store/{store}-jq-1.8 /nix/store/{store}-src/bin/run_hook.py "
        f"token:{store} cache_{store}.json {shortest} "
        # Kept: one short, two digits, a capital at either end of the run, one version digit.
        f"{short} {two_digits} {capital_first} {capital_last} internationalizationutils2"
    )

    assert extract_terms(text) == [
        "run_hook.py",
        short,
        two_digits,
        capital_first,
        capital_last,
        "internationalizationutils2",
    ]


def test_the_readme_says_which_lower_case_runs_are_left_out() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    assert (
        "It leaves out a term that holds a run of 20 or more lower-case letters and digits, "
        "at least 3 of them digits, as a Nix store hash does. A file name with no such run "
        "stays, even when its path holds one."
    ) in " ".join(readme.split())


def test_a_path_that_looks_like_a_mixed_case_key_goes_with_its_file_name() -> None:
    store = "/nix/store/" + "k2xg7bqz" * 4
    # Key-shaped without its slashes, then in one part.
    assert extract_terms(f"{store}-source/Makefile {store}-MyApp/bin/run_hook.py") == []

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert (
        "stays, even when its path holds one. But a path is left out with its file name if one "
        "part of it, or all of it without the slashes, looks like a mixed-case key, as in "
        "`/nix/store/<hash>-source/Makefile`."
    ) in " ".join(readme.split())
