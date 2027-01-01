"""The terms hook reads a file cited with its line number as the file."""

from __future__ import annotations

from pathlib import Path

from scribe.session_terms import extract_terms


def test_a_file_cited_with_its_line_number_is_the_file_itself() -> None:
    cited = "see src/scribe/cli.py:120, cli.py:133:7 and notes.md:12-20. on akms25:8080"

    assert extract_terms(cited) == [
        "cli.py",
        "src/scribe/cli.py",
        "cli.py",
        "notes.md",
        "akms25:8080",
    ]
    # A path with no extension loses its number too, and 6 digits are still a line.
    assert extract_terms("scripts/run:7 cli.py:123456") == ["scripts/run", "cli.py"]
    # A run of 7 digits is the shape of a hash, so the token stays refused whole.
    assert extract_terms("cli.py:1234567") == []


def test_the_readme_says_a_cited_file_is_kept_without_its_line_number() -> None:
    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = " ".join(readme.read_text(encoding="utf-8").split())

    assert (
        "A file cited with its line number, as in `src/scribe/cli.py:120`, "
        "is kept without the number."
    ) in text


def test_punctuation_before_a_line_number_goes_with_the_number() -> None:
    assert extract_terms("src/scribe/cli.py::120") == ["cli.py", "src/scribe/cli.py"]
    # A "." left after the key would hide it from the credential test.
    key = "Zq7" * 8
    assert extract_terms(f"prod-config.example.toml:{key}.:12") == []
    # With no line number to take off, a token is trimmed once, as any other.
    assert extract_terms("main.py((") == []


def test_a_quoted_file_with_its_line_number_outside_the_quotes_is_the_file() -> None:
    assert extract_terms("`src/scribe/cli.py`:120") == ["cli.py", "src/scribe/cli.py"]


def test_a_parenthesis_before_a_line_number_does_not_expose_a_key() -> None:
    key = "Zq7" * 8
    for cited in (f"{key}.(:12)", f"{key}.():12", f"{key}.(:12:3)", f"{key}.(:12-15)"):
        assert extract_terms(f"prod-config.example.toml:{cited}") == []
    # A "(" still refuses the token, as it does with the number on.
    assert extract_terms(f"app.toml:{key}.d(:12)") == []


def test_a_mark_at_an_end_of_a_name_does_not_hide_a_key_once_the_number_is_off() -> None:
    key = "Zq7" * 8
    # With its number each is over the length cap, so only the credential test is left.
    for name in (f"{key}./", f"{key}~", f".{key}", f"~{key}"):
        assert extract_terms(f"prod-config.example.toml:{name}:12") == [], name
    for end in ("~", "./"):
        assert extract_terms(f"prod-config.local.toml:{key[:12]}/{key[12:]}{end}:12") == [], end
    for end in ("+", ".+"):
        assert extract_terms(f"prod-config.example/a.d/{key}{end}:12") == [], end
    # The same marks beside ordinary names keep the file.
    assert extract_terms("~/.config/../src/cli.py~:12") == ["cli.py~", "~/.config/../src/cli.py~"]


def test_a_file_under_a_home_or_a_dot_directory_is_kept_without_its_line_number() -> None:
    # Without its leading mark, each of these joined up would look like a mixed-case key.
    for path in (
        "~/Projects/Scribe2/Makefile",
        ".config/Projects2/Makefile",
        "../Lib2/Src/Makefile",
    ):
        assert extract_terms(f"{path}:12") == ["Makefile", path]


def test_a_key_cut_by_a_slash_or_beside_a_dot_stays_refused_once_the_number_is_off() -> None:
    key = "Zq7" * 8
    halves = f"{key[:14]}/{key[14:]}"
    # With its number, or its quotes, none of these is a term.
    for cited in (
        f"prod-config.local.toml:~{halves}:12",
        f"prod-config.local.toml:.{halves}:12:3",
        f"`app.toml:~{halves}`:12-20",
        f"prod-config.example/a.d/{halves}:12",
        f"prod-config.example.toml:a.d/{key[:9]}+{key[9:]}:123",
        f"prod-config.example.tom:{key}.d:12",
        f"prod-config.example.region.toml:{'JBSWY3DP' * 2}.d:123456",
        f"prod-config.example.tom:{'Qoxwm' * 4}7.d:123456",
        f"prod-config.example.{key}.d:123456",
        f"a/prod-config.example.{key}.d:123456",
        # After a label the last half goes too, though with the number it was a term.
        f"prod-config.local.toml:~{key[:12]}/{key[12:]}:12",
    ):
        assert extract_terms(cited) == [], cited


def test_a_long_path_is_kept_and_a_doubtful_one_leaves_its_file_name() -> None:
    path = "/home/dev/Projects/Scribe2/src/scribe/cli.py"
    assert extract_terms(f"{path}:120-123456") == ["cli.py", path]
    # Joined up, this path has the shape of a key, but its file name was a term with the number.
    doubtful = "src/main/java/com/example/codec/Base64Utils.java"
    assert extract_terms(f"{doubtful}:120") == ["Base64Utils.java"]
    doubtful = "services/example/java/SessionTermsExtractor2.java"
    assert extract_terms(f"{doubtful}:120") == ["SessionTermsExtractor2.java"]
    # A path that was a term with its number is one without it, doubtful or not.
    path = "web1:/srv/app/Http2Client/Main.java"
    assert extract_terms(f"{path}:12") == ["Main.java", path]
    # So is a path cited with no number.
    path = "lib/SessionTermsExtractor2.d/"
    assert extract_terms(path) == ["SessionTermsExtractor2.d", path]


def test_a_cited_backup_of_a_file_with_no_extension_is_kept() -> None:
    # Joined up without its "~", each path is as long and as mixed as a key.
    for folder in (
        "src/Component2",
        "docs/Release2",
        "src/Component2/Documentation/Examples",
        "src/Http2Client/i18n/Docker",
        "HEAD:src/Component2",
    ):
        path = f"{folder}/Makefile~"
        assert extract_terms(f"{path}:12") == ["Makefile~", path]
    # After a label, the two halves of a key before the same mark stay refused.
    halves = "/".join(["Zq7" * 4] * 2)
    assert extract_terms(f"app.toml:{halves}~:12") == []


def test_a_cut_key_with_its_one_digit_last_stays_refused_once_the_number_is_off() -> None:
    half = "QoxWM" * 2
    for cited in (
        f"prod-config.local.toml:~{half}/{half}7:123456",
        f"`~/{half}/{half}7`:12",
    ):
        assert not any(half in term and "/" in term for term in extract_terms(cited)), cited


def test_a_mark_between_a_label_and_a_key_does_not_hide_the_key() -> None:
    # Joined from pieces, so that no scanner takes this file to hold a key.
    key = "uIqVne" + "/jhktjabLe+" + "Dczv4"
    for label in ("prod-config.local.toml:", "web1@"):
        for mark in (".", "~", "+", ".~+"):
            for number in ("", ":123456"):
                cited = f"{label}{mark}{key}/{number}"
                assert extract_terms(cited) == [], cited
    # The cost: after a host, a dot directory that joined up looks like a key goes too.
    assert extract_terms("web1:.config/Projects2/Makefile") == []


def test_a_path_start_after_a_label_is_not_taken_off() -> None:
    # Without "./", "../" or "~/", each of these joined up would look like a mixed-case key.
    for path in (
        "web1:~/Projects/Scribe2/src/cli",
        "web1:./Projects/Scribe2/src/cli",
        "web1:../Projects/Scribe2/src/cli",
    ):
        assert path in extract_terms(path), path


def test_the_readme_says_a_mark_after_a_label_hides_no_key() -> None:
    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = " ".join(readme.read_text(encoding="utf-8").split())

    assert (
        "A `.`, `~` or `+` between a `:` or `@` and a letter, digit, `_` or `-`, as in "
        "`web1:.config/Projects2/Makefile`, does not hide such a key: what follows the mark is "
        "tested as if the mark were not there."
    ) in text
