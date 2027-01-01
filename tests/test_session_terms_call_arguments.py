"""The terms hook keeps a call written with its arguments as its name."""

from __future__ import annotations

from pathlib import Path

from scribe.session_terms import extract_terms


def test_a_call_written_with_its_arguments_gives_its_name() -> None:
    assert extract_terms("then `run_hook(payload, state=path)` and read_tail(path).") == [
        "run_hook",
        "read_tail",
    ]
    for arguments in ("x", '"x"', "'x'", "*args", "[1,", "{a:", "-1", "12)", "https://a.example/b"):
        assert extract_terms(f"json.loads({arguments}") == ["json.loads"], arguments
    assert extract_terms("print(len(s)) go(now file(s) D1=$(grep x)") == []
    # Joined here, so that the secret scan reads no key in this file.
    key = "aB3dE5g" + "H7jK9mN" + "1pQ3sT5"
    assert extract_terms(f"{key}(x) {key}.d(x)") == []
    assert extract_terms(f"set_key({key})") == ["set_key"]
    assert extract_terms("run_hook() main.py(( rows[a_b](n)") == ["run_hook"]
    # No name: after a path or "$", before "(", ")" or ":", or ending in a point.
    refused = "a/b:run_it(x) $do_it(y) run_me((x make_it().then hook_id(:x os_path.(x"
    assert extract_terms(refused) == []


def test_the_readme_says_a_call_is_kept_as_its_name() -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert (
        "A call written with its arguments, such as `run_hook(payload)`, is kept as its name."
        in " ".join(readme.split())
    )


def test_a_path_with_a_parenthesis_in_a_folder_name_is_no_call() -> None:
    text = "docs(old)/notes.md (see my_docs(v(1)))-b/src/main.py:12 my_docs(old)/"
    assert extract_terms(text) == ["notes.md", "main.py"]
    # A "/" in the arguments, at any depth, leaves it a call.
    assert extract_terms("f_n(g(x)/my_var) run_me(x).load(docs/b.py)") == ["f_n", "run_me"]


def test_a_parenthesis_that_closes_no_call_leaves_its_arguments_unread() -> None:
    # In a string, whether the string ends in the token or not, in "[...]" or after a "\".
    for arguments in (
        r'r"[^)]/file_name")',
        '"a)/notes.md")',
        "'a)/notes.md b')",
        "`a)/notes.md`)",
        r'"\")/notes.md")',
        r"/\)/my_file/b_c)",
        "/[^)]+/my_file)",
    ):
        assert extract_terms(f"re.compile({arguments}") == ["re.compile"], arguments
    # A path all the same: an apostrophe opens no string, and a closed one hides no "/".
    for path in ("my_docs(Bob's)/notes.md", "`my_docs(old)-b`/notes.md", 'my_docs("a")/notes.md'):
        assert extract_terms(path) == ["notes.md"], path


def test_a_key_called_with_arguments_of_punctuation_alone_gives_no_term() -> None:
    # Joined here, so that the secret scan reads no key in this file.
    key = "aB3dE5g" + "H7jK9mN" + "1pQ3sT5"
    for arguments in ('"."', '""', "...", "*", "[]", "{}", "'?'"):
        assert extract_terms(f"{key}.d({arguments})") == [], arguments
        assert extract_terms(f"`run_hook({arguments})`, then") == ["run_hook"], arguments


def test_a_file_name_with_a_parenthesis_is_no_call_where_it_is_cited_or_linked() -> None:
    for text in (
        "data_export(1).csv:12",
        "(see data_export(v(1))_b.csv:12-20),",
        "[download](report.v2(1).csv)",
        "[download](report.v2(final).tar.gz)",
    ):
        assert extract_terms(text) == [], text
    # No extension after the "(...)", or no line number and no link.
    calls = 'read_tail("a).csv:12") read_tail(docs/a.md:12) get_row(0).val'
    assert extract_terms(calls) == ["read_tail", "read_tail", "get_row"]


def test_a_bracket_pair_in_the_arguments_of_a_call_starts_no_second_call() -> None:
    # A "](" that cuts the token, with and without a blank in the string before it.
    for pattern in ("[0-9](v1.0(beta)?)", "a [0-9](v1.0(beta)?)", "a v[0-9](v1.0(beta)?)"):
        assert extract_terms(f're.compile(r"{pattern}")') == ["re.compile"], pattern
    assert extract_terms("hooks[k](read_tail.x(n))") == []
    # A link's text is still read as a call, and its target as a file.
    linked = ["run_hook", "api.md", "docs/api.md"]
    assert extract_terms("[run_hook(payload)](docs/api.md)") == linked


def test_a_linked_file_with_any_extension_is_no_call() -> None:
    for extension in ("7z", "3mf", "tar.7z", "zip"):
        assert extract_terms(f"[download](archive.v2(1).{extension})") == [], extension


def test_a_string_that_holds_quotes_keeps_the_arguments_unread() -> None:
    for arguments in (
        'r"""(src=")/images/icons.png""")',
        'r"""a"b)/images/my_icon.png""")',
        "'''a'b)/my_file.md''')",
        'f"{folder.rstrip(")")}/notes.md")',
        'f"{names[")"]}/notes.md")',
        'f"{names["a"]})/notes.md")',
        '"a","b)/notes.md")',
    ):
        assert extract_terms(f"re.compile({arguments}") == ["re.compile"], arguments
    # A quoted text that can hide no ")" leaves the token a path.
    for path in (
        "my_docs('24-'25)/notes.md",
        """my_docs("Bob's")/notes.md""",
        "my_docs(r'a')/notes.md",
    ):
        assert extract_terms(path) == ["notes.md"], path


def test_a_folder_named_after_a_short_year_leaves_the_token_a_path() -> None:
    for path in ("my_docs('24)/notes.md:12", "my_docs('90s)-b/notes.md"):
        assert extract_terms(path) == ["notes.md"], path
    # A string: a later quote closes it, or its prefix stands before it.
    for argument in ("'24)/notes.md'", "r'24)/notes.md b'"):
        assert extract_terms(f"re.compile({argument})") == ["re.compile"], argument


def test_a_folder_named_after_an_owner_of_one_letter_leaves_the_token_a_path() -> None:
    for owner in ("B's", "b's", "T's", "Fr's"):
        assert extract_terms(f"my_docs({owner})/notes.md") == ["notes.md"], owner
    # A string: a later quote closes it, no "s" follows alone, or no letter stands before it.
    for argument in ("r's)/file.py'", "r'sa)/file.py b'", "'s)/file.py b'"):
        assert extract_terms(f"re.compile({argument})") == ["re.compile"], argument


def test_the_text_of_a_link_that_names_its_file_is_no_call() -> None:
    for link in (
        "[report.v2(1).csv](report.v2(1).csv)",
        "[`report.v2(1).csv`](docs/report.v2%281%29.csv)",
        "[the report.v2(1).csv](<docs/report.v2(1).csv#top>)",
        "[my_docs(old)](docs/my_docs(old)/)",
    ):
        assert extract_terms(link) == [], link
    # The text is a call: the file is another, or only its anchor holds the text.
    assert extract_terms("[get_row(0).val](docs/api.md)") == ["get_row", "api.md", "docs/api.md"]
    assert extract_terms("[get_row(int)](docs/api.html#get_row(int))") == ["get_row"]
    # The key check still reads the name of a call whose arguments the trim takes.
    key = "aB3dE5g" + "H7jK9mN" + "1pQ3sT5"
    assert extract_terms(f'[{key}.d(".")](docs/{key}.d%20a.md)') == []


def test_an_f_string_that_starts_as_a_year_or_an_owner_keeps_the_arguments_unread() -> None:
    for start in ("s", "24", "s-x)", "24-x"):
        for prefix in ("f", ""):
            argument = f"{prefix}'{start}{{names['a']}})/my_file.md'"
            assert extract_terms(f"re.compile({argument})") == ["re.compile"], argument
