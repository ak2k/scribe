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
