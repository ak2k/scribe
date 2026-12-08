"""The local recognizers: the resolver, the pinned uvx runs and their answers, all faked."""

from __future__ import annotations

import errno
import json
import os
import re
import shlex
import subprocess
import tempfile
import traceback
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scribe import ear as ear_module
from scribe.diarizer import Tools
from scribe.ear import (
    DEFAULT_TIMEOUT_S,
    EXCLUDE_NEWER,
    FAILED,
    PACKAGE,
    RECOGNIZERS,
    VERSION,
    WITH,
    Heard,
    LocalEars,
    parse_output,
)
from scribe.errors import EarError
from tests.child_env_cases import ALL_BUT_THE_WORKER, DROPPED, KEPT, TOKENS
from tests.diarizer_fakes import FFMPEG, TOKEN, UVX, FakeWorker, found, full_disk

if TYPE_CHECKING:
    from collections.abc import Callable

    from scribe.ear import Recognizer

COHERE, QWEN = RECOGNIZERS
_WEIGHTS = ("config.json", "model.safetensors")
_CACHE_NAMES = ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME")


def answer(intervals: list[list[float]], **changes: object) -> dict[str, object]:
    """A well-formed OUT for `intervals`, with any top-level key replaced."""
    body: dict[str, object] = {
        "versions": {"python": "3.12.13", "transformers": "5.18.0"},
        "device": "mps",
        "dtype": "bfloat16",
        "runtime_s": 2.5,
        "texts": [f"heard {start:g}" for start, _ in intervals],
    }
    return {**body, **changes}


def _snapshot(hub: Path, model: str, revision: str) -> Path:
    return hub / f"models--{model.replace('/', '--')}" / "snapshots" / revision


def _fill(hub: Path) -> None:
    for spec in RECOGNIZERS:
        snapshot = _snapshot(hub, spec.model, spec.revision)
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in _WEIGHTS:
            (snapshot / name).write_text("{}", encoding="utf-8")


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Hugging Face cache holding both pinned snapshots."""
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    _fill(hub)
    return hub


def _ears(
    fake: FakeWorker,
    *,
    host: tuple[str, str] = ("Darwin", "arm64"),
    which: Callable[[str], str | None] = found,
) -> LocalEars:
    return LocalEars(run=fake.run, which=which, host=lambda: host)


def _audio(tmp_path: Path) -> Path:
    clip = tmp_path / "-clip.mp3"
    clip.write_bytes(b"pretend this is audio")
    return clip


def test_each_recognizer_runs_in_turn_on_the_decoded_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    fake = FakeWorker(answer)
    clip = _audio(tmp_path)

    heard = _ears(fake).hear(clip, [(1.0, 4.0), (2.5, 5.0)], max_new_tokens=1024)

    decode, *spawns = fake.calls
    samples = decode[-1]
    assert decode == [FFMPEG, "-nostdin", "-v", "error", "-i", str(clip.absolute()), "-vn",
        "-ac", "1", "-ar", "16000", "-f", "f32le", samples]  # fmt: skip
    pinned = [UVX, "--python", "3.12", "--exclude-newer", "2026-09-30T21:00:00Z"]
    pinned += ["--from", "transformers==5.18.0", "--with", "torch==2.14.1"]
    pinned += ["--with", "numpy==2.5.3", "--with", "librosa==1.0.0", "python", "-P"]
    assert [spawn[: len(pinned)] for spawn in spawns] == [pinned, pinned]
    assert [len(spawn) for spawn in spawns] == [len(pinned) + 3] * 2
    worker = (resources.files("scribe") / "ear_worker.py").read_text(encoding="utf-8")
    assert fake.workers == [worker, worker]
    request = {"audio": samples, "intervals": [[1.0, 4.0], [2.5, 5.0]], "max_new_tokens": 1024}
    assert [json.loads(raw) for raw in fake.requests] == [
        {**request, "name": "cohere-transcribe", "model": "CohereLabs/cohere-transcribe-03-2026",
            "revision": "b1eacc2686a3d08ceaae5f24a88b1d519620bc09"},
        {**request, "name": "qwen3-asr", "model": "Qwen/Qwen3-ASR-1.7B-hf",
            "revision": "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"},
    ]  # fmt: skip
    assert not any(TOKEN in part for argv in fake.calls for part in argv)
    assert fake.timeouts == [DEFAULT_TIMEOUT_S] * 3
    assert not Path(samples).parent.exists()
    versions = {"python": "3.12.13", "transformers": "5.18.0"}
    assert heard == tuple(
        Heard(spec, versions, "mps", "bfloat16", 2.5, ("heard 1", "heard 2.5"))
        for spec in RECOGNIZERS
    )


_UV_CACHE_MISS = (
    "  \u00d7 No solution found when resolving `--with` dependencies:\n"
    "  ╰─▶ Because transformers was not found in the cache and you require "
    "transformers==5.18.0, we can conclude that your requirements are unsatisfiable.\n"
    "      hint: Packages were unavailable because the network was disabled. When the "
    "network is disabled, registry packages may only be read from the cache.\n"
)


def test_an_offline_cache_miss_names_the_command_that_fills_uvs_cache(tmp_path: Path) -> None:
    fake = FakeWorker(answer, returncode=1, stderr=_UV_CACHE_MISS)
    with pytest.raises(EarError) as caught:
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)], recognizers=(QWEN,))

    message = str(caught.value)
    # Offline still downloads nothing: one decode, one offline uvx run, no online retry.
    assert len(fake.calls) == 2
    assert fake.envs[1]["UV_OFFLINE"] == "1"
    assert "\n" not in message
    assert f"--exclude-newer {EXCLUDE_NEWER}" in message
    assert f"--from {PACKAGE}=={VERSION}" in message
    assert all(f"--with {pin}" in message for pin in WITH)


def test_an_offline_cache_miss_ends_with_the_whole_fill_command_quoted_for_a_shell(
    tmp_path: Path,
) -> None:
    # A space in uvx's path is what a shell needs quoted.
    uvx = "/opt/no where/bin/uvx"
    fake = FakeWorker(answer, returncode=1, stderr=_UV_CACHE_MISS)
    ears = _ears(fake, which={"uvx": uvx, "ffmpeg": FFMPEG}.get)
    with pytest.raises(EarError) as caught:
        ears.hear(_audio(tmp_path), [(0.0, 3.0)], recognizers=(QWEN,))

    # The worker's own pins resolve its environment; `python -c pass` runs nothing in it.
    worker = fake.calls[1]
    assert worker[0] == uvx
    fill = [*worker[: worker.index("python")], "python", "-c", "pass"]
    assert str(caught.value).endswith(f": {shlex.join(fill)}")


def test_an_offline_cache_miss_with_uvs_cache_disabled_says_to_unset_uv_no_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # uv then uses a temporary cache for each run, so a fill would not outlast it.
    monkeypatch.setenv("UV_NO_CACHE", "1")
    fake = FakeWorker(answer, returncode=1, stderr=_UV_CACHE_MISS)
    with pytest.raises(EarError) as caught:
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)], recognizers=(QWEN,))

    assert fake.envs[1]["UV_NO_CACHE"] == "1"
    advice = "(UV_OFFLINE unset; UV_NO_CACHE unset for this and every later run): "
    assert advice in str(caught.value)


def _as_bash_reads(line: str) -> list[str]:
    # bash and zsh read $'\xHH...' as the bytes it names.
    def quoted(escaped: re.Match[str]) -> str:
        return shlex.quote(bytes.fromhex(escaped.group(1).replace("\\x", "")).decode())

    return shlex.split(re.sub(r"\$'((?:\\x[0-9a-f]{2})+)'", quoted, line))


# Each is a gap EarError would join into one space.
@pytest.mark.parametrize("gap", ["  ", "\t", "\n", " \u2028 "], ids=["spaces", "tab", "lf", "ls"])
def test_an_offline_cache_miss_fill_command_keeps_each_whitespace_of_uvxs_path(
    tmp_path: Path, gap: str
) -> None:
    uvx = f"/opt/no{gap}where/bin/uvx"
    fake = FakeWorker(answer, returncode=1, stderr=_UV_CACHE_MISS)
    ears = _ears(fake, which={"uvx": uvx, "ffmpeg": FFMPEG}.get)
    with pytest.raises(EarError) as caught:
        ears.hear(_audio(tmp_path), [(0.0, 3.0)], recognizers=(QWEN,))

    worker = fake.calls[1]
    assert worker[0] == uvx
    fill = [*worker[: worker.index("python")], "python", "-c", "pass"]
    # The command is all that follows the advice's second colon.
    assert _as_bash_reads(str(caught.value).split(": ", 2)[2]) == fill


# Given to the decode, Cohere's worker, Qwen's worker: the token only where the gated model is
# loaded, and the opt-out of sending one everywhere else.
@pytest.mark.parametrize(
    ("name", "given_to"),
    [(name, [False, True, False]) for name in TOKENS]
    + [(name, [True, False, True]) for name in ALL_BUT_THE_WORKER],
)
def test_each_child_is_given_only_the_hugging_face_names_it_needs(
    name: str, given_to: list[bool], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "1")
    fake = FakeWorker(answer)

    _ears(fake).hear(_audio(tmp_path), [(1.0, 4.0)])

    assert [name in env for env in fake.envs] == given_to


@pytest.mark.parametrize("offline", [True, False])
def test_offline_keeps_both_workers_to_what_is_cached(
    offline: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ("UV_OFFLINE", "HF_HUB_OFFLINE")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    fake = FakeWorker(answer)

    _ears(fake).hear(_audio(tmp_path), [(1.0, 4.0)], offline=offline)

    given_names = [{name: env[name] for name in names if name in env} for env in fake.envs]
    expected = dict.fromkeys(names, "1") if offline else {}
    assert given_names == [{}, expected, expected]


def test_the_worker_marks_its_failures_as_this_module_reads_them() -> None:
    source = (resources.files("scribe") / "ear_worker.py").read_text(encoding="utf-8")

    assert f'FAILED = "{FAILED}"' in source


_NOISE = "UserWarning: something is deprecated\n" * 20
# uv's phrase, in a failure the worker reports after uv has resolved and started it.
_MODEL_FILE_MISS = "processor_config.json was not found in the cache"


@pytest.mark.parametrize(
    ("fake", "expected"),
    [
        (
            FakeWorker(answer, returncode=1, stderr=f"{_NOISE}{FAILED}OSError: not cached\n"),
            "cohere-transcribe exited 1: OSError: not cached",
        ),
        (
            FakeWorker(answer, returncode=1, stderr=f"{FAILED}OSError: {_MODEL_FILE_MISS}\n"),
            f"cohere-transcribe exited 1: OSError: {_MODEL_FILE_MISS}",
        ),
        (
            # Stopped after its traceback and before its own line.
            FakeWorker(answer, returncode=-15, stderr=f"Traceback:\nOSError: {_MODEL_FILE_MISS}\n"),
            f"cohere-transcribe exited -15: Traceback: OSError: {_MODEL_FILE_MISS}",
        ),
        (
            FakeWorker(answer, returncode=2, stderr="error: Network connectivity is disabled"),
            "cohere-transcribe exited 2: error: Network connectivity is disabled",
        ),
        (FakeWorker(answer, returncode=3, stdout="only stdout"), "exited 3: only stdout"),
        (
            FakeWorker(lambda _: None, stderr="warned"),
            "cohere-transcribe exited 0 without writing an answer: warned",
        ),
        (FakeWorker(lambda _: "[not json"), "cohere-transcribe wrote an unexpected answer"),
        (FakeWorker(lambda i: answer(i, extra=1)), "at extra"),
        (FakeWorker(lambda i: answer(i, **{"a\nb": 1})), "(at a b)"),
        (FakeWorker(lambda i: answer(i, versions={"x\ny": 1})), "(at versions.x y)"),
        (FakeWorker(lambda i: answer(i, texts=[])), "cohere-transcribe heard 0 of 1 clips"),
        (
            FakeWorker(answer, error=subprocess.TimeoutExpired(["uvx"], 1.0)),
            f"cohere-transcribe did not finish within {DEFAULT_TIMEOUT_S:g} s",
        ),
        (FakeWorker(answer, error=OSError("exec format error")), f"cannot run {UVX}"),
        (FakeWorker(answer, decode_returncode=1), "ffmpeg exited 1: bad mp3"),
    ],
    ids=[
        "worker-line",
        "worker-line-naming-the-cache",
        "traceback-naming-the-cache",
        "uvx",
        "stdout",
        "no-answer",
        "not-json",
        "extra-field",
        "line-break-key",
        "line-break-nested-key",
        "count",
        "timeout",
        "unrunnable",
        "decode",
    ],
)
def test_a_failed_run_is_one_ear_error_naming_its_cause(
    tmp_path: Path, fake: FakeWorker, expected: str
) -> None:
    with pytest.raises(EarError) as caught:
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert expected in str(caught.value)
    assert "\n" not in str(caught.value)
    assert not Path(fake.calls[0][-1]).parent.exists()


def _nothing(_name: str) -> str | None:
    return None


def _no_ffmpeg(name: str) -> str | None:
    return UVX if name == "uvx" else None


@pytest.mark.parametrize(
    ("host", "which", "expected"),
    [
        (("Linux", "x86_64"), found, "need Apple silicon"),
        (("Darwin", "x86_64"), found, "this is Darwin x86_64"),
        (("Darwin", "arm64"), _nothing, "uvx is not on PATH"),
        (("Darwin", "arm64"), _no_ffmpeg, "ffmpeg is not on PATH"),
    ],
)
def test_an_unusable_machine_is_refused_before_anything_runs(
    tmp_path: Path,
    host: tuple[str, str],
    which: Callable[[str], str | None],
    expected: str,
) -> None:
    fake = FakeWorker(answer)

    with pytest.raises(EarError, match=expected):
        _ears(fake, host=host, which=which).hear(_audio(tmp_path), [(0.0, 3.0)])
    assert fake.calls == []


@pytest.mark.parametrize("spec", RECOGNIZERS, ids=[spec.name for spec in RECOGNIZERS])
@pytest.mark.parametrize("name", _WEIGHTS)
def test_an_uncached_snapshot_is_refused_before_anything_runs(
    tmp_path: Path, cache: Path, spec: Recognizer, name: str
) -> None:
    (_snapshot(cache, spec.model, spec.revision) / name).unlink()
    fake = FakeWorker(answer)

    with pytest.raises(EarError, match=f"{spec.model} at {spec.revision} is not in the Hugging"):
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)])
    assert fake.calls == []


def test_an_uncached_recognizer_does_not_stop_the_other(tmp_path: Path, cache: Path) -> None:
    (_snapshot(cache, COHERE.model, COHERE.revision) / "model.safetensors").unlink()
    fake = FakeWorker(answer)

    with pytest.raises(EarError, match=f"{COHERE.model} at {COHERE.revision} is not in"):
        _ears(fake).resolve()
    assert _ears(fake).resolve((QWEN,)) == Tools(UVX, FFMPEG)
    (heard,) = _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)], recognizers=(QWEN,))

    assert heard.recognizer == QWEN
    assert [json.loads(request)["name"] for request in fake.requests] == [QWEN.name]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a 0o000 directory, so nothing fails")
def test_an_unreadable_cache_is_one_ear_error_before_anything_runs(
    tmp_path: Path, cache: Path
) -> None:
    snapshots = _snapshot(cache, COHERE.model, COHERE.revision).parent
    snapshots.chmod(0o000)
    fake = FakeWorker(answer)
    try:
        with pytest.raises(EarError) as caught:
            _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)])
    finally:
        snapshots.chmod(0o700)

    assert "\n" not in str(caught.value)
    assert fake.calls == []


def test_no_working_directory_is_one_ear_error_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))
    fake = FakeWorker(answer)

    with pytest.raises(EarError, match="No such file or directory") as caught:
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert "\n" not in str(caught.value)
    assert fake.calls == []


def test_a_relative_audio_name_after_the_working_directory_is_deleted_is_one_ear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    fake = FakeWorker(answer)

    # Any exception, so a raw one escaping fails the assertion rather than the run.
    with pytest.raises(Exception) as caught:
        _ears(fake).hear(Path("clip.mp3"), [(0.0, 3.0)])

    assert caught.type is EarError, repr(caught.value)
    assert "No such file or directory" in str(caught.value)
    assert "\n" not in str(caught.value)
    assert fake.calls == []


@pytest.mark.parametrize("separator", ["\n", "\r", "\u2028"], ids=["lf", "cr", "ls"])
def test_a_missing_cache_whose_path_holds_a_line_break_is_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separator: str
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / f"missing{separator}cache"))
    fake = FakeWorker(answer)

    with pytest.raises(EarError, match="is not in the Hugging Face cache") as caught:
        _ears(fake).resolve()

    assert str(caught.value).splitlines() == [str(caught.value)]
    assert fake.calls == []


def test_a_program_whose_path_holds_a_line_break_is_one_line(tmp_path: Path) -> None:
    fake = FakeWorker(answer, error=OSError("exec format error"))

    def found_in_odd_place(name: str) -> str | None:
        return {"uvx": "/opt/no\nwhere/uvx", "ffmpeg": FFMPEG}.get(name)

    with pytest.raises(EarError, match="cannot run") as caught:
        _ears(fake, which=found_in_odd_place).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert str(caught.value).splitlines() == [str(caught.value)]


# A token copied with a line break inside it, as a terminal wraps a long line.
_WRAPPED = f"{TOKEN[:12]}\r\n{TOKEN[12:]}"
_BROKEN = {"crlf": _WRAPPED, "lf": f"{TOKEN[:12]}\n{TOKEN[12:]}"}


def test_a_token_in_uvxs_path_is_not_in_the_ear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    fake = FakeWorker(answer, error=OSError("exec format error"))

    def found_under_the_token(name: str) -> str | None:
        return {"uvx": f"/opt/{TOKEN}/bin/uvx", "ffmpeg": FFMPEG}.get(name)

    with pytest.raises(EarError, match="cannot run") as caught:
        _ears(fake, which=found_under_the_token).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert TOKEN not in str(caught.value)
    assert TOKEN not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("held", [TOKEN, *_BROKEN.values()], ids=["plain", *_BROKEN])
def test_a_token_in_the_fill_advice_is_redacted_and_an_unset_one_redacts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", held)
    monkeypatch.setenv("HF_TOKEN", "")
    uvx = f"/opt/{held}/bin/uvx"
    fake = FakeWorker(answer, returncode=1, stderr=_UV_CACHE_MISS)

    def found_under_the_token(name: str) -> str | None:
        return {"uvx": uvx, "ffmpeg": FFMPEG}.get(name)

    with pytest.raises(EarError, match="fill it once") as caught:
        _ears(fake, which=found_under_the_token).hear(
            _audio(tmp_path), [(0.0, 3.0)], recognizers=(QWEN,)
        )

    message = str(caught.value)
    assert TOKEN not in message
    assert message.endswith("python -c pass")
    # The command is all that follows the advice's second colon, as a shell reads it.
    assert _as_bash_reads(message.split(": ", 2)[2])[:2] == ["/opt/[redacted]/bin/uvx", "--python"]
    assert "HF_TOKEN" not in message


def test_a_token_in_the_cache_path_is_not_in_the_resolve_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / TOKEN / "hub"))
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", TOKEN[:20])

    with pytest.raises(EarError, match="is not in the Hugging Face cache") as caught:
        _ears(FakeWorker(answer)).resolve()

    assert TOKEN not in str(caught.value)
    assert str(tmp_path / "[redacted]" / "hub") in str(caught.value)


def test_a_blank_token_variable_leaves_the_ear_error_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ears = _ears(FakeWorker(answer), host=("Linux", "x86_64"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    with pytest.raises(EarError, match="need Apple silicon") as unset:
        ears.hear(_audio(tmp_path), [(0.0, 3.0)])
    monkeypatch.setenv("HF_TOKEN", " ")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "\n")

    with pytest.raises(EarError) as blank:
        ears.hear(_audio(tmp_path), [(0.0, 3.0)])

    assert str(blank.value) == str(unset.value)


def test_a_token_with_whitespace_around_it_is_redacted_as_hugging_face_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", f" {TOKEN}\n")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    fake = FakeWorker(answer, error=OSError("exec format error"))

    def found_under_the_token(name: str) -> str | None:
        return {"uvx": f"/opt/{TOKEN}/bin/uvx", "ffmpeg": FFMPEG}.get(name)

    with pytest.raises(EarError, match="cannot run") as caught:
        _ears(fake, which=found_under_the_token).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert TOKEN not in str(caught.value)
    assert "/opt/[redacted]/bin/uvx" in str(caught.value)


@pytest.mark.parametrize("held", _BROKEN.values(), ids=list(_BROKEN))
def test_a_token_in_uvxs_path_is_not_in_the_os_error_naming_that_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    monkeypatch.setenv("HF_TOKEN", held)
    uvx = f"/opt/{held}/bin/uvx"
    fake = FakeWorker(answer, error=OSError(errno.ENOEXEC, os.strerror(errno.ENOEXEC), uvx))

    with pytest.raises(EarError) as caught:
        _ears(fake, which={"uvx": uvx, "ffmpeg": FFMPEG}.get).hear(_audio(tmp_path), [(0.0, 3.0)])

    # OSError spells the path it names as Python escapes it.
    named = OSError(errno.ENOEXEC, os.strerror(errno.ENOEXEC), "/opt/[redacted]/bin/uvx")
    assert str(caught.value) == f"cannot run /opt/[redacted]/bin/uvx: {named}"


@pytest.mark.parametrize(
    "in_path", [TOKEN, _WRAPPED], ids=["as-hugging-face-reads-it", "as-the-variable-holds-it"]
)
def test_a_line_wrapped_token_is_redacted_in_each_form_a_cache_path_can_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_path: str
) -> None:
    monkeypatch.setenv("HF_TOKEN", _WRAPPED)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / in_path / "hub"))

    with pytest.raises(EarError, match="is not in the Hugging Face cache") as caught:
        _ears(FakeWorker(answer)).resolve()

    assert str(tmp_path / "[redacted]" / "hub") in str(caught.value)


def test_a_long_report_holds_no_token_split_where_it_is_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    kept = ear_module._EXCERPT_CHARS  # pyright: ignore[reportPrivateUsage]  # where a report is cut
    path, half = f"/opt/{TOKEN}/bin/uvx", len(TOKEN) // 2
    # The report is cut inside each mention of the path: its kept start ends with the token's
    # first half, and its kept end begins with the second half.
    head = "w" * (kept - len("/opt/") - half) + path
    tail = path + "z" * (kept - len(path) + len("/opt/") + half)
    fake = FakeWorker(answer, returncode=1, stderr=f"{head} {tail}")

    with pytest.raises(EarError, match=r"exited 1: w+/opt/") as caught:
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert TOKEN not in str(caught.value).replace(" ... ", "")


def test_a_token_the_marker_would_spell_is_not_in_the_ear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "redacted")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / TOKEN / "hub"))

    # Through hear, which redacts resolve's message a second time.
    with pytest.raises(EarError, match="is not in the Hugging Face cache") as caught:
        _ears(FakeWorker(answer)).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert "redacted" not in str(caught.value)
    assert re.search(rf" under {re.escape(str(tmp_path))}/\S/hub/models--", str(caught.value))


def test_a_token_replaced_during_the_call_is_not_in_the_ear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # uvx is under the token the call starts with, the worker is handed the next one and names
    # both, and a third is set before the error is raised.
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    later = iter(("hf_" + "y" * 34, "hf_" + "z" * 34))
    fake = FakeWorker(answer)

    def run(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        done = fake.run(argv, env=env, timeout=timeout)
        monkeypatch.setenv("HF_TOKEN", next(later))
        if argv[0] == FFMPEG:
            return done
        return subprocess.CompletedProcess(argv, 1, "", f"{argv[0]} was handed {env['HF_TOKEN']}")

    uvx = f"/opt/{TOKEN}/bin/uvx"
    ears = LocalEars(
        run, which={"uvx": uvx, "ffmpeg": FFMPEG}.get, host=lambda: ("Darwin", "arm64")
    )
    with pytest.raises(EarError) as caught:
        ears.hear(_audio(tmp_path), [(0.0, 3.0)], recognizers=(COHERE,))

    assert str(caught.value) == (
        "cohere-transcribe exited 1: /opt/[redacted]/bin/uvx was handed [redacted]"
    )


def test_a_request_that_cannot_be_written_is_one_ear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "write_text", full_disk)
    fake = FakeWorker(answer)

    with pytest.raises(EarError, match="No space left on device") as caught:
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert "\n" not in str(caught.value)
    assert [argv[0] for argv in fake.calls] == [FFMPEG]


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        ({"HF_HUB_CACHE": "a", "HUGGINGFACE_HUB_CACHE": "b", "HF_HOME": "c"}, "a"),
        ({"HUGGINGFACE_HUB_CACHE": "b", "HF_HOME": "c", "XDG_CACHE_HOME": "d"}, "b"),
        ({"HF_HOME": "c", "XDG_CACHE_HOME": "d"}, "c/hub"),
        ({"XDG_CACHE_HOME": "d"}, "d/huggingface/hub"),
        ({"HOME": "e"}, "e/.cache/huggingface/hub"),
    ],
)
def test_the_cache_is_found_where_hugging_face_looks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: dict[str, str], expected: str
) -> None:
    for name in _CACHE_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in names.items():
        monkeypatch.setenv(name, str(tmp_path / value))
    fake = FakeWorker(answer)

    with pytest.raises(EarError) as caught:
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert f"under {_snapshot(tmp_path / expected, COHERE.model, COHERE.revision)}" in str(
        caught.value
    )


# Hugging Face's client substitutes variables in each of these. The workers are
# not given SCRIBE_CACHE, so they must be handed the cache it names.
@pytest.mark.parametrize(
    ("names", "hub"),
    [
        ({"HF_HUB_CACHE": "$SCRIBE_CACHE/hub"}, "hub"),
        ({"HF_HUB_CACHE": "${SCRIBE_CACHE}/hub"}, "hub"),
        ({"HUGGINGFACE_HUB_CACHE": "$SCRIBE_CACHE/hub"}, "hub"),
        ({"HF_HOME": "$SCRIBE_CACHE"}, "hub"),
        ({"XDG_CACHE_HOME": "$SCRIBE_CACHE"}, "huggingface/hub"),
    ],
    ids=["hub-cache", "hub-cache-braced", "legacy-hub-cache", "hf-home", "xdg-cache-home"],
)
def test_a_cache_named_through_a_variable_is_found_and_is_the_one_each_worker_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: dict[str, str], hub: str
) -> None:
    for name in _CACHE_NAMES:
        monkeypatch.delenv(name, raising=False)
    _fill(tmp_path / hub)
    monkeypatch.setenv("SCRIBE_CACHE", str(tmp_path))
    for name, value in names.items():
        monkeypatch.setenv(name, value)
    fake = FakeWorker(answer)

    assert _ears(fake).resolve() == Tools(UVX, FFMPEG)
    _ears(fake).hear(_audio(tmp_path), [(1.0, 4.0)])

    assert [env.get("HF_HUB_CACHE") for env in fake.envs[1:]] == [str(tmp_path / hub)] * 2


def test_a_cache_under_a_user_with_no_home_is_looked_for_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Hugging Face's client leaves a `~user` it cannot find as it is: a relative path.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_CACHE", "~scribe-no-such-user/hub")
    fake = FakeWorker(answer)

    with pytest.raises(EarError, match="under ~scribe-no-such-user/hub/models--"):
        _ears(fake).resolve()
    assert fake.calls == []


# Every character `str.splitlines` breaks on, drawn often: a key holding one is rare otherwise.
_breaks = st.sampled_from(list("\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"))
_text = st.text(st.characters() | _breaks, max_size=4)
_json = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | _text,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_text, inner),
    max_leaves=8,
)
_keys = st.sampled_from(["versions", "device", "dtype", "runtime_s", "texts", "other"])


def _parses_or_is_one_line(raw: bytes) -> None:
    try:
        parse_output(COHERE, raw, 1)
    except EarError as exc:
        assert str(exc).splitlines() == [str(exc)]


@given(st.one_of(st.binary(max_size=40), _json.map(json.dumps).map(str.encode)))
def test_any_answer_either_parses_or_is_a_one_line_ear_error(raw: bytes) -> None:
    _parses_or_is_one_line(raw)


@given(_keys, _json)
def test_a_well_formed_answer_with_one_field_changed_parses_or_is_a_one_line_ear_error(
    key: str, value: object
) -> None:
    _parses_or_is_one_line(json.dumps(answer([[0.0, 1.0]], **{key: value})).encode())


def test_only_the_recognizers_asked_for_run(tmp_path: Path) -> None:
    fake = FakeWorker(answer)

    heard = _ears(fake).hear(_audio(tmp_path), [(1.0, 4.0)], recognizers=(QWEN,))

    assert [json.loads(raw)["name"] for raw in fake.requests] == ["qwen3-asr"]
    assert [ear.recognizer for ear in heard] == [QWEN]


def _second_fails(bad: FakeWorker) -> tuple[FakeWorker, LocalEars]:
    """Ears whose first worker answers and whose second, Qwen's, runs as `bad` says."""
    good = FakeWorker(answer)

    def run(
        argv: list[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        chosen = bad if argv[-2].endswith(f"{QWEN.name}.json") else good
        return chosen.run(argv, env=env, timeout=timeout)

    return good, LocalEars(run=run, which=found, host=lambda: ("Darwin", "arm64"))


@pytest.mark.parametrize(
    ("bad", "expected"),
    [
        (
            FakeWorker(answer, returncode=1, stderr=f"{FAILED}OSError: not cached\n"),
            "qwen3-asr exited 1: OSError: not cached",
        ),
        (FakeWorker(lambda _: None), "qwen3-asr exited 0 without writing an answer"),
        (FakeWorker(lambda i: answer(i, texts=[])), "qwen3-asr heard 0 of 1 clips"),
        (
            FakeWorker(answer, error=subprocess.TimeoutExpired(["uvx"], 1.0)),
            f"qwen3-asr did not finish within {DEFAULT_TIMEOUT_S:g} s",
        ),
    ],
    ids=["exit", "no-answer", "count", "timeout"],
)
def test_the_second_workers_failure_names_it_and_leaves_no_working_directory(
    tmp_path: Path, bad: FakeWorker, expected: str
) -> None:
    good, ears = _second_fails(bad)

    with pytest.raises(EarError) as caught:
        ears.hear(_audio(tmp_path), [(0.0, 3.0)])

    assert expected in str(caught.value)
    assert COHERE.name not in str(caught.value)
    assert [json.loads(raw)["name"] for raw in good.requests] == [COHERE.name]
    assert not Path(good.calls[0][-1]).parent.exists()


@pytest.mark.parametrize("name", DROPPED)
def test_no_child_is_given(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, "secret")
    fake = FakeWorker(answer)

    _ears(fake).hear(_audio(tmp_path), [(1.0, 4.0)])

    assert [name in env for env in fake.envs] == [False, False, False]


@pytest.mark.parametrize("name", KEPT)
def test_every_child_is_given(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, str(tmp_path))
    fake = FakeWorker(answer)

    _ears(fake).hear(_audio(tmp_path), [(1.0, 4.0)])

    assert [name in env for env in fake.envs] == [True, True, True]


@pytest.mark.parametrize("runtime", ["NaN", "Infinity", "-Infinity"])
def test_a_runtime_that_is_not_finite_is_an_ear_error(runtime: str) -> None:
    raw = json.dumps(answer([[0.0, 1.0]], runtime_s=0.0)).replace("0.0", runtime, 1)
    assert f'"runtime_s": {runtime}' in raw

    with pytest.raises(EarError, match=r"\(at runtime_s\)"):
        parse_output(COHERE, raw.encode(), 1)


@pytest.mark.parametrize("text", [1, None, ["heard"], {"text": "heard"}])
def test_a_text_that_is_not_a_string_is_an_ear_error(text: object) -> None:
    raw = json.dumps(answer([[0.0, 1.0]], texts=[text])).encode()

    with pytest.raises(EarError, match=r"\(at texts\.0\)"):
        parse_output(COHERE, raw, 1)


def test_a_long_report_keeps_its_start_and_its_end(tmp_path: Path) -> None:
    kept = ear_module._EXCERPT_CHARS  # pyright: ignore[reportPrivateUsage]  # where a report is cut
    head, middle, tail = "h" * (kept + 1), "m" * kept, "t" * (kept + 1)
    fake = FakeWorker(answer, returncode=1, stderr=f"{head}{middle}{tail}")

    with pytest.raises(EarError) as caught:
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert str(caught.value) == f"cohere-transcribe exited 1: {head[:kept]} ... {tail[-kept:]}"


def test_a_report_of_twice_the_kept_length_is_whole(tmp_path: Path) -> None:
    kept = ear_module._EXCERPT_CHARS  # pyright: ignore[reportPrivateUsage]  # where a report is cut
    report = "h" * kept + "t" * kept
    fake = FakeWorker(answer, returncode=1, stderr=report)

    with pytest.raises(EarError) as caught:
        _ears(fake).hear(_audio(tmp_path), [(0.0, 3.0)])

    assert str(caught.value) == f"cohere-transcribe exited 1: {report}"
