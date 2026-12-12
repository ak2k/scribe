"""The pyannote backend: the pinned uvx run, its request and its answer, all faked here."""

from __future__ import annotations

import contextlib
import json
import subprocess
import tempfile
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scribe.attribution import Speech
from scribe.diarizer import (
    DEFAULT_TIMEOUT_S,
    DIMENSION,
    FAILED,
    Diarization,
    PyannoteDiarizer,
    parse_output,
)
from scribe.errors import ExternalServiceError, ToolMissingError
from tests.child_env_cases import ALL_BUT_THE_WORKER, DROPPED, KEPT, TOKENS
from tests.diarizer_fakes import FFMPEG, TOKEN, UVX, FakeWorker, answer, found, full_disk

if TYPE_CHECKING:
    from collections.abc import Callable

REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"


def _nothing(_name: str) -> str | None:
    return None


def _no_ffmpeg(name: str) -> str | None:
    return UVX if name == "uvx" else None


def _backend(
    fake: FakeWorker,
    *,
    host: tuple[str, str] = ("Darwin", "arm64"),
    which: Callable[[str], str | None] = found,
) -> PyannoteDiarizer:
    return PyannoteDiarizer(run=fake.run, which=which, host=lambda: host)


def _audio(tmp_path: Path) -> Path:
    clip = tmp_path / "-clip.mp3"
    clip.write_bytes(b"pretend this is audio")
    return clip


def test_the_run_decodes_the_audio_then_runs_the_pinned_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    fake = FakeWorker()
    clip = _audio(tmp_path)

    result = _backend(fake).diarize(clip, [(1.0, 4.0), (2.5, 5.0)])

    decode, spawn = fake.calls
    wav = decode[-1]
    assert decode == [FFMPEG, "-nostdin", "-v", "error", "-i", str(clip.absolute()), "-vn",
        "-ac", "1", "-ar", "16000", wav]  # fmt: skip
    pinned = [UVX, "--python", "3.13", "--exclude-newer", "2026-09-24T00:00:00Z"]
    pinned += ["--from", "pyannote.audio==4.0.7", "--with", "torch==2.14.0"]
    pinned += ["--with", "numpy==2.5.3", "--with", "soundfile==0.14.0", "python", "-P"]
    assert spawn[: len(pinned)] == pinned
    assert len(spawn) == len(pinned) + 3
    worker = resources.files("scribe") / "diarize_worker.py"
    assert fake.workers == [worker.read_text(encoding="utf-8")]
    assert json.loads(fake.requests[0]) == {
        "audio": wav,
        "model": "pyannote/speaker-diarization-community-1",
        "revision": REVISION,
        "intervals": [[1.0, 4.0], [2.5, 5.0]],
    }
    # The token reaches the worker only through its environment. Bound first: an
    # assert over an environment itself would print its values.
    decode_names, worker_token = set(fake.envs[0]), fake.envs[1].get("HF_TOKEN")
    assert worker_token == TOKEN
    assert "HF_TOKEN" not in decode_names
    assert not any(TOKEN in part for argv in fake.calls for part in argv)
    assert TOKEN.encode() not in fake.requests[0]
    assert fake.timeouts == [DEFAULT_TIMEOUT_S, DEFAULT_TIMEOUT_S]
    assert not Path(wav).parent.exists()
    assert result == Diarization(
        device="mps",
        runtime_s=1.5,
        speech=(Speech(0.0, 2.0, "SPEAKER_00"),),
        embeddings=((0.5,) * DIMENSION, (0.5,) * DIMENSION),
    )


def test_an_embedding_only_run_asks_the_worker_to_skip_the_timeline(tmp_path: Path) -> None:
    fake = FakeWorker()

    _backend(fake).diarize(_audio(tmp_path), [(1.0, 4.0)], timeline=False)
    default = FakeWorker()
    _backend(default).diarize(_audio(tmp_path), [(1.0, 4.0)])

    assert json.loads(fake.requests[0])["timeline"] is False
    assert "timeline" not in json.loads(default.requests[0])
    # The worker's own docstring tells what the key does.
    source = (resources.files("scribe") / "diarize_worker.py").read_text(encoding="utf-8")
    assert '"timeline": false' in source


def _child_names(
    tmp_path: Path, name: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[set[str], set[str]]:
    """Run the decode and the worker with `name` set; return the names each was given."""
    monkeypatch.setenv(name, value)
    fake = FakeWorker()
    _backend(fake).diarize(_audio(tmp_path), [(1.0, 4.0)])
    decode_env, worker_env = fake.envs
    return set(decode_env), set(worker_env)


@pytest.mark.parametrize("name", DROPPED)
def test_no_child_is_given(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decode_names, worker_names = _child_names(tmp_path, name, "secret", monkeypatch)

    assert name not in decode_names | worker_names


@pytest.mark.parametrize("name", TOKENS)
def test_only_the_worker_is_given(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decode_names, worker_names = _child_names(tmp_path, name, "secret", monkeypatch)

    assert name in worker_names
    assert name not in decode_names


@pytest.mark.parametrize("name", KEPT)
def test_both_children_are_given(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decode_names, worker_names = _child_names(tmp_path, name, str(tmp_path), monkeypatch)

    assert name in decode_names & worker_names


@pytest.mark.parametrize("name", ALL_BUT_THE_WORKER)
def test_the_decode_and_not_the_worker_is_given(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decode_names, worker_names = _child_names(tmp_path, name, "1", monkeypatch)

    assert name in decode_names
    assert name not in worker_names


def test_the_worker_marks_its_failures_as_this_module_reads_them() -> None:
    source = (resources.files("scribe") / "diarize_worker.py").read_text(encoding="utf-8")

    assert f'FAILED = "{FAILED}"' in source


_NOISE = "UserWarning: torchcodec is not installed\n" * 20


@pytest.mark.parametrize(
    ("fake", "expected"),
    [
        (
            FakeWorker(
                returncode=1,
                stdout="Could not download config.yaml ...\n* visit https://hf.co/...\n",
                stderr=f"{_NOISE}{FAILED}cannot load it: set HF_TOKEN\n",
            ),
            "the diarizer exited 1: cannot load it: set HF_TOKEN",
        ),
        (
            FakeWorker(returncode=2, stderr="error: No solution found when resolving"),
            "the diarizer exited 2: error: No solution found",
        ),
        (FakeWorker(returncode=3, stdout="only stdout"), "exited 3: only stdout"),
        (FakeWorker(lambda _: None, stderr="warned"), "exited 0 without writing an answer: warned"),
        (FakeWorker(lambda _: "[not json"), "unexpected answer"),
        (FakeWorker(lambda i: answer(i, extra=1)), "at extra"),
        (FakeWorker(lambda i: answer(i, **{"a\nb": 1})), "(at a b)"),
        (FakeWorker(lambda i: answer(i, embeddings=[])), "embedded 0 of 1 intervals"),
        (FakeWorker(lambda i: answer(i, embeddings=[[0.5] * 3])), "3 values, not 256"),
        (
            FakeWorker(error=subprocess.TimeoutExpired(["uvx"], 1.0)),
            f"the diarizer did not finish within {DEFAULT_TIMEOUT_S:g} s",
        ),
        (FakeWorker(error=OSError("exec format error")), f"cannot run {UVX}"),
        (FakeWorker(decode_returncode=1), "ffmpeg exited 1: bad mp3"),
    ],
    ids=[
        "worker-line",
        "uvx",
        "stdout",
        "no-answer",
        "not-json",
        "extra-field",
        "line-break-key",
        "count",
        "dimension",
        "timeout",
        "unrunnable",
        "decode",
    ],
)
def test_a_failed_run_is_one_service_error_naming_its_cause(
    tmp_path: Path, fake: FakeWorker, expected: str
) -> None:
    with pytest.raises(ExternalServiceError) as caught:
        _backend(fake).diarize(_audio(tmp_path), [(0.0, 3.0)])

    assert expected in str(caught.value)
    assert "\n" not in str(caught.value)


def test_no_working_directory_is_one_service_error_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))
    fake = FakeWorker()

    with pytest.raises(ExternalServiceError, match="No such file or directory") as caught:
        _backend(fake).diarize(_audio(tmp_path), [(0.0, 3.0)])

    assert "\n" not in str(caught.value)
    assert fake.calls == []


def test_a_request_that_cannot_be_written_is_one_service_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "write_text", full_disk)
    fake = FakeWorker()

    with pytest.raises(ExternalServiceError, match="No space left on device") as caught:
        _backend(fake).diarize(_audio(tmp_path), [(0.0, 3.0)])

    assert "\n" not in str(caught.value)
    assert [argv[0] for argv in fake.calls] == [FFMPEG]


def test_a_long_report_keeps_both_ends() -> None:
    fake = FakeWorker(returncode=1, stderr="Resolving pyannote " + "x " * 400 + "the cause")

    with pytest.raises(ExternalServiceError, match=r"Resolving pyannote .* \.\.\. .*the cause$"):
        PyannoteDiarizer(run=fake.run, which=found, host=lambda: ("Darwin", "arm64")).diarize(
            Path("a.mp3"), []
        )


@pytest.mark.parametrize(
    ("host", "which", "error", "expected"),
    [
        (("Linux", "aarch64"), found, ExternalServiceError, "this is Linux aarch64"),
        (("Darwin", "x86_64"), found, ExternalServiceError, "this is Darwin x86_64"),
        (("Linux", "x86_64"), _nothing, ExternalServiceError, "uvx is not on PATH"),
        (("Darwin", "arm64"), _nothing, ExternalServiceError, "uvx is not on PATH"),
        (("Darwin", "arm64"), _no_ffmpeg, ToolMissingError, "ffmpeg is not on PATH"),
    ],
)
def test_an_unusable_machine_is_refused_before_anything_runs(
    tmp_path: Path,
    host: tuple[str, str],
    which: Callable[[str], str | None],
    error: type[ExternalServiceError],
    expected: str,
) -> None:
    fake = FakeWorker()

    with pytest.raises(error, match=expected):
        _backend(fake, host=host, which=which).diarize(_audio(tmp_path), [(0.0, 3.0)])
    assert fake.calls == []


@pytest.mark.parametrize("host", [("Darwin", "arm64"), ("Linux", "x86_64")])
def test_a_supported_machine_runs_the_worker(tmp_path: Path, host: tuple[str, str]) -> None:
    fake = FakeWorker()

    _backend(fake, host=host).diarize(_audio(tmp_path), [(0.0, 3.0)])

    assert [argv[0] for argv in fake.calls] == [FFMPEG, UVX]


def test_linux_installs_the_cpu_build_of_torch_and_macos_the_default(tmp_path: Path) -> None:
    macos, linux = FakeWorker(), FakeWorker()

    _backend(macos).diarize(_audio(tmp_path), [(0.0, 3.0)])
    _backend(linux, host=("Linux", "x86_64")).diarize(_audio(tmp_path), [(0.0, 3.0)])

    on_macos, on_linux = macos.calls[1], linux.calls[1]
    assert "--torch-backend" not in on_macos
    assert on_linux[:3] == [UVX, "--torch-backend", "cpu"]
    assert on_linux[3:-3] == on_macos[1:-3]


_FOUR_HOURS_S = 4 * 3600.0


def test_the_worker_is_given_longer_than_the_audio_lasts_on_a_host_without_apple_s_gpu(
    tmp_path: Path,
) -> None:
    fake = FakeWorker(audio_s=_FOUR_HOURS_S)

    _backend(fake, host=("Linux", "x86_64")).diarize(_audio(tmp_path), [(0.0, 3.0)])

    decode_s, worker_s = fake.timeouts
    assert decode_s == DEFAULT_TIMEOUT_S
    assert worker_s > _FOUR_HOURS_S


def test_the_worker_s_ceiling_on_apple_silicon_does_not_grow_with_the_audio(
    tmp_path: Path,
) -> None:
    fake = FakeWorker(audio_s=_FOUR_HOURS_S)

    _backend(fake).diarize(_audio(tmp_path), [(0.0, 3.0)])

    assert fake.timeouts == [DEFAULT_TIMEOUT_S, DEFAULT_TIMEOUT_S]


def test_a_null_embedding_is_kept_as_none() -> None:
    raw = json.dumps(answer([[0.0, 1.0], [1.0, 2.0]], embeddings=[None, [0.0] * DIMENSION]))

    assert parse_output(raw.encode(), 2).embeddings == (None, (0.0,) * DIMENSION)


_json = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=4),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=4), inner),
    max_leaves=8,
)
_keys = st.sampled_from(["versions", "device", "runtime_s", "exclusive", "embeddings", "other"])


@given(st.one_of(st.binary(max_size=40), _json.map(json.dumps).map(str.encode)))
def test_any_answer_either_parses_or_is_a_service_error(raw: bytes) -> None:
    with contextlib.suppress(ExternalServiceError):
        parse_output(raw, 1)


@given(_keys, _json)
def test_a_well_formed_answer_with_one_field_changed_parses_or_is_a_service_error(
    key: str, value: object
) -> None:
    raw = json.dumps(answer([[0.0, 1.0]], **{key: value})).encode()

    with contextlib.suppress(ExternalServiceError):
        parse_output(raw, 1)
