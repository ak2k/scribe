"""The worker's one line for a model it cannot load, with pyannote and the Hub faked."""

from __future__ import annotations

import importlib.util
import json
import runpy
import sys
from importlib import resources
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, NoReturn, cast

import pytest

from scribe.diarizer import DIMENSION, FAILED, MODEL, TOKEN_NAMES, parse_output
from tests.diarizer_fakes import TOKEN

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


# The pinned huggingface_hub's error classes, as far as the worker tells them apart.
class HfHubHTTPError(OSError):
    def __init__(self, message: str, *, status: int) -> None:
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status)


class RepositoryNotFoundError(HfHubHTTPError): ...


class GatedRepoError(RepositoryNotFoundError): ...


class RevisionNotFoundError(HfHubHTTPError): ...


class EntryNotFoundError(Exception): ...


class LocalEntryNotFoundError(FileNotFoundError, EntryNotFoundError): ...


def _uncached(cause: BaseException | None) -> LocalEntryNotFoundError:
    """What hf_hub_download raises when the file is not cached and the Hub gave no file."""
    error = LocalEntryNotFoundError(f"cannot find the requested files {TOKEN}")
    error.__cause__ = cause
    return error


def _loaded(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    *,
    mps: bool = False,
    cuda: bool = False,
    on: list[str] | None = None,
) -> ModuleType:
    """Load the worker over stand-ins for what it imports; loading the model raises `error`.

    `cuda` True is a GPU torch sees and runs work on. `on` collects the device the
    pipeline is moved to.
    """

    def refuse(_model: str, *, revision: str) -> NoReturn:
        raise error

    def load(_model: str, *, revision: str) -> SimpleNamespace:
        return SimpleNamespace(to=move)

    def move(device: str) -> NoReturn:
        assert on is not None
        on.append(device)
        raise error

    def add(_other: int) -> None: ...

    def ones(*_shape: int, device: str) -> SimpleNamespace:
        return SimpleNamespace(add_=add, device=device)

    def synchronize() -> None: ...

    errors = {
        "GatedRepoError": GatedRepoError,
        "HfHubHTTPError": HfHubHTTPError,
        "LocalEntryNotFoundError": LocalEntryNotFoundError,
    }
    stand_ins: dict[str, dict[str, object]] = {
        "numpy": {},
        "soundfile": {},
        "torch": {
            "device": str,
            "backends": SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
            "cuda": SimpleNamespace(is_available=lambda: cuda, synchronize=synchronize),
            "ones": ones,
        },
        "huggingface_hub": {},
        "huggingface_hub.errors": dict(errors),
        "pyannote": {},
        "pyannote.audio": {
            "Pipeline": SimpleNamespace(from_pretrained=refuse if on is None else load)
        },
    }
    for name, attributes in stand_ins.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    # Loading turns pyannote's telemetry off in this process's environment; this undoes it.
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "true")
    with resources.as_file(resources.files("scribe") / "diarize_worker.py") as path:
        spec = importlib.util.spec_from_file_location("diarize_worker", path)
        assert spec is not None
        assert spec.loader is not None
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
    return worker


def _worker(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> Callable[[list[str]], int]:
    return cast("Callable[[list[str]], int]", vars(_loaded(monkeypatch, error))["main"])


@pytest.mark.parametrize(
    ("mps", "cuda", "device"),
    [(True, True, "mps"), (False, True, "cpu"), (False, False, "cpu")],
    ids=["mps", "cuda", "cpu"],
)
def test_the_pipeline_runs_on_mps_when_torch_has_it_and_otherwise_on_cpu(
    monkeypatch: pytest.MonkeyPatch, *, mps: bool, cuda: bool, device: str
) -> None:
    worker = _loaded(monkeypatch, LookupError(), mps=mps, cuda=cuda)

    assert cast("Callable[[], str]", vars(worker)["_device"])() == device


class _MovedError(Exception): ...


@pytest.mark.parametrize(
    ("mps", "cuda", "device"),
    [(True, True, "mps"), (False, True, "cpu"), (False, False, "cpu")],
    ids=["mps", "cuda", "cpu"],
)
def test_a_run_moves_the_pipeline_to_the_device_it_picked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mps: bool, cuda: bool, device: str
) -> None:
    on: list[str] = []
    worker = _loaded(monkeypatch, _MovedError(), mps=mps, cuda=cuda, on=on)
    main = cast("Callable[[list[str]], int]", vars(worker)["main"])
    request = tmp_path / "in.json"
    request.write_text(
        json.dumps({"audio": "a.wav", "model": MODEL, "revision": "abc", "intervals": []}),
        encoding="utf-8",
    )

    with pytest.raises(_MovedError):
        main([str(request), str(tmp_path / "out.json")])

    assert on == [device]


_TOKEN_ADVICE = (
    "; it is gated: HF_TOKEN, or a saved `hf auth login`, must hold a token whose account "
    f"accepted its terms at https://hf.co/{MODEL}"
)
_UNREACHABLE = ": it is not in the Hugging Face cache, and the Hub is unreachable"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            GatedRepoError(f"403 {TOKEN}", status=403),
            f" from Hugging Face (GatedRepoError){_TOKEN_ADVICE}",
        ),
        (
            RepositoryNotFoundError(f"401 {TOKEN}", status=401),
            f" from Hugging Face (RepositoryNotFoundError){_TOKEN_ADVICE}",
        ),
        (
            HfHubHTTPError(f"401 {TOKEN}", status=401),
            f" from Hugging Face (HfHubHTTPError){_TOKEN_ADVICE}",
        ),
        (
            _uncached(HfHubHTTPError(f"403 {TOKEN}", status=403)),
            f" from Hugging Face (LocalEntryNotFoundError){_TOKEN_ADVICE}",
        ),
        (_uncached(None), f"{_UNREACHABLE} (LocalEntryNotFoundError)"),
        (_uncached(ConnectionError(TOKEN)), f"{_UNREACHABLE} (LocalEntryNotFoundError)"),
        (
            _uncached(HfHubHTTPError(f"503 {TOKEN}", status=503)),
            f"{_UNREACHABLE} (LocalEntryNotFoundError)",
        ),
        (
            RevisionNotFoundError(f"404 {TOKEN}", status=404),
            " from Hugging Face: HTTP 404 (RevisionNotFoundError)",
        ),
        (
            HfHubHTTPError(f"429 {TOKEN}", status=429),
            " from Hugging Face: HTTP 429 (HfHubHTTPError)",
        ),
    ],
    ids=[
        "gated",
        "no-token",
        "bad-token",
        "forbidden-uncached",
        "offline",
        "no-connection",
        "hub-down",
        "no-such-revision",
        "rate-limited",
    ],
)
def test_a_model_that_cannot_load_is_one_line_naming_its_cause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: BaseException,
    expected: str,
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    main = _worker(monkeypatch, error)
    request = tmp_path / "in.json"
    request.write_text(
        json.dumps({"audio": "a.wav", "model": MODEL, "revision": "abc", "intervals": []}),
        encoding="utf-8",
    )

    code = main([str(request), str(tmp_path / "out.json")])

    out, err = capsys.readouterr()
    assert code == 1
    assert err.splitlines() == [f"{FAILED}cannot load {MODEL} at abc{expected}"]
    assert TOKEN not in out + err
    assert not (tmp_path / "out.json").exists()


def test_an_uncached_model_the_hub_answered_with_an_http_error_is_not_called_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    request = tmp_path / "in.json"
    request.write_text(
        json.dumps({"audio": "a.wav", "model": MODEL, "revision": "abc", "intervals": []}),
        encoding="utf-8",
    )
    # The Hub answered each: a rate limit, and a revision it does not hold.
    causes = [
        HfHubHTTPError("429", status=429),
        RevisionNotFoundError("404", status=404),
    ]
    lines: list[str] = []
    for cause in causes:
        _worker(monkeypatch, _uncached(cause))([str(request), str(tmp_path / "out.json")])
        lines += capsys.readouterr().err.splitlines()

    named = [
        (status in line, "unreachable" in line)
        for status, line in zip(["HTTP 429", "HTTP 404"], lines, strict=True)
    ]
    assert named == [(True, False), (True, False)]


def test_a_failure_outside_the_hub_s_errors_that_quotes_the_token_does_not_show_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    # Not a Hub error class, so it reaches the worker's last-resort report as uvx runs it.
    _loaded(monkeypatch, OSError(f"401 {TOKEN}"))
    request = tmp_path / "in.json"
    request.write_text(
        json.dumps({"audio": "a.wav", "model": MODEL, "revision": "abc", "intervals": []}),
        encoding="utf-8",
    )
    argv = ["diarize_worker.py", str(request), str(tmp_path / "out.json")]
    monkeypatch.setattr(sys, "argv", argv)

    with (
        resources.as_file(resources.files("scribe") / "diarize_worker.py") as path,
        pytest.raises(SystemExit) as exited,
    ):
        runpy.run_path(str(path), run_name="__main__")

    out, err = capsys.readouterr()
    assert exited.value.code == 1
    assert [line for line in err.splitlines() if line.startswith(FAILED)] == [
        f"{FAILED}OSError: 401 <hidden>"
    ]
    assert TOKEN not in out + err


def test_a_failure_that_quotes_the_saved_token_does_not_show_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    saved = "hf_savedbyhflogin000000000000000000"
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"):
        monkeypatch.delenv(name, raising=False)
    _loaded(monkeypatch, OSError(f"401 {saved}"))
    # The token a login saved is found by the client, not by the environment.
    monkeypatch.setattr(
        sys.modules["huggingface_hub"], "get_token", lambda: f" {saved}\n", raising=False
    )
    request = tmp_path / "in.json"
    request.write_text(
        json.dumps({"audio": "a.wav", "model": MODEL, "revision": "abc", "intervals": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["diarize_worker.py", str(request), str(tmp_path / "o.json")])

    with (
        resources.as_file(resources.files("scribe") / "diarize_worker.py") as path,
        pytest.raises(SystemExit),
    ):
        runpy.run_path(str(path), run_name="__main__")

    out, err = capsys.readouterr()
    assert [line for line in err.splitlines() if line.startswith(FAILED)] == [
        f"{FAILED}OSError: 401 <hidden>"
    ]
    assert saved not in out + err


@pytest.mark.parametrize("name", TOKEN_NAMES)
def test_a_failure_that_quotes_the_token_under_any_name_scribe_hands_over_does_not_show_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    # The others set but empty, as `NAME=` leaves them; the token with the newline a file ends in.
    for other in TOKEN_NAMES:
        monkeypatch.setenv(other, "")
    monkeypatch.setenv(name, f"{TOKEN}\n")
    _loaded(monkeypatch, OSError(f"401 {TOKEN}"))
    request = tmp_path / "in.json"
    request.write_text(
        json.dumps({"audio": "a.wav", "model": MODEL, "revision": "abc", "intervals": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["diarize_worker.py", str(request), str(tmp_path / "o.json")])

    with (
        resources.as_file(resources.files("scribe") / "diarize_worker.py") as path,
        pytest.raises(SystemExit),
    ):
        runpy.run_path(str(path), run_name="__main__")

    out, err = capsys.readouterr()
    assert [line for line in err.splitlines() if line.startswith(FAILED)] == [
        f"{FAILED}OSError: 401 <hidden>"
    ]
    assert TOKEN not in out + err


def test_an_embedding_only_request_never_runs_the_diarization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []

    class _NoTurns:
        def itertracks(self, *, yield_label: bool) -> list[tuple[object, object, str]]:
            assert yield_label
            return []

    class _Pipeline:
        def __call__(self, _file: dict[str, object]) -> SimpleNamespace:
            ran.append("diarization")
            return SimpleNamespace(exclusive_speaker_diarization=_NoTurns())

    def load(_model: str, _revision: str, _device: object) -> _Pipeline:
        return _Pipeline()

    def read(_path: str, *, dtype: str) -> tuple[SimpleNamespace, int]:
        assert dtype == "float32"
        return SimpleNamespace(ndim=1), 16000

    def from_numpy(_audio: object) -> dict[None, str]:
        return {None: "waveform"}

    worker = _loaded(monkeypatch, LookupError())
    # Past the model load the stand-ins hold nothing: the run needs a pipeline, a
    # device with a type, the read and the tensor; no interval leaves nothing to embed.
    monkeypatch.setattr(worker, "_load", load)
    monkeypatch.setattr(worker, "_device", lambda: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(sys.modules["soundfile"], "read", read, raising=False)
    monkeypatch.setattr(sys.modules["torch"], "from_numpy", from_numpy, raising=False)
    request = tmp_path / "in.json"
    body: dict[str, object] = {"audio": "a.wav", "model": MODEL, "revision": "abc", "intervals": []}
    request.write_text(json.dumps({**body, "timeline": False}), encoding="utf-8")
    main = cast("Callable[[list[str]], int]", vars(worker)["main"])

    code = main([str(request), str(tmp_path / "out.json")])

    out = cast("dict[str, object]", json.loads((tmp_path / "out.json").read_text(encoding="utf-8")))
    assert code == 0
    assert (out["exclusive"], out["embeddings"]) == ([], [])
    assert ran == []
    # A request without the key runs the diarization as before.
    request.write_text(json.dumps(body), encoding="utf-8")
    assert main([str(request), str(tmp_path / "out.json")]) == 0
    assert ran == ["diarization"]


def test_an_embedding_only_request_still_embeds_each_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Mono(list[float]):
        ndim = 1

    class _Embedding:
        min_num_samples = 1600

        def __call__(self, waveform: list[float]) -> list[list[float]]:
            # The first value names the stretch's length, so each answer shows what it embedded.
            return [[float(len(waveform)), *[0.5] * (DIMENSION - 1)]]

    class _Pipeline:
        _embedding = _Embedding()

        def __call__(self, _file: dict[str, object]) -> NoReturn:
            raise AssertionError

    def load(_model: str, _revision: str, _device: object) -> _Pipeline:
        return _Pipeline()

    def read(_path: str, *, dtype: str) -> tuple[_Mono, int]:
        assert dtype == "float32"
        return _Mono([0.0] * 32000), 16000

    def from_numpy(audio: list[float]) -> dict[tuple[None, None], list[float]]:
        return {(None, None): audio}

    worker = _loaded(monkeypatch, LookupError())
    monkeypatch.setattr(worker, "_load", load)
    monkeypatch.setattr(worker, "_device", lambda: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(sys.modules["soundfile"], "read", read, raising=False)
    monkeypatch.setattr(sys.modules["numpy"], "ascontiguousarray", list, raising=False)
    monkeypatch.setattr(sys.modules["torch"], "from_numpy", from_numpy, raising=False)
    request = tmp_path / "in.json"
    intervals = [[0, 1], [0.5, 2], [1.95, 2]]
    body = {"audio": "a.wav", "model": MODEL, "revision": "abc", "intervals": intervals}
    request.write_text(json.dumps({**body, "timeline": False}), encoding="utf-8")

    code = cast("Callable[[list[str]], int]", vars(worker)["main"])(
        [str(request), str(tmp_path / "out.json")]
    )

    answer = (tmp_path / "out.json").read_bytes()
    out = cast("dict[str, object]", json.loads(answer))
    assert code == 0
    # The last stretch is shorter than the model takes, so it has no embedding.
    rest = [0.5] * (DIMENSION - 1)
    assert out["embeddings"] == [[16000.0, *rest], [24000.0, *rest], None]
    # scribe's own reading accepts the answer, and it holds no speech.
    assert parse_output(answer, len(intervals)).speech == ()
