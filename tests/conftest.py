"""Shared test fixtures."""

import os
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NoReturn

import anyio
import anyio.abc
import pytest
import structlog
from hypothesis import settings

# A loaded machine can stretch any example past a fixed deadline, so no property
# test's verdict may depend on how long one example ran. The active profile stays
# the parent so a CI environment keeps the rest of what it selects.
settings.register_profile("scribe", settings.default, deadline=None)
settings.load_profile("scribe")

# A fake secret every test runs with. `make test` runs the suite at -vv, where
# pytest prints whole mappings, and fails if this value shows up anywhere in its
# output: an assertion or log line that would print a developer's real keys.
CANARY_NAME = "SCRIBE_TEST_CANARY_API_KEY"
CANARY = "scribe-canary-6c1e0f9b2d7a"
# The allowlist keeps the name above from every child, so a second canary under a
# name it passes stands in for what the children are given (a proxy or index URL
# with a password in it).
PASSING_CANARY_NAME = "LC_SCRIBE_TEST_CANARY"
PASSING_CANARY = "scribe-canary-3a8d5e2f1c94"


@pytest.fixture
def anyio_backend() -> str:
    """Default anyio backend for async tests. Override per-test if needed."""
    return "asyncio"


@pytest.fixture(autouse=True)
def canary_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the canary secrets, so a test that prints an environment prints them too."""
    monkeypatch.setenv(CANARY_NAME, CANARY)
    monkeypatch.setenv(PASSING_CANARY_NAME, PASSING_CANARY)


@pytest.fixture(autouse=True)
def no_voice_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's own SCRIBE_VOICES_DIR from reaching a test."""
    monkeypatch.delenv("SCRIBE_VOICES_DIR", raising=False)


@pytest.fixture(autouse=True)
def reset_structlog() -> Iterator[None]:
    """Undo a CLI run's logging setup, which binds the stderr that run captured."""
    yield
    structlog.reset_defaults()


@pytest.fixture(autouse=True)
def plain_typer_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render typer's help and error panels unstyled at 80 columns, whatever shell or CI runs."""
    # typer reads GITHUB_ACTIONS, FORCE_COLOR, PY_COLORS and TERMINAL_WIDTH once, at import,
    # so clearing them here would come too late. A fixed answer also keeps rich from
    # consulting TTY_COMPATIBLE and FORCE_COLOR on each render, and a fixed width wins over
    # COLUMNS. 80 is rich's own width when no stream is a terminal, as under pytest's capture.
    monkeypatch.setattr("typer.rich_utils.FORCE_TERMINAL", False)
    monkeypatch.setattr("typer.rich_utils.MAX_WIDTH", 80)


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a CLI test that reaches the real backend, rather than let it spawn claude."""

    def refuse(**_settings: object) -> NoReturn:
        raise AssertionError(
            "reached the real claude backend; swap it in or pass --no-llm-speakers"
        )

    monkeypatch.setattr("scribe.cli.ClaudeCliBackend", refuse)


@pytest.fixture(autouse=True)
def no_real_parakeet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a CLI test that uses a real parakeet backend, of either kind, rather than spawn.

    Only `inputs` answers: `transcribe` plans its outputs against it before anything runs.
    """

    class Refused:
        def inputs(self) -> dict[str, Path]:
            return {}

        def __getattr__(self, _name: str) -> NoReturn:
            raise AssertionError("reached the real parakeet backend; swap it in")

    monkeypatch.setattr("scribe.cli.parakeet_backend", Refused)


@pytest.fixture(autouse=True)
def no_real_diarizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a CLI test that reaches the real pyannote backend, rather than let it spawn uvx."""

    def refuse() -> NoReturn:
        raise AssertionError("reached the real pyannote backend; swap it in")

    monkeypatch.setattr("scribe.cli.PyannoteDiarizer", refuse)


@pytest.fixture(autouse=True)
def no_real_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a test that reaches the real server, rather than let it bind a port."""

    def refuse(*_args: object, **_settings: object) -> NoReturn:
        raise AssertionError("reached the real server; swap uvicorn.run out")

    monkeypatch.setattr("uvicorn.run", refuse)


@pytest.fixture(autouse=True)
def no_real_focus(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail a test that reaches the real focus query, rather than let it run osascript."""
    reached: list[str] = []

    def refuse(argv: Sequence[str], _timeout: float) -> NoReturn:
        reached.append(argv[0])
        raise AssertionError("reached the real focus query; inject a runner")

    monkeypatch.setattr("scribe.focus.run_program", refuse)
    yield
    # A request turns any query error into a verdict, so the refusal alone could pass unseen.
    assert not reached, "reached the real focus query; inject a runner"


@pytest.fixture(autouse=True)
def no_real_herdr(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail a test that connects to the real herdr socket, rather than let it ask the live herdr."""
    real = {str(Path.home() / ".config" / "herdr" / "herdr.sock")}
    if os.environ.get("HERDR_SOCKET_PATH"):
        real.add(os.environ["HERDR_SOCKET_PATH"])
    reached: list[str] = []
    connect = anyio.connect_unix

    async def guarded(path: str | bytes | os.PathLike[str]) -> anyio.abc.UNIXSocketStream:
        if os.fsdecode(path) in real:
            reached.append(os.fsdecode(path))
            raise AssertionError("reached the real herdr socket; pass a fake one")
        return await connect(path)

    monkeypatch.setattr("anyio.connect_unix", guarded)
    yield
    # A failed herdr ask falls back to Ghostty, so the refusal alone could pass unseen.
    assert not reached, "reached the real herdr socket; pass a fake one"


@pytest.fixture
def short_dir() -> Iterator[Path]:
    """A directory for a unix socket: macOS caps its path at 104 bytes, which tmp_path can pass."""
    made = Path(tempfile.mkdtemp(dir="/tmp", prefix="hd"))
    yield made
    shutil.rmtree(made)
