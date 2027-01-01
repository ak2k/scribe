"""The FIFO tests of test_call_publish.py and test_override_terms.py on a loaded machine."""

from __future__ import annotations

import contextlib
import errno
import inspect
import os
import threading
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from tests import test_call_publish, test_override_terms

if TYPE_CHECKING:
    from collections.abc import Callable

RUN_SECONDS = 30  # above the 19.26 s measured under load, below the 60 s limit
HANG_SECONDS = 60  # the longest one join waits for a run that has started


class SlowThread:
    """A thread whose run ends only after its test has given it RUN_SECONDS of join time.

    It adds up the join limits and waits for none of them. The target then runs
    in a real thread, which every later join waits for, as a real one does.
    """

    def __init__(self, *, target: Callable[[], object], daemon: bool) -> None:
        self.thread = threading.Thread(target=target, daemon=daemon)
        self.given = 0.0

    def start(self) -> None:
        pass

    def join(self, timeout: float | None = None) -> None:
        if self.thread.ident is None:
            self.given += RUN_SECONDS if timeout is None else timeout
            if self.given < RUN_SECONDS:
                return
            self.thread.start()
        self.thread.join(HANG_SECONDS if timeout is None else min(timeout, HANG_SECONDS))

    def is_alive(self) -> bool:
        return self.thread.ident is None or self.thread.is_alive()


def test_a_join_waits_for_a_run_that_an_earlier_join_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    limits: list[float | None] = []
    thread = SlowThread(target=release.wait, daemon=True)
    join = thread.thread.join

    def release_and_join(timeout: float | None = None) -> None:
        limits.append(timeout)
        release.set()
        join(timeout)

    with monkeypatch.context() as patch:
        patch.setitem(globals(), "HANG_SECONDS", 0)
        thread.join(RUN_SECONDS)
    # The run goes on until a later join reaches the real thread, however late that is.
    monkeypatch.setattr(thread.thread, "join", release_and_join)
    try:
        thread.join(60)

        assert limits == [60]
        assert not thread.is_alive()
    finally:
        release.set()


def test_the_later_join_check_fails_on_a_join_that_does_not_wait_however_late_it_comes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    join = SlowThread.join

    def first_only(thread: SlowThread, timeout: float | None = None) -> None:
        if thread.thread.ident is None:
            join(thread, timeout)
        else:
            time.sleep(1)  # the pause a loaded machine can make before the later join

    monkeypatch.setattr(SlowThread, "join", first_only)
    failed = False
    try:
        test_a_join_waits_for_a_run_that_an_earlier_join_started(monkeypatch)
    except AssertionError:
        failed = True

    assert failed


def test_the_fifo_tests_do_not_fail_where_a_run_takes_30_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(test_call_publish, "threading", SimpleNamespace(Thread=SlowThread))
    merged = test_call_publish.test_call_sweep_waits_on_no_fifo_at_the_merged_json_of_a_replaced_mic
    checks: dict[str, Callable[[Path, pytest.MonkeyPatch], None]] = {
        "call-finish turns": (
            test_call_publish.test_call_finish_runs_no_voices_step_on_turns_written_to_a_fifo
        ),
        "call-sweep receipt": (
            test_call_publish.test_call_sweep_goes_on_past_a_fifo_under_a_receipts_name
        ),
        "merged.json": lambda path, patch: merged(path, patch, writer=False),
        "merged.json with a writer": lambda path, patch: merged(path, patch, writer=True),
    }

    failed: list[str] = []
    for name, check in checks.items():
        directory = tmp_path / name
        directory.mkdir()
        with monkeypatch.context() as patch:
            # What the own_state fixture of test_call_publish.py sets for its tests.
            patch.setenv("XDG_STATE_HOME", str(directory / "state"))
            try:
                check(directory, patch)
            except (AssertionError, OSError):
                failed.append(name)

    assert failed == []


def test_the_person_file_fifo_tests_do_not_fail_where_a_run_takes_30_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(test_override_terms, "threading", SimpleNamespace(Thread=SlowThread))
    fixture = cast("Callable[..., object]", test_override_terms.served)
    served = cast(
        "Callable[[pytest.MonkeyPatch, Path], test_override_terms.Served]", inspect.unwrap(fixture)
    )

    failed: list[str] = []
    for check in (
        test_override_terms.test_a_bad_person_file_at_start_is_logged_and_serve_starts_without_it,
        test_override_terms.test_a_person_file_gone_bad_keeps_its_last_good_read,
    ):
        directory = tmp_path / check.__name__
        directory.mkdir()
        with monkeypatch.context() as patch:
            try:
                check(served(patch, directory), "a FIFO")
            except pytest.fail.Exception:
                failed.append(check.__name__)

    assert failed == []


def test_a_call_sweep_run_over_its_limit_fails_on_the_sweep_tests_assertion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Longer than the limit, and no reader waits on the FIFO when the sweep test opens it.
    monkeypatch.setitem(globals(), "RUN_SECONDS", 90)
    monkeypatch.setattr(test_call_publish, "threading", SimpleNamespace(Thread=SlowThread))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    raised: type[Exception] | None = None
    try:
        test_call_publish.test_call_sweep_goes_on_past_a_fifo_under_a_receipts_name(
            tmp_path, monkeypatch
        )
    except (AssertionError, OSError) as exc:
        raised = type(exc)

    assert raised is AssertionError


type Check = Callable[[Path, pytest.MonkeyPatch], None]


def person_file(
    check: Callable[[test_override_terms.Served, str], None], state: str = "a FIFO"
) -> Check:
    """Give `check` a person file in `state` and what its `served` fixture makes."""
    fixture = cast("Callable[..., object]", test_override_terms.served)
    served = cast(
        "Callable[[pytest.MonkeyPatch, Path], test_override_terms.Served]", inspect.unwrap(fixture)
    )
    return lambda path, patch: check(served(patch, path), state)


FIFO_TESTS: dict[str, Check] = {
    "call-finish turns": (
        test_call_publish.test_call_finish_runs_no_voices_step_on_turns_written_to_a_fifo
    ),
    "call-sweep receipt": (
        test_call_publish.test_call_sweep_goes_on_past_a_fifo_under_a_receipts_name
    ),
    "merged.json": partial(
        test_call_publish.test_call_sweep_waits_on_no_fifo_at_the_merged_json_of_a_replaced_mic,
        writer=False,
    ),
    "serve start": person_file(
        test_override_terms.test_a_bad_person_file_at_start_is_logged_and_serve_starts_without_it
    ),
    "dictation": person_file(
        test_override_terms.test_a_person_file_gone_bad_keeps_its_last_good_read
    ),
}


def read_twice(fifo: Path) -> None:
    """Read `fifo` as a command that takes it for a file does, and end where it is gone."""
    with contextlib.suppress(FileNotFoundError):
        fifo.read_bytes()
        fifo.read_bytes()


def left_running(
    name: str, directory: Path, monkeypatch: pytest.MonkeyPatch, *, reads: bool = False
) -> bool:
    """Whether the FIFO test `name` fails on its own message and leaves its run going.

    With `reads`, the run waits on the FIFO in place of the command.
    """
    threads: list[SlowThread] = []

    def thread(*, target: Callable[[], object], daemon: bool) -> SlowThread:
        if reads:
            (fifo,) = (path for path in directory.rglob("*") if path.is_fifo())
            target = partial(read_twice, fifo)
        threads.append(SlowThread(target=target, daemon=daemon))
        return threads[-1]

    directory.mkdir()
    with monkeypatch.context() as patch:
        for module in (test_call_publish, test_override_terms):
            patch.setattr(module, "threading", SimpleNamespace(Thread=thread))
        patch.setenv("XDG_STATE_HOME", str(directory / "state"))
        with pytest.raises((AssertionError, pytest.fail.Exception), match=r"waited|blocked"):
            FIFO_TESTS[name](directory, patch)
    return threads[0].is_alive()


def test_a_run_over_its_limit_has_ended_when_its_fifo_test_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Over the first limit of 60 s, and within the 60 s the clean-up gives after it.
    monkeypatch.setitem(globals(), "RUN_SECONDS", 90)

    assert [n for n in FIFO_TESTS if left_running(n, tmp_path / n, monkeypatch)] == []


def test_a_call_sweep_run_that_reads_its_receipt_fifo_twice_ends_with_the_sweep_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(globals(), "HANG_SECONDS", 1)

    assert not left_running("call-sweep receipt", tmp_path / "run", monkeypatch, reads=True)


def test_a_run_that_reads_its_fifo_after_its_limit_ends_with_its_fifo_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(globals(), "RUN_SECONDS", 90)
    monkeypatch.setitem(globals(), "HANG_SECONDS", 1)

    assert [n for n in FIFO_TESTS if left_running(n, tmp_path / n, monkeypatch, reads=True)] == []


def test_a_run_that_reads_its_fifo_as_the_clean_up_ends_has_ended_with_its_fifo_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    left: list[tuple[float, str]] = []
    # The clean-up goes on until 180 s of join time.
    for seconds in (119.85, 119.95, 170):
        monkeypatch.setitem(globals(), "RUN_SECONDS", seconds)
        for name in FIFO_TESTS:
            if left_running(name, tmp_path / f"{name} {seconds}", monkeypatch, reads=True):
                left.append((seconds, name))

    assert left == []


def test_a_run_that_reads_its_fifo_after_the_clean_up_waits_for_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[SlowThread] = []

    def start(run: SlowThread) -> None:
        runs.append(run)

    monkeypatch.setattr(SlowThread, "start", start)
    monkeypatch.setitem(globals(), "RUN_SECONDS", 200)
    for name in FIFO_TESTS:
        assert left_running(name, tmp_path / name, monkeypatch, reads=True)
    for run in runs:
        run.join(200)

    assert [run.is_alive() for run in runs] == [False] * len(FIFO_TESTS)


@pytest.mark.parametrize("name", FIFO_TESTS)
def test_a_fifo_test_that_cannot_move_its_fifo_ends_its_run_and_fails_on_its_own_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    def full(*_: object) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def start(_: SlowThread) -> None:
        # The test has made its files by now.
        monkeypatch.setattr(Path, "rename", full)
        monkeypatch.setattr(Path, "replace", full)

    monkeypatch.setattr(SlowThread, "start", start)
    monkeypatch.setitem(globals(), "RUN_SECONDS", 119.95)
    left: bool | OSError
    try:
        left = left_running(name, tmp_path / "run", monkeypatch, reads=True)
    except OSError as exc:
        left = exc

    assert left is False


@pytest.mark.parametrize("state", test_override_terms.PERSON_STATES)
@pytest.mark.parametrize(
    "check",
    [
        test_override_terms.test_a_bad_person_file_at_start_is_logged_and_serve_starts_without_it,
        test_override_terms.test_a_person_file_gone_bad_keeps_its_last_good_read,
    ],
)
def test_a_person_file_test_over_its_limit_ends_its_run_in_every_state_of_the_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    check: Callable[[test_override_terms.Served, str], None],
    state: str,
) -> None:
    monkeypatch.setitem(FIFO_TESTS, "person file", person_file(check, state))
    monkeypatch.setitem(globals(), "RUN_SECONDS", 125)
    left: bool | OSError
    try:
        left = left_running("person file", tmp_path / "run", monkeypatch)
    except OSError as exc:
        left = exc

    assert left is False
