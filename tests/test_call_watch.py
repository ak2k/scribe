"""Timelines of who holds the microphone in, starts and stops out."""

from __future__ import annotations

import contextlib
import copy
import json
import plistlib
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, override

import pytest
from hypothesis import given
from hypothesis import strategies as st
from structlog.testing import capture_logs
from typer.testing import CliRunner

from scribe import call_watch
from scribe.call_watch import (
    CONFIRM_SECONDS,
    DEFAULT_APPS,
    GRACE_SECONDS,
    HIJACK_BUNDLE_ID,
    OUTAGE_SECONDS,
    READBACK_SECONDS,
    RESEND_SECONDS,
    Action,
    Marker,
    Note,
    Read,
    Recording,
    Starting,
    State,
    Stopping,
    Timings,
    VanishedProcessError,
    Verb,
    command_text,
    decide,
    input_holders,
    is_call_app,
    marker_path,
    needs_running,
    require_macos,
    restored_state,
    watch,
)
from scribe.cli import app
from scribe.errors import AppError, ExternalServiceError, UnsupportedPlatformError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

TIMINGS = Timings(
    confirm_seconds=3.0,
    grace_seconds=30.0,
    readback_seconds=5.0,
    resend_seconds=30.0,
    outage_seconds=30.0,
)
ZOOM = frozenset({"us.zoom.xos"})
CHROME = frozenset({"com.google.Chrome.helper"})
QUIET: frozenset[str] = frozenset()
HIJACK = frozenset({HIJACK_BUNDLE_ID})
NEVER_CALLS = (
    HIJACK_BUNDLE_ID,
    "ai.krisp.krispMac",
    "com.prakashjoshipax.VoiceInk",
    "com.p5sys.jump.mac.viewer",
)

type Span = tuple[int, frozenset[str] | Read]


@dataclass
class Trace:
    actions: list[tuple[float, Action]] = field(default_factory=list[tuple[float, Action]])
    notes: list[tuple[float, Note]] = field(default_factory=list[tuple[float, Note]])
    state: State = field(default_factory=State)

    def verbs(self) -> list[Action]:
        return [action for _, action in self.actions]

    def events(self) -> list[str]:
        return [note.event for _, note in self.notes]

    def notified(self) -> list[str]:
        return [note.notify for _, note in self.notes if note.notify]


def replay(
    spans: Sequence[Span],
    *,
    state: State | None = None,
    answers: bool = True,
    hijack_running: bool = True,
    session_running: bool = False,
    start: float = 0.0,
) -> Trace:
    """Decide once a second over `spans`, with Audio Hijack answering the actions it is sent."""
    trace = Trace(state=state or State())
    now = start
    running = session_running
    for seconds, holding in spans:
        for _ in range(seconds):
            read = (
                holding if isinstance(holding, Read) else holding | (HIJACK if running else QUIET)
            )
            step = decide(trace.state, now, read, hijack_running=hijack_running, timings=TIMINGS)
            trace.state = step.state
            trace.notes.extend((now, note) for note in step.notes)
            if step.action is not None:
                trace.actions.append((now, step.action))
                if answers:
                    running = step.action in {"start", "resend-start"}
            now += 1.0
    return trace


def resume(state: State, spans: Sequence[Span], *, hijack_running: bool = True) -> Trace:
    """Replay on from a state an earlier replay left, later than any time it holds."""
    return replay(spans, state=state, start=10_000.0, hijack_running=hijack_running)


def test_the_named_constants_hold_the_measured_values() -> None:
    assert (CONFIRM_SECONDS, GRACE_SECONDS, READBACK_SECONDS, RESEND_SECONDS, OUTAGE_SECONDS) == (
        3.0,
        30.0,
        5.0,
        30.0,
        30.0,
    )
    assert Timings() == TIMINGS


def test_a_hold_shorter_than_the_confirmation_starts_nothing() -> None:
    assert replay([(3, ZOOM), (60, QUIET)]).verbs() == []


def test_a_hold_past_the_confirmation_starts_once() -> None:
    trace = replay([(120, ZOOM)])
    assert trace.actions == [(3.0, "start")]


def test_a_release_shorter_than_the_grace_stops_nothing() -> None:
    assert replay([(20, ZOOM), (10, QUIET), (20, ZOOM)]).verbs() == ["start"]


def test_a_release_past_the_grace_stops_once() -> None:
    trace = replay([(20, ZOOM), (120, QUIET)])
    assert trace.verbs() == ["start", "stop"]
    assert trace.actions[1][0] - 20.0 >= 30.0


@pytest.mark.parametrize("bundle", NEVER_CALLS)
def test_an_app_off_the_list_never_starts(bundle: str) -> None:
    assert replay([(120, frozenset({bundle}))]).verbs() == []


def test_an_app_off_the_list_keeps_nothing_alive() -> None:
    krisp = frozenset({"ai.krisp.krispMac"})
    assert replay([(20, ZOOM), (120, krisp)]).verbs() == ["start", "stop"]


@pytest.mark.parametrize(
    ("short", "gap"),
    [(6, 22), (3, 1), (4, 1)],
    ids=["six-then-gap", "three-ticks-observes-two-seconds", "observes-three-seconds"],
)
def test_the_real_openings_give_one_recording(short: int, gap: int) -> None:
    trace = replay([(short, CHROME), (gap, QUIET), (3000, CHROME), (60, QUIET)])
    assert trace.verbs() == ["start", "stop"]


def test_the_opening_that_confirms_nothing_starts_within_the_next_holds_confirmation() -> None:
    trace = replay([(3, CHROME), (1, QUIET), (100, CHROME)])
    assert trace.actions == [(7.0, "start")]


@pytest.mark.parametrize(
    "bundle",
    [
        "com.google.Chrome",
        "com.google.Chrome.helper",
        "COM.GOOGLE.CHROME.HELPER",
        "us.zoom.xos",
        "com.microsoft.teams2",
        "com.apple.avconferenced",
        "com.apple.TelephonyUtilities",
        "org.ferdium.ferdium-app",
        "org.ferdium.ferdium-app.helper",
        # A plain prefix, because a boundary rule would lose the real com.microsoft.teams2.
        "com.google.ChromeX",
    ],
)
def test_a_bundle_id_on_the_list_matches(bundle: str) -> None:
    assert is_call_app(bundle, DEFAULT_APPS)


@pytest.mark.parametrize(
    "bundle", ["com.googlex.Chrome", "us.zoomer", "org.mozilla.firefox", "", *NEVER_CALLS]
)
def test_a_bundle_id_off_the_list_does_not_match(bundle: str) -> None:
    assert not is_call_app(bundle, DEFAULT_APPS)


def test_audio_hijack_never_counts_even_when_a_prefix_covers_it() -> None:
    assert not is_call_app(HIJACK_BUNDLE_ID, ("com.rogueamoeba.",))


def test_a_start_that_does_not_read_back_warns_once_and_resends() -> None:
    trace = replay([(100, ZOOM)], answers=False)
    assert trace.actions == [
        (3.0, "start"),
        (33.0, "resend-start"),
        (63.0, "resend-start"),
        (93.0, "resend-start"),
    ]
    assert trace.events().count("call_watch.start_unconfirmed") == 1
    assert [when for when, note in trace.notes if note.notify] == [8.0]


def test_a_start_is_resent_only_while_the_call_holds_input() -> None:
    trace = replay([(10, ZOOM), (25, QUIET), (2, ZOOM)], answers=False)
    assert trace.actions == [(3.0, "start"), (35.0, "resend-start")]


def test_a_late_confirmation_ends_the_resending() -> None:
    silent = replay([(40, ZOOM)], answers=False)
    assert silent.verbs() == ["start", "resend-start"]
    step = decide(silent.state, 40.0, ZOOM | HIJACK, timings=TIMINGS)
    assert isinstance(step.state.session, Recording)
    state = step.state
    for second in range(41, 200):
        step = decide(state, float(second), ZOOM | HIJACK, timings=TIMINGS)
        state = step.state
        assert step.action is None
        assert not step.notes


def test_a_second_call_warns_again_after_the_first_ended() -> None:
    trace = replay([(20, ZOOM), (40, QUIET), (20, ZOOM)], answers=False)
    assert len(trace.notified()) >= 2
    assert trace.events().count("call_watch.start_unconfirmed") == 2


def test_a_stop_that_does_not_read_back_warns_once_and_resends() -> None:
    state = replay([(10, ZOOM | HIJACK), (31, HIJACK)]).state
    assert isinstance(state.session, Stopping)
    trace = resume(state, [(100, HIJACK)])
    assert trace.verbs() == ["stop", "resend-stop", "resend-stop", "resend-stop"]
    assert len(trace.notified()) == 1
    assert trace.events().count("call_watch.stop_unconfirmed") == 1


def test_a_late_stop_confirmation_ends_the_resending_and_clears_the_marker() -> None:
    state = replay([(10, ZOOM | HIJACK), (31, HIJACK)]).state
    trace = resume(state, [(40, HIJACK), (60, QUIET)])
    assert trace.verbs() == ["stop", "resend-stop"]
    assert trace.events().count("call_watch.stop_done") == 1
    assert trace.state.marker is None


def against_a_slow_stop(
    state: State, spans: Sequence[tuple[int, frozenset[str]]], *, lands_after: float
) -> Trace:
    """Decide once a second from a running session that a stop ends `lands_after` seconds
    after it is sent. A start lands by the next poll and changes nothing while one runs."""
    trace = Trace(state=state)
    running = True
    landings: list[tuple[float, bool]] = []
    now = 10_000.0
    for seconds, holding in spans:
        for _ in range(seconds):
            for _when, after in sorted(landing for landing in landings if landing[0] <= now):
                running = after
            landings = [landing for landing in landings if landing[0] > now]
            read = holding | (HIJACK if running else QUIET)
            step = decide(trace.state, now, read, timings=TIMINGS)
            trace.state = step.state
            trace.notes.extend((now, note) for note in step.notes)
            if step.action is not None:
                trace.actions.append((now, step.action))
                starts = step.action in {"start", "resend-start"}
                landings.append((now + (0.25 if starts else lands_after), starts))
            now += 1.0
    return trace


def test_a_call_confirmed_while_a_stop_lands_starts_after_it_lands() -> None:
    # The stop goes out at 10 000 s, and the read at 10 004 s is the last to show it running.
    state = replay([(10, ZOOM), (31, QUIET)]).state
    trace = against_a_slow_stop(state, [(1, QUIET), (60, ZOOM)], lands_after=4.5)
    assert trace.verbs() == ["stop", "start"]
    assert trace.actions[1][0] > 10_004.5
    assert isinstance(trace.state.session, Recording)
    assert trace.state.session.holding
    assert "call_watch.start_confirmed" in trace.events()
    assert "call_watch.recording_released" not in trace.events()


def test_a_call_confirmed_while_another_session_holds_input_starts_after_the_window() -> None:
    state = replay([(10, ZOOM | HIJACK), (31, HIJACK)]).state
    trace = resume(state, [(1, HIJACK), (100, ZOOM | HIJACK)])
    assert trace.actions == [(10_000.0, "stop"), (10_005.0, "start")]
    assert isinstance(trace.state.session, Recording)
    assert trace.state.marker == "confirmed"


def test_a_hold_too_short_to_confirm_does_not_interrupt_a_stop_being_resent() -> None:
    state = replay([(10, ZOOM | HIJACK), (31, HIJACK)]).state
    trace = resume(state, [(29, HIJACK), (2, ZOOM | HIJACK), (5, HIJACK)])
    assert trace.verbs() == ["stop", "resend-stop"]


def test_a_call_back_on_the_poll_after_the_grace_keeps_the_recording() -> None:
    # The grace ends on the poll at 40 s, and the call is back on the poll at 41 s.
    returned = replay([(10, ZOOM), (31, QUIET), (1, ZOOM)])
    assert returned.actions == [(3.0, "start")]
    assert isinstance(returned.state.session, Recording)
    trace = replay([(10, ZOOM), (31, QUIET), (20, ZOOM), (40, QUIET)])
    assert trace.actions == [(3.0, "start"), (92.0, "stop")]
    assert "call_watch.recording_released" not in trace.events()
    assert trace.state.marker is None


def test_a_call_back_on_the_poll_after_the_grace_resumes_an_unread_start() -> None:
    trace = replay([(10, ZOOM), (31, QUIET), (40, ZOOM)], answers=False)
    assert trace.actions == [(3.0, "start"), (71.0, "resend-start")]
    assert isinstance(trace.state.session, Starting)


def test_a_release_during_a_call_notifies_once_and_starts_nothing() -> None:
    state = replay([(10, ZOOM)]).state
    assert isinstance(state.session, Recording)
    trace = resume(state, [(100, ZOOM)])
    assert trace.verbs() == []
    assert trace.events() == ["call_watch.recording_released"]
    assert len(trace.notified()) == 1


def test_after_a_release_the_next_start_needs_the_call_to_end_and_return() -> None:
    state = replay([(10, ZOOM)]).state
    trace = resume(state, [(50, ZOOM), (45, QUIET), (10, ZOOM)])
    assert trace.verbs() == ["stop", "start"]


def test_a_release_as_the_call_ends_is_not_called_a_lost_recording() -> None:
    state = replay([(10, ZOOM)]).state
    trace = resume(state, [(10, QUIET)])
    assert "call_watch.recording_released" not in trace.events()


def test_each_release_of_a_call_notifies() -> None:
    state = replay([(10, ZOOM)]).state
    trace = resume(state, [(5, ZOOM), (5, ZOOM | HIJACK), (5, ZOOM)])
    assert trace.events() == [
        "call_watch.recording_released",
        "call_watch.recording_resumed",
        "call_watch.recording_released",
    ]


def test_a_stop_is_not_sent_when_audio_hijack_is_not_running() -> None:
    state = replay([(10, ZOOM)]).state
    trace = resume(state, [(50, QUIET)], hijack_running=False)
    assert trace.verbs() == []
    assert trace.events() == ["call_watch.stop_not_needed"]
    assert trace.state.marker is None


def test_the_running_check_is_asked_only_before_a_first_stop_with_input_released() -> None:
    assert not needs_running(State(), QUIET)
    assert not needs_running(State(session=Recording()), QUIET)
    pending = State(session=Stopping(marker="confirmed"))
    assert needs_running(pending, QUIET)
    assert not needs_running(pending, HIJACK)
    assert not needs_running(pending, Read.FAILED)
    assert not needs_running(State(session=Stopping("stopping", 1.0, 1.0)), QUIET)
    assert not needs_running(restored_state("stopping"), QUIET)


def test_a_short_outage_stays_quiet() -> None:
    state = replay([(10, ZOOM)]).state
    trace = resume(state, [(29, Read.FAILED), (5, ZOOM | HIJACK)])
    assert trace.verbs() == []
    assert trace.notes == []


def test_a_long_outage_notifies_once_and_its_end_is_logged() -> None:
    state = replay([(10, ZOOM)]).state
    trace = resume(state, [(200, Read.FAILED), (5, ZOOM | HIJACK)])
    assert trace.verbs() == []
    assert trace.events() == ["call_watch.reads_failing", "call_watch.reads_recovered"]
    assert len(trace.notified()) == 1


def test_each_long_outage_notifies() -> None:
    trace = replay([(40, Read.FAILED), (1, QUIET), (40, Read.FAILED), (1, QUIET)])
    assert len(trace.notified()) == 2


def test_an_outage_is_not_a_release() -> None:
    assert replay([(20, ZOOM), (120, Read.FAILED), (20, ZOOM)]).verbs() == ["start"]


def test_an_outage_is_not_a_hold_and_starts_nothing() -> None:
    assert replay([(120, Read.FAILED)]).verbs() == []


def test_time_in_an_outage_does_not_count_toward_the_grace() -> None:
    trace = replay([(20, ZOOM), (5, QUIET), (120, Read.FAILED), (5, QUIET)])
    assert trace.verbs() == ["start"]


def test_time_in_an_outage_does_not_count_toward_the_confirmation() -> None:
    assert replay([(2, ZOOM), (120, Read.FAILED)]).verbs() == []
    assert replay([(2, ZOOM), (20, Read.FAILED), (2, ZOOM)]).actions == [(23.0, "start")]


class TestRestart:
    def test_sent_and_a_call_resumes_the_read_back_without_sending(self) -> None:
        trace = replay([(120, ZOOM)], state=restored_state("sent"), answers=False)
        assert trace.actions == [
            (30.0, "resend-start"),
            (60.0, "resend-start"),
            (90.0, "resend-start"),
        ]
        assert [when for when, note in trace.notes if note.notify] == [5.0]

    def test_sent_and_a_call_is_confirmed_by_the_read_back(self) -> None:
        trace = replay([(5, ZOOM | HIJACK)], state=restored_state("sent"))
        assert trace.verbs() == []
        assert isinstance(trace.state.session, Recording)

    def test_confirmed_and_a_call_sends_nothing(self) -> None:
        trace = replay([(120, ZOOM | HIJACK)], state=restored_state("confirmed"))
        assert trace.verbs() == []
        assert trace.notes == []

    def test_confirmed_and_a_call_leaves_a_persons_stop_standing(self) -> None:
        trace = replay([(120, ZOOM)], state=restored_state("confirmed"))
        assert trace.verbs() == []
        assert trace.events() == ["call_watch.recording_released"]

    @pytest.mark.parametrize("marker", ["sent", "confirmed"])
    def test_a_marker_and_no_call_runs_the_grace_from_zero_then_stops(self, marker: Marker) -> None:
        trace = replay([(70, HIJACK)], state=restored_state(marker))
        assert trace.verbs() == ["stop", "resend-stop"]
        assert trace.actions[0][0] >= 30.0
        assert "call_watch.start_unconfirmed" not in trace.events()

    def test_sent_and_no_call_warns_of_nothing(self) -> None:
        trace = replay([(60, QUIET)], state=restored_state("sent"))
        assert trace.verbs() == ["stop"]
        assert trace.notified() == []

    def test_a_call_returning_in_the_restarted_grace_keeps_the_session(self) -> None:
        trace = replay([(10, HIJACK), (60, ZOOM | HIJACK)], state=restored_state("confirmed"))
        assert trace.verbs() == []

    def test_no_marker_and_no_call_sends_nothing(self) -> None:
        trace = replay([(120, HIJACK)], state=restored_state(None))
        assert trace.verbs() == []
        assert trace.notes == []

    def test_no_marker_and_a_call_runs_the_confirmation(self) -> None:
        trace = replay([(10, ZOOM)], state=restored_state(None))
        assert trace.actions == [(3.0, "start")]

    def test_a_failed_first_read_decides_nothing(self) -> None:
        trace = replay([(5, Read.FAILED)], state=restored_state("sent"))
        assert trace.verbs() == []
        assert trace.state.marker == "sent"


# A reading of each kind the watcher can see, and the gaps polls can come at.
_reads = st.sampled_from([QUIET, ZOOM, CHROME, HIJACK, ZOOM | HIJACK, HIJACK | CHROME, Read.FAILED])
_timelines = st.lists(
    st.tuples(st.floats(0.1, 45.0), _reads, st.booleans()),
    max_size=120,
)


@given(_timelines)
def test_starts_and_stops_pair(timeline: list[tuple[float, frozenset[str] | Read, bool]]) -> None:
    state = State()
    now = 0.0
    start_open = False
    confirmed = False
    for gap, read, running in timeline:
        now += gap
        was = state.session
        step = decide(state, now, read, hijack_running=running, timings=TIMINGS)
        state = step.state
        events = {note.event for note in step.notes}
        if read is Read.FAILED:
            assert step.action is None
            assert state.session == was
        if step.action == "start":
            assert not confirmed, "a start after a confirmed start with no stop between"
            assert not isinstance(was, Starting), "a repeat start is a resend"
            start_open = True
        elif step.action == "resend-start":
            assert isinstance(was, Starting), "a resend of a start not awaiting confirmation"
            assert not confirmed
        elif step.action == "stop":
            assert start_open, "a stop with no start before it"
            start_open = False
            confirmed = False
        elif step.action == "resend-stop":
            assert isinstance(was, Stopping), "a resend of a stop not awaiting confirmation"
        if "call_watch.stop_not_needed" in events:
            start_open = False
            confirmed = False
        if isinstance(state.session, Recording):
            confirmed = True


@given(st.lists(st.tuples(st.floats(0.1, 45.0), st.sampled_from(NEVER_CALLS)), max_size=60))
def test_no_app_off_the_list_ever_acts(timeline: list[tuple[float, str]]) -> None:
    state = State()
    now = 0.0
    for gap, bundle in timeline:
        now += gap
        step = decide(state, now, frozenset({bundle}), timings=TIMINGS)
        state = step.state
        assert step.action is None


@given(st.text())
def test_a_session_name_stays_a_single_valid_string(name: str) -> None:
    forms: tuple[tuple[Verb, str], ...] = (("start", ").start()"), ("stop", ").stop()"))
    for verb, tail in forms:
        text = command_text(name, verb)
        assert text.startswith("app.sessionWithName(")
        assert text.endswith(tail)
        assert "\n" not in text
        assert json.loads(text.removeprefix("app.sessionWithName(").removesuffix(tail)) == name


@pytest.mark.parametrize("name", ['Call "A"', "back\\slash", "a\nb", "é\u2028"])
def test_a_hard_session_name_is_escaped(name: str) -> None:
    text = command_text(name, "start")
    assert text.isascii()
    assert '"' + json.dumps(name)[1:-1] + '"' in text


class FakeObjects:
    def __init__(self, table: Mapping[int, tuple[str, bool] | None]) -> None:
        self.table = table

    def object_ids(self) -> Sequence[int]:
        return list(self.table)

    def _entry(self, obj: int) -> tuple[str, bool]:
        entry = self.table[obj]
        if entry is None:
            raise VanishedProcessError
        return entry

    def holds_input(self, obj: int) -> bool:
        return self._entry(obj)[1]

    def bundle_id(self, obj: int) -> str:
        return self._entry(obj)[0]


def test_the_walk_returns_only_processes_holding_input() -> None:
    objects = FakeObjects({1: ("us.zoom.xos", True), 2: ("com.apple.Music", False), 3: ("", True)})
    assert input_holders(objects) == frozenset({"us.zoom.xos"})


def test_a_process_object_that_vanishes_is_skipped_not_a_failed_read() -> None:
    objects = FakeObjects({1: None, 2: ("us.zoom.xos", True)})
    assert input_holders(objects) == frozenset({"us.zoom.xos"})


def test_a_process_object_that_vanishes_between_its_two_reads_is_skipped() -> None:
    class Halfway(FakeObjects):
        @override
        def bundle_id(self, obj: int) -> str:
            raise VanishedProcessError

    assert input_holders(Halfway({1: ("us.zoom.xos", True)})) == QUIET


def test_a_failing_read_raises_rather_than_returning_an_empty_set() -> None:
    class Broken(FakeObjects):
        @override
        def object_ids(self) -> Sequence[int]:
            raise ExternalServiceError("CoreAudio status 1")

    with pytest.raises(AppError):
        input_holders(Broken({}))


class _EndError(Exception):
    pass


def _inline(job: Callable[[], None]) -> None:
    job()


OPEN_PREFIX = ("/usr/bin/open", "-g", "-b", "com.rogueamoeba.audiohijack")


@dataclass
class FakeMac:
    """A clock, a reader and an argv runner, with Audio Hijack answering the files it is sent."""

    directory: Path
    call: Callable[[float], frozenset[str] | None]
    end: float
    now: float = 1000.0
    began: float = 1000.0
    session_running: bool = False
    app_running: bool = True
    answers: bool = True
    stop_ignored: bool = False
    open_error: Exception | None = None
    open_error_until: float = float("inf")
    check_error: Exception | None = None
    notify_error: Exception | None = None
    plist: Path | None = None
    background: Callable[[Callable[[], None]], None] = _inline
    marker_seen_at_open: list[str | None] = field(default_factory=list[str | None])
    opens: list[tuple[float, str, str]] = field(default_factory=list[tuple[float, str, str]])
    notifications: list[str] = field(default_factory=list[str])
    notify_argv: list[list[str]] = field(default_factory=list[list[str]])
    running_checks: int = 0

    @property
    def marker_path(self) -> Path:
        return marker_path(self.directory, "Call")

    def elapsed(self) -> float:
        return self.now - self.began

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.elapsed() >= self.end:
            raise _EndError

    def reader(self) -> frozenset[str]:
        held = self.call(self.elapsed())
        if held is None:
            raise ExternalServiceError("CoreAudio status 1")
        return held | (HIJACK if self.session_running else QUIET)

    def runner(self, argv: Sequence[str], timeout: float) -> str:
        assert timeout > 0
        program = argv[0]
        if program == "/usr/bin/open":
            return self._open(argv)
        if program == "/usr/bin/osascript":
            if self.notify_error is not None:
                raise self.notify_error
            self.notifications.append(argv[-1])
            self.notify_argv.append(list(argv))
            return ""
        assert program == "/usr/bin/lsappinfo"
        self.running_checks += 1
        if self.check_error is not None:
            raise self.check_error
        return 'ASN:0x0-0x1-"Audio Hijack":\n' if self.app_running else "\n"

    def _open(self, argv: Sequence[str]) -> str:
        assert tuple(argv[:4]) == OPEN_PREFIX
        path = Path(argv[4])
        assert path.parent == self.directory
        self.marker_seen_at_open.append(
            self.marker_path.read_text() if self.marker_path.is_file() else None
        )
        if self.open_error is not None and self.elapsed() < self.open_error_until:
            raise self.open_error
        text = path.read_text()
        self.opens.append((self.elapsed(), path.name, text))
        if self.answers:
            starts = text.strip().endswith(".start()")
            self.session_running = starts or self.stop_ignored
        return ""

    def run(self, session: str = "Call") -> list[dict[str, Any]]:
        with capture_logs() as logs, pytest.raises(_EndError):
            watch(
                self.directory,
                session=session,
                apps=DEFAULT_APPS,
                reader=self.reader,
                runner=self.runner,
                clock=self.clock,
                sleep=self.sleep,
                poll_seconds=1.0,
                timings=TIMINGS,
                sessions_plist=self.plist,
                background=self.background,
            )
        return cast("list[dict[str, Any]]", logs)

    def verbs(self) -> list[str]:
        return [verb for _, verb in self.sent()]

    def sent(self) -> list[tuple[float, str]]:
        return [
            (when, name.removesuffix(".ahcommand").rpartition(".")[2])
            for when, name, _ in self.opens
        ]


def call_between(
    start: float, stop: float, holders: frozenset[str] = ZOOM
) -> Callable[[float], frozenset[str]]:
    return lambda elapsed: holders if start <= elapsed < stop else QUIET


def test_the_loop_runs_a_call_from_start_to_stop(tmp_path: Path) -> None:
    mac = FakeMac(tmp_path, call_between(0.0, 60.0), end=120.0)
    logs = mac.run()
    assert mac.verbs() == ["start", "stop"]
    assert mac.opens[0][0] == 3.0
    assert mac.opens[0][2] == 'app.sessionWithName("Call").start()\n'
    assert mac.opens[1][2] == 'app.sessionWithName("Call").stop()\n'
    assert not mac.marker_path.exists()
    assert mac.notifications == []
    assert mac.running_checks == 0
    assert [log["event"] for log in logs if log["log_level"] == "error"] == []


def test_the_marker_is_written_before_open_runs_and_confirmed_after(tmp_path: Path) -> None:
    mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=20.0)
    mac.run()
    assert mac.marker_seen_at_open == ["sent"]
    assert mac.marker_path.read_text() == "confirmed"


def test_the_marker_is_cleared_only_when_the_stop_is_done(tmp_path: Path) -> None:
    mac = FakeMac(tmp_path, call_between(0.0, 10.0), end=60.0, stop_ignored=True)
    mac.run()
    assert mac.verbs()[:2] == ["start", "stop"]
    assert mac.marker_path.read_text() == "stopping"


def test_a_session_name_with_a_quote_reaches_the_file_as_one_string(tmp_path: Path) -> None:
    mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=10.0)
    mac.run(session='My "big" \\ call')
    text = mac.opens[0][2]
    assert text == 'app.sessionWithName("My \\"big\\" \\\\ call").start()\n'


@pytest.mark.parametrize(
    "error", [ExternalServiceError("exit 1: no"), RuntimeError("surprise"), OSError("gone")]
)
def test_a_hook_that_fails_ends_nothing_and_is_retried(tmp_path: Path, error: Exception) -> None:
    mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=70.0, open_error=error)
    logs = mac.run()
    assert len(mac.marker_seen_at_open) == 3  # at 3 s, 33 s and 63 s
    assert len(mac.notifications) == 1
    assert [log["event"] for log in logs].count("call_watch.hook_failed") == 3
    assert str(error) in next(
        cast("str", log["error"]) for log in logs if log["event"] == "call_watch.hook_failed"
    )


def test_a_hook_that_recovers_is_confirmed(tmp_path: Path) -> None:
    mac = FakeMac(
        tmp_path,
        call_between(0.0, 3600.0),
        end=70.0,
        open_error=OSError("gone"),
        open_error_until=20.0,
    )
    mac.run()
    assert mac.verbs() == ["start"]
    assert mac.marker_path.read_text() == "confirmed"


def test_the_loop_warns_once_and_resends_when_open_drops_the_command(tmp_path: Path) -> None:
    mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=100.0, answers=False)
    logs = mac.run()
    assert [when for when, _, _ in mac.opens] == [3.0, 33.0, 63.0, 93.0]
    assert len(mac.notifications) == 1
    assert [log["log_level"] for log in logs if log["event"] == "call_watch.start_unconfirmed"] == [
        "error"
    ]


def test_a_notification_passes_its_text_as_an_argument(tmp_path: Path) -> None:
    mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=20.0, answers=False)
    mac.run()
    assert mac.notify_argv[0][:7] == [
        "/usr/bin/osascript",
        "-e",
        "on run argv",
        "-e",
        'display notification (item 1 of argv) with title "scribe call-watch"',
        "-e",
        "end run",
    ]
    assert mac.notify_argv[0][7] == mac.notifications[0]
    assert mac.notifications[0] not in " ".join(mac.notify_argv[0][:7])


def test_a_failed_notification_is_logged_and_changes_nothing(tmp_path: Path) -> None:
    mac = FakeMac(
        tmp_path,
        call_between(0.0, 3600.0),
        end=70.0,
        answers=False,
        notify_error=ExternalServiceError("exit 1: denied"),
    )
    logs = mac.run()
    assert [when for when, _, _ in mac.opens] == [3.0, 33.0, 63.0]
    assert [log["event"] for log in logs].count("call_watch.notify_failed") == 1


def test_a_stop_is_not_opened_when_the_app_is_not_running(tmp_path: Path) -> None:
    mac = FakeMac(tmp_path, call_between(0.0, 10.0), end=80.0)
    mac.marker_path.write_text("confirmed")
    mac.app_running = False
    mac.run()
    assert mac.running_checks == 1
    assert mac.verbs() == []
    assert not mac.marker_path.exists()


def test_a_failed_running_check_sends_the_stop_and_is_logged(tmp_path: Path) -> None:
    mac = FakeMac(
        tmp_path, lambda _: QUIET, end=60.0, check_error=ExternalServiceError("exit 1: no")
    )
    mac.marker_path.write_text("confirmed")
    logs = mac.run()
    assert mac.verbs() == ["stop"]
    assert [log["event"] for log in logs].count("call_watch.running_check_failed") == 1


class TestLoopRestart:
    def test_sent_and_a_call_sends_nothing_until_the_resend(self, tmp_path: Path) -> None:
        mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=20.0, answers=False)
        mac.marker_path.write_text("sent")
        mac.run()
        assert mac.opens == []
        assert len(mac.notifications) == 1
        assert mac.marker_path.read_text() == "sent"

    def test_confirmed_and_a_call_sends_nothing(self, tmp_path: Path) -> None:
        mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=100.0)
        mac.marker_path.write_text("confirmed")
        mac.run()
        assert mac.opens == []
        assert mac.marker_path.read_text() == "confirmed"

    def test_a_marker_and_no_call_stops_after_the_grace(self, tmp_path: Path) -> None:
        mac = FakeMac(tmp_path, lambda _: QUIET, end=60.0, session_running=True)
        mac.marker_path.write_text("confirmed")
        mac.run()
        assert mac.verbs() == ["stop"]
        assert mac.opens[0][0] >= 30.0
        assert not mac.marker_path.exists()

    def test_no_marker_and_no_call_sends_nothing_and_writes_nothing(self, tmp_path: Path) -> None:
        mac = FakeMac(tmp_path, lambda _: QUIET, end=100.0, session_running=True)
        mac.run()
        assert mac.opens == []
        assert not mac.marker_path.exists()

    def test_no_marker_and_a_call_runs_the_confirmation(self, tmp_path: Path) -> None:
        mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=10.0)
        mac.run()
        assert [when for when, _, _ in mac.opens] == [3.0]

    def test_an_unreadable_marker_counts_as_sent_and_is_logged(self, tmp_path: Path) -> None:
        mac = FakeMac(tmp_path, lambda _: QUIET, end=60.0, session_running=True)
        mac.marker_path.write_text("garbled")
        logs = mac.run()
        assert mac.verbs() == ["stop"]
        assert [log["event"] for log in logs].count("call_watch.marker_unreadable") == 1


def test_a_marker_that_cannot_be_written_holds_back_no_start(tmp_path: Path) -> None:
    def call(_elapsed: float) -> frozenset[str]:
        marker_path(tmp_path, "Call").mkdir(exist_ok=True)
        return ZOOM

    mac = FakeMac(tmp_path, call, end=40.0)
    logs = mac.run()
    assert mac.sent() == [(3.0, "start")]
    assert [log["event"] for log in logs].count("call_watch.marker_failed") == 1
    assert mac.notifications == []


def test_a_marker_write_that_fails_on_the_start_poll_still_starts(tmp_path: Path) -> None:
    blocker = marker_path(tmp_path, "Call")

    def call(elapsed: float) -> frozenset[str]:
        if elapsed == 3.0:
            blocker.mkdir()
        elif elapsed == 4.0:
            blocker.rmdir()
        return ZOOM

    mac = FakeMac(tmp_path, call, end=10.0)
    logs = mac.run()
    assert mac.sent() == [(3.0, "start")]
    assert [log["event"] for log in logs].count("call_watch.marker_failed") == 1
    assert mac.marker_path.is_file()
    assert mac.marker_path.read_text() == "confirmed"


def deny_marker_checks(
    monkeypatch: pytest.MonkeyPatch, directory: Path, denied: Callable[[], bool]
) -> None:
    """Make the marker's existence check raise while `denied()` holds.

    Injected rather than a mode-000 directory, which root could still read.
    """
    real_exists = Path.exists

    def exists(path: Path, *, follow_symlinks: bool = True) -> bool:
        if denied() and path == marker_path(directory, "Call"):
            raise PermissionError(13, "Permission denied", str(path))
        return real_exists(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "exists", exists)


def test_a_marker_check_that_raises_during_a_recording_ends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    denied = {"now": False}

    def call(elapsed: float) -> frozenset[str]:
        denied["now"] = 8.0 <= elapsed < 15.0
        return ZOOM if elapsed < 20.0 else QUIET

    deny_marker_checks(monkeypatch, tmp_path, lambda: denied["now"])
    mac = FakeMac(tmp_path, call, end=60.0)
    ended: OSError | None = None
    logs: list[dict[str, Any]] = []
    try:
        logs = mac.run()
    except OSError as exc:
        ended = exc
    assert ended is None
    assert mac.verbs() == ["start", "stop"]
    assert [log["event"] for log in logs].count("call_watch.marker_failed") == 1
    assert not mac.marker_path.exists()


def test_each_marker_check_outage_is_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    denied = {"now": False}

    def call(elapsed: float) -> frozenset[str]:
        denied["now"] = 8.0 <= elapsed < 10.0 or 15.0 <= elapsed < 17.0
        return ZOOM

    deny_marker_checks(monkeypatch, tmp_path, lambda: denied["now"])
    mac = FakeMac(tmp_path, call, end=30.0)
    logs = mac.run()
    assert [log["event"] for log in logs].count("call_watch.marker_failed") == 2


def test_a_directory_removed_between_calls_is_recreated_for_the_next(tmp_path: Path) -> None:
    directory = tmp_path / "call-watch"

    def call(elapsed: float) -> frozenset[str]:
        if elapsed == 5.0:
            shutil.rmtree(directory)
        return ZOOM if elapsed >= 10.0 else QUIET

    mac = FakeMac(directory, call, end=30.0)
    mac.run()
    assert mac.verbs() == ["start"]
    assert mac.marker_path.read_text() == "confirmed"


def test_a_directory_removed_during_a_recording_does_not_lose_the_stop(tmp_path: Path) -> None:
    directory = tmp_path / "call-watch"

    def call(elapsed: float) -> frozenset[str]:
        if elapsed == 8.0:
            shutil.rmtree(directory)
        return ZOOM if elapsed < 10.0 else QUIET

    mac = FakeMac(directory, call, end=60.0)
    mac.run()
    assert mac.verbs() == ["start", "stop"]
    assert not mac.marker_path.exists()


@given(st.text(), st.text())
def test_a_marker_filename_is_safe_for_any_session_name(first: str, second: str) -> None:
    path = marker_path(Path("state"), first)
    assert path.parent == Path("state")
    assert path.name.isascii()
    assert len(path.name) < 100
    assert "/" not in path.name
    assert (path == marker_path(Path("state"), second)) == (first == second)


def test_a_name_that_is_no_filename_gets_a_marker(tmp_path: Path) -> None:
    name = "../" * 200 + "a\nb\u2028\udc80"
    mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=10.0)
    logs = mac.run(session=name)
    assert marker_path(tmp_path, name).read_text() == "confirmed"
    assert "call_watch.marker_failed" not in [log["event"] for log in logs]


def test_a_marker_from_another_session_is_never_acted_on(tmp_path: Path) -> None:
    first = FakeMac(tmp_path, call_between(0.0, 3600.0), end=10.0)
    first.run(session="A")
    assert first.verbs() == ["start"]
    other = FakeMac(tmp_path, lambda _: QUIET, end=200.0, session_running=True)
    other.run(session="B")
    assert other.opens == []
    back = FakeMac(tmp_path, lambda _: QUIET, end=60.0, session_running=True)
    back.run(session="A")
    assert back.verbs() == ["stop"]


def test_each_session_keeps_its_own_command_file(tmp_path: Path) -> None:
    first = FakeMac(tmp_path, call_between(0.0, 3600.0), end=40.0, answers=False)
    first.run(session="A")
    second = FakeMac(tmp_path, call_between(0.0, 3600.0), end=40.0, answers=False)
    second.run(session="B")
    assert first.sent() == second.sent() == [(3.0, "start"), (33.0, "start")]
    first_names = {name for _, name, _ in first.opens}
    second_names = {name for _, name, _ in second.opens}
    assert len(first_names) == len(second_names) == 1
    assert first_names.isdisjoint(second_names)


def _killed_after_a_stop_went_out(directory: Path) -> FakeMac:
    # The call ends at 10 s, the grace at 40 s, and the stop goes out on the poll at 41 s.
    mac = FakeMac(directory, call_between(0.0, 10.0), end=42.0)
    mac.run()
    assert mac.verbs() == ["start", "stop"]
    assert mac.marker_seen_at_open == ["sent", "stopping"]
    return mac


def test_a_restart_after_a_sent_stop_starts_the_next_call(tmp_path: Path) -> None:
    _killed_after_a_stop_went_out(tmp_path)
    mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=20.0)
    mac.run()
    assert mac.sent() == [(3.0, "start")]
    assert mac.notifications == []
    assert mac.marker_path.read_text() == "confirmed"


def test_a_restart_after_a_sent_stop_with_no_call_clears_the_marker(tmp_path: Path) -> None:
    _killed_after_a_stop_went_out(tmp_path)
    mac = FakeMac(tmp_path, lambda _: QUIET, end=5.0)
    mac.run()
    assert mac.opens == []
    assert mac.running_checks == 0
    assert not mac.marker_path.exists()


def test_a_restart_after_a_sent_stop_resumes_its_read_back(tmp_path: Path) -> None:
    _killed_after_a_stop_went_out(tmp_path)
    mac = FakeMac(tmp_path, lambda _: QUIET, end=40.0, session_running=True, stop_ignored=True)
    mac.run()
    assert mac.sent() == [(30.0, "stop")]
    assert len(mac.notifications) == 1
    assert mac.running_checks == 0
    assert mac.marker_path.exists()


def test_a_persons_stop_still_stands_across_a_restart(tmp_path: Path) -> None:
    first = FakeMac(tmp_path, call_between(0.0, 3600.0), end=10.0)
    first.run()
    assert first.marker_path.read_text() == "confirmed"
    mac = FakeMac(tmp_path, call_between(0.0, 3600.0), end=100.0)
    mac.run()
    assert mac.opens == []
    assert len(mac.notifications) == 1


def test_a_directory_removed_during_a_recording_gets_its_marker_back(tmp_path: Path) -> None:
    directory = tmp_path / "call-watch"

    def call(elapsed: float) -> frozenset[str]:
        if elapsed == 8.0:
            shutil.rmtree(directory)
        return ZOOM

    mac = FakeMac(directory, call, end=9.0)
    mac.run()
    assert mac.marker_path.is_file()
    assert mac.marker_path.read_text() == "confirmed"
    after = FakeMac(directory, lambda _: QUIET, end=40.0, session_running=True)
    after.run()
    assert after.verbs() == ["stop"]
    assert after.opens[0][0] >= 30.0


def test_a_read_outage_in_the_loop_notifies_once(tmp_path: Path) -> None:
    def call(elapsed: float) -> frozenset[str] | None:
        return None if 20.0 <= elapsed < 100.0 else ZOOM

    mac = FakeMac(tmp_path, call, end=110.0)
    logs = mac.run()
    assert mac.verbs() == ["start"]
    assert len(mac.notifications) == 1
    failing = next(log for log in logs if log["event"] == "call_watch.reads_failing")
    assert failing["log_level"] == "error"
    assert "CoreAudio status 1" in cast("str", failing["error"])
    assert [log["event"] for log in logs].count("call_watch.reads_recovered") == 1


def test_a_steady_call_logs_per_state_change_and_not_per_poll(tmp_path: Path) -> None:
    mac = FakeMac(tmp_path, call_between(0.0, 4000.0), end=4100.0)
    logs = mac.run()
    assert len(logs) <= 6


def test_log_lines_hold_only_ids_names_times_and_error_text(tmp_path: Path) -> None:
    def call(elapsed: float) -> frozenset[str] | None:
        if 20.0 <= elapsed < 60.0:
            return None
        return ZOOM if elapsed < 100.0 else QUIET

    mac = FakeMac(tmp_path, call, end=200.0, app_running=True)
    logs = mac.run()
    assert logs
    allowed = {"event", "log_level", "session", "apps", "error", "action"}
    for log in logs:
        assert set(log) <= allowed


def test_the_directory_is_created_and_an_unusable_one_is_an_app_error(tmp_path: Path) -> None:
    mac = FakeMac(tmp_path / "a" / "b", call_between(0.0, 3600.0), end=10.0)
    mac.run()
    assert mac.directory.is_dir()
    blocked = tmp_path / "file"
    blocked.write_text("")
    with pytest.raises(AppError):
        watch(blocked / "sub", reader=mac.reader, runner=mac.runner, sleep=mac.sleep)


def test_require_macos_refuses_other_platforms() -> None:
    require_macos("darwin")
    with pytest.raises(UnsupportedPlatformError):
        require_macos("linux")


def test_importing_the_module_loads_no_framework() -> None:
    code = (
        "import ctypes\n"
        "def refuse(*a, **k): raise AssertionError('loaded at import')\n"
        "ctypes.CDLL = refuse\n"
        "import scribe.call_watch\n"
    )
    done = subprocess.run(  # noqa: S603  # this interpreter and a constant program
        [sys.executable, "-c", code], capture_output=True, check=False, timeout=60
    )
    assert done.returncode == 0, done.stderr


cli = CliRunner()


def _record_watch(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake(directory: Path, **kwargs: object) -> None:
        calls.append({"directory": directory, **kwargs})

    monkeypatch.setattr("scribe.call_watch.watch", fake)
    monkeypatch.setattr("scribe.cli.sys.platform", "darwin")
    return calls


def test_the_command_exits_two_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scribe.cli.sys.platform", "linux")
    result = cli.invoke(app, ["call-watch"])
    assert result.exit_code == 2
    assert "macOS" in result.output


def test_the_command_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _record_watch(monkeypatch)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    result = cli.invoke(app, ["call-watch"])
    assert result.exit_code == 0, result.output
    assert calls == [
        {
            "directory": tmp_path / "scribe" / "call-watch",
            "session": "Call",
            "apps": DEFAULT_APPS,
            "sessions_plist": Path.home()
            / "Library"
            / "Application Support"
            / "Audio Hijack 4"
            / "Sessions.plist",
        }
    ]


def test_app_replaces_the_default_list(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _record_watch(monkeypatch)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    result = cli.invoke(app, ["call-watch", "--session", "Other", "--app", "a.b", "--app", "c.d"])
    assert result.exit_code == 0, result.output
    assert calls[0]["session"] == "Other"
    assert calls[0]["apps"] == ("a.b", "c.d")


@pytest.mark.parametrize("arguments", [["--app", ""], ["--session", ""], ["--app", "  "]])
def test_an_empty_name_is_refused(monkeypatch: pytest.MonkeyPatch, arguments: list[str]) -> None:
    calls = _record_watch(monkeypatch)
    result = cli.invoke(app, ["call-watch", *arguments])
    assert result.exit_code == 2
    assert calls == []


def test_an_app_error_from_the_watcher_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_directory: Path, **_kwargs: object) -> None:
        raise ExternalServiceError("state directory")

    monkeypatch.setattr("scribe.call_watch.watch", fail)
    monkeypatch.setattr("scribe.cli.sys.platform", "darwin")
    assert cli.invoke(app, ["call-watch"]).exit_code == 2


def test_the_help_lists_only_the_two_options() -> None:
    result = cli.invoke(app, ["call-watch", "--help"])
    assert result.exit_code == 0
    assert "--session" in result.output
    assert "--app" in result.output
    assert "--help" in result.output


SHIPPED_SESSION = Path(__file__).parent.parent / "contrib" / "audio-hijack" / "Call.ah4session"


def _sessions_plist(*sessions: dict[str, Any]) -> bytes:
    return plistlib.dumps(
        {"listMinimumSupportedVersion": 100, "listVersion": 100, "modelItems": list(sessions)}
    )


def _pinned_session() -> dict[str, Any]:
    pinned = cast("dict[str, Any]", plistlib.loads(SHIPPED_SESSION.read_bytes()))
    # As installed: a fixed device, another folder, moved blocks and the Stop script attached.
    for block in pinned["sessionData"]["geBlocks"]:
        block["geBlockPositionX"] = 1.0
        if block["geObjectInfo"] in {"AudioDeviceInputBlock", "AudioDeviceOutputBlock"}:
            block["geNodeProperties"]["deviceArchive"] = {"deviceName": "Poly BT700"}
        if block["geObjectInfo"] == "AudioRecorderBlock":
            block["geNodeProperties"]["folderPathWithTilde"] = "~/Calls"
    pinned["automations"] = {
        "modelItems": [{"enabled": True, "eventType": "sessionDidStop", "scriptUUID": "S"}]
    }
    return pinned


def _set_at(session: dict[str, Any], path: tuple[str | int, ...], value: object) -> None:
    parent: Any = session
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value


def _nested_at(*path: str | int) -> bytes:
    """Return a Sessions.plist whose Call holds an array nested past the recursion limit."""
    session = _pinned_session()
    _set_at(session, path, "NESTED")
    # plistlib cannot write this depth, so the XML is spliced in.
    nested = b"<array>" * 100_000 + b"</array>" * 100_000
    return _sessions_plist(session).replace(b"<string>NESTED</string>", nested)


_FILE_NAME = ("sessionData", "geBlocks", 1, "geNodeProperties", "fileName")


def test_session_drift_names_a_call_session_that_lost_its_shape() -> None:
    drift = getattr(call_watch, "session_drift", None)
    assert callable(drift), "call_watch.session_drift(data, session) is missing"
    pinned = _pinned_session()
    no_output = copy.deepcopy(pinned)
    blocks = no_output["sessionData"]["geBlocks"]
    dropped = next(b for b in blocks if b["geObjectInfo"] == "AudioDeviceOutputBlock")
    blocks.remove(dropped)
    for block in blocks:
        block["geBlockOutputUUIDs"] = [
            uuid for uuid in block["geBlockOutputUUIDs"] if uuid != dropped["geNodeUuid"]
        ]
    other = copy.deepcopy(pinned) | {"sessionName": "Podcast"}

    assert drift(_sessions_plist(other, pinned), "Call") == []
    lost = cast("list[str]", drift(_sessions_plist(no_output), "Call"))
    assert "session 'Call': AudioDeviceOutputBlock 7B50BC44 is missing" in lost
    assert drift(_sessions_plist(other), "Call") == ["session 'Call': no session of that name"]


def test_session_drift_reports_each_kind_of_change() -> None:
    session = _pinned_session()
    blocks = session["sessionData"]["geBlocks"]
    recorder = next(b for b in blocks if b["geObjectInfo"] == "AudioRecorderBlock")
    recorder["geNodeProperties"]["fileName"] = "Renamed"
    system = next(b for b in blocks if b["geObjectInfo"] == "SystemAudioBlock")
    system["geBlockOutputUUIDs"] = []
    blocks.append({**recorder, "geNodeUuid": "ADDED-0000"})
    session["automations"]["modelItems"][0]["enabled"] = False
    lines = call_watch.session_drift(_sessions_plist(session), "Call")
    text = "\n".join(lines)
    assert "AudioRecorderBlock 0DB89735 has fileName 'Renamed', not 'Call %date %time app'" in text
    assert "SystemAudioBlock 74C17565 feeds [], not ['0DB89735-" in text
    assert "AudioRecorderBlock ADDED-00 is not in the shape" in text
    assert "no enabled Stop automation" in text
    assert len(lines) == 4
    assert all(line.startswith("session 'Call': ") for line in lines)


def test_the_packaged_shape_is_the_shipped_session_with_a_stop_automation() -> None:
    shipped = cast("dict[str, Any]", plistlib.loads(SHIPPED_SESSION.read_bytes()))
    packaged = resources.files("scribe").joinpath("data/call_shape.json").read_text()
    assert call_watch.session_shape(shipped) == json.loads(packaged)
    # A session of exactly the shipped shape drifts in nothing but the Stop automation.
    assert call_watch.session_drift(_sessions_plist(shipped), "Call") == [
        "session 'Call': no enabled Stop automation"
    ]


def test_session_drift_refuses_bytes_that_are_no_sessions_plist() -> None:
    with pytest.raises(ValueError, match=r"Sessions\.plist"):
        call_watch.session_drift(b"not a plist", "Call")
    truncated = b"<?xml version='1.0'?><plist version='1.0'><dict><key>modelItems</key>"
    stray_key = b"<?xml version='1.0'?><plist version='1.0'><key>a</key></plist>"
    numbered = _pinned_session()
    numbered["sessionData"]["geBlocks"][0]["geNodeUuid"] = 7
    for data in (
        truncated,
        stray_key,
        plistlib.dumps({"listVersion": 100}),
        _sessions_plist(_pinned_session() | {"automations": []}),
        _sessions_plist(_pinned_session() | {"sessionData": {}}),
        _sessions_plist(numbered),
    ):
        with pytest.raises(ValueError):
            call_watch.session_drift(data, "Call")


_PLIST_VALUES = st.recursive(
    st.booleans() | st.integers(-9, 9) | st.text("ab", max_size=2) | st.binary(max_size=2),
    lambda inner: st.lists(inner, max_size=2) | st.dictionaries(st.text("ab"), inner, max_size=2),
    max_leaves=4,
)
_SESSION_KEYS: tuple[tuple[str | int, ...], ...] = (
    ("automations",),
    ("automations", "modelItems", 0),
    ("sessionData", "geBlocks"),
    ("sessionData", "geBlocks", 0),
    ("sessionData", "geBlocks", 0, "geNodeUuid"),
    ("sessionData", "geBlocks", 0, "geNodeProperties"),
    ("sessionData", "geBlocks", 0, "geBlockOutputUUIDs"),
)


@given(st.sampled_from(_SESSION_KEYS), _PLIST_VALUES, st.floats(0.0, 1.0))
def test_session_drift_raises_nothing_but_value_error(
    path: tuple[str | int, ...], value: object, kept: float
) -> None:
    session = _pinned_session()
    _set_at(session, path, value)
    data = _sessions_plist(session)
    for prefix in (data, data[: int(len(data) * kept)]):
        with contextlib.suppress(ValueError):
            call_watch.session_drift(prefix, "Call")


@pytest.mark.parametrize(
    "path",
    [
        ("sessionName",),
        ("sessionData", "geBlocks", 1, "geObjectInfo"),
        _FILE_NAME,
        ("sessionData", "geBlocks", 1, "geBlockOutputUUIDs", 0),
        ("automations", "modelItems", 0, "eventType"),
        ("automations", "modelItems", 0, "enabled"),
    ],
)
def test_session_drift_raises_only_value_error_on_a_deeply_nested_value(
    path: tuple[str | int, ...],
) -> None:
    with contextlib.suppress(ValueError):
        call_watch.session_drift(_nested_at(*path), "Call")


def _drifted_plist(tmp_path: Path) -> Path:
    session = _pinned_session()
    session["automations"] = {"modelItems": []}
    path = tmp_path / "Sessions.plist"
    path.write_bytes(_sessions_plist(session))
    return path


def test_the_loop_warns_at_start_and_before_each_start_and_notifies_once(tmp_path: Path) -> None:
    mac = FakeMac(
        tmp_path / "state",
        call_between(0.0, 3600.0),
        end=100.0,
        answers=False,
        plist=_drifted_plist(tmp_path),
    )
    logs = mac.run()
    drifts = [log for log in logs if log["event"] == "call_watch.session_drift"]
    assert {log["log_level"] for log in drifts} == {"warning"}
    starts = [
        at
        for at, log in enumerate(logs)
        if log["event"] == "call_watch.sent" and log["action"] in {"start", "resend-start"}
    ]
    assert len(starts) >= 2
    assert all(logs[at - 1]["event"] == "call_watch.session_drift" for at in starts)
    assert len(drifts) == 1 + len(starts)
    shown = [text for text in mac.notifications if "no enabled Stop automation" in text]
    assert len(shown) == 1


@pytest.mark.parametrize(
    "content", [None, b"not a plist", pytest.param(_nested_at(*_FILE_NAME), id="nested")]
)
def test_a_missing_plist_is_one_warning_and_the_loop_runs_on(
    tmp_path: Path, content: bytes | None
) -> None:
    plist = tmp_path / "Sessions.plist"
    if content is not None:
        plist.write_bytes(content)
    mac = FakeMac(
        tmp_path / "state", call_between(0.0, 3600.0), end=100.0, answers=False, plist=plist
    )
    logs = mac.run()
    unreadable = [log for log in logs if log["event"] == "call_watch.session_plist_unreadable"]
    assert len(unreadable) == 1
    assert unreadable[0]["log_level"] == "warning"
    assert mac.opens[0][0] == 3.0
    assert "start" in mac.verbs()
    assert plist.exists() == (content is not None)


def test_the_loop_checks_the_session_at_start_before_any_call(tmp_path: Path) -> None:
    mac = FakeMac(
        tmp_path / "state",
        lambda _elapsed: QUIET,
        end=10.0,
        plist=_drifted_plist(tmp_path),
    )
    logs = mac.run()
    assert mac.opens == []
    drifts = [log for log in logs if log["event"] == "call_watch.session_drift"]
    assert len(drifts) == 1
    assert len([text for text in mac.notifications if "Stop automation" in text]) == 1


def test_session_drift_compares_the_blocks_of_a_session_with_no_automation_section() -> None:
    session = _pinned_session()
    del session["automations"]
    blocks = session["sessionData"]["geBlocks"]
    blocks.remove(next(b for b in blocks if b["geNodeUuid"].startswith("5AF7673B")))
    assert call_watch.session_drift(_sessions_plist(session), "Call") == [
        "session 'Call': AudioRecorderBlock 5AF7673B is missing",
        "session 'Call': no enabled Stop automation",
    ]


def test_session_drift_refuses_a_session_where_two_blocks_share_a_uuid() -> None:
    session = _pinned_session()
    blocks = session["sessionData"]["geBlocks"]
    copied = copy.deepcopy(blocks[1])
    copied["geNodeProperties"]["fileName"] = "Elsewhere"
    blocks.insert(0, copied)
    with pytest.raises(ValueError, match="geNodeUuid"):
        call_watch.session_drift(_sessions_plist(session), "Call")


def test_session_drift_names_a_block_whose_kind_changed() -> None:
    session = _pinned_session()
    blocks = session["sessionData"]["geBlocks"]
    microphone = next(b for b in blocks if b["geObjectInfo"] == "AudioDeviceInputBlock")
    microphone["geObjectInfo"] = "SystemAudioBlock"
    assert call_watch.session_drift(_sessions_plist(session), "Call") == [
        "session 'Call': AudioDeviceInputBlock 788702FB is missing",
        "session 'Call': SystemAudioBlock 788702FB is not in the shape",
    ]


def test_a_drift_whose_notification_failed_is_notified_at_the_next_check(tmp_path: Path) -> None:
    mac = FakeMac(
        tmp_path / "state",
        call_between(0.0, 3600.0),
        end=10.0,
        notify_error=OSError("Notification Center is busy"),
        plist=_drifted_plist(tmp_path),
    )
    call = mac.call

    def recovered(elapsed: float) -> frozenset[str] | None:
        mac.notify_error = None
        return call(elapsed)

    mac.call = recovered
    logs = mac.run()
    assert [log["event"] for log in logs].count("call_watch.notify_failed") == 1
    assert len([text for text in mac.notifications if "Stop automation" in text]) == 1


def test_a_hung_drift_notifier_delays_no_start(tmp_path: Path) -> None:
    mac = FakeMac(
        tmp_path / "state", call_between(0.0, 8.0), end=60.0, plist=_drifted_plist(tmp_path)
    )
    hung = threading.Event()

    def runner(argv: Sequence[str], timeout: float) -> str:
        if argv[0] != "/usr/bin/osascript":
            return mac.runner(argv, timeout)
        if threading.current_thread() is threading.main_thread():
            # Waited for by the loop, a hung notifier holds it for its whole timeout.
            mac.now += timeout
            raise ExternalServiceError("osascript timed out")
        # Off the loop it stays hung, so it logs nothing into a later test.
        hung.set()
        threading.Event().wait()
        return ""

    with capture_logs(), pytest.raises(_EndError):
        watch(
            mac.directory,
            reader=mac.reader,
            runner=runner,
            clock=mac.clock,
            sleep=mac.sleep,
            poll_seconds=1.0,
            sessions_plist=mac.plist,
        )
    assert mac.verbs() == ["start", "stop"]
    assert mac.opens[0][0] == 3.0
    assert hung.wait(10.0)


def test_session_drift_refuses_a_null_automation_section() -> None:
    # Only the binary format can hold a null.
    data = plistlib.dumps(
        {"modelItems": [_pinned_session() | {"automations": None}]}, fmt=plistlib.FMT_BINARY
    )
    with pytest.raises(ValueError, match=r"Sessions\.plist"):
        call_watch.session_drift(data, "Call")


def test_a_drift_line_two_blocks_share_is_notified_once(tmp_path: Path) -> None:
    session = _pinned_session()
    blocks = session["sessionData"]["geBlocks"]
    recorder = next(b for b in blocks if b["geObjectInfo"] == "AudioRecorderBlock")
    # Two extra recorders whose UUIDs differ only past the eight characters a line shows.
    blocks.extend({**recorder, "geNodeUuid": f"12345678-{n}"} for n in (1, 2))
    plist = tmp_path / "Sessions.plist"
    plist.write_bytes(_sessions_plist(session))
    mac = FakeMac(tmp_path / "state", lambda _elapsed: QUIET, end=10.0, plist=plist)
    logs = mac.run()
    line = "session 'Call': AudioRecorderBlock 12345678 is not in the shape"
    assert [log["drift"] for log in logs if log.get("drift") == line] == [line, line]
    assert mac.notifications.count(line) == 1
