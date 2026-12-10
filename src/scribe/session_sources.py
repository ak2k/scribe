"""Session terms for `scribe serve`: hook files polled off the request path, merged per dictation.

Each source (the local hook file, or one host's, read over ssh) is refreshed in
the background and keeps its last good blocks; a dictation only merges what is
already in memory, so no request waits on ssh or a slow disk.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import threading
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import anyio
import anyio.to_thread
import structlog

from scribe.errors import AppError, ExternalServiceError, InputValidationError
from scribe.session_terms import MAX_FETCH_BYTES, REACH, parse_blocks
from scribe.vocab import Vocab
from scribe.xai_stt import MAX_KEYTERMS, check_keyterms

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from structlog.stdlib import BoundLogger

    from scribe.focus import Focus, FocusSource, HerdrReason, Verdict
    from scribe.session_terms import SessionBlock

    Runner = Callable[[Sequence[str], float], str]
    Clock = Callable[[], datetime]

LOCAL_POLL_SECONDS = 1.0
REMOTE_POLL_SECONDS = 3.0
FETCH_TIMEOUT_SECONDS = 4.0
# Relative to the remote home: the hosts set no XDG_STATE_HOME.
REMOTE_FILE = ".local/state/scribe/terms/current.txt"
# Holds a space, so no valid host can share its name.
LOCAL_NAME = "local file"
_STDERR_CHARS = 200
# Process group ids of the programs `run_program` has running, for a shutdown to kill.
_live_groups: set[int] = set()
_live_lock = threading.Lock()


def _logger() -> BoundLogger:
    return structlog.get_logger(__name__)  # pyright: ignore[reportAny]  # structlog.get_logger is Any


def _utcnow() -> datetime:
    return datetime.now(UTC)


def run_program(argv: Sequence[str], timeout: float) -> str:
    """Run `argv` and return its standard output.

    Raises:
        ExternalServiceError: the program is missing, exits non-zero, outlives
            `timeout` (its process group is killed), or prints something other
            than UTF-8.

    """
    try:
        # A new session puts the program and its descendants in one process group.
        with subprocess.Popen(  # noqa: S603  # argv is ssh to a checked host or a fixed macOS program
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as process:
            with _live_lock:
                _live_groups.add(process.pid)
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                # The group, not only ssh: a ProxyCommand helper would outlive it.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                raise ExternalServiceError(f"no answer within {timeout:g} s") from exc
            finally:
                with _live_lock:
                    _live_groups.discard(process.pid)
    except OSError as exc:
        raise ExternalServiceError(f"cannot run {argv[0]}: {exc.strerror}") from exc
    if process.returncode != 0:
        lines = stderr.decode(errors="replace").strip().splitlines()
        detail = lines[-1][:_STDERR_CHARS] if lines else "no error output"
        raise ExternalServiceError(f"exit {process.returncode}: {detail}")
    try:
        return stdout.decode()
    except UnicodeDecodeError as exc:
        raise ExternalServiceError("the output is not UTF-8") from exc


def kill_live_programs() -> None:
    """SIGKILL the process group of every program `run_program` still has running."""
    with _live_lock:
        groups = list(_live_groups)
    for group in groups:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)


def check_host(host: str) -> None:
    """Refuse a host value ssh could read as an option or as more than one argument.

    Raises:
        InputValidationError: it is empty, starts with "-", or holds whitespace
            or a control character.

    """
    if (
        not host
        or host.startswith("-")
        or any(char.isspace() or unicodedata.category(char).startswith("C") for char in host)
    ):
        raise InputValidationError(f"--session-terms-host {host!r} is not a host name")


@dataclass(frozen=True)
class _Good:
    blocks: tuple[SessionBlock, ...]
    at: datetime


def _live(good: _Good | None, now: datetime) -> tuple[SessionBlock, ...]:
    return () if good is None else tuple(block for block in good.blocks if block.expires > now)


def _recent(good: _Good | None, now: datetime) -> tuple[SessionBlock, ...]:
    return () if good is None else tuple(b for b in good.blocks if b.ranked >= now - REACH)


class Source:
    """One hook file, with the blocks of its last good read."""

    def __init__(self, name: str, fetch: Callable[[], str | None], *, interval: float) -> None:
        """Hold a source that `fetch` reads; None from it means unchanged since the last read."""
        self.name = name
        self.interval = interval
        self._fetch = fetch
        self._good: _Good | None = None
        self._failure: str | None = None

    def refresh(self, clock: Clock) -> None:
        """Read the source; a failure keeps the last good blocks and logs once per new cause."""
        try:
            text = self._fetch()
            if text is None:
                # Unchanged since the last read, which stands, good or bad.
                if self._failure is None and self._good is not None:
                    self._good = _Good(self._good.blocks, clock())
                return
            blocks = tuple(parse_blocks(text))
        except AppError as exc:
            self._failed(" ".join(str(exc).split()))
            return
        except Exception as exc:  # noqa: BLE001  # a poll never stops the server; the type is the cause
            self._failed(type(exc).__name__)
            return
        if self._failure is not None:
            _logger().info("serve.session_terms_restored", source=self.name)
            self._failure = None
        self._good = _Good(blocks, clock())

    def _failed(self, cause: str) -> None:
        if cause != self._failure:
            _logger().warning("serve.session_terms_failed", source=self.name, error=cause)
        self._failure = cause

    def live(self, now: datetime) -> tuple[SessionBlock, ...]:
        """The blocks of the last good read that have not expired by `now`."""
        return _live(self._good, now)

    def live_and_recent(
        self, now: datetime
    ) -> tuple[tuple[SessionBlock, ...], tuple[SessionBlock, ...]]:
        """`live`, and the blocks ranked within `REACH` of `now`, expired or not.

        Both come from one read, though the poller may swap in a newer one meanwhile.
        """
        good = self._good
        return _live(good, now), _recent(good, now)

    def health(self, now: datetime) -> dict[str, object]:
        """Counts and the last good read's age; no term or session id."""
        # One read: the poller may swap in a newer read meanwhile.
        good = self._good
        live = _live(good, now)
        return {
            "source": self.name,
            "blocks": len(live),
            "terms": sum(len(block.terms) for block in live),
            "age_seconds": None if good is None else round((now - good.at).total_seconds()),
        }


class _LocalFile:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._signature: tuple[int, int] | None = None

    def __call__(self) -> str | None:
        try:
            info = self.path.stat()
            signature = (info.st_mtime_ns, info.st_size)
            if signature == self._signature:
                return None
            text = self.path.read_text(encoding="utf-8")
        # Forgotten, so a file put back unchanged is read and its recovery seen.
        except OSError as exc:
            self._signature = None
            raise ExternalServiceError(f"cannot read {self.path}: {exc.strerror}") from exc
        # A non-UTF-8 file raises UnicodeDecodeError, not OSError.
        except ValueError as exc:
            self._signature = None
            raise ExternalServiceError(f"cannot read {self.path}: {exc}") from exc
        self._signature = signature
        return text


def local_source(path: Path, *, interval: float = LOCAL_POLL_SECONDS) -> Source:
    """The hook file on this machine, read again whenever its time or size changes."""
    return Source(LOCAL_NAME, _LocalFile(path), interval=interval)


def remote_source(host: str, *, runner: Runner, interval: float = REMOTE_POLL_SECONDS) -> Source:
    """The hook file on `host`, fetched with `runner` over ssh."""
    argv = ["ssh", "-o", "ConnectTimeout=2", "-o", "BatchMode=yes", host, "cat", REMOTE_FILE]

    def fetch() -> str:
        text = runner(argv, FETCH_TIMEOUT_SECONDS)
        if len(text.encode()) > MAX_FETCH_BYTES:
            raise ExternalServiceError(f"more than {MAX_FETCH_BYTES} bytes of output")
        return text

    return Source(host, fetch, interval=interval)


@dataclass(frozen=True)
class Merged:
    """The keyterms of one dictation, and how many and which each source gave.

    `names` lists each source's terms in the order they are sent, less any that
    holds, ignoring case and between non-word characters, the id, cwd or title of
    a merged or `known` session.
    """

    terms: tuple[str, ...]
    counts: dict[str, int]
    focused: int = 0
    names: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class FocusUse:
    """What focus did for one dictation: its verdict, the terms it put first, and who named it.

    `herdr` is what became of the herdr ask and `herdr_ms` how long it took.
    """

    verdict: Verdict
    terms: int
    source: FocusSource
    herdr: HerdrReason = "off"
    # A timing never makes two uses differ.
    herdr_ms: float | None = field(default=None, compare=False)


def _keyterm(term: str) -> bool:
    try:
        check_keyterms([term])
    except InputValidationError:
        return False
    return True


def _holds(term: str, values: set[str]) -> bool:
    folded = term.casefold()
    return any(re.search(rf"(?<!\w){re.escape(value)}(?!\w)", folded) for value in values)


def merge(
    static: Sequence[str],
    sources: Sequence[tuple[str, Sequence[SessionBlock]]],
    focused: tuple[str, SessionBlock] | None = None,
    known: Sequence[SessionBlock] = (),
) -> Merged:
    """Static terms whole, then the focused block's, then terms the blocks take by turns.

    `static` is a parsed terms file, so at most `MAX_KEYTERMS`, and each source's
    blocks are its live ones; `focused`, a source's name and the block of the
    session being dictated into, may have expired. The turns' terms are listed
    newest rank first. Repeats and terms xAI would refuse are skipped; the list
    ends at `MAX_KEYTERMS`. `known` are the other blocks of the same read.
    """
    taken = dict.fromkeys(static)
    owners: dict[str, str] = {}
    counts = dict.fromkeys((name for name, _ in sources), 0)
    lead = 0
    if focused is not None:
        owner, mine = focused
        for term in mine.terms:
            if len(taken) >= MAX_KEYTERMS:
                break
            if term not in taken and _keyterm(term):
                taken[term] = None
                owners[term] = owner
                lead += 1
        counts[owner] = counts.get(owner, 0) + lead
    first = list(taken)
    live = sorted(
        ((name, block) for name, blocks in sources for block in blocks),
        key=lambda pair: pair[1].ranked,
        reverse=True,
    )
    # A turn per block, so one busy session cannot crowd out another.
    queues = [(name, iter(block.terms)) for name, block in live]
    while queues and len(taken) < MAX_KEYTERMS:
        for entry in list(queues):
            name, terms = entry
            term = next((t for t in terms if t not in taken and _keyterm(t)), None)
            if term is None:
                queues.remove(entry)
            elif len(taken) < MAX_KEYTERMS:
                taken[term] = None
                owners[term] = name
                counts[name] += 1
    # Turns choose the terms; they are listed newest block first because snapping
    # takes the first of two spellings sharing letters, and the newer one is meant;
    # the focused block's terms are listed before all of them, so its spelling wins.
    chosen = taken.keys() - static
    listed = dict.fromkeys(first)
    for _, block in live:
        listed.update((term, None) for term in block.terms if term in chosen)
    # A kept record must hold no session's id, cwd or tab title, not even inside a term.
    blocks = [*(b for _, b in live), *([focused[1]] if focused is not None else []), *known]
    hidden = {v.casefold() for b in blocks for v in (b.session_id, b.cwd, *b.titles) if v}
    names: dict[str, list[str]] = {name: [] for name in counts}
    for term in listed:
        if term in owners and not _holds(term, hidden):
            names[owners[term]].append(term)
    return Merged(tuple(listed), counts, lead, names)


class SessionTerms:
    """Every source of session terms, polled in the background and merged per dictation."""

    def __init__(
        self, sources: Sequence[Source], *, clock: Clock = _utcnow, focus: Focus | None = None
    ) -> None:
        """Hold `sources`; `clock` decides what has expired; `focus` picks a local block to lead."""
        self.sources = tuple(sources)
        self.focus = focus
        self._clock = clock
        self._local = next((source for source in self.sources if source.name == LOCAL_NAME), None)

    async def vocab(self, static: Vocab) -> tuple[Vocab, dict[str, int], FocusUse]:
        """The static vocabulary with the session terms merged in, per-source counts, and focus."""
        vocab, merged, use = await self.merged_vocab(static)
        return vocab, merged.counts, use

    async def merged_vocab(self, static: Vocab) -> tuple[Vocab, Merged, FocusUse]:
        """`vocab`, with the whole merge: the counts and the names each source gave."""
        now = self._clock()
        # One read per source: the focused block and the turns must come from the same file.
        reads = [(source, source.live_and_recent(now)) for source in self.sources]
        picked = None
        focused = None
        if self.focus is not None:
            # A remote tab shows the herdr title and this Mac's cwd, so only local blocks qualify.
            recent = next((r for source, (_, r) in reads if source is self._local), ())
            picked = await self.focus.pick(recent)
            focused = None if picked.block is None else (LOCAL_NAME, picked.block)
        live = [(source.name, blocks) for source, (blocks, _) in reads]
        # An expired block still names a session whose title a live block's term can repeat.
        known = [block for _, (_, recent) in reads for block in recent]
        merged = merge(static.terms, live, focused, known)
        use = (
            FocusUse("off", merged.focused, "off")
            if picked is None
            else FocusUse(
                picked.verdict, merged.focused, picked.source, picked.herdr, picked.herdr_ms
            )
        )
        return Vocab(terms=merged.terms, aliases=static.aliases), merged, use

    async def poll(self) -> None:
        """Refresh each source on its interval until cancelled."""
        if not self.sources:
            return
        # Off AnyIO's default limiter, which dictations share, so hung fetches can
        # never stall one; a thread per source so a hung host delays no other source.
        limiter = anyio.CapacityLimiter(len(self.sources))
        try:
            async with anyio.create_task_group() as group:
                for source in self.sources:
                    group.start_soon(self._poll, source, limiter)
        finally:
            # The abandoned fetch threads outlive this scope; their programs must not.
            kill_live_programs()

    async def _poll(self, source: Source, limiter: anyio.CapacityLimiter) -> None:
        failure: str | None = None
        while True:
            try:
                # Abandoned on shutdown, once poll's finally has killed any program it runs.
                await anyio.to_thread.run_sync(
                    source.refresh, self._clock, abandon_on_cancel=True, limiter=limiter
                )
            # Escaping here would end the lifespan, its other pollers and the xAI client;
            # the type alone is logged, as the text can quote a title or a path.
            except Exception as exc:  # noqa: BLE001  # no poll may fail a dictation
                cause = type(exc).__name__
                if cause != failure:
                    _logger().warning("serve.poller_failed", poller=source.name, error=cause)
                failure = cause
            else:
                if failure is not None:
                    _logger().info("serve.poller_restored", poller=source.name)
                failure = None
            await anyio.sleep(source.interval)

    def health(self) -> list[dict[str, object]]:
        """Per source: live blocks and terms, and the age of its last good read."""
        now = self._clock()
        return [source.health(now) for source in self.sources]

    def focus_health(self) -> dict[str, object] | None:
        """The last focus query's outcome, or None when focus is off."""
        return None if self.focus is None else self.focus.health()
