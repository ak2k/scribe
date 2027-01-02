"""Command line entry point: one subcommand per stage."""

from __future__ import annotations

import atexit
import dataclasses
import errno
import fcntl
import hashlib
import inspect
import io
import json
import math
import os
import re
import secrets
import select
import shutil
import stat
import sys
import tempfile
import time
import unicodedata
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout, suppress
from contextvars import ContextVar
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, NoReturn, assert_never, cast

import typer
from pydantic import ValidationError
from typer.models import ParameterInfo

from scribe import attribution, ensemble, gemini_stt, session_terms, third_ear
from scribe.attendees import looks_like_label, name_speakers, parse_attendees
from scribe.claude_cli import DEFAULT_MAX_BUDGET_USD, ClaudeCliBackend
from scribe.cleanup import (
    CLEANUP_PROMPT_VERSION,
    DEFAULT_CHUNK_WORDS,
    DEFAULT_CLEANUP_MODEL,
    CleanupRequest,
    clean,
    final_speakers,
    parse_pairs,
    provenance_header,
    read_pairs_file,
    read_regular_bytes,
    strip_speaker_labels,
    verify_numbers,
)
from scribe.coverage import describe, fill_holes, moved, possible_drop
from scribe.curated import fill_ranges, read_front, render_curated
from scribe.diarizer import DIMENSION, MODEL, PACKAGE, REVISION, VERSION, PyannoteDiarizer
from scribe.disputes import (
    clips_directory,
    cut_clips,
    find_disputes,
    pick_record,
    render_disputes,
    summarize,
)
from scribe.ear import LocalEars
from scribe.errors import (
    AppError,
    EarError,
    ExternalServiceError,
    InputValidationError,
    PublishBusyError,
)
from scribe.fidelity import check_fidelity
from scribe.gaps import check_gaps, clock, format_gap
from scribe.log import configure
from scribe.outputs import OutputPlan, plan_outputs, prove_writable, sibling
from scribe.parakeet import parakeet_backend
from scribe.pick import (
    DEFAULT_PICK_MODEL,
    GUARDED_DROP,
    PICK_PROMPT_VERSION,
    RESTORED_ADD,
    PickedBy,
    assemble,
    find_spots,
    pick_readings,
    recorded_diarized,
    replay_readings,
)
from scribe.platform_io import materialize_dataless_files
from scribe.recheck import SPAN_DEADLINE_S
from scribe.recheck import recheck as recheck_spans
from scribe.schema import Engine, Source, Transcript, from_xai_response
from scribe.speakers import (
    DEFAULT_SPEAKER_MODEL,
    NAMES_PROMPT_VERSION,
    SPEAKER_PROMPT_VERSION,
    needs_relabeling,
    relabel,
)
from scribe.tracks import (
    APP_FILL,
    BLEED_RULE,
    DEFAULT_ME,
    MAX_SKEW_S,
    MIC,
    MIC_FILL,
    TrackFile,
    count_runs,
    merge_tracks,
)
from scribe.turns import (
    DEFAULT_MIN_TURN_SECONDS,
    DEFAULT_MIN_TURN_WORDS,
    DEFAULT_SNAP_WORDS,
    rank_labels,
    turns_from_speakers,
    word_speakers,
)
from scribe.vocab import TermsFile
from scribe.voices import (
    Calibration,
    CalibrationInputs,
    CalibrationKinds,
    HeldVoice,
    NamedFile,
    VoiceEntry,
    VoicesAudio,
    VoicesFile,
    VoicesMic,
    VoicesNamed,
    VoiceSource,
    align,
    calibration_in_use,
    calibration_name,
    certain_impostor_pairs,
    companion,
    configured,
    count_self,
    counted_self,
    cross_host_scores,
    current_entries,
    decide,
    display_names,
    entry_file_name,
    fits,
    fold,
    forget_cut,
    genuine_scores,
    is_conflict_copy,
    is_current,
    is_entry_name,
    is_folder,
    is_named,
    is_sized,
    is_sized_file,
    is_temporary,
    is_turns_name,
    library_dir,
    library_files,
    margin,
    model_key,
    naming_folder,
    now,
    person_name,
    prototypes,
    proxy_cut,
    proxy_impostor_pairs,
    read_entries,
    render,
    rendered_labels,
    require_finite,
    same_turns,
    self_prototype,
    speaker_number,
    speaker_record,
    stats,
    this_host,
    threshold,
    turns_fingerprint,
    unit_mean,
    voices_path,
    write_entry,
    write_once,
)
from scribe.vote import first_decrease, vote_transcripts
from scribe.writers import MERGE_STAMP_LINE, merge_stamp, to_markdown, to_srt, to_vtt
from scribe.xai_stt import (
    DEFAULT_MODEL,
    DEFAULT_VAD_THRESHOLD,
    INVISIBLE_KEYTERM_CHARS,
    MAX_KEYTERM_CHARS,
    MAX_UPLOAD_BYTES,
    XaiStt,
    check_input,
    check_keyterms,
    check_vad_threshold,
    resolve_api_key,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Mapping, Sequence

    from scribe.attendees import SpeakerNames
    from scribe.attribution import Naming
    from scribe.cleanup import CleanResult, MalformedCause, NumberDiff
    from scribe.coverage import Fill
    from scribe.diarizer import Diarization
    from scribe.fidelity import Fidelity
    from scribe.pick import Picking, Side
    from scribe.schema import Word
    from scribe.speakers import Relabeling
    from scribe.tracks import Merged
    from scribe.voices import VoicesSpeaker

# Enough of a stderr line to act on without pasting a whole transcript into it.
_MISSING_SHOWN = 10
_MOVES_SHOWN = 3
# How a chunk whose reply was set aside is named on stderr, by the rule it broke.
_MALFORMED: dict[MalformedCause, str] = {
    "max_tokens": "stopped at the output limit",
    "outside_text": "came back with text outside its turn tags",
    "foreign_id": "came back with an id it was not sent",
    "repeated_id": "came back with one of its turns more than once",
    "missing_id": "came back without one of its turns",
    "out_of_order": "came back with its turns out of order",
    "wordless": "came back with no words",
    "short": "came back with far fewer words than it was sent",
}

# DIVERGE: plain click help, not rich's panels: rich's options table cuts long option
# names at a narrow terminal, where click's formatter wraps the help text instead.
app = typer.Typer(
    help="Turn recorded speech into a diarized, cleaned transcript.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
)
main = app


@app.callback()
def before_every_command() -> None:
    """Set what the whole process needs before any command runs."""
    materialize_dataless_files()


terms_app = typer.Typer(
    help="Keep the vocabulary of Claude Code sessions for dictation.",
    no_args_is_help=True,
    rich_markup_mode=None,
)
app.add_typer(terms_app, name="terms")
# No no_args_is_help: click would exit 2 on a bare group before the callback runs.
voices_app = typer.Typer(
    help="The voice library's commands; off unless SCRIBE_VOICES_DIR names its folder.",
    invoke_without_command=True,
    rich_markup_mode=None,
)
app.add_typer(voices_app, name="voices")


class Format(StrEnum):
    """An artifact `scribe turns` can write."""

    json = "json"
    md = "md"
    srt = "srt"
    vtt = "vtt"


_SUFFIXES = {Format.json: ".turns.json", Format.md: ".md", Format.srt: ".srt", Format.vtt: ".vtt"}
# What turns writes when no --format is given, as call-finish runs it.
_DEFAULT_FORMATS = (Format.json, Format.md)
_SPEAKERS_SIDECAR = "speakers sidecar"
# Distinct from 2 (nothing was run) and 3 (cleanup drift): the artifacts exist,
# but no model call behind them succeeded.
_EXIT_NO_CHUNK = 4
# Distinct from 2 (bad input): the inputs were fine, but xAI heard none of the
# spans, so nothing is written and a later run can try again.
_EXIT_NO_VOTE = 5
# Distinct from 2: another publish held the lock, so this run did nothing and
# its caller must not touch the recordings either.
_EXIT_BUSY = 3


def _one_line(message: object) -> str:
    # A pydantic report is multi-line; joined, it is the one line a CLI owes its
    # caller instead of a traceback. Only the lines are joined: a run of spaces
    # inside one (a path's) is kept as it is.
    return " ".join(line for line in (part.strip() for part in str(message).splitlines()) if line)


def _fail(exc: AppError) -> NoReturn:
    typer.echo(f"scribe: {_one_line(exc)}", err=True)
    raise typer.Exit(2)


def _sha256(path: Path) -> str:
    """Hash a file's bytes so a transcript records which audio produced it."""
    try:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError as exc:
        raise InputValidationError(f"cannot read audio file {path}: {exc}") from exc


def _keyterms(items: list[str], path: Path | None) -> list[str]:
    """Merge a one-term-per-line file with repeated flags, dropping repeats."""
    terms: list[str] = []
    if path is not None:
        try:
            # utf-8-sig: a byte order mark some editors write is not part of a term.
            raw = read_regular_bytes(path, "--keyterm-file").decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InputValidationError(f"cannot read --keyterm-file {path}: {exc}") from exc
        # Split on "\n" only: splitlines() also breaks on U+000B, U+000C, U+001C-U+001E,
        # U+0085, U+2028 and U+2029, which would turn one bad line into two terms. A "\r"
        # before the newline (a CRLF file) is stripped with the rest of the line's whitespace.
        for number, text in enumerate(raw.split("\n"), start=1):
            line = text.strip()
            if not line or line.startswith("#"):
                continue
            # The error names the line, not its text: a pasted transcript
            # sentence must not reach a log.
            if any(unicodedata.category(char) == "Cc" for char in line):
                rule = "holds a control character"
            # Not Cc, but check_keyterms would refuse these by quoting the line.
            elif any(unicodedata.category(char) in {"Zl", "Zp"} for char in line):
                rule = "holds a line or paragraph separator"
            elif any(char in INVISIBLE_KEYTERM_CHARS for char in line):
                rule = "holds an invisible zero-width character"
            elif len(line) > MAX_KEYTERM_CHARS:
                rule = f"is {len(line)} characters; xAI accepts at most {MAX_KEYTERM_CHARS}"
            else:
                terms.append(line)
                continue
            raise InputValidationError(f"--keyterm-file {path}:{number}: {rule}")
    # A repeat would spend one of the request's term slots on nothing.
    merged = list(dict.fromkeys([*terms, *(item.strip() for item in items)]))
    check_keyterms(merged)
    return merged


def _xai_transcript(
    client: XaiStt,
    audio: Path,
    source: Source,
    *,
    model: str,
    language: str,
    format_text: bool,
    diarize: bool,
    keyterms: list[str],
    vad_threshold: float,
) -> Transcript:
    payload = client.transcribe(
        audio,
        model=model,
        language=language or None,
        format_text=format_text,
        diarize=diarize,
        keyterms=keyterms,
        vad_threshold=vad_threshold,
    )
    params: dict[str, float | int | bool | str] = {
        "language": language,
        # The effective value, not the flag: the request omits
        # `format` when no language accompanies it.
        "format": format_text and bool(language),
        "diarize": diarize,
        "vad_threshold": vad_threshold,
    }
    if keyterms:
        params["keyterms"] = json.dumps(keyterms)
    return from_xai_response(
        payload, source=source, engine=Engine(name="xai-stt", model=model, params=params)
    )


def _progress(line: str) -> None:
    typer.echo(line, err=True)


@app.command()
def transcribe(
    audio_path: Path = typer.Argument(..., metavar="AUDIO", help="Audio file to transcribe."),
    out: Path | None = typer.Option(
        None, "--out", help="Where to write the transcript. Default: AUDIO's stem beside the input."
    ),
    language: str = typer.Option(
        "en",
        "--language",
        help="Language code that enables number and currency formatting; empty sends none.",
    ),
    format_text: bool = typer.Option(
        True, "--format/--no-format", help="Write numbers and currency as digits, not words."
    ),
    diarize: bool = typer.Option(
        True, "--diarize/--no-diarize", help="Ask the engine for a speaker id per word."
    ),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="Transcription model to send."),
    keyterm: list[str] = typer.Option(
        [],
        "--keyterm",
        help="A name or term to bias recognition toward. Repeat for more.",
    ),
    keyterm_file: Path | None = typer.Option(
        None, "--keyterm-file", help="File of terms, one per line; # comments and blanks skipped."
    ),
    vad_threshold: float = typer.Option(
        DEFAULT_VAD_THRESHOLD,
        "--vad-threshold",
        help="Speech probability, 0 to 1, below which xAI skips audio as silence; 0 is off.",
    ),
    vote_engines: bool = typer.Option(
        False, "--vote", help="Also run Parakeet and Gemini, and vote the three into --out."
    ),
    max_usd: float | None = typer.Option(
        None,
        "--max-usd",
        help="With --vote, the most Gemini may spend, in USD. "
        f"Default: {gemini_stt.DEFAULT_MAX_USD}",
    ),
    cross_check: bool = typer.Option(
        True,
        "--cross-check/--no-cross-check",
        help="Fill holes in the words from a local Parakeet transcript of the same audio.",
    ),
    pick: bool = typer.Option(
        True,
        "--pick/--no-pick",
        help="Where the filled words and Parakeet's disagree, have a model pick which was said.",
    ),
    pick_model: str = typer.Option(
        DEFAULT_PICK_MODEL, "--pick-model", help="Model the pick is asked for."
    ),
    pick_context: str | None = typer.Option(
        None,
        "--pick-context",
        help="Background on the recording for the pick. Never added to the transcript.",
    ),
) -> None:
    """Transcribe an audio file with xAI speech-to-text.

    Needs XAI_API_KEY in the environment. Render the result with `scribe turns`.
    xAI costs about $0.10 per audio hour.

    --keyterm and --keyterm-file together may give at most 100 distinct terms
    of at most 50 characters each, the limits the API documents. The terms sent
    are recorded in the transcript's engine params.

    As keyterms, list distinctive names and terms: a short, common-sounding
    name can be forced in where a similar word was said.

    With --vote, Parakeet TDT v3 transcribes the audio locally, then xAI, then
    Gemini, its words timed by Parakeet's, and a word of xAI's changes, or one is
    added, only where the other two agree. --out holds the voted transcript;
    each engine's own is written beside it as soon as that engine finishes, as
    BASE.parakeet.json, BASE.xai.json and BASE.gemini.json, where BASE is --out
    less .transcript.json or .json. A failed engine exits 2 and keeps those
    already written. --vote needs what `scribe parakeet` needs (uvx on Apple
    silicon, parakeet-cli and its model elsewhere), ffmpeg and ffprobe on PATH,
    and GEMINI_API_KEY besides XAI_API_KEY; the audio goes to xAI and to Google.
    It costs xAI about $0.10 and Gemini about $0.55 per audio hour, Gemini's part
    capped by --max-usd. A first Parakeet run on Apple silicon downloads a
    ~1.2 GB model.

    Unless --no-cross-check is given, Parakeet TDT v3 then transcribes the
    audio locally: on Apple silicon with parakeet-mlx, about 45 s per audio
    hour (a first run downloads a ~1.2 GB model); elsewhere with parakeet-cli,
    6 to 28 min per audio hour on 8 CPU threads, as `scribe parakeet`
    describes. Its transcript goes beside --out as BASE.parakeet.json.
    Where 3 or more of xAI's words in a row are each more
    than 2 s from where Parakeet heard them, they first move to Parakeet's
    times, and each run moved is printed. Where xAI's words then have a hole
    of 2 s or more in which Parakeet heard at least 3 words xAI has nowhere
    near, those words are inserted, with no speaker (`scribe turns` shows them
    as "Speaker ?"), and each filled span is printed. With --vote the voted words are filled from
    the Parakeet run the vote made. Where Parakeet cannot run, the holes are
    checked by loudness as `scribe gaps` does. Nothing in the cross-check
    changes the exit code or the path printed: a failure is one stderr line,
    and --out keeps xAI's words.

    Unless --no-pick is given, a model then picks, at each spot where the
    filled words and Parakeet's disagree in what was said, which of the two
    readings was said, as `scribe pick` does; --pick-model and --pick-context
    are its --model and --context. It is asked through the `claude` CLI on
    PATH: the words, not the audio, go to Anthropic. No pick runs with --vote
    or --no-cross-check, or where Parakeet could not run, and --pick-context
    with --no-pick, --vote or --no-cross-check exits 2. Nor does the pick
    change the exit code or the path printed: a failure ends in one stderr
    line (a retried claude call is logged as a warning before it), and --out
    keeps the filled words.

    Where the pick rewrites --out, the list `scribe disputes` writes for it,
    without clips, goes beside it as BASE.disputes.md, and its counts are
    printed. Where the run rewrites --out but the pick does not, as with
    --no-pick, --vote or --no-cross-check, or where the pick finds no spot even
    though the fill filled spans, no list is written, and a file or link an
    earlier run left at that path is removed. A link there to an input or to a
    directory stays, named in one stderr line, and a run that exits 2 before
    it changes --out leaves the list as it was. Nor does the list change the
    exit code or the path printed: a failure is one stderr line, and a list
    that cannot be written leaves none from an earlier run.
    """
    started = time.monotonic()
    try:
        if max_usd is not None and not vote_engines:
            raise InputValidationError("--max-usd caps Gemini's spending, which only --vote runs")
        if pick_context is not None and (not pick or vote_engines or not cross_check):
            raise InputValidationError(
                "--pick-context is background for the pick, which --no-pick, --vote "
                "and --no-cross-check each turn off"
            )
        terms = _keyterms(keyterm, keyterm_file)
        check_vad_threshold(vad_threshold)
        client = XaiStt(resolve_api_key())
        # Before anything opens the input: reading a FIFO or a character device
        # blocks, so the regular-file check has to come first, not just inside
        # the client. The client still runs it against its own max_bytes.
        check_input(audio_path, MAX_UPLOAD_BYTES)
        destination = (
            audio_path.with_name(f"{audio_path.stem}.transcript.json") if out is None else out
        )
        # Planned before the upload, which is paid for.
        inputs = {"the audio file": audio_path}
        if keyterm_file is not None:
            inputs["the --keyterm-file"] = keyterm_file
        # Parakeet reads these later, so every output's plan has to see them first.
        if cross_check or vote_engines:
            inputs |= parakeet_backend().inputs()
    except AppError as exc:
        _fail(exc)

    with _no_stale_list(destination, inputs):
        try:
            xai = partial(
                _xai_transcript,
                client,
                audio_path,
                model=model,
                language=language,
                format_text=format_text,
                diarize=diarize,
                keyterms=terms,
                vad_threshold=vad_threshold,
            )
            if vote_engines:
                # Gemini logs through structlog, which prints to stdout unconfigured.
                # Warnings only: its pre-flight figure is in the Gemini progress line.
                configure("warning")
                voted = ensemble.transcribe_voted(
                    audio_path,
                    Source(kind="audio", ref=str(audio_path), sha256=_sha256(audio_path)),
                    destination,
                    inputs,
                    xai=xai,
                    parakeet=parakeet_backend(),
                    max_usd=gemini_stt.DEFAULT_MAX_USD if max_usd is None else max_usd,
                    report=_progress,
                    fill=cross_check,
                )
                _list_disputes(None, voted, inputs)
                typer.echo(str(voted))
                return
            plan = plan_outputs({"--out": destination}, inputs)
            _prove_room(plan["--out"])
            # The hash and the upload read the file separately, so a file that
            # changes between them (or between upload retries) is sent as bytes the
            # recorded digest does not describe: it names the bytes read here.
            # Accepted, rather than holding a 500 MB upload in memory to hash it.
            digest = _sha256(audio_path)
            transcript = xai(Source(kind="audio", ref=str(audio_path), sha256=digest))
            try:
                kept = _write_out(transcript, plan["--out"], cross_check=cross_check)
            # ValueError too: `model_dump_json` raises PydanticSerializationError, a
            # ValueError, on upstream text that UTF-8 cannot encode.
            except (OSError, ValueError) as exc:
                raise InputValidationError(
                    f"cannot write transcript to {plan['--out']}: {exc}"
                ) from exc
        except AppError as exc:
            _fail(exc)

        spoken = "audio" if transcript.duration is None else f"{transcript.duration:.1f} s of audio"
        typer.echo(f"transcribed {spoken} in {time.monotonic() - started:.1f} s", err=True)
        picked = None
        written = plan["--out"]
        if kept is not None:
            # Not _warn: folding whitespace would misname a path that holds a run of spaces.
            typer.echo(f"scribe: not cross-checking: {kept}", err=True)
        elif cross_check:
            checked = _cross_check(audio_path, transcript, written, inputs)
            if pick and checked is not None:
                picked = _pick(*checked, written, model=pick_model, context=pick_context)
        _list_disputes(picked, plan["--out"], inputs)
    typer.echo(str(plan["--out"]))


def _warn(message: str) -> None:
    typer.echo(f"scribe: {_one_line(message)}", err=True)


def _warn_escaped(message: str) -> None:
    """Print a line with each character that a stderr of strict errors cannot encode escaped."""
    while True:
        try:
            _warn(message)
        except UnicodeEncodeError as exc:
            # The stream names what it refused: its codec's name can be missing or another's.
            refused = exc.object[exc.start : exc.end]
            escaped = message.translate({ord(char): ascii(char)[1:-1] for char in refused})
            if escaped == message:
                raise
            message = escaped
        else:
            return


def _warn_or_drop(message: str, *, ask_room: bool = True) -> None:
    """Print a line that a stderr with no room or no reader loses, which must not fail or hang.

    Without `ask_room` it waits for room as any write does: a pipe can take a line that `select`
    reports no room for.
    """
    stream = sys.stderr
    # A process started with no stderr has None here.
    if stream is None:
        return
    alone = False
    with suppress(OSError, ValueError):
        # A write to a full pipe can wait for a reader that itself waits for this program to end;
        # one that is only behind makes room within the second. No descriptor, no such pipe.
        if ask_room:
            with suppress(AttributeError, io.UnsupportedOperation):
                if not select.select([], [stream.fileno()], [], 1)[1]:
                    return
        # What the stream holds already goes first, so that this line cannot cost it.
        stream.flush()
        alone = True
        # The stream writes the line, not its descriptor: only the stream knows its encoding, its
        # color setting and what a wrapper around the descriptor does to the bytes.
        _warn_escaped(message)
        return
    # The stream still holds the line, in front of all it is given next. Python's own kind of
    # stderr can drop it: for one flush the writer under its buffer takes each byte and writes
    # none. Any other keeps it, as does a codec that starts its text with a mark: the bytes
    # dropped could be ones that the rest cannot be read without, such as a gzip header.
    if (
        alone
        and type(stream) is io.TextIOWrapper
        and type(stream.buffer) is io.BufferedWriter
        and not "".encode(stream.encoding)
    ):
        methods: dict[str, object] = stream.buffer.raw.__dict__
        own = {name: methods[name] for name in ("write",) if name in methods}
        methods["write"] = len
        try:
            with suppress(OSError, ValueError):
                stream.flush()
                return
        finally:
            del methods["write"]
            methods.update(own)
    # Registered once, however many lines are held.
    atexit.unregister(_release_unwritable_stderr)
    atexit.register(_release_unwritable_stderr)


def _release_unwritable_stderr() -> None:
    """Put an empty stderr in place of one that at exit still cannot write what it holds.

    The interpreter's last flush of it would exit 120. Its descriptor stays as it is, since
    stdout may write there too, and a path that stdout did not take must fail the run.
    """
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.flush()
    except (OSError, ValueError):
        # One stream for both is flushed as stdout too. A path it refused has raised already.
        if sys.stdout is stream:
            sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()


def _kept_as_is(out: Path) -> str | None:
    """Say in one line why the cross-check must leave `out` as written; None if it may."""
    # The fill and the pick swap a temporary file in over --out, which would
    # turn a FIFO or a device into a plain file.
    shown = "".join(char if char.isprintable() else ascii(char)[1:-1] for char in str(out))
    try:
        mode = out.stat().st_mode
    except FileNotFoundError:
        return None
    # The cross-check is optional; a file of a kind that cannot be told may be a FIFO.
    except OSError as exc:
        return f"cannot look up {shown}: {exc}"
    return None if stat.S_ISREG(mode) else f"{shown} is not a regular file"


def _write_out(transcript: Transcript, out: Path, *, cross_check: bool) -> str | None:
    """Write `transcript` to `out`; say in one line why the cross-check must leave it, or None."""
    # Told before the write: a FIFO's reader can remove its name once it has read.
    kept = _kept_as_is(out) if cross_check else None
    # Whole for a regular file; a FIFO is written through, as it was.
    _dump(transcript, out, None)
    if cross_check and kept is None:
        # Told again after: a FIFO put at the path during the write took the transcript.
        kept = _kept_as_is(out)
    return kept


def _prove_room(out: Path) -> None:
    """Refuse, before the upload, an `out` whose folder cannot take the file a whole write adds."""
    # A FIFO or a device is written through and adds no file.
    if _kept_as_is(out) is not None:
        return
    folder = out.resolve().parent
    # Named as _write_whole names its temporary file, so a path too long for that fails here.
    probe = folder / f".{secrets.token_hex(8)}"
    try:
        handle = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.close(handle)
        finally:
            probe.unlink()
    except OSError as exc:
        # The error's own text names the probe, a file nobody asked for.
        raise InputValidationError(
            f"cannot write transcript to {out}: cannot add a file to {folder}: {exc.strerror}"
        ) from exc


def _replace(transcript: Transcript, path: Path) -> None:
    """Write `transcript` over `path` whole: a write that fails leaves `path` as it was."""
    target = path.resolve()
    _refuse_held(path, target)
    handle, name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        # mkstemp's owner-only mode would otherwise replace the file's own.
        temporary.chmod(stat.S_IMODE(target.stat().st_mode))
        transcript.dump(temporary)
        # Looked at again: a held original can be put back at the name during the write.
        _refuse_held(path)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _cross_check(
    audio: Path, transcript: Transcript, out: Path, inputs: dict[str, Path]
) -> tuple[Transcript, Transcript] | None:
    """Fill `out`'s holes from Parakeet, or check them by loudness; exit 2 only on a refused write.

    Returns:
        The filled transcript and Parakeet's, when the filled one was written
        to `out`; otherwise None.

    """
    label = "the Parakeet transcript"
    backend = parakeet_backend()
    try:
        kept: Path | None = plan_outputs(
            {label: sibling(out, ".parakeet.json")},
            {"--out": out, **inputs},
        )[label]
    # OSError and RuntimeError too: a name too long to look up, or a link that loops.
    except (AppError, OSError, RuntimeError) as exc:
        _warn(f"not keeping Parakeet's transcript: {exc}")
        kept = None
    try:
        backend.resolve()
        _warn(f"cross-checking against Parakeet, run locally ({backend.pace})")
        reference = backend.transcribe(audio, source=transcript.source)
        # Filled from no words, every hole would be reported clear without being checked.
        if transcript.words and not reference.words:
            raise ExternalServiceError(f"it heard no words in {audio}")
    # OSError too: the run's temporary directory can fail to be made or removed.
    except (AppError, OSError) as exc:
        _warn(f"Parakeet cannot cross-check: {exc}; checking the holes by loudness instead")
        try:
            found = check_gaps(transcript, audio)
        except AppError as exc:
            _warn(f"no cross-check ran: {exc}")
            return None
        for gap in found.gaps:
            _warn(possible_drop(gap.start, gap.end))
        flags = f"{len(found.gaps)} {'hole' if len(found.gaps) == 1 else 'holes'} flagged"
        _warn(f"cross-check by loudness: {flags}")
        return None
    if kept is not None:
        try:
            _write_artifact(kept, reference.model_dump_json(indent=2) + "\n")
        except (OSError, ValueError) as exc:
            _warn(f"not keeping Parakeet's transcript: cannot write {kept}: {exc}")
        # A refusal by the writer, such as an output linked to an original call-finish holds.
        except AppError as exc:
            _fail(exc)
    filled, fill = fill_holes(transcript, reference)
    _report_fill(fill)
    try:
        _replace(filled, out)
    except (OSError, ValueError) as exc:
        _warn(f"cannot write the filled transcript to {out}: {exc}; it keeps xAI's words")
        return None
    # A refusal by the writer, such as an output linked to an original call-finish holds.
    except AppError as exc:
        _fail(exc)
    return filled, reference


def _pick(
    filled: Transcript, reference: Transcript, out: Path, *, model: str, context: str | None
) -> Transcript | None:
    """Pick `filled`'s or `reference`'s words where they disagree; exit 2 only on a refused write.

    Returns:
        The picked transcript, when it was written to `out`; otherwise None.

    """
    # The pick logs through structlog, which prints to stdout unconfigured.
    configure("warning")
    kept = "--out keeps the filled words"
    for role, words in (("the filled transcript's", filled.words), ("Parakeet's", reference.words)):
        # xAI's words can step back, and the pick refuses words out of start order.
        if (index := first_decrease(words)) is not None:
            _warn(f"not picking: {role} word {index} starts before word {index - 1}; {kept}")
            return None
    if not find_spots(filled.words, reference.words):
        return None
    try:
        backend = ClaudeCliBackend(model=model, disable_tools=True)
        backend.resolve()
    except AppError as exc:
        _warn(f"not picking: {exc}; {kept}")
        return None
    picking = pick_readings(filled, reference, backend, context=context)
    if len(picking.failed) == len(picking.chunks):
        _warn(f"the pick failed on {len(picking.failed)} of {len(picking.chunks)} chunks; {kept}")
        return None
    try:
        _replace(picking.transcript, out)
    except (OSError, ValueError) as exc:
        _warn(f"cannot write the picked transcript to {out}: {exc}; {kept}")
        return None
    # A refusal by the writer, such as an output linked to an original call-finish holds.
    except AppError as exc:
        _fail(exc)
    _report_pick(picking, backend.model)
    return picking.transcript


class _ListRefused(typer.Exit):
    """Exit 2 on a disputes list its writer refused; what is at the list's path stays."""


def _list_disputes(picked: Transcript | None, out: Path, inputs: dict[str, Path]) -> None:
    """Write `picked`'s disputes list beside `out`, as `scribe disputes` does.

    Only a refusal by the writer, such as of a list linked to an original call-finish holds,
    fails the run (exit 2), and what is at the list's path stays. With no `picked`, or a list
    that cannot be written otherwise, a file or link an earlier run left at the list's path is
    removed instead: it describes another `out`.
    """
    path = sibling(out, ".disputes.md")
    read = {"--out": out, **inputs, "the Parakeet transcript": sibling(out, ".parakeet.json")}
    try:
        # A directory there is not one scribe wrote, and planning would refuse it.
        if picked is None and not _file_or_link(path):
            return
        plan_outputs({"the disputes list": path}, read)
    # OSError too: a name too long for the filesystem fails the lookup. RuntimeError:
    # resolving a link that loops raises it.
    except (AppError, OSError, RuntimeError) as exc:
        refused = "not listing the disputes" if picked is not None else f"not removing {path}"
        _warn(f"{refused}: {exc}")
        return
    if picked is None:
        if (stays := _remove_stale_list(path)) is not None:
            _warn(stays)
        return
    try:
        found = find_disputes(picked, out)
        _check_regular(path)
        rendered = render_disputes(found)
    except AppError as exc:
        stays = _remove_stale_list(path)
        _warn(f"not listing the disputes: {exc}" + ("" if stays is None else f"; {stays}"))
        return
    try:
        _write_artifact(path, rendered)
    # RuntimeError: resolving a folder link that loops since the plans raises it.
    except (OSError, RuntimeError, ValueError) as exc:
        stays = _remove_stale_list(path)
        _warn(
            f"not listing the disputes: cannot write {path}: {exc}"
            + ("" if stays is None else f"; {stays}")
        )
        return
    # A refusal by the writer, such as an output linked to an original call-finish holds.
    except AppError as exc:
        # A stderr nobody reads any more must not turn the refusal into a failure that drops it.
        with suppress(OSError, ValueError):
            _warn(str(exc))
        _drop_unwritable_stderr()
        raise _ListRefused(2) from exc
    _warn(f"listed the disputes in {path}: {summarize(found)}")


def _remove_stale_list(path: Path) -> str | None:
    """Remove the file or link at `path`, never a directory; say why it stays, if it does."""
    try:
        if _file_or_link(path):
            path.unlink(missing_ok=True)
    except OSError as exc:
        return f"cannot remove the stale {path}: {exc}"
    return None


def _check_regular(path: Path) -> None:
    """Refuse `path` if what is there is not a regular file."""
    try:
        mode = path.stat().st_mode
    # Nothing there, or nothing that can be looked up, which the write then reports.
    except OSError:
        return
    # A FIFO blocks its writer while no reader has it open, or once its reader
    # stops reading; a device can block too, or take the list and keep none.
    if not stat.S_ISREG(mode):
        raise InputValidationError(f"cannot write {path}: not a regular file")


def _file_or_link(path: Path) -> bool:
    try:
        return path.is_symlink() or path.is_file()
    except OSError as exc:
        # No file can have a name too long to look up.
        if exc.errno == errno.ENAMETOOLONG:
            return False
        raise


@contextmanager
def _no_stale_list(out: Path, inputs: dict[str, Path]) -> Generator[None]:
    """Remove the list an earlier run left beside `out` if the body raises once `out` changed.

    A body that finishes has run the list step itself; one that raises before
    `out` changes leaves the list, which still describes `out`, and so does a list
    step that refused what is at the list's path.
    """
    before = _fingerprint(out)
    try:
        yield
    except _ListRefused:
        raise
    # BaseException: a Ctrl-C or a closed pipe ends the run as surely as a failure does.
    except BaseException:
        if _fingerprint(out) != before:
            _list_disputes(None, out, inputs)
        raise


def _fingerprint(path: Path) -> tuple[int, int, int] | None:
    """Tell the file at `path` before a write from after it; None where none can be looked up."""
    try:
        found = path.stat()
    except OSError:
        return None
    # A replaced file has a new inode; one written in place, a new size or modification time.
    return found.st_ino, found.st_size, found.st_mtime_ns


def _speakers_metadata(
    result: Relabeling,
    backend: ClaudeCliBackend,
    *,
    words: int,
    naming: dict[str, object] | None,
) -> str:
    metadata: dict[str, object] = {
        "backend": backend.name,
        "model": backend.model,
        "prompt_version": SPEAKER_PROMPT_VERSION,
        "words": words,
        "words_relabeled": result.relabeled,
        "chunks_failed": list(result.failed),
        "chunks": [dataclasses.asdict(chunk) for chunk in result.chunks],
    }
    if naming is not None:
        metadata["naming"] = naming
    return json.dumps(metadata, indent=2) + "\n"


def _by_label(
    by_speaker: Mapping[int, str | int], labels: Mapping[int | None, str]
) -> dict[str, object]:
    """`by_speaker` keyed by rank label instead of speaker id, in rank order."""
    return {
        label: by_speaker[speaker]
        for speaker, label in labels.items()
        if speaker is not None and speaker in by_speaker
    }


def _naming_metadata(
    found: SpeakerNames,
    missing: tuple[int, ...],
    attendees: tuple[str, ...],
    labels: Mapping[int | None, str],
) -> dict[str, object]:
    # Where each mention is, by word and time, but not its quote: the sidecar
    # holds no copy of the words.
    evidence = [
        {
            "chunk": mention.chunk,
            "name": mention.name,
            "said": mention.said,
            "kind": mention.kind,
            "word": mention.word,
            "time": mention.time,
            "by": None if mention.word is None else labels[mention.by],
            "by_one_of": [labels[speaker] for speaker in mention.by_one_of],
            "points_to": None if mention.points_to is None else labels[mention.points_to],
            "status": mention.status,
            "reason": mention.reason,
        }
        for mention in found.evidence
    ]
    return {
        "prompt_version": NAMES_PROMPT_VERSION,
        "attendees": list(attendees),
        "names": _by_label(found.names, labels),
        "unassigned": list(found.unassigned),
        "pointed": {name: _by_label(counts, labels) for name, counts in found.pointed.items()},
        "says": {name: _by_label(counts, labels) for name, counts in found.says.items()},
        "names_blocks_missing": list(missing),
        "evidence": evidence,
    }


def _name_from_words(
    words: Sequence[Word],
    speakers: Sequence[int | None],
    relabeled: Relabeling | None,
    attendees: tuple[str, ...],
    engine: Engine,
) -> tuple[Mapping[int, str], Engine, dict[str, object] | None]:
    """Name speakers where the words point at attendees, recorded in `engine` and on stderr.

    Returns:
        The names by speaker id, `engine` with them, and the sidecar's
        account of them; None for that where no attendees were given or no
        speaker pass ran.

    """
    if not attendees:
        return {}, engine, None
    if relabeled is None:
        why = "fewer than two speakers" if words else "the input has no words"
        _warn(f"names from the words: no speaker pass ran ({why}), so nobody was named")
        return {}, engine, None
    # On the speakers the turns are built from, so each pointer lands on a turn.
    labels = rank_labels(speakers)
    found = name_speakers(words, speakers, relabeled.claims, attendees)
    named = _by_label(found.names, labels)
    shown = ", ".join(f"{label}={name}" for label, name in named.items()) or "none"
    missing = relabeled.names_blocks_missing
    # A missing list leaves out whatever that chunk would have counted, for or against.
    lacking = (
        f"; {len(missing)} of {len(relabeled.chunks)} chunks returned no names list"
        if missing
        else ""
    )
    _warn(
        f"names from the words (prompt {NAMES_PROMPT_VERSION}): {shown}; "
        f"unassigned: {', '.join(found.unassigned) or 'none'}{lacking}"
    )
    # A string, like the diarizer's runs: engine params hold no objects.
    params = engine.params | {"speaker_names": json.dumps(named)}
    metadata = _naming_metadata(found, missing, attendees, labels)
    return found.names, engine.model_copy(update={"params": params}), metadata


def _report_speakers(result: Relabeling, backend: ClaudeCliBackend, *, words: int) -> str:
    return (
        f"scribe: speakers relabeled by {backend.model} (prompt {SPEAKER_PROMPT_VERSION}): "
        f"{result.relabeled} of {words} words changed, "
        f"{len(result.chunks) - len(result.failed)} of {len(result.chunks)} chunks answered"
    )


def _words_input(path: Path) -> tuple[Transcript, bool, str]:
    """Load the transcript `turns` reads, and whether its words came from a diarized one.

    The third value is the sha256 of the bytes parsed: a second read could find another file.

    Raises:
        InputValidationError: it cannot be read or is no transcript, it has
            neither words nor turns, or its pick_diarized is not true or false.

    """
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise InputValidationError(f"cannot read transcript {path}: {exc}") from exc
    transcript = Transcript.parse(raw, path)
    if not transcript.words and not transcript.turns:
        raise InputValidationError(f"{path} has neither words nor turns")
    # A pick that restored every word leaves none with a speaker (pick.assemble).
    return transcript, _diarized(transcript, str(path)), hashlib.sha256(raw).hexdigest()


def _diarized(transcript: Transcript, named: str) -> bool:
    """Return `transcript`'s `recorded_diarized`, a refusal of it naming the input as `named`."""
    try:
        return recorded_diarized(transcript.engine.params)
    except InputValidationError as exc:
        raise InputValidationError(f"{named}: {exc}") from exc


@app.command()
def turns(
    input_path: Path = typer.Argument(
        ..., metavar="INPUT.json", help="Transcript JSON, as `scribe schema` describes it."
    ),
    out_dir: Path | None = typer.Option(
        None, "--out-dir", help="Where to write artifacts. Default: beside the input."
    ),
    formats: list[Format] = typer.Option(
        list(_DEFAULT_FORMATS), "--format", help="Artifact to write; repeat for more than one."
    ),
    min_turn_seconds: float = typer.Option(
        DEFAULT_MIN_TURN_SECONDS,
        "--min-turn-seconds",
        help="Turns shorter than this may be merged into a neighbor.",
    ),
    min_turn_words: int = typer.Option(
        DEFAULT_MIN_TURN_WORDS,
        "--min-turn-words",
        help="Turns with fewer words than this may be merged.",
    ),
    snap_words: int = typer.Option(
        DEFAULT_SNAP_WORDS,
        "--snap-words",
        min=0,
        help="Words a mid-sentence speaker switch may move to reach a sentence end; 0 is off.",
    ),
    llm_speakers: bool = typer.Option(
        True,
        "--llm-speakers/--no-llm-speakers",
        help="Have a model correct who said what, one call per ~700 words; the words never change.",
    ),
    speaker_model: str = typer.Option(
        DEFAULT_SPEAKER_MODEL, "--speaker-model", help="Model the speaker pass is asked for."
    ),
    attendees: str | None = typer.Option(
        None,
        "--attendees",
        help='Who was at the meeting, comma-separated ("Alice, Bruno, Carol"); the speaker pass '
        "names a label for one where the words show who it is.",
    ),
    audio_speakers: bool = typer.Option(
        True,
        "--audio-speakers/--no-audio-speakers",
        help="Name 'Speaker ?' words from a local diarization of the audio where a voice "
        "match agrees.",
    ),
    audio: Path | None = typer.Option(
        None,
        "--audio",
        help="The recording, for --audio-speakers. Default: INPUT's source audio, "
        "or a merged INPUT's call app side.",
    ),
    to_stdout: bool = typer.Option(
        False, "--stdout", help="Print the markdown to stdout and write nothing."
    ),
) -> None:
    """Group a transcript's words into speaker turns and render them.

    A transcript that arrived with turns but no word timings keeps its turns:
    there is nothing to rebuild them from.

    Unless --no-llm-speakers is given, a model then corrects each word's
    speaker through the `claude` CLI on PATH, on its own subscription auth. Its
    provenance goes to INPUT's stem plus .speakers.json beside the artifacts
    (to stderr with --stdout); a run that writes none removes one left there.
    The pass can reorder who counts as "Speaker 1", "Speaker 2", ..., so a
    `cleanup --speaker` key made from other output may need its numbers
    checked. A chunk whose call fails keeps the diarizer's
    speakers, with one stderr line saying so.

    With --attendees the same calls also list where the words name each
    attendee: addressing whoever speaks next or spoke last, the speaker naming
    themself, or a mention. A label takes an attendee's name only where at
    least two such places point at it, at least twice as many as at any
    other label, and none of its own turns says that name; otherwise it stays
    "Speaker N". One stderr line lists the names, who was left unassigned,
    and how many chunks returned no names list. A name off the list, or a
    listed name never said, names no label; whether a spoken form is a
    listed name is the model's judgment. The sidecar holds each place, what
    was said there, and why it counted or not. A named label is a new key
    for `cleanup --speaker`.

    Unless --no-audio-speakers is given, the words no engine attributed
    ("Speaker ?") are then named from the audio, when there are any and at
    least two speakers: pyannote's Community-1 diarizes the recording locally,
    and a word takes a speaker only where the diarizer's cluster for it and a
    match of its voice against each speaker's other speech agree; the rest stay
    "Speaker ?". The audio is --audio, else INPUT's source audio, read relative
    to the current directory; a recorded sha256 must match it. It needs macOS
    on arm64 or Linux on x86_64, uvx and ffmpeg on PATH. It runs on Apple
    silicon's GPU, about 85 s per audio hour, and on the CPU on Linux; a first
    run downloads ~960 MB. The model is gated: accept its terms at
    https://hf.co/pyannote/speaker-diarization-community-1 and set HF_TOKEN.
    A named word before its speaker's first word changes the "Speaker N" ranks
    too, so a `cleanup --speaker` key made from other output may need its
    numbers checked. What was named goes to the turns JSON's engine params. A
    failure is one stderr line, and the words stay unattributed.

    On a transcript `merge` wrote, the microphone's words keep its label and
    are never moved, named or given a name. The speaker pass reads them as
    context with no speaker, and changes only the call app's words; a name
    pointed at the microphone's turn names nobody. The audio naming hears
    only the call app's words, in the app side's source audio, or in --audio,
    which is then that recording. The sidecar counts the app side's words.
    A merged transcript without exactly one app track runs neither pass.

    Exit 2 is a bad input, an unwritable output, or, with the pass on, no usable
    claude CLI, found before anything is written; so are --audio with
    --no-audio-speakers, an --audio that does not exist or is not a regular
    file, --attendees with --no-llm-speakers, and an --attendees list that is
    empty, repeats a name, or holds an empty name, a label, a line break, "|",
    "<" or ">". Exit 4 means every model call failed; the artifacts are written
    anyway, with the diarizer's speakers.
    """
    # With --stdout the markdown is the output; unconfigured, structlog prints there.
    configure()
    try:
        _check_audio(audio, audio_speakers=audio_speakers)
        listed = _check_attendees(attendees, llm_speakers=llm_speakers)
        transcript, diarized, digest = _words_input(input_path)
    except AppError as exc:
        _fail(exc)

    llm_speakers, audio_speakers, listed, scope = _passes(
        transcript, input_path, llm=llm_speakers, audio=audio_speakers, attendees=listed
    )

    words = transcript.words
    settled = word_speakers(
        words,
        min_turn_seconds=min_turn_seconds,
        min_turn_words=min_turn_words,
        snap_words=snap_words,
    )
    # The passes see every word, so the far side's turns keep the mic's replies between
    # them, but a word out of scope has no speaker to them: none is moved to or from it.
    held = frozenset(scope.held)
    speakers = [speaker if index in held else None for index, speaker in enumerate(settled)]
    relabeling = llm_speakers and needs_relabeling(speakers)

    directory = input_path.parent if out_dir is None else out_dir
    outputs: dict[str, Path] = {
        fmt: directory / f"{input_path.stem}{_SUFFIXES[fmt]}" for fmt in formats
    }
    sidecar = directory / f"{input_path.stem}.speakers.json"
    if relabeling:
        outputs[_SPEAKERS_SIDECAR] = sidecar
    try:
        # Before the mkdir, so a refused run leaves no new directory behind,
        # and before any model call is paid for.
        plan = (
            None
            if to_stdout
            else plan_outputs(outputs, {"the input": input_path}, missing_parent_ok=True)
        )
    except AppError as exc:
        _fail(exc)

    backend = _speaker_backend(speaker_model) if relabeling else None
    fifos: dict[str, int] = {}
    with ExitStack() as stack:
        if plan is not None:
            # Before the calls, which are paid for; after the CLI lookup, so a
            # machine without `claude` is left without a new directory. A FIFO
            # output stays held until the write: closed, it is end of file to a
            # reader already waiting on it.
            _make_directory(directory)
            try:
                fifos = dict(stack.enter_context(_proven_outputs(plan)))
            except AppError as exc:
                _fail(exc)
            if not relabeling:
                _remove_stale_sidecar(sidecar, input_path)
        relabeled = (
            None
            if backend is None
            else (
                relabel([word.text for word in words], speakers, backend, attendees=listed),
                backend,
            )
        )
        if relabeled is not None:
            speakers = list(relabeled[0].speakers)
        # The words keep their own speakers, so an earlier run's names are not in them: its
        # counts would describe turns this run builds only if it names the words again.
        engine = _without_naming(transcript.engine)
        # After the pass: it leaves unattributed words alone, and could undo a name from audio.
        # Only the words heard in the scope's recording are named from it; with that recording
        # missing or not the one transcribed, naming is one warning and the pass above stands.
        if audio_speakers:
            speakers, engine = _name_scope_from_audio(words, speakers, scope, audio, engine)
        # After the audio names, which can add a turn for a pointer to land on.
        names, engine, naming = _name_from_words(
            words, speakers, None if relabeled is None else relabeled[0], listed, engine
        )
        speakers = [
            speaker if index in held else settled[index] for index, speaker in enumerate(speakers)
        ]
        built = (
            transcript
            if not words
            else transcript.model_copy(
                update={
                    "engine": engine,
                    "turns": turns_from_speakers(
                        words,
                        speakers,
                        names,
                        tracks=transcript.tracks,
                        diarized=diarized,
                    ),
                }
            )
        )
        built = _rendered_by_voices(built, directory, input_path.stem)

        if plan is None:
            typer.echo(to_markdown(built), nl=False)
        else:
            _write_turn_artifacts(
                plan,
                fifos,
                directory,
                formats,
                built,
                relabeled,
                naming,
                words=len(scope.held),
                stamp=_stamp_of(input_path, transcript, digest),
            )
    if relabeled is not None:
        _finish_speakers(*relabeled, words=len(scope.held), printed=plan is None)


# Not a dataclass, which needs its module in sys.modules: this one also loads from its file alone.
class _Scope(NamedTuple):
    """The indexes of the words the speaker passes may change, and the recording they are in."""

    held: tuple[int, ...]
    source: Source


def _pass_scope(transcript: Transcript) -> _Scope | None:
    """Every word of one recording; a merged call's app-side words; None for other merges.

    A mic side is one person, already labeled, and its voice is not in the app
    recording, so the passes may change only the app side, and only where one
    app track says which recording that is.
    """
    words = transcript.words
    if transcript.tracks is None:
        return _Scope(tuple(range(len(words))), transcript.source)
    apps = [index for index, track in enumerate(transcript.tracks) if track.role == "app"]
    if len(apps) != 1:
        return None
    (track,) = apps
    held = tuple(index for index, word in enumerate(words) if word.track == track)
    return _Scope(held, transcript.tracks[track].source)


def _passes(
    transcript: Transcript, input_path: Path, *, llm: bool, audio: bool, attendees: tuple[str, ...]
) -> tuple[bool, bool, tuple[str, ...], _Scope]:
    """The speaker passes to run, the attendees, and the words the passes may change.

    Where `_pass_scope` finds none, no pass runs and no attendee is named; each
    pass asked for and skipped is one stderr line.
    """
    scope = _pass_scope(transcript)
    if scope is not None:
        return llm, audio, attendees, scope
    apps = sum(track.role == "app" for track in transcript.tracks or ())
    held = f"{input_path} holds {apps} call-app tracks"
    if llm:
        named = "; --attendees names nobody" if attendees else ""
        _warn(f"speaker pass skipped: {held}, and the pass reads exactly one{named}")
    if audio:
        _warn(f"audio naming skipped: {held}, and naming reads exactly one")
    return False, False, (), _Scope((), transcript.source)


def _name_scope_from_audio(
    words: Sequence[Word],
    speakers: Sequence[int | None],
    scope: _Scope,
    audio: Path | None,
    engine: Engine,
) -> tuple[list[int | None], Engine]:
    """`_name_from_audio` on the scope's words alone, in the scope's recording."""
    heard, engine = _name_from_audio(
        [words[index] for index in scope.held],
        [speakers[index] for index in scope.held],
        scope.source,
        audio,
        engine,
    )
    named = list(speakers)
    for index, speaker in zip(scope.held, heard, strict=True):
        named[index] = speaker
    return named, engine


def _check_attendees(attendees: str | None, *, llm_speakers: bool) -> tuple[str, ...]:
    if attendees is None:
        return ()
    if not llm_speakers:
        raise InputValidationError(
            "--attendees rides the speaker pass, which --no-llm-speakers skips"
        )
    return parse_attendees(attendees)


def _check_audio(audio: Path | None, *, audio_speakers: bool) -> None:
    if audio is not None and not audio_speakers:
        raise InputValidationError("--audio is read only by --audio-speakers")
    # A usage error like a missing INPUT, where a missing source audio is not.
    if audio is not None and not audio.exists():
        raise InputValidationError(f"--audio {audio} does not exist")
    if audio is not None:
        check_input(audio, sys.maxsize)


def _source_audio(source: Source, audio: Path | None) -> Path:
    if audio is not None:
        path = audio
    elif source.kind == "audio":
        # The path as typed at transcription, so a relative one is read from here.
        path = Path(source.ref)
        if not path.exists():
            raise InputValidationError(f"the source audio {path} does not exist; pass --audio")
    else:
        raise InputValidationError("the transcript names no source audio; pass --audio")
    # Before the hash or ffmpeg opens it: reading a FIFO or a character device blocks.
    check_input(path, sys.maxsize)
    if source.sha256 is not None and _sha256(path) != source.sha256:
        raise InputValidationError(f"{path} is not the audio the transcript was made from")
    return path


def _recording_inputs(source: Source, audio: Path | None = None) -> dict[str, Path]:
    """The recording a command only reads, named so plan_outputs refuses an --out that is it.

    Only the path is planned: nothing here opens the file, so a recording that
    is missing, or not the transcript's, is left to the command that needs it.
    """
    if audio is not None:
        return {"the audio file": audio}
    if source.kind != "audio":
        return {}
    path = Path(source.ref)
    try:
        found = path.exists()
    except OSError:
        # Raised, not False, for a path under a directory this user cannot search.
        return {}
    return {"the audio file": path} if found else {}


def _name_from_audio(
    words: Sequence[Word],
    speakers: list[int | None],
    source: Source,
    audio: Path | None,
    engine: Engine,
) -> tuple[list[int | None], Engine]:
    """Name the unattributed words from the audio and record it in `engine`; never fail the run."""
    if not attribution.can_name(speakers):
        return speakers, engine
    unattributed = speakers.count(None)
    try:
        path = _source_audio(source, audio)
        backend = PyannoteDiarizer()
        backend.resolve()
        _warn(
            f"naming {unattributed} unattributed words with pyannote Community-1, run locally "
            "(about 85 s per audio hour on Apple silicon; a first run downloads ~960 MB)"
        )
        planned = attribution.plan(words, speakers)
        diarization = backend.diarize(path, planned.intervals)
        naming = attribution.name_unattributed(
            planned, words, speakers, diarization.speech, diarization.embeddings
        )
    # OSError too: the run's temporary directory can fail to be made.
    except (AppError, OSError) as exc:
        _warn(f"the diarizer cannot name {unattributed} unattributed words: {exc}")
        return speakers, engine
    _warn(f"the diarizer named {naming.named} of {unattributed} unattributed words")
    return list(naming.speakers), _diarizer_engine(engine, naming, diarization)


def _without_naming(engine: Engine) -> Engine:
    params = {
        key: value
        for key, value in engine.params.items()
        if key not in {"diarizer", "speaker_names"} and not key.startswith(("diarizer_", "voices"))
    }
    return engine.model_copy(update={"params": params})


# Set while call-finish or call-sweep runs turns, whose voices step reads the same library
# setting: turns adds the refusal it printed, and the step, which would print it again, is skipped.
_REFUSALS_SAID: ContextVar[list[AppError] | None] = ContextVar("refusals_said", default=None)
# Set for the same run of turns: it renders the captions that are there, so one moved away
# meanwhile is not created again.
_SKIP_ABSENT_CAPTIONS: ContextVar[bool] = ContextVar("skip_absent_captions", default=False)
# The originals a call-finish publish holds, by file and by resolved path, each with the label
# its refusal names.
_HELD_ORIGINALS: ContextVar[Mapping[_FileId | Path, str] | None] = ContextVar(
    "held_originals", default=None
)


def _refuse_held(path: Path, target: Path | int | None = None) -> None:
    """Refuse a write at `path` whose file, `target` (a path or an open file) or `path`'s, is held.

    A resolved `target` is refused by its name as well. Only call-finish holds originals.
    `path` is followed as a write follows it, so a link loop there leads to no file.
    """
    held = _HELD_ORIGINALS.get()
    if not held:
        return
    if isinstance(target, int):
        opened = os.fstat(target)
        keys: list[_FileId | Path | None] = [(opened.st_dev, opened.st_ino)]
    elif target is None:
        keys = [_file_id(path)]
    else:
        # A held original a release has moved aside while it reads is back at its name later.
        keys = [_file_id(target), target]
    for key in keys:
        if key is not None and key in held:
            raise InputValidationError(f"{path} is {held[key]}")


def _rendered_by_voices(built: Transcript, directory: Path, stem: str) -> Transcript:
    """Return `built` with the names its current voices file holds; else `built` itself.

    Off unless the voice library is set. A setting that is refused is one warning. No worker
    runs, and the voices file is read, never written.
    """
    try:
        library = configured(os.environ)
    except AppError as exc:
        # A stderr nobody reads any more must not fail the turns this run writes.
        with suppress(OSError, ValueError):
            _warn("voices: " + str(exc))
        _drop_unwritable_stderr()
        said = _REFUSALS_SAID.get()
        if said is not None:
            said.append(exc)
        return built
    if library is None:
        return built
    scope = _pass_scope(built)
    audio = None if scope is None else scope.source.sha256
    stored = _fitting(directory / (stem + ".voices.json"), built, audio)
    if stored is None:
        return built
    return render(built, stored) or built


def _diarizer_engine(engine: Engine, naming: Naming, diarization: Diarization) -> Engine:
    runs = [
        [run.start, run.end, run.words, {str(speaker): count for speaker, count in run.named}]
        for run in naming.runs
    ]
    params = engine.params | {
        "diarizer": f"{PACKAGE} {VERSION} {MODEL}@{REVISION}",
        "diarizer_device": diarization.device,
        "diarizer_unattributed": naming.unattributed,
        "diarizer_named": naming.named,
        "diarizer_runs": json.dumps(runs),
    }
    return engine.model_copy(update={"params": params})


def _speaker_backend(model: str) -> ClaudeCliBackend:
    backend = ClaudeCliBackend(model=model, disable_tools=True)
    try:
        # Once, before the fan-out, so a machine without `claude` fails before
        # anything is written.
        backend.resolve()
    except AppError as exc:
        typer.echo(
            f"scribe: {_one_line(exc)}; pass --no-llm-speakers to build turns without it",
            err=True,
        )
        raise typer.Exit(2) from exc
    return backend


def _make_directory(directory: Path) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        # An unusable --out-dir is caller input, so it earns the same one stderr
        # line and exit 2 that an unreadable input file gets.
        _fail(InputValidationError(f"cannot write artifacts to {directory}: {exc}"))


def _remove_stale_sidecar(path: Path, input_path: Path) -> None:
    # This run writes no sidecar, so one an earlier run left would describe the
    # artifacts about to replace its own. A link goes, never what it points
    # to, and a directory there is not one scribe wrote. A sidecar that the
    # input's path resolves through is the input's own data: it stays.
    if not (path.is_symlink() or path.is_file()):
        return
    try:
        if not _resolves_through(input_path, path):
            path.unlink(missing_ok=True)
    except OSError as exc:
        _fail(InputValidationError(f"cannot remove the stale {path}: {exc}"))


# Linux allows 40 links in one path lookup and macOS 32, so a walk past this
# means the links changed after the input was read.
_MAX_LINKS = 40


def _resolves_through(input_path: Path, path: Path) -> bool:
    """Whether the entry at path holds the input's data or is met resolving input_path."""
    try:
        found, directory = path.lstat(), path.parent.stat()
    except FileNotFoundError:
        # Another run removed it after the caller checked.
        return False
    # The walk cannot follow a descriptor whose file lost its other name, so the
    # data is compared first. The stat raises if the input no longer resolves.
    if os.path.samestat(found, input_path.stat()):
        return True
    resolved, pending, links = Path("/"), list(reversed(input_path.absolute().parts)), 0
    while pending:
        part = pending.pop()
        if part == "..":
            resolved = resolved.parent
            continue
        here = resolved / part
        try:
            entry = here.lstat()
        except FileNotFoundError:
            # A /proc fd link to a pipe, as <(...) passes, or to a removed file
            # names no path; the input's data was compared above.
            return False
        # unlink removes a name, and a file replaced under the sidecar's name keeps
        # it. A case-insensitive file system finds the sidecar's own entry under
        # another case or Unicode form of the name, so that form needs its inode.
        if (
            _folded(part) == _folded(path.name)
            and os.path.samestat(resolved.stat(), directory)
            and (part == path.name or os.path.samestat(entry, found))
        ):
            return True
        if not stat.S_ISLNK(entry.st_mode):
            resolved = here
            continue
        links += 1
        if links > _MAX_LINKS:
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(input_path))
        # An absolute target's first part is "/", which the join restarts from.
        pending.extend(reversed(here.readlink().parts))
    return False


def _folded(name: str) -> str:
    return unicodedata.normalize("NFD", name).casefold()


_SIBLING_ATTEMPTS = 100


def _destination(path: Path) -> Path:
    """The file a write through `path` lands on, found as the kernel finds it.

    Raises:
        OSError: A directory on the way is missing, a link names a directory, or the links loop.

    """
    directory = False
    # One look more than the links followed: the last link's target is checked too.
    for _ in range(_MAX_LINKS + 1):
        if not path.is_symlink():
            if directory:
                raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
            # Strict: the kernel cannot pass a missing directory that a ".." follows.
            return path.parent.resolve(strict=True) / path.name
        # The kernel takes a link that ends in "/", "." or ".." to name a directory.
        text = os.readlink(path)  # noqa: PTH115 - Path.readlink drops a trailing "/" or "."
        directory = directory or text.rpartition("/")[2] in {"", ".", ".."}
        path = path.parent / text
    raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))


def _new_sibling(target: Path, mode: int) -> tuple[int, Path]:
    """Create a hidden file beside `target` at a name nothing holds, and open it to write.

    The file's mode is `mode` less the umask.

    Raises:
        FileExistsError: Every name tried is taken.

    """
    prefix = f".{target.name}"
    attempt = 0
    while attempt < _SIBLING_ATTEMPTS:
        tag = f"{os.getpid()}" if attempt == 0 else f"{os.getpid()}.{attempt}"
        temporary = target.with_name(f"{prefix}.{tag}.tmp")
        try:
            # O_EXCL: a file or a link already at the name is not this run's to write.
            return os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), temporary
        except FileExistsError:
            attempt += 1
        except OSError as exc:
            if exc.errno != errno.ENAMETOOLONG or prefix == ".scribe":
                raise
            # An output's name near the length limit leaves no room for the suffix.
            prefix = ".scribe"
    raise FileExistsError(errno.EEXIST, "no free temporary name", str(target.parent))


def _has_access_acl(file: int | Path) -> bool:
    """Whether `file` carries a POSIX access ACL, which can let in whom its mode does not show."""
    if sys.platform != "linux":
        return False
    try:
        os.getxattr(file, "system.posix_acl_access")
    except OSError as exc:
        if exc.errno in {errno.ENODATA, errno.ENOTSUP}:
            return False
        raise
    return True


def _same_access(descriptor: int, existing: os.stat_result, target: Path) -> bool:
    """Whether the new file at `descriptor` lets in whom the file at `target` does, mode aside."""
    made = os.fstat(descriptor)
    return (
        (made.st_uid, made.st_gid) == (existing.st_uid, existing.st_gid)
        and not _has_access_acl(descriptor)
        and not _has_access_acl(target)
    )


def _rewrite(path: Path, text: str, existing: os.stat_result | None) -> None:
    """Write `text` into the file at `path` itself, which `existing` describes.

    A write that fails puts the file's bytes and times back: call-sweep counts
    an output newer than its recording as done.
    """
    if not _HELD_ORIGINALS.get():
        # Written by name: a file moved from `path` meanwhile keeps its bytes.
        if existing is None:
            path.write_text(text, encoding="utf-8")
            return
        previous = path.read_bytes()
        try:
            path.write_text(text, encoding="utf-8")
        except OSError:
            path.write_bytes(previous)
            os.utime(path, ns=(existing.st_atime_ns, existing.st_mtime_ns))
            raise
        return
    # Opened untruncated and looked at as opened: a link made at `path` since the caller looked
    # can lead to an original call-finish holds, and only the file looked at is written.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT if existing is None else os.O_RDWR, 0o666)
    try:
        _refuse_held(path, descriptor)
        previous = b""
        if existing is not None:
            with os.fdopen(descriptor, "rb", closefd=False) as handle:
                previous = handle.read()
        try:
            _put_bytes(descriptor, text.encode("utf-8"))
        except OSError:
            if existing is not None:
                _put_bytes(descriptor, previous)
                os.utime(descriptor, ns=(existing.st_atime_ns, existing.st_mtime_ns))
            raise
    finally:
        os.close(descriptor)


def _put_bytes(descriptor: int, data: bytes) -> None:
    """Make the file open at `descriptor` hold `data` and nothing else."""
    os.ftruncate(descriptor, 0)
    os.lseek(descriptor, 0, os.SEEK_SET)
    view = memoryview(data)
    while view:
        view = view[os.write(descriptor, view) :]


def _write_artifact(path: Path, text: str) -> None:
    """Write `text` over `path` whole: a write that fails leaves `path` as it was."""
    try:
        existing: os.stat_result | None = path.stat()
    except FileNotFoundError:
        existing = None
    # A FIFO or a device takes the text as a stream, which replacing it would end.
    if existing is not None and not stat.S_ISREG(existing.st_mode):
        if not _HELD_ORIGINALS.get():
            path.write_text(text, encoding="utf-8")
            return
        # Opened untruncated and looked at as opened: a link changed since the look above can
        # lead to an original call-finish holds.
        descriptor = os.open(path, os.O_WRONLY)
        try:
            _refuse_held(path, descriptor)
            # A file put in the device's place takes the text alone, as a truncating open leaves it.
            if stat.S_ISREG(os.fstat(descriptor).st_mode):
                os.ftruncate(descriptor, 0)
            with os.fdopen(descriptor, "w", encoding="utf-8", closefd=False) as stream:
                stream.write(text)
        finally:
            os.close(descriptor)
        return
    # A link keeps pointing where it did; its target takes the text.
    target = _destination(path)
    _refuse_held(path, target)
    if existing is not None:
        # A rename never asks whether the file itself may be written, as a write does.
        os.close(os.open(target, os.O_WRONLY))
    # No more readable while it fills than the file it replaces; a new one takes the umask.
    mode = 0o666 if existing is None else stat.S_IMODE(existing.st_mode) & 0o777
    try:
        descriptor, temporary = _new_sibling(target, mode)
    except PermissionError:
        # A directory that takes no new file can still hold a writable output.
        _rewrite(target, text, existing)
        return
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            replacing = existing is None or _same_access(descriptor, existing, target)
            if replacing:
                handle.write(text)
        if not replacing:
            # A new file cannot take another owner's or group's place, or an ACL's.
            _rewrite(target, text, existing)
            temporary.unlink(missing_ok=True)
            return
        if existing is not None:
            temporary.chmod(stat.S_IMODE(existing.st_mode))
        # Looked at again: a link made at `path` during the write names a held original.
        _refuse_held(path)
        temporary.replace(target)
    # A temporary that cannot be removed must not hide what ended the write, such as a refusal.
    except BaseException:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise


def _stamp_of(input_path: Path, transcript: Transcript, digest: str) -> str:
    """Return the merge stamp of the markdown of a call's ".merged.json", else "".

    call-sweep reads it to tell which merge the markdown renders. `digest` is the input's sha256.
    """
    merged = transcript.tracks is not None and input_path.name.endswith(".merged.json")
    return merge_stamp(digest) if merged else ""


def _write_turn_artifacts(
    plan: OutputPlan,
    fifos: Mapping[str, int],
    directory: Path,
    formats: list[Format],
    built: Transcript,
    relabeled: tuple[Relabeling, ClaudeCliBackend] | None,
    naming: dict[str, object] | None,
    *,
    words: int,
    stamp: str,
) -> None:
    def put(label: str, text: str) -> None:
        # exists() follows a link, so a target moved away is not created through it either.
        if (
            _SKIP_ABSENT_CAPTIONS.get()
            and label in (Format.srt, Format.vtt)
            and not plan[label].exists()
        ):
            return
        # A FIFO output is written through the descriptor held since its proof.
        if label not in fifos:
            _write_artifact(plan[label], text)
            return
        with os.fdopen(fifos[label], "w", encoding="utf-8", closefd=False) as stream:
            stream.write(text)

    try:
        if Format.json in formats:
            put(Format.json, built.model_dump_json(indent=2) + "\n")
        if Format.srt in formats:
            put(Format.srt, to_srt(built))
        if Format.vtt in formats:
            put(Format.vtt, to_vtt(built))
        # After the captions: call-sweep reads it as done, so a failed caption write is retried.
        if Format.md in formats:
            put(Format.md, stamp + to_markdown(built))
        if relabeled is not None:
            put(
                _SPEAKERS_SIDECAR,
                _speakers_metadata(*relabeled, words=words, naming=naming),
            )
    except OSError as exc:
        _fail(InputValidationError(f"cannot write artifacts to {directory}: {exc}"))
    # A refusal by the writer, such as an output linked to an original call-finish holds.
    except AppError as exc:
        _fail(exc)


def _finish_speakers(
    result: Relabeling, backend: ClaudeCliBackend, *, words: int, printed: bool
) -> None:
    if printed:
        # No sidecar beside printed markdown, so its provenance goes here.
        typer.echo(_report_speakers(result, backend, words=words), err=True)
    if result.failed:
        listed = ", ".join(str(index) for index in result.failed)
        typer.echo(
            f"scribe: the speaker pass failed on {len(result.failed)} of {len(result.chunks)} "
            f"chunks ({listed}); their words keep the diarizer's speakers",
            err=True,
        )
    if len(result.failed) == len(result.chunks):
        raise typer.Exit(_EXIT_NO_CHUNK)


def _one_track(transcript: Transcript, described: str) -> Transcript:
    """Refuse a merged transcript, whose tracks only `scribe turns` keeps apart."""
    if transcript.tracks is not None:
        raise InputValidationError(
            f"{described} merges two tracks, which only `scribe turns` keeps apart"
        )
    return transcript


def _noted(
    transcript: Transcript, path: Path
) -> tuple[list[tuple[float, float]], dict[str, list[tuple[float, float]]]]:
    """The spans the reading copy notes recovered speech in, and any speaker's own.

    A merged transcript keeps each track's apart: the mic track's label takes
    the mic's spans, and every other turn the app's.
    """
    if transcript.tracks is None:
        return fill_ranges(transcript.engine, path), {}
    mic = fill_ranges(transcript.engine, path, key=MIC_FILL)
    labels = [track.label for track in transcript.tracks if track.role == "mic"]
    return fill_ranges(transcript.engine, path, key=APP_FILL), {
        label: mic for label in labels if label is not None
    }


def _turns_input(path: Path) -> Transcript:
    """Load a transcript and insist its turns are filled."""
    transcript = Transcript.load(path)
    if not transcript.turns:
        raise InputValidationError(f"{path} has no turns; run `scribe turns` on it first")
    for turn in transcript.turns:
        _reject_line_break(turn.speaker, f"a turn speaker in {path}")
    return transcript


def _reject_line_break(label: str, where: str) -> None:
    """Refuse a speaker label holding a line break: no one line carries it whole."""
    if label and label.splitlines() != [label]:
        raise InputValidationError(f"{where} holds a line break: {label!r}")


def _pairs(items: list[str], path: Path | None, *, option: str, file_option: str) -> dict[str, str]:
    """Merge a KEY=VALUE file with repeated flags, the flags winning."""
    pairs = {} if path is None else read_pairs_file(path, file_option)
    pairs.update(parse_pairs(items, option))
    return pairs


def _clean_destination(input_path: Path, out: Path | None) -> Path:
    if out is not None:
        return out
    return input_path.with_name(f"{input_path.stem.removesuffix('.turns')}.clean.md")


def _sidecar(destination: Path) -> Path:
    # Derived from the OUTPUT, so an --out pointing elsewhere leaves nothing at
    # all beside the input.
    return destination.with_name(f"{destination.stem.removesuffix('.clean')}.cleanup.json")


def _write_text(path: Path, text: str) -> None:
    try:
        path.write_text(text, encoding="utf-8")
    # ValueError too: text the filesystem encoding cannot represent fails here,
    # not at the render.
    except (OSError, ValueError) as exc:
        raise InputValidationError(f"cannot write {path}: {exc}") from exc


def _write_sidecar(
    path: Path,
    result: CleanResult,
    diff: NumberDiff,
    fidelity: Fidelity,
    backend: ClaudeCliBackend,
) -> None:
    metadata = {
        "backend": backend.name,
        "model": backend.model,
        "prompt_version": CLEANUP_PROMPT_VERSION,
        "chunks": result.chunks,
        "truncated_chunks": result.truncated_chunks,
        "malformed_chunks": [item.model_dump() for item in result.malformed_chunks],
        "emptied_turns": result.emptied_turns,
        "stripped_labels": result.stripped_labels,
        # Metadata only: the replies' text would make this a second copy of the
        # recording, and the prompts would make it a copy of the input.
        "completions": [item.model_dump(exclude={"text"}) for item in result.completions],
        "numbers_checked": diff.checked,
        "numbers_missing": diff.missing,
        "numbers_reduced": diff.reduced,
        "numbers_added": diff.added,
        "fidelity": fidelity.model_dump(),
    }
    _write_text(path, json.dumps(metadata, indent=2) + "\n")


@app.command()
def cleanup(
    input_path: Path = typer.Argument(
        ..., metavar="INPUT.turns.json", help="Transcript JSON whose turns are already built."
    ),
    out: Path | None = typer.Option(
        None, "--out", help="Markdown to write. Default: INPUT's stem plus .clean.md, beside it."
    ),
    curated: Path | None = typer.Option(
        None,
        "--curated",
        help="Also write a reading copy here: each turn under its speaker and start time.",
    ),
    front: Path | None = typer.Option(
        None, "--front", help="File whose text opens the --curated copy, copied as written."
    ),
    model: str = typer.Option(
        DEFAULT_CLEANUP_MODEL, "--model", help="Model the cleanup backend is asked for."
    ),
    speaker: list[str] = typer.Option(
        [], "--speaker", help='Rename a speaker, as "Speaker 1=Ann Lee". Repeat for more.'
    ),
    speakers_file: Path | None = typer.Option(
        None, "--speakers-file", help="File of Speaker=Name lines; # comments and blanks skipped."
    ),
    glossary: list[str] = typer.Option(
        [], "--glossary", help='Correct an ASR garble, as "ackme=Acme". Repeat for more.'
    ),
    glossary_file: Path | None = typer.Option(
        None, "--glossary-file", help="File of wrong=right lines; # comments and blanks skipped."
    ),
    context: str | None = typer.Option(
        None, "--context", help="Background on the recording. Never added to the transcript."
    ),
    title: str | None = typer.Option(
        None, "--title", help="Title for the provenance header. Default: the input's stem."
    ),
    max_budget_usd: float = typer.Option(
        DEFAULT_MAX_BUDGET_USD,
        "--max-budget-usd",
        help="Ceiling for ONE backend call, not for the run. The floor is about $0.10 a call.",
    ),
    chunk_words: int = typer.Option(
        DEFAULT_CHUNK_WORDS,
        "--chunk-words",
        min=1,
        help="Words per chunk; each chunk is one call.",
    ),
    allow_number_drift: bool = typer.Option(
        False,
        "--allow-number-drift",
        help="Still exit 0 when a number went missing, changed or was added.",
    ),
    allow_speaker_moves: bool = typer.Option(
        False,
        "--allow-speaker-moves",
        help="Still exit 0 when cleanup put words under another speaker.",
    ),
) -> None:
    """Clean up a transcript's turns with an LLM, checking numbers and speakers survive.

    Needs the `claude` CLI on PATH, on its own subscription auth. Writes the
    cleaned markdown and a metadata sidecar beside it. Exit 3 means a number
    went missing, changed or was added, a word ended up under another speaker than the
    one who said it, or a chunk's reply was malformed and the chunk kept its
    input text uncleaned; both files are written anyway. Content words
    changed beyond the edits cleanup is asked to make are warned about and
    recorded in the sidecar, without changing the exit.
    A bad input or a backend failure exits 2.
    """
    # stdout carries only the output path; unconfigured, structlog prints there.
    configure()
    try:
        if front is not None and curated is None:
            raise InputValidationError("--front needs --curated")
        transcript = _turns_input(input_path)
        speaker_key = _pairs(
            speaker, speakers_file, option="--speaker", file_option="--speakers-file"
        )
        for name in speaker_key.values():
            _reject_line_break(name, "a --speaker name")
        request = CleanupRequest(
            turns=transcript.turns,
            speaker_key=speaker_key,
            glossary=_pairs(
                glossary, glossary_file, option="--glossary", file_option="--glossary-file"
            ),
            context=context,
        )
        front_text = None if front is None else read_front(front)
        # Only the reading copy reads the fill record, so a malformed one fails
        # only a run that writes it.
        ranges, by_speaker = ([], {}) if curated is None else _noted(transcript, input_path)
        destination = _clean_destination(input_path, out)
        # Planned before a backend call is paid for. The input transcript is a
        # paid transcription's output and nothing else holds a copy.
        inputs = {"the input transcript": input_path}
        if speakers_file is not None:
            inputs["the --speakers-file"] = speakers_file
        if glossary_file is not None:
            inputs["the --glossary-file"] = glossary_file
        if front is not None:
            inputs["the --front file"] = front
        inputs.update(_recording_inputs(transcript.source))
        outputs = {"--out": destination, "sidecar": _sidecar(destination)}
        if curated is not None:
            outputs["--curated"] = curated
        plan = plan_outputs(outputs, inputs)
        prove_writable(plan)
        backend = ClaudeCliBackend(model=model, max_budget_usd=max_budget_usd, disable_tools=True)
        result = clean(request, backend, max_words=chunk_words)
        diff = verify_numbers(
            "\n\n".join(turn.text for turn in request.turns),
            strip_speaker_labels(result.text, final_speakers(request)),
            glossary=request.glossary,
        )
        fidelity = check_fidelity(request, result.text, max_words=chunk_words)
        header = provenance_header(
            title=title or input_path.stem.removesuffix(".turns"),
            source=transcript.source,
            engine=transcript.engine,
            backend_name=backend.name,
            backend_model=backend.model,
            speaker_key=request.speaker_key,
            number_diff=diff,
            generated_at=datetime.now(UTC),
        )
        _write_text(plan["--out"], header + result.text)
        _write_sidecar(plan["sidecar"], result, diff, fidelity, backend)
        # Rendered from the kept turns, not from the markdown: a turn's text
        # can hold blank lines, so the markdown does not split back into turns.
        if curated is not None:
            _write_text(
                plan["--curated"],
                render_curated(request, result.kept, ranges, front_text, by_speaker=by_speaker),
            )
    except AppError as exc:
        _fail(exc)

    _report_replies(result)
    _report_numbers(diff)
    _report_fidelity(fidelity)
    typer.echo(str(plan["--out"]))
    if (
        result.truncated_chunks
        or (diff.drifted and not allow_number_drift)
        or (fidelity.moved_words and not allow_speaker_moves)
    ):
        raise typer.Exit(3)


def _report_numbers(diff: NumberDiff) -> None:
    if diff.missing:
        listed = ", ".join(diff.missing[:_MISSING_SHOWN])
        typer.echo(
            f"scribe: {len(diff.missing)} number(s) did not survive cleanup: {listed}", err=True
        )
    if diff.reduced:
        listed = ", ".join(diff.reduced[:_MISSING_SHOWN])
        new = ", ".join(diff.added[:_MISSING_SHOWN])
        typer.echo(
            f"scribe: {len(diff.reduced)} number(s) appear fewer times after cleanup: {listed}"
            + (f"; new after cleanup: {new}" if diff.added else ""),
            err=True,
        )
    if diff.added and not diff.reduced:
        new = ", ".join(diff.added[:_MISSING_SHOWN])
        typer.echo(f"scribe: {len(diff.added)} number(s) new after cleanup: {new}", err=True)


def _report_replies(result: CleanResult) -> None:
    for item in result.malformed_chunks[:_MISSING_SHOWN]:
        # Only a reply stopped at the output limit is helped by smaller chunks.
        advice = "; lower --chunk-words" if item.cause == "max_tokens" else ""
        typer.echo(
            f"scribe: chunk {item.chunk} {_MALFORMED[item.cause]} ({item.cause}); "
            f"its input text is kept uncleaned{advice}",
            err=True,
        )
    if len(result.malformed_chunks) > _MISSING_SHOWN:
        typer.echo(
            f"scribe: {len(result.malformed_chunks) - _MISSING_SHOWN} more chunk(s) kept their "
            "input text uncleaned; the sidecar names each",
            err=True,
        )


def _report_fidelity(fidelity: Fidelity) -> None:
    if fidelity.moved_words:
        listed = "; ".join(
            f'turn {span.turn} {span.from_speaker} to {span.to_speaker} "{span.words}"'
            for span in fidelity.moved_spans[:_MOVES_SHOWN]
        )
        typer.echo(
            f"scribe: {fidelity.moved_words} word(s) moved to another speaker in cleanup: {listed}",
            err=True,
        )
    if fidelity.content_edit_words:
        typer.echo(
            f"scribe: {fidelity.content_edit_words} content word(s) changed in cleanup "
            f"({fidelity.content_edits_per_1000} per 1,000); spans are in the sidecar",
            err=True,
        )


@app.command()
def schema() -> None:
    """Print the `Transcript` JSON schema."""
    typer.echo(json.dumps(Transcript.model_json_schema(), indent=2))


def _voter(path: Path, role: str, *, ordered: bool) -> Transcript:
    """Load one of `vote`'s inputs, insisting on words, in start order if `ordered`."""
    transcript = _one_track(Transcript.load(path), f"{role} {path}")
    words = transcript.words
    if not words:
        raise InputValidationError(f"{role} {path} has no words")
    # The aligner walks a hypothesis in start order and would misalign it silently.
    if ordered and (index := first_decrease(words)) is not None:
        raise InputValidationError(
            f"{role} {path} word {index} starts at {words[index].start} s, before word "
            f"{index - 1} at {words[index - 1].start} s; word starts must not decrease"
        )
    return transcript


def _one_recording(*loaded: tuple[str, Path, Transcript]) -> None:
    """Refuse inputs that record different audio sha256; one without a sha256 is not compared."""
    first: tuple[str, Path, str] | None = None
    for role, path, transcript in loaded:
        digest = transcript.source.sha256
        if not digest:
            continue
        if first is None:
            first = (role, path, digest)
        elif digest != first[2]:
            raise InputValidationError(
                f"{role} {path} was made from other audio than {first[0]} {first[1]}: "
                "their sha256 differ"
            )


@contextmanager
def _proven_outputs(plan: OutputPlan) -> Generator[Mapping[str, int]]:
    """Prove `plan`'s outputs writable, and hold each FIFO among them open while the body runs.

    Yields each FIFO's descriptor by label, for the body to write through. A
    FIFO is opened once, and that open is its proof: a close is end of file to
    a reader already waiting on it, and reopened, a FIFO whose reader has left
    blocks its writer.

    Raises:
        InputValidationError: A FIFO among the outputs has no reader, or
            prove_writable refuses another output.

    """
    held: dict[str, int] = {}
    try:
        for label, path in plan.paths.items():
            try:
                fifo = stat.S_ISFIFO(path.stat().st_mode)
            # Nothing there yet, or nothing that can be looked up: prove_writable judges both.
            except OSError:
                continue
            if not fifo:
                continue
            try:
                held[label] = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
                # Blocking for the write: a transcript larger than the pipe waits for the reader.
                os.set_blocking(held[label], True)
                fifo = stat.S_ISFIFO(os.fstat(held[label]).st_mode)
            # Refused here, not left to prove_writable: a reader that came after
            # this open would take that one's close for end of file.
            except OSError as exc:
                raise InputValidationError(f"cannot write {path}: {exc}") from exc
            # A file put in the FIFO's place since the look is replaced through
            # its path; this descriptor would keep the file's longer tail.
            if not fifo:
                os.close(held.pop(label))
        prove_writable(
            OutputPlan({label: path for label, path in plan.paths.items() if label not in held})
        )
        yield held
    finally:
        for descriptor in held.values():
            os.close(descriptor)


def _open_special(path: Path) -> int | None:
    """Open `path` for writing when it exists and is not a regular file; else None."""
    try:
        # Non-blocking: a FIFO put at `path` during the run may have no reader. Neither
        # created nor truncated: an absent or regular output is replaced whole instead.
        descriptor = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    if stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        return None
    return descriptor


def _write_whole(text: str, path: Path) -> int | None:
    """Write `text` over `path` whole: a write that fails leaves `path` as it was.

    Returns None, or, replacing nothing, an open special file found at `path` after the write.
    """
    target = path.resolve()
    _refuse_held(path, target)
    # Not named for `target`: a name near the limit would have no room for a longer one.
    temporary = target.with_name(f".{secrets.token_hex(8)}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            mode: int | None = None
            with suppress(FileNotFoundError):
                mode = stat.S_IMODE(target.stat().st_mode)
                # The umask's mode would otherwise replace the file's own.
                os.fchmod(descriptor, mode)
            stream.write(text)
            stream.flush()
            if mode is not None:
                # Set again: the write clears a set-user-ID or set-group-ID bit.
                os.fchmod(descriptor, mode)
        # Looked at again: a FIFO put at the path during the write takes the transcript.
        special = _open_special(target)
        if special is None:
            _refuse_held(path)
            temporary.replace(target)
        return special
    finally:
        temporary.unlink(missing_ok=True)


def _dump(transcript: Transcript, path: Path, fifo: int | None) -> None:
    """Write `transcript` to `path` as Transcript.dump does, through `fifo` if one is held."""
    text = transcript.model_dump_json(indent=2) + "\n"
    descriptor = _open_special(path) if fifo is None else fifo
    if descriptor is None:
        descriptor = _write_whole(text, path)
        if descriptor is None:
            return
    with os.fdopen(descriptor, "w", encoding="utf-8", closefd=fifo is None) as stream:
        os.set_blocking(descriptor, True)
        stream.write(text)


@app.command()
def vote(
    backbone_path: Path = typer.Argument(
        ..., metavar="BACKBONE", help="Transcript whose words are kept, in order, as the slots."
    ),
    primary_path: Path = typer.Argument(
        ...,
        metavar="PRIMARY",
        help="Hypothesis a changed word takes its spelling from, and an inserted word its times.",
    ),
    secondary_path: Path = typer.Argument(
        ..., metavar="SECONDARY", help="The second hypothesis voting with PRIMARY."
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Where to write the result. Default: BACKBONE's name ending .voted.json, beside it.",
    ),
) -> None:
    """Vote three transcripts of one recording into one, word by word.

    A BACKBONE word changes only to a token PRIMARY and SECONDARY agree on,
    and keeps its times and speaker. Words both place in a gap between
    BACKBONE's words are inserted, with PRIMARY's times and the speaker of the
    nearest BACKBONE word; 3 or more in a row inside a pause of 2 s or more in
    BACKBONE's words, where it may have dropped another speaker's turn, get no
    speaker ("Speaker ?" in `scribe turns`). Nothing is deleted, fillers are never
    introduced, and a run of only backchannels ("yeah", "okay") that stands alone, after a
    sentence end or a pause of 0.3 s or more, is not inserted.

    PRIMARY's and SECONDARY's word starts must not decrease; their speakers
    are ignored. The result has no turns: run `scribe turns` on it next.
    """
    try:
        backbone = _voter(backbone_path, "BACKBONE", ordered=False)
        primary = _voter(primary_path, "PRIMARY", ordered=True)
        secondary = _voter(secondary_path, "SECONDARY", ordered=True)
        _one_recording(
            ("BACKBONE", backbone_path, backbone),
            ("PRIMARY", primary_path, primary),
            ("SECONDARY", secondary_path, secondary),
        )
        destination = sibling(backbone_path, ".voted.json") if out is None else out
        plan = plan_outputs(
            {"--out": destination},
            {"BACKBONE": backbone_path, "PRIMARY": primary_path, "SECONDARY": secondary_path},
        )
        with _proven_outputs(plan) as fifos:
            _prove_room(plan["--out"])
            voted = vote_transcripts(backbone, primary, secondary)
            try:
                _dump(voted, plan["--out"], fifos.get("--out"))
            # ValueError too: `model_dump_json` raises PydanticSerializationError, a
            # ValueError, on text that UTF-8 cannot encode.
            except (OSError, ValueError) as exc:
                raise InputValidationError(
                    f"cannot write transcript to {plan['--out']}: {exc}"
                ) from exc
    except AppError as exc:
        _fail(exc)

    typer.echo(str(plan["--out"]))


def _track_file(path: Path, role: str) -> TrackFile:
    """Load one of `merge`'s inputs, insisting on one track, and hash it."""
    # One read, so the hash is of the bytes parsed even if the file is replaced.
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise InputValidationError(f"cannot read transcript {path}: {exc}") from exc
    transcript = Transcript.parse(raw, path)
    if transcript.tracks is not None:
        raise InputValidationError(f"{role} {path} merges two tracks already")
    return TrackFile(transcript, path, hashlib.sha256(raw).hexdigest())


@app.command()
def merge(
    mic_path: Path = typer.Argument(
        ..., metavar="MIC", help="Transcript of the operator's microphone."
    ),
    app_path: Path = typer.Argument(..., metavar="APP", help="Transcript of the call app's audio."),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Where to write the result. Default: MIC's name ending .merged.json, beside it.",
    ),
    me: str = typer.Option(DEFAULT_ME, "--me", help="The label of the operator's turns."),
    offset: float = typer.Option(
        0.0, "--offset", metavar="SECONDS", help="How much later MIC runs than APP."
    ),
) -> None:
    """Merge the two sides of a call, each transcribed on its own, into one transcript.

    Every APP word is kept as it is. Every MIC word is kept under the label
    --me, unless it is the far side leaking into the microphone: a MIC word
    goes when an APP word of the same text, not already answering for
    another, starts within 0.25 s of it once --offset is taken off (rule
    bleed-1). The offset applied is never measured from the words: stems
    recorded together sit well inside 0.25 s, so the default 0 fits them, and
    stems from elsewhere need their offset given. When MIC words repeat APP
    words at a steady offset other than the one applied, a second stderr line
    names it; merge does not apply it. Nothing is retimed. The result
    keeps each input's fill ranges that still hold its words, apart, for
    `cleanup --curated`, but not their pick records: each input's own
    disputes list stays the place to read those.

    When one side is wordless, the result is the other side's words, and a
    line before the summary names the wordless side. That side was muted or
    missed by the recording, as when the call app's audio was not captured.

    stdout is the path written; stderr has one summary line, naming the offset
    applied. Exit 2, before anything is written: an --offset that is not a
    finite number; a --me that reads like a speaker label; an input that is
    unreadable, not a transcript, merged already or without a duration; MIC
    and APP both without words; MIC and APP holding one transcript; durations
    more than 2 s apart; or an --out that cannot be written. Run `scribe turns`
    on the result next.
    """
    try:
        if not math.isfinite(offset):
            raise InputValidationError(f"--offset {offset} is not a finite number of seconds")
        # The app side's speakers are labeled "Speaker N", or "Speaker ?" where unattributed;
        # cleanup's fidelity check reads a label with spaces, `*` and `:` stripped.
        if looks_like_label(me.strip(" \t*:")):
            raise InputValidationError(f"--me {me!r} looks like a speaker label")
        mic_file, app_file = _track_file(mic_path, "MIC"), _track_file(app_path, "APP")
        if not mic_file.transcript.words and not app_file.transcript.words:
            raise InputValidationError(f"MIC {mic_path} and APP {app_path}: neither has words")
        # A transcript merged with its own copy would lose every keyed mic word as bleed.
        if mic_file.sha256 == app_file.sha256:
            raise InputValidationError(f"MIC {mic_path} and APP {app_path} are one transcript")
        mic_s, app_s = mic_file.transcript.duration, app_file.transcript.duration
        # The last word's end is no stand-in: either side can fall silent long before the call ends.
        if mic_s is None or app_s is None:
            role, path = ("MIC", mic_path) if mic_s is None else ("APP", app_path)
            raise InputValidationError(
                f"{role} {path} records no duration, so it cannot be shown to be a side of one call"
            )
        if abs(mic_s - app_s) > MAX_SKEW_S:
            raise InputValidationError(
                f"MIC {mic_path} lasts {mic_s:.1f} s and APP {app_path} {app_s:.1f} s, "
                f"more than {MAX_SKEW_S} s apart: not two sides of one call"
            )
        destination = sibling(mic_path, ".merged.json") if out is None else out
        plan = plan_outputs({"--out": destination}, {"MIC": mic_path, "APP": app_path})
        with _proven_outputs(plan) as fifos:
            _prove_room(plan["--out"])
            merged = merge_tracks(mic_file, app_file, me=me, offset=offset)
            try:
                _dump(merged.transcript, plan["--out"], fifos.get("--out"))
            except (OSError, ValueError) as exc:
                raise InputValidationError(
                    f"cannot write transcript to {plan['--out']}: {exc}"
                ) from exc
    except AppError as exc:
        _fail(exc)

    for role, side in (("MIC", mic_file), ("APP", app_file)):
        if not side.transcript.words:
            _warn_or_drop(
                f"{role} {side.path} has no words; merged the other side's words alone",
                ask_room=False,
            )
    _report_merge(merged)
    # The path goes first: the offset line may use up the room left in an output they share.
    try:
        typer.echo(str(plan["--out"]))
    finally:
        _report_skew(merged)


def _report_merge(merged: Merged) -> None:
    words = merged.transcript.words
    kept = sum(word.track == MIC for word in words)
    runs = "/".join(str(count) for count in count_runs(merged.dropped))
    _warn_or_drop(
        f"merged {len(words) - kept} app words and {kept} of {kept + len(merged.dropped)} mic "
        f"words; {len(merged.dropped)} mic words dropped as {BLEED_RULE} copies, by run length "
        f"1/2/3+: {runs}; offset {merged.offset:+.3f} s, from --offset",
        ask_room=False,
    )


def _report_skew(merged: Merged) -> None:
    if merged.skew is not None:
        _warn_or_drop(
            f"the mic repeats the app at offset {merged.skew:+z.2f} s, not the one applied, so "
            f"the far side's words may stand as yours; merge again with --offset {merged.skew:z.2f}"
        )


def _report_fill(fill: Fill) -> None:
    for run in fill.retimed:
        _warn(moved(run))
    for span in fill.filled:
        _warn(
            f"filled {clock(span.start)}-{clock(span.end)} "
            f"({span.words} words from Parakeet, no speaker)"
        )
    for span in fill.unresolved:
        _warn(possible_drop(span.start, span.end))
    _warn(f"cross-check: {describe(fill)}")


@app.command(name="fill")
def fill_command(
    transcript_path: Path = typer.Argument(
        ..., metavar="TRANSCRIPT", help="Transcript whose holes are filled; its words all stay."
    ),
    reference_path: Path = typer.Argument(
        ..., metavar="REFERENCE", help="Transcript of the same audio, as `scribe parakeet` writes."
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Where to write the result. Default: TRANSCRIPT's name ending .filled.json.",
    ),
) -> None:
    """Fill holes in a transcript's words with the words a reference heard there.

    First, where 3 or more TRANSCRIPT words in a row are each more than 2 s
    from the REFERENCE word their text lines up with, they move to REFERENCE's
    times, held between the words around them, and each run moved is printed.
    Words said again near where REFERENCE heard them stay, and so does every
    word when TRANSCRIPT's are not in start order. A TRANSCRIPT filled before
    is not re-timed again, even against a different REFERENCE.

    A hole is a stretch of at least 2 s with no word, the start and end of the
    audio included; a word counts for at most its first 2 s. A hole is filled
    when REFERENCE has 3 words or more there, fillers aside, that TRANSCRIPT
    lacks within 8 s of it: every REFERENCE word from the first such word to
    the last goes in, with REFERENCE's times and no speaker. Every TRANSCRIPT
    word is kept, in order, with its text and speaker. A 30 s window where
    REFERENCE has 20 such words and no hole took them is printed as possible
    dropped speech.

    The result has no turns: run `scribe turns` on it next, which labels the
    filled words "Speaker ?" when the others have speakers.

    A REFERENCE made from other audio than TRANSCRIPT (their recorded sha256
    differ) is refused, with exit 2; an input with no sha256 is not compared.
    """
    try:
        transcript = _one_track(Transcript.load(transcript_path), f"TRANSCRIPT {transcript_path}")
        # Its turns would go stale with no words left to rebuild them from.
        if transcript.turns and not transcript.words:
            raise InputValidationError(f"{transcript_path} has turns but no words to fill between")
        reference = _one_track(Transcript.load(reference_path), f"REFERENCE {reference_path}")
        _one_recording(
            ("TRANSCRIPT", transcript_path, transcript), ("REFERENCE", reference_path, reference)
        )
        destination = sibling(transcript_path, ".filled.json") if out is None else out
        plan = plan_outputs(
            {"--out": destination},
            {
                "TRANSCRIPT": transcript_path,
                "REFERENCE": reference_path,
                **_recording_inputs(transcript.source),
            },
        )
        with _proven_outputs(plan) as fifos:
            _prove_room(plan["--out"])
            filled, fill = fill_holes(transcript, reference)
            try:
                _dump(filled, plan["--out"], fifos.get("--out"))
            except (OSError, ValueError) as exc:
                raise InputValidationError(
                    f"cannot write transcript to {plan['--out']}: {exc}"
                ) from exc
    except AppError as exc:
        _fail(exc)

    _report_fill(fill)
    typer.echo(str(plan["--out"]))


def _unpicked(picked: Sequence[Side], delivered: Sequence[Side]) -> str:
    """Name the words held where no model picked: the transcript's, save any the ears flipped."""
    flipped = sum(
        was == "failed" and now != was for was, now in zip(picked, delivered, strict=True)
    )
    held = "the transcript's words"
    return f"{held} save {flipped} the third ear flipped to the reference's" if flipped else held


def _report_pick(
    picking: Picking,
    model: str,
    version: str = PICK_PROMPT_VERSION,
    replayed: Path | None = None,
    delivered: Sequence[Side] | None = None,
) -> None:
    picked = picking.picked
    unpicked = _unpicked(picked, picked if delivered is None else delivered)
    counts = (
        f"the reference's reading at {picked.count('reference')} of "
        f"{len(picked)} disputed spots ({picked.count('unsure')} unsure)"
    )
    line = (
        f"scribe: picked {counts} with {model}, prompt {version}"
        if replayed is None
        else f"scribe: replayed the sides {replayed} records, asking no model: {counts}, "
        f"as {model} picked them with prompt {version}"
    )
    # A replay has no chunk, so no failed-chunk line counts the spots no model picked.
    if replayed is not None and (failed := picked.count("failed")):
        line += f"; {failed} recorded failed, keeping {unpicked}"
    if guarded := picked.count("guarded"):
        line += (
            f"; {guarded} guarded, keeping the transcript's words where the reading "
            f"picked is {GUARDED_DROP} or more words shorter"
        )
    if restored := picked.count("restored"):
        line += (
            f"; {restored} restored, putting in the reference's words where they are "
            f"{RESTORED_ADD} or more words longer than the transcript's"
        )
    typer.echo(line, err=True)
    if picking.failed:
        listed = ", ".join(str(chunk.index) for chunk in picking.failed)
        spots = sum(len(chunk.spots) for chunk in picking.failed)
        typer.echo(
            f"scribe: the pick failed on {len(picking.failed)} of {len(picking.chunks)} chunks "
            f"({listed}); their {spots} spots keep {unpicked}",
            err=True,
        )


def _replayed(
    path: Path, recording: str | None, *, hearing_without_names: bool = False
) -> tuple[list[tuple[float, float, str, str, Side]], str, str, int]:
    """Read the spots and sides PICKED records, and the model, prompt and background behind them.

    Each side is the pick's own: where the ears flipped a spot, not the one
    delivered. `recording` is the inputs' audio sha256, if they record one.
    """
    picked = Transcript.load(path)
    # A pick of another recording can hold the same spots to the word.
    if recording and picked.source.sha256 and picked.source.sha256 != recording:
        raise InputValidationError(
            f"PICKED {path} was made from other audio than these inputs: their sha256 differ"
        )
    record: list[tuple[float, float, str, str, Side]] = pick_record(picked, path)
    own = third_ear.own_sides(picked, path)
    if own is not None:
        if len(own) != len(record):
            raise InputValidationError(
                f"--sides-from {path}: its ear_record holds {len(own)} spots "
                f"where its pick_record holds {len(record)}"
            )
        # The ears never see the names: without them they flip such a spot again.
        if hearing_without_names and third_ear.context_kept(picked, path):
            raise InputValidationError(
                f"--sides-from {path}: its ears kept a spot for a name of --names; "
                "give those --names with --audio"
            )
        record = [(*row[:4], side) for row, side in zip(record, own, strict=True)]
    try:
        by = PickedBy.model_validate(picked.engine.params)
    except ValidationError as exc:
        first = exc.errors()[0]
        key = first["loc"][0]
        raise InputValidationError(
            f"--sides-from {path} names no {key}"
            if first["type"] == "missing"
            else f"--sides-from {path} has a malformed {key}: {first['msg']}"
        ) from exc
    return record, by.pick_model, by.pick_prompt_version, by.pick_context_chars


def _hear(
    transcript: Transcript,
    reference: Transcript,
    picking: Picking,
    audio: Path,
    names: str | None,
) -> tuple[Picking, str, Sequence[Side]]:
    """Deliver the sides rule ear-1 makes of the pick's, or on any failure its own; say which."""
    windows = third_ear.clips(transcript, reference, picking.spots, picking.picked)
    if not windows:
        return (
            picking,
            "scribe: no third ear, the pick's readings stand: there is no spot to hear",
            picking.picked,
        )
    try:
        heard = LocalEars().hear(audio, windows)
    # OSError too: the run's temporary directory can fail to be made.
    except (EarError, OSError) as exc:
        return picking, f"scribe: no third ear, the pick's readings stand: {exc}", picking.picked
    sides, params = third_ear.vote(
        transcript, reference, picking.spots, picking.picked, heard, names=names
    )
    delivered = assemble(transcript, reference, picking.spots, sides, {**picking.params, **params})
    ears, seconds = ", ".join(ear.recognizer.name for ear in heard), params["ear_seconds"]
    line = (
        f"scribe: third ear heard {len(windows)} spots with {ears} in {seconds:g} s; "
        f"{params['ear_to_reference']} flipped to the reference, "
        f"{params['ear_to_transcript']} to the transcript"
    )
    return dataclasses.replace(picking, transcript=delivered), line, sides


@app.command(name="pick")
def pick_command(
    transcript_path: Path = typer.Argument(
        ..., metavar="TRANSCRIPT", help="Transcript whose words stay except where REFERENCE's win."
    ),
    reference_path: Path = typer.Argument(
        ..., metavar="REFERENCE", help="Transcript of the same audio, as `scribe parakeet` writes."
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Where to write the result. Default: TRANSCRIPT's name ending .picked.json.",
    ),
    model: str = typer.Option(DEFAULT_PICK_MODEL, "--model", help="Model the pick is asked for."),
    context: str | None = typer.Option(
        None, "--context", help="Background on the recording. Never added to the transcript."
    ),
    names: str | None = typer.Option(
        None,
        "--names",
        help="Comma-separated names, each matched as written, that --audio's ears never flip "
        "a reading away from. Not sent to the model.",
    ),
    sides_from: Path | None = typer.Option(
        None,
        "--sides-from",
        metavar="PICKED",
        help="Take each spot's side as the pick chose it in PICKED, a pick of the same two "
        "inputs; ask no model.",
    ),
    audio: Path | None = typer.Option(
        None,
        "--audio",
        metavar="AUDIO",
        help="TRANSCRIPT's recording, for two local recognizers to hear each spot in.",
    ),
) -> None:
    """Pick, where two transcripts of one recording disagree, which reading was said.

    TRANSCRIPT and REFERENCE are aligned word by word. A disputed spot is where
    they differ in what was said, not only in how it was written: numbers,
    contractions, fillers, repeats, spacing and accents aside, and neither
    side fillers alone. Words only one of them heard are left to `scribe fill`.

    A model reads the conversation around each spot and picks one of the two
    readings, or neither when unsure; it never writes words of its own. It is
    asked through the `claude` CLI on PATH, on its own subscription auth, one
    call per ~1,500 words, six at a time: the words, not the audio, go to
    Anthropic. --context gives it background, such as who was at the
    recording; a reading that matches a name or term in it, or sounds like
    one, is more likely picked. The background is never added to the words.

    Where REFERENCE's reading is picked, its words replace TRANSCRIPT's there,
    each with REFERENCE's times held between the words around it and the
    speaker of the nearest word replaced, unless they are 5 or more fewer
    than TRANSCRIPT's: that pick is guarded and TRANSCRIPT's words stay, as a
    wrong removal loses speech. Where REFERENCE's reading is 10 or more words
    longer than TRANSCRIPT's, counted as said (a spelled-out number word by
    word), fillers and repeats aside, its words go in the same way whatever
    the model picks, but with no speaker: the spot is restored, as keeping the
    shorter loses speech. Every other word stays as it was.
    The result records each spot and its pick in its engine params, and has
    no turns: run `scribe turns` on it next.

    --sides-from replays the sides the pick chose in PICKED, as they stand,
    with no call; where its ears flipped a spot, only --audio flips it again.
    --model and --context are then unused, and --names is read only by --audio.
    Where PICKED's ears kept a spot for a name of --names, --audio needs --names.

    --audio has two recognizers, run on this machine, hear each spot in its
    own clip of AUDIO. A spot takes the reading the pick set aside only where
    both heard that one; never against the guard or the restore, nor away
    from a reading holding a name listed in --names, matched as written,
    that the other lacks, as the recognizers never see it. --context guards
    nothing. A spot guarded or restored is not heard.
    Should they fail, one line says so and the pick's readings stand.

    Both inputs' word starts must not decrease. Exit 2 is a bad input, inputs
    that record different audio sha256, a TRANSCRIPT picked before, a PICKED
    whose spots are not these inputs', a PICKED whose ears kept a spot for a
    --names name reheard by --audio with no --names, an AUDIO not TRANSCRIPT's
    recording, an unwritable output, or no usable claude CLI, found before any call. Exit 4
    means every call failed; the result is written anyway, with TRANSCRIPT's
    words save where --audio flipped a spot.
    """
    # stdout carries only the output path; unconfigured, structlog prints there.
    configure()
    try:
        transcript = _voter(transcript_path, "TRANSCRIPT", ordered=True)
        # Its spots would compare REFERENCE with words REFERENCE already gave it.
        if "pick_record" in transcript.engine.params:
            raise InputValidationError(f"TRANSCRIPT {transcript_path} was picked already")
        # Here, before any call or replay, so the refusal names TRANSCRIPT.
        _diarized(transcript, f"TRANSCRIPT {transcript_path}")
        reference = _voter(reference_path, "REFERENCE", ordered=True)
        ours, theirs = transcript.source.sha256, reference.source.sha256
        if ours and theirs and ours != theirs:
            raise InputValidationError(
                f"REFERENCE {reference_path} was made from other audio than TRANSCRIPT "
                f"{transcript_path}: their sha256 differ"
            )
        # Either input alone may record the sha256 of the one recording both are of.
        recording = ours or theirs
        destination = sibling(transcript_path, ".picked.json") if out is None else out
        # The source audio as the transcript names it, besides --audio below.
        inputs = {
            "TRANSCRIPT": transcript_path,
            "REFERENCE": reference_path,
            **_recording_inputs(transcript.source),
        }
        if sides_from is not None:
            inputs["PICKED"] = sides_from
        if audio is not None:
            source = transcript.source.model_copy(update={"sha256": recording})
            inputs["AUDIO"] = _source_audio(source, audio)
        plan = plan_outputs({"--out": destination}, inputs)
        # Before the calls, which are paid for.
        prove_writable(plan)
        if sides_from is None:
            backend = ClaudeCliBackend(model=model, disable_tools=True)
            backend.resolve()
            picking = pick_readings(transcript, reference, backend, context=context)
            model, version = backend.model, PICK_PROMPT_VERSION
        else:
            record, model, version, chars = _replayed(
                sides_from,
                recording,
                hearing_without_names=audio is not None and not (names or "").strip(),
            )
            try:
                picking = replay_readings(
                    transcript,
                    reference,
                    record,
                    model=model,
                    version=version,
                    context_chars=chars,
                    replayed_from=str(sides_from),
                )
            except InputValidationError as exc:
                raise InputValidationError(f"--sides-from {sides_from}: {exc}") from exc
        hearing, delivered = None, picking.picked
        if audio is not None:
            picking, hearing, delivered = _hear(transcript, reference, picking, audio, names)
        try:
            picking.transcript.dump(plan["--out"])
        except (OSError, ValueError) as exc:
            raise InputValidationError(
                f"cannot write transcript to {plan['--out']}: {exc}"
            ) from exc
    except AppError as exc:
        _fail(exc)

    _report_pick(picking, model, version, sides_from, delivered)
    if hearing is not None:
        typer.echo(hearing, err=True)
    typer.echo(str(plan["--out"]))
    if picking.chunks and len(picking.failed) == len(picking.chunks):
        raise typer.Exit(_EXIT_NO_CHUNK)


@app.command(name="disputes")
def disputes_command(
    transcript_path: Path = typer.Argument(
        ...,
        metavar="TRANSCRIPT",
        help="Transcript the pick ran on, as `scribe transcribe` or `scribe pick` writes.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Where to write the list. Default: TRANSCRIPT's name ending .disputes.md.",
    ),
    clips: bool = typer.Option(
        False, "--clips", help="Also cut each entry's audio into a directory beside --out."
    ),
    audio: Path | None = typer.Option(
        None, "--audio", help="Audio to cut the clips from. Default: TRANSCRIPT's source audio."
    ),
) -> None:
    """List every spot the pick compared and every span the fill flagged, likeliest errors first.

    TRANSCRIPT is one the pick ran on, in `scribe transcribe` or `scribe pick`.
    Every spot the pick recorded is listed once: where, the reading the
    transcript holds and the engine that heard it, then the reading set aside
    and its engine. So is every span the fill put the reference's words in,
    and every span of possible dropped speech it could not repair. So is every
    stretch of 3 or more words only the reference recognizer heard, where the
    transcript's pick recorded them. A stretch's words are counted as the pick
    counts them: fillers and repeats aside, a number written in words as one, a
    contraction as the words it stands for. A stretch where the transcript
    holds a filler is not listed, and words a later fill from the same
    reference put in are listed only with the fill; after more than one
    fill, so are the words any of them put in. Entries are
    ranked by band, then by time. A: words missing on one side, which is a
    reading 5 or more words shorter than the other as the pick counts them,
    fillers and repeats aside; a pick guarded or restored; a fill or
    unresolved span; or such a stretch. B: the pick was unsure or gave no answer. C: 4 or more
    words differ. D: 1 to 3 differ. E: same words once folded; the difference
    is with the words around the spot (for example a number split
    differently). Not listed: shorter stretches only one engine heard and
    stretches only the transcript's engine heard, unless the fill filled or
    flagged them, and words both got wrong the same way.
    Unlisted text is unverified. The quotes are the words before cleanup.

    --clips also cuts each entry's audio, from 3 s before it to 3 s after, into
    an AAC file named for its number and start, in a directory named for --out
    with .clips in place of .md, and each entry names its clip. The audio is
    --audio, else TRANSCRIPT's source audio, read relative to the current
    directory; a recorded sha256 must match it. It needs ffmpeg on PATH.

    Writes only --out and, with --clips, its clips directory; sends nothing
    over the network. Exit 2 is a bad input, a transcript with no pick record,
    an unwritable output, --audio without --clips, or, with --clips, audio
    that is missing or not TRANSCRIPT's, no ffmpeg, a clips directory that is
    not empty, or an entry that starts at or past the audio's end, all found
    before anything is written. A failed cut exits 2 too: it leaves the clips
    directory and any earlier list as they were, and writes no list.
    """
    try:
        if audio is not None and not clips:
            raise InputValidationError("--audio is read only by --clips")
        transcript = _one_track(Transcript.load(transcript_path), f"TRANSCRIPT {transcript_path}")
        found = find_disputes(transcript, transcript_path)
        destination = sibling(transcript_path, ".disputes.md") if out is None else out
        inputs = {"TRANSCRIPT": transcript_path}
        recording = _source_audio(transcript.source, audio) if clips else None
        if recording is not None:
            inputs["the audio file"] = recording
        else:
            inputs.update(_recording_inputs(transcript.source))
        plan = plan_outputs({"--out": destination}, inputs)
        # Every run, before the clips and the write: a list that cannot be
        # written after the clips leaves a clips directory that blocks the next
        # run, and opening a FIFO nobody reads blocks forever. A FIFO is held
        # open from here to the write, as vote and merge hold theirs: a close
        # is end of file to a reader already waiting on it.
        with _proven_outputs(plan):
            linked: dict[int, Path] = {}
            if recording is not None:
                # Beside --out, never planned with it: plan_outputs refuses a
                # directory that exists, where an empty one is fine here.
                directory = clips_directory(plan["--out"])
                cut = cut_clips(found.entries, recording, directory, duration=transcript.duration)
                linked = {number: Path(directory.name, clip.name) for number, clip in cut.items()}
            _write_text(plan["--out"], render_disputes(found, linked))
    except AppError as exc:
        _fail(exc)

    _warn(summarize(found))
    typer.echo(str(plan["--out"]))


@app.command(name="recheck")
def recheck_command(
    transcript_path: Path = typer.Argument(
        ...,
        metavar="TRANSCRIPT",
        help="Filled transcript, as `scribe transcribe` writes, whose spans are re-read.",
    ),
    audio: Path = typer.Option(..., "--audio", help="The recording TRANSCRIPT was made from."),
    out: Path = typer.Option(..., "--out", help="Where to write the votes, as JSON."),
) -> None:
    """Re-read each span the fill filled or flagged, and record every engine's vote on it.

    Each span in TRANSCRIPT's fill_ranges and fill_unresolved_ranges is cut
    from --audio, 5 s past each end, and sent on its own to xAI with
    TRANSCRIPT's keyterms, language, format and VAD threshold, undiarized,
    always with the default model. The local recognizers read the same clips
    where this host can run them; where it cannot, each span records their
    vote as not run, with why.
    --out holds, per span, its kind and times, the engine whose words the
    fill took there, and one vote per engine, xAI's words timed on the
    recording's clock; and the hashes of TRANSCRIPT and the recording.

    A span starting at or past the recording's end is not sent, and every
    engine's vote on it is out of range. The local recognizers may write up
    to 8 tokens per second of the longest clip, and at least 256.

    Needs XAI_API_KEY in the environment and ffmpeg on PATH. A span whose
    clip or request fails records the failure and the run goes on. Exit 2 is
    a bad input, a transcript of another model, with no duration or without
    those settings, audio that is not TRANSCRIPT's, no key, no ffmpeg, or an
    --out that is an input, all found before any request. Exit 5 is a run with spans in which
    xAI heard none of them, sent or out of range: --out is not written, and
    a file already there is removed; one that cannot be is exit 2.
    """
    # stdout carries only the output path; unconfigured, structlog prints there.
    configure()
    try:
        try:
            raw = transcript_path.read_bytes()
        except OSError as exc:
            raise InputValidationError(f"cannot read transcript {transcript_path}: {exc}") from exc
        transcript = _one_track(
            Transcript.parse(raw, transcript_path), f"TRANSCRIPT {transcript_path}"
        )
        api_key = resolve_api_key()
        recording = _source_audio(transcript.source, audio)
        plan = plan_outputs(
            {"--out": out}, {"TRANSCRIPT": transcript_path, "the audio file": recording}
        )
        prove_writable(plan)
        checked = recheck_spans(
            transcript,
            transcript_path,
            recording,
            XaiStt(api_key, deadline_seconds=SPAN_DEADLINE_S),
            LocalEars(),
            transcript_sha256=hashlib.sha256(raw).hexdigest(),
            source_sha256=transcript.source.sha256 or _sha256(recording),
        )
        xai = [span.votes[0] for span in checked.spans]
        if xai and not any(vote.status == "heard" for vote in xai):
            # A failure says more than an out-of-range span, so it is named when there is one.
            first = next((vote for vote in xai if vote.status == "failed"), xai[0])
            _warn(f"xAI heard none of the {len(xai)} spans; first: {first.reason}")
            # An earlier run's file left in place would read as this run's votes.
            try:
                plan["--out"].unlink(missing_ok=True)
            except OSError as exc:
                raise InputValidationError(f"cannot remove {plan['--out']}: {exc}") from exc
            raise typer.Exit(_EXIT_NO_VOTE)
        try:
            text = checked.model_dump_json(indent=2) + "\n"
        # ValueError: `model_dump_json` raises PydanticSerializationError on a
        # reply text UTF-8 cannot encode, which `_write_text` never sees.
        except ValueError as exc:
            raise InputValidationError(f"cannot write {plan['--out']}: {exc}") from exc
        _write_text(plan["--out"], text)
    except AppError as exc:
        _fail(exc)

    votes = [vote for span in checked.spans for vote in span.votes]
    tally = {
        status: sum(vote.status == status for vote in votes)
        for status in ("heard", "failed", "not run")
    }
    _warn(
        f"rechecked {len(checked.spans)} spans: {tally['heard']} votes heard, "
        f"{tally['failed']} failed, {tally['not run']} not run"
    )
    typer.echo(str(plan["--out"]))


@app.command()
def parakeet(
    audio_path: Path = typer.Argument(..., metavar="AUDIO", help="Audio file to transcribe."),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Where to write the transcript. Default: AUDIO's stem plus .parakeet.json, beside it.",
    ),
) -> None:
    """Transcribe an audio file locally with Parakeet TDT v3.

    On Apple silicon, runs parakeet-mlx 0.5.2 through `uvx`, which must be on
    PATH; the first run downloads the package and a ~1.2 GB model and can take
    minutes. Elsewhere, runs whisper.cpp's parakeet-cli, found on PATH or at
    SCRIBE_PARAKEET_CLI, on the ggml model file SCRIBE_PARAKEET_MODEL names
    (an absolute path; nothing is downloaded), after ffmpeg, which must be on
    PATH, converts the audio. It takes 6 to 28 min per audio hour on 8 CPU
    threads, by the machine's load, and more per hour under 11 min of audio
    (5 min of audio took 1.5 to 5 min); SCRIBE_PARAKEET_THREADS sets the
    count, which is at most 8 unless set. parakeet-cli holds all the audio it
    is given in memory, about 15 GB for 31 min, and heard no words in an hour
    of audio, so audio over 31 min goes to it in overlapping pieces of about
    30 min, one at a time. Audio it could not finish within the run's limit at
    its slow pace, about 2.1 h, is refused before it runs. A host measured
    faster or slower sets its own slow pace in SCRIBE_PARAKEET_PACE, in
    minutes per audio hour; at 12, the limit holds about 5 h. Either way nothing
    is uploaded and no key is needed. A run is stopped after 60 minutes. The
    words carry timings but no speakers.
    """
    started = time.monotonic()
    try:
        backend = parakeet_backend()
        backend.resolve()
        # Before the hash opens it: reading a FIFO or a character device blocks.
        check_input(audio_path, sys.maxsize)
        destination = (
            audio_path.with_name(f"{audio_path.stem}.parakeet.json") if out is None else out
        )
        plan = plan_outputs(
            {"--out": destination}, {"the audio file": audio_path, **backend.inputs()}
        )
        # A first run can take minutes, and an unwritable output would discard it.
        prove_writable(plan)
        source = Source(kind="audio", ref=str(audio_path), sha256=_sha256(audio_path))
        typer.echo(backend.notice, err=True)
        transcript = backend.transcribe(audio_path, source=source)
        try:
            transcript.dump(plan["--out"])
        # ValueError too: `model_dump_json` raises PydanticSerializationError, a
        # ValueError, on a source path UTF-8 cannot encode.
        except (OSError, ValueError) as exc:
            raise InputValidationError(
                f"cannot write transcript to {plan['--out']}: {exc}"
            ) from exc
    except AppError as exc:
        _fail(exc)

    elapsed = time.monotonic() - started
    typer.echo(f"transcribed {len(transcript.words)} words in {elapsed:.1f} s", err=True)
    typer.echo(str(plan["--out"]))


@app.command()
def gemini(
    audio_path: Path = typer.Argument(..., metavar="AUDIO", help="Audio file to transcribe."),
    anchor_path: Path = typer.Option(
        ...,
        "--anchor",
        metavar="ANCHOR.json",
        help="Word-timed transcript of the same audio, whose word times the Gemini words take.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Where to write the transcript. Default: AUDIO's stem plus .gemini.json, beside it.",
    ),
    max_usd: float = typer.Option(
        gemini_stt.DEFAULT_MAX_USD,
        "--max-usd",
        help="Most the run may spend, in USD.",
    ),
) -> None:
    """Transcribe an audio file with Gemini, timed by another transcript's words.

    Needs GEMINI_API_KEY in the environment, and ffmpeg and ffprobe on PATH.
    The audio goes to Gemini in 600 s chunks starting every 595 s. Each word
    takes its time from the ANCHOR word it aligns with, as a point (end equals
    start), and is a lowercase token without punctuation or speaker: input for
    word voting, not a transcript to read.

    Refused before any call when the expected cost passes --max-usd, and
    stopped with nothing written when an attempt's worst case could pass it.
    The cost goes to stderr and into the transcript's engine params.
    """
    # stdout carries only the output path; unconfigured, structlog prints there.
    configure()
    try:
        anchor = _one_track(Transcript.load(anchor_path), f"the --anchor transcript {anchor_path}")
        api_key = gemini_stt.resolve_api_key()
        # Before the hash opens it: reading a FIFO or a character device blocks.
        check_input(audio_path, sys.maxsize)
        destination = audio_path.with_name(f"{audio_path.stem}.gemini.json") if out is None else out
        plan = plan_outputs(
            {"--out": destination},
            {"the audio file": audio_path, "the --anchor transcript": anchor_path},
        )
        prove_writable(plan)
        transcript = gemini_stt.transcribe(
            audio_path,
            anchor,
            source=Source(kind="audio", ref=str(audio_path), sha256=_sha256(audio_path)),
            api_key=api_key,
            max_usd=max_usd,
        )
        try:
            transcript.dump(plan["--out"])
        except (OSError, ValueError) as exc:
            raise InputValidationError(
                f"cannot write transcript to {plan['--out']}: {exc}"
            ) from exc
    except AppError as exc:
        _fail(exc)

    cost = transcript.engine.params["cost_usd"]
    typer.echo(f"scribe: {len(transcript.words)} words from Gemini for ${cost}", err=True)
    typer.echo(str(plan["--out"]))


@app.command()
def gaps(
    transcript_path: Path = typer.Argument(
        ..., metavar="TRANSCRIPT", help="Transcript whose words are checked."
    ),
    audio_path: Path = typer.Argument(
        ..., metavar="AUDIO", help="The audio the transcript was made from."
    ),
) -> None:
    """Flag holes in a transcript where the audio still sounds like speech.

    A hole is a stretch of at least 6 s with no word, the start and end of the
    audio included; a word counts for at most its first 2 s. A hole is flagged
    when, in some 6 s stretch of it, the loudest tenth of the 50 ms frames is
    within 25 dB of the level of the transcript's words: speech the engine may
    have dropped, worth a listen. Prints one line per flag: the whole hole's
    span, its length, and that loudest stretch's level relative to speech. A
    transcript with no words is one hole, flagged on length alone.

    Needs ffmpeg on PATH. Writes no file and sends nothing over the network.
    """
    try:
        transcript = _one_track(Transcript.load(transcript_path), f"TRANSCRIPT {transcript_path}")
        # Before ffmpeg opens it: reading a FIFO or a character device blocks.
        check_input(audio_path, sys.maxsize)
        found = check_gaps(transcript, audio_path)
    except AppError as exc:
        _fail(exc)

    for gap in found.gaps:
        typer.echo(format_gap(gap))
    flags = f"{len(found.gaps)} {'hole' if len(found.gaps) == 1 else 'holes'} flagged"
    if found.speech_db is None:
        typer.echo(f"scribe: {flags}; no words, so no speech level", err=True)
    else:
        typer.echo(f"scribe: {flags}; speech level {found.speech_db:.1f} dB", err=True)


@terms_app.command(name="hook")
def terms_hook() -> None:
    """Run as a Claude Code hook: read its JSON on stdin, keep the session's terms.

    Writes under $XDG_STATE_HOME/scribe (else ~/.local/state/scribe): the
    session's terms in terms/sessions/, the terms of the last 24 hours'
    sessions, one block each, in terms/current.txt, and, on UserPromptSubmit,
    the prompt in prompts.jsonl. Prints nothing and exits 0 whatever happens, since a
    UserPromptSubmit hook's stdout becomes model context; failures go to
    terms/hook.log.
    """
    with redirect_stdout(io.StringIO()):
        session_terms.main(sys.stdin.buffer, os.environ)


def _xdg_home(variable: str, fallback: str) -> Path:
    return session_terms.xdg_home(os.environ, variable, fallback, home=Path.home())


@voices_app.callback()
def voices_group(ctx: typer.Context) -> None:
    """The voice library's commands; off unless SCRIBE_VOICES_DIR names its folder."""
    configure()
    try:
        library_dir(os.environ)
    except AppError as exc:
        _fail(exc)
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


def _scan_transcripts(paths: Sequence[Path]) -> list[Path]:
    """Expand each PATH into the *.turns.json files it names; a folder lists its own, sorted.

    Raises:
        InputValidationError: A PATH is neither a *.turns.json file nor a folder, or
            cannot be read.
    """
    # Keyed by the resolved folder and the name: one transcript named two ways is
    # scanned once, and a link of another name keeps its own voices file.
    found: dict[tuple[Path, str], Path] = {}
    for path in paths:
        try:
            if path.is_dir():
                listed = sorted(
                    child
                    for child in path.iterdir()
                    if is_turns_name(child.name)
                    and not is_conflict_copy(child.name)
                    and child.is_file()
                )
            elif is_turns_name(path.name) and path.is_file():
                listed = [path]
            else:
                raise InputValidationError(f"{path} is neither a *.turns.json file nor a folder")
            for each in listed:
                found.setdefault((each.parent.resolve(), each.name), each)
        except OSError as exc:
            raise InputValidationError(f"cannot read {path}: {exc}") from exc
    return list(found.values())


def _scan_audio(source: Source, turns_path: Path) -> tuple[Path, str]:
    """Return the transcript's audio and its sha256, checked before any decode."""
    match source.kind:
        case "audio":
            pass
        case "krisp" | "other":
            raise InputValidationError("the transcript names no source audio")
        case _:
            assert_never(source.kind)
    if source.sha256 is None:
        raise InputValidationError("the source audio has no recorded sha256")
    named = Path(source.ref)
    # A folder moved since transcription still holds its audio beside the transcript.
    path = named if named.is_absolute() and named.exists() else turns_path.parent / named.name
    if not path.exists():
        raise InputValidationError(f"the source audio {named.name} is not found")
    return _source_audio(source, path), source.sha256


def _voices_target(turns_path: Path) -> Path:
    """Return the voices file beside `turns_path`, refused unless it is absent or a regular file.

    Raises:
        InputValidationError: It is a link, a FIFO or another file that is not a
            regular file, which the scan's rename would replace.
        OSError: The stat fails other than for a missing file.
    """
    path = voices_path(turns_path)
    try:
        found = path.lstat()
    except FileNotFoundError:
        return path
    if not stat.S_ISREG(found.st_mode):
        raise InputValidationError(f"the voices file {path} is not a regular file")
    return path


def _publish(path: Path, text: str) -> None:
    """Write `text` to a new file and rename it to `path`, replacing whatever entry is there.

    Never written through: a link made at `path` after `_voices_target` checked it
    is replaced, and the file it leads to keeps its bytes.
    """
    descriptor, temporary = _new_sibling(path, 0o666)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _embed_private(
    audio: Path, sha256: str, intervals: Sequence[tuple[float, float]]
) -> Diarization:
    """Embed `intervals` of a private copy of `audio`, refused unless it hashes to `sha256`."""
    # The decode reads a private copy of the bytes hashed: the recording can be
    # replaced and put back while it is read.
    private = tempfile.TemporaryDirectory(prefix="scribe-voices-", ignore_cleanup_errors=True)
    with private as folder:
        copy = Path(folder) / audio.name
        shutil.copyfile(audio, copy)
        if _sha256(copy) != sha256:
            raise InputValidationError(f"{audio} changed while the scan read it")
        return PyannoteDiarizer().diarize(copy, intervals, timeline=False)


def _scan_mic(
    turns_path: Path, transcript: Transcript, voices: Path
) -> tuple[VoicesMic, VoiceEntry | None] | None:
    """Embed the mic words of a merged call with one labeled mic track; its record, new entry.

    Only a merged call's mic side is known to be the operator. The mic words are
    speaker 0 and every other word None over the whole word list in mic-clock order,
    so an app word ends a mic segment.
    """
    tracks = transcript.tracks or []
    mics = [index for index, track in enumerate(tracks) if track.role == "mic"]
    if len(mics) != 1:
        return None
    (mic,) = mics
    track = tracks[mic]
    label = track.label
    # Trimmed and NFC-normalized, as `forget` reads a name; an empty label names nobody.
    name = unicodedata.normalize("NFC", (label or "").strip())
    if label is None or not name:
        return None
    # merge keeps each side's own clock, so the list order is not the mic's: put
    # the words in mic-clock order, an app word shifted by the merge offset.
    offset = transcript.engine.params.get("merge_offset_s", 0.0)
    # A non-number, or an int no float holds, counts as no offset.
    shift = (
        float(offset)
        if isinstance(offset, float | int)
        and not isinstance(offset, bool)
        and abs(offset) <= sys.float_info.max
        else 0.0
    )
    words = sorted(
        transcript.words,
        key=lambda word: (word.start, 0) if word.track == mic else (word.start + shift, -1),
    )
    numbers = [0 if word.track == mic else None for word in words]
    segments = attribution.centroid_segments(words, numbers)
    order = attribution.shuffled(segments)
    taken = [
        (segments[index].start, segments[index].end)
        for index in order.get(0, ())[: attribution.CENTROID_SEGMENTS]
    ]
    embeddings: Sequence[Sequence[float] | None] = ()
    sha256 = ""
    # A mic side with no segments is thin without its recording being found or read.
    if taken:
        audio, sha256 = _scan_audio(track.source, turns_path)
        embeddings = _embed_private(audio, sha256, taken).embeddings
    # Only for its numbers: a VoicesSpeaker's label is "Speaker N", never the mic's.
    record = speaker_record("Speaker 0", taken, embeddings)
    if record.centroid is None:
        thin = VoicesMic(
            label=label, segments=record.segments, seconds=record.seconds, entry=None, reason="thin"
        )
        return thin, None
    entry = VoiceEntry(
        schema_version=1,
        name=name,
        kind="self",
        model=model_key(),
        package=f"{PACKAGE} {VERSION}",
        dimension=DIMENSION,
        vector=record.centroid,
        seconds=record.seconds,
        segments=record.segments,
        source=VoiceSource(
            transcript=voices.name, audio_sha256=sha256, label=label, intervals=record.intervals
        ),
        enrolled_at=now(),
        host=this_host(),
    )
    kept = _self_entry_file(entry)
    file_name = entry_file_name(name, sha256, entry.model, entry.kind) if kept is None else kept
    held = VoicesMic(
        label=label, segments=record.segments, seconds=record.seconds, entry=file_name, reason=None
    )
    return held, entry if kept is None else None


def _self_entry_file(
    entry: VoiceEntry, among: Sequence[tuple[str, VoiceEntry]] | None = None
) -> str | None:
    """The library file, as renamed, of the self entry of `entry`'s mic recording and model.

    The recording and the model are the voice, as the entry's id says, so one recording
    has one self entry. It is looked for `among` those entries when given.

    Raises:
        InputValidationError: The recording is enrolled under another name.
    """
    # Quiet: the scan reads the library only to find this entry, and `list` names a damaged file.
    listed = read_entries(library_dir(os.environ), lambda _: None) if among is None else among
    found = [
        (file_name, held)
        for file_name, held in listed
        if held.kind == "self"
        and held.source.audio_sha256 == entry.source.audio_sha256
        and held.model == entry.model
        and is_sized(held)
    ]
    for file_name, held in found:
        if fold(held.name) == fold(entry.name):
            return file_name
    if found:
        file_name, held = found[0]
        raise InputValidationError(
            f"the mic recording is enrolled as {held.name} in {file_name}, "
            f"not as {entry.name}; nothing was changed"
        )
    return None


def _entry_at(folder: Path, file_name: str, locked: int | None) -> list[tuple[str, VoiceEntry]]:
    """The entry `file_name` holds in the folder `locked` holds, or by path in `folder` with None.

    Empty when the file is no regular file or no entry.
    """
    try:
        # O_NONBLOCK: opening a FIFO with no writer would block forever.
        descriptor = os.open(
            folder / file_name if locked is None else file_name,
            os.O_RDONLY | os.O_NONBLOCK,
            dir_fd=locked,
        )
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                return []
            return [(file_name, VoiceEntry.model_validate_json(handle.read()))]
    # ValueError covers pydantic's ValidationError.
    except (OSError, ValueError):
        return []


def _scan_one(turns_path: Path, transcript: Transcript, locked: int | None) -> None:
    """Embed `transcript`'s unnamed speakers and write NAME.voices.json beside it.

    The self entry is written through `locked`, the descriptor `_library_held` yielded;
    with None it is written by path.
    """
    if not transcript.words:
        raise InputValidationError("the transcript has no words")
    labels = align(transcript.turns, transcript.words)
    scope = _pass_scope(transcript)
    if scope is None:
        raise InputValidationError("a merged transcript needs exactly one app track")
    words = [transcript.words[index] for index in scope.held]
    numbers = [speaker_number(labels[index]) for index in scope.held]
    voices = _voices_target(turns_path)
    audio, sha256 = _scan_audio(scope.source, turns_path)
    segments = attribution.centroid_segments(words, numbers)
    order = attribution.shuffled(segments)
    present = sorted({number for number in numbers if number is not None})
    taken = {
        number: [
            (segments[index].start, segments[index].end)
            for index in order.get(number, ())[: attribution.CENTROID_SEGMENTS]
        ]
        for number in present
    }
    intervals = [interval for number in present for interval in taken[number]]
    embeddings: Sequence[Sequence[float] | None] = ()
    device = "none"
    if intervals:
        diarization = _embed_private(audio, sha256, intervals)
        embeddings, device = diarization.embeddings, diarization.device
    mic = _scan_mic(turns_path, transcript, voices)
    speakers: list[VoicesSpeaker] = []
    at = 0
    for number in present:
        count = len(taken[number])
        record = speaker_record(f"Speaker {number}", taken[number], embeddings[at : at + count])
        speakers.append(record)
        at += count
    stored = VoicesFile(
        schema_version=1,
        model=model_key(),
        package=f"{PACKAGE} {VERSION}",
        dimension=DIMENSION,
        device=device,
        audio=VoicesAudio(ref=str(audio.absolute()), sha256=sha256),
        turns_fingerprint=turns_fingerprint(transcript.turns),
        speakers=speakers,
        mic=None if mic is None else mic[0],
    )
    # Turns relabeled while the worker ran may have a newer scan's file, which this would replace,
    # and a track or source changed makes the vectors another recording's.
    if _read_turns(turns_path) != transcript:
        raise InputValidationError("the transcript changed while the scan read it")
    try:
        text = stored.model_dump_json(indent=2) + "\n"
    # PydanticSerializationError, a ValueError, on an audio path UTF-8 cannot encode.
    except ValueError as exc:
        raise InputValidationError(f"cannot write {voices}: {exc}") from exc
    # After the checks, so a transcript that fails leaves no entry.
    if mic is not None and mic[1] is not None:
        folder = library_dir(os.environ)
        file_name, wrote = write_entry(folder, mic[1], dir_fd=locked)
        # Another scan of this recording may have written the entry since the lookup; any
        # other file there would leave the voices file naming an entry list never shows.
        # Read where the write was refused: a library replaced since the lock lacks it.
        if (
            not wrote
            and _self_entry_file(mic[1], _entry_at(folder, file_name, locked)) != file_name
        ):
            raise InputValidationError(
                f"{folder / file_name} exists and is no self entry of {mic[1].name} "
                "from this recording; nothing was changed"
            )
    _publish(voices, text)


def _recordings(turns_path: Path, transcript: Transcript) -> dict[str, Path]:
    """Each recording file of `transcript` and of its tracks, where a scan looks for it."""
    found: dict[str, Path] = {}
    for source in (transcript.source, *(track.source for track in transcript.tracks or ())):
        if source.kind != "audio":
            continue
        named = Path(source.ref)
        for path in (named, turns_path.parent / named.name):
            # A path under a directory this user cannot search raises; nothing writes there.
            with suppress(OSError):
                if path.exists():
                    found[f"the recording {path}"] = path
    return found


def _refuse_respelled_numbers(turns_path: Path, labels: Collection[str]) -> None:
    """Refuse a label `speaker_number` reads as Speaker N that is not spelled "Speaker N".

    The scan's record of it is "Speaker N", so a name decided for it would land on no turn.
    """
    for label in sorted(labels):
        number = speaker_number(label)
        if number is not None and label != f"Speaker {number}":
            raise InputValidationError(
                f"{turns_path} labels a speaker {label}, not Speaker {number}"
            )


def _refuse_unfinished(
    stored: VoicesFile, held: Sequence[tuple[str, VoiceEntry]], target: Path
) -> None:
    """Refuse a record whose stored voice is in a named entry of it: its `voices name` stopped.

    That run's rerun finishes the voices file; a match would clear the voice it looks for.
    """
    for each in stored.speakers:
        for file_name, entry in held:
            source = (entry.source.audio_sha256, entry.source.label, entry.model, entry.vector)
            mine = (stored.audio.sha256, each.label, stored.model, each.centroid)
            if is_named(entry) and source == mine:
                raise InputValidationError(
                    f"{each.label} of {target} is enrolled as {entry.name} in {file_name}; "
                    f"run scribe voices name again to finish"
                )


def _fitting(path: Path, transcript: Transcript, audio: str | None) -> VoicesFile | None:
    """The voices file at `path`, read once, if it `fits` the turns and is of `audio`; else None.

    Another recording's voices file can hold the same turns, and a check of one read says
    nothing of the next.
    """
    try:
        stored = _read_voices(path)
    except AppError:
        return None
    return stored if fits(stored, transcript.turns) and stored.audio.sha256 == audio else None


def _refuse_entry_links(
    outputs: Mapping[str, Path], folder: Path, locked: int | None, entry: str
) -> None:
    """Refuse an output whose write lands on `entry` in `folder` or the folder `locked` holds.

    The scan writes the self entry through `locked`: in a library replaced since the lock,
    the files `plan_outputs` was given by path do not hold it.
    """
    held = [folder.stat()] if locked is None else [folder.stat(), os.fstat(locked)]
    for label, path in outputs.items():
        # A destination that cannot be found takes no write.
        with suppress(OSError):
            landed = _destination(path)
            parent = landed.parent.stat()
            if _folded(landed.name) == _folded(entry) and any(
                (parent.st_dev, parent.st_ino) == (each.st_dev, each.st_ino) for each in held
            ):
                raise InputValidationError(f"{label} {path} is the library file {landed}")


def _refuse_held_outputs(
    folder: Path,
    locked: int,
    outputs: Mapping[str, Path],
    recordings: Mapping[str, Path],
    stored: VoicesFile,
) -> None:
    """Refuse an apply output whose write lands on a recording or a library file."""
    # A sync client's copy of a calibration holds no ".voice". A transcript kept in the library
    # folder, and its voices file, are none.
    copies = [
        path
        for path in folder.iterdir()
        if path.name.startswith("calibration.")
        and path.name.endswith(".json")
        and not path.name.endswith(".voices.json")
        and not is_turns_name(path.name)
        and path.is_file()
    ]
    held = sorted({*_held_library(folder), *copies})
    library = {f"the library file {path}": path for path in held}
    plan_outputs(outputs, {**recordings, **library})
    if stored.mic is not None and stored.mic.entry is not None:
        _refuse_entry_links(outputs, folder, locked, stored.mic.entry)
    here, mine = folder.stat(), os.fstat(locked)
    # The files listed by path above would not be the ones a link into the locked folder reaches.
    if (here.st_dev, here.st_ino) != (mine.st_dev, mine.st_ino):
        raise InputValidationError(
            f"the library {folder} was replaced while apply read it; run it again"
        )


@voices_app.command(name="apply")
def voices_apply(
    turns_path: Path = typer.Argument(..., metavar="TURNS.json", help="A *.turns.json file."),
) -> None:
    """Name each speaker of TURNS.json the library's voices match, and write why for each.

    Scans first when the voices file is missing or stale. A label is named only when
    its best name scores at or above T and leads the runner-up by M, each name once;
    with no calibration nobody is named. The voices file is always rewritten;
    turns.json and the markdown only when the names change them. It holds the library
    lock from its first read to its last write, so a forget run meanwhile is refused.
    """
    try:
        if not is_turns_name(turns_path.name):
            raise InputValidationError(f"{turns_path} is not a .turns.json file")
        folder = library_dir(os.environ)
        with _library_held(folder) as locked:
            transcript = _read_turns(turns_path)
            labels = {turn.speaker for turn in transcript.turns}
            _refuse_respelled_numbers(turns_path, labels)
            target = _voices_target(turns_path)
            # The markdown and turns.json are written through a link: neither may be a recording.
            outputs = {
                "the voices file": target,
                "turns.json": turns_path,
                "the markdown": companion(turns_path, ".md"),
            }
            recordings = _recordings(turns_path, transcript)
            plan_outputs(outputs, recordings)
            scope = _pass_scope(transcript)
            audio = None if scope is None else scope.source.sha256
            stored = _fitting(target, transcript, audio)
            if stored is None:
                _scan_one(turns_path, transcript, _HELD_LIBRARY.get())
                stored = _fitting(target, transcript, audio)
            if stored is None:
                raise InputValidationError(f"{target} changed while apply read it; run it again")
            held = read_entries(folder, _warn)
            _refuse_unfinished(stored, held, target)
            # A merged call's tracks are this recording too, whatever its mic entry's file is
            # named now.
            tracks = transcript.tracks or ()
            mine = {track.source.sha256 for track in tracks if track.source.sha256 is not None}
            calibration = calibration_in_use(folder, _warn)
            merged = transcript.tracks is not None
            speakers = decide(
                stored, current_entries(held), calibration, labels, mine=mine, merged=merged
            )
            decided = stored.model_copy(update={"speakers": speakers})
            # Shadow mode: with no calibration the turns keep their labels, an enrolled name's too.
            rendered = None if calibration is None else render(transcript, decided)
            # A relabel by hand, while the library was read: these writes would undo it.
            if _read_turns(turns_path) != transcript:
                raise InputValidationError(
                    f"{turns_path} changed while apply read it; run it again"
                )
            if _read_voices(target) != stored:
                raise InputValidationError(f"{target} changed while apply read it; run it again")
            # Again with the library: the scan can write a self entry that a link at an output
            # names.
            _refuse_held_outputs(folder, locked, outputs, recordings, stored)
            # The markdown first: a rerun renders only while turns.json is not yet rendered.
            writes = (
                {}
                if rendered is None or rendered == transcript
                else {
                    "the markdown": to_markdown(rendered),
                    "turns.json": rendered.model_dump_json(indent=2) + "\n",
                }
            )
            for label in writes:
                _refuse_special(label, outputs[label])
            if writes:
                stamp = _merge_line_of(outputs["the markdown"])
                writes["the markdown"] = stamp + writes["the markdown"]
            _rewrite_voices(target, decided)
            for label, text in writes.items():
                # A link made during the write before would take this one.
                _refuse_held_outputs(folder, locked, outputs, recordings, stored)
                _write_artifact(outputs[label], text)
    # ValueError too: a score that overflows to infinity fails the Match.
    except (AppError, OSError, ValueError) as exc:
        _fail(AppError(str(exc)))


@voices_app.command(name="scan")
def voices_scan(
    paths: list[Path] = typer.Argument(
        ..., metavar="PATH...", help="A *.turns.json file, or a folder of them."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List the transcripts it would scan; run and write nothing."
    ),
) -> None:
    """Write NAME.voices.json beside each NAME.turns.json: each unnamed speaker's voice.

    A transcript whose voices file has this model and these turns is current and
    skipped without reading its audio. A transcript that fails is one stderr
    line, and the scan goes on; the exit is 0.
    """
    try:
        transcripts = _scan_transcripts(paths)
    except AppError as exc:
        _fail(exc)
    scanned = current = failed = 0
    hours = 0.0
    for turns_path in transcripts:
        try:
            # A name, forget or calibrate during the scan would see its write undone or
            # measure files this one is changing; a dry run writes nothing and takes no lock.
            with nullcontext() if dry_run else _library_held(library_dir(os.environ)) as locked:
                transcript = Transcript.load(turns_path)
                if is_current(voices_path(turns_path), transcript.turns):
                    current += 1
                elif dry_run:
                    typer.echo(str(turns_path))
                    scanned += 1
                    last = transcript.words[-1].end if transcript.words else 0.0
                    hours += (last if transcript.duration is None else transcript.duration) / 3600
                else:
                    _scan_one(turns_path, transcript, locked)
                    scanned += 1
        # OSError too: a stat of the audio or the write of the voices file can fail.
        except (AppError, OSError) as exc:
            failed += 1
            _warn(f"voices scan: {turns_path}: {exc}")
    if dry_run:
        _warn(f"voices scan: {scanned} to scan, {hours:.2f} hours of audio")
    else:
        _warn(f"voices scan: {scanned} scanned, {current} current, {failed} failed")


def _read_turns(path: Path) -> Transcript:
    """Return the transcript at `path`, refusing a pipe: a read under the lock would wait on it."""
    return Transcript.parse(read_regular_bytes(path, "the transcript"), path)


def _refuse_special(label: str, path: Path) -> None:
    """Refuse an existing `path` that is not a regular file: a write to a pipe can wait."""
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISREG(mode):
        raise InputValidationError(f"cannot write {label} {path}: not a regular file")


def _merge_line_of(markdown: Path) -> str:
    """Return the first merge stamp `markdown` holds, or "" when it holds none or does not read.

    Never computed from the `.merged.json` there now: that can be of a later merge than the one
    the markdown renders, and call-sweep tells the two apart by this line.
    """
    try:
        found = MERGE_STAMP_LINE.search(read_regular_bytes(markdown, "the markdown"))
    except InputValidationError:
        return ""
    return "" if found is None else merge_stamp(found[1].decode())


def _read_voices(path: Path) -> VoicesFile:
    """Return the voices file at `path`; one that is not of this version is refused."""
    try:
        return VoicesFile.model_validate_json(read_regular_bytes(path, "the voices file"))
    # ValueError covers pydantic's ValidationError.
    except ValueError as exc:
        raise InputValidationError(f"{path} is not a voices file: {exc}") from exc


def _refuse_irregular_voices(path: Path) -> None:
    """Refuse the voices file `path` when it is a link or another file that is not regular."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise InputValidationError(f"the voices file {path} is not a regular file")


def _rewrite_voices(path: Path, stored: VoicesFile) -> None:
    """Replace the regular file `path` with `stored`, whole."""
    _refuse_irregular_voices(path)
    _publish(path, stored.model_dump_json(indent=2) + "\n")


# The descriptor `_library_held` holds, for a command run inside it, as call-finish runs apply.
_HELD_LIBRARY: ContextVar[int | None] = ContextVar("held_library", default=None)


@contextmanager
def _library_held(folder: Path) -> Generator[int]:
    """Hold the library folder's lock, refused while a voices command that writes holds it.

    A forget run between a name's read and its write of a voices file would see
    that write put back the voice it cleared, and so would one run while a scan
    embeds or an apply reads the library. A calibrate run during a name, forget, scan or
    apply would measure entries and voices files that run is changing.

    It yields the locked folder's descriptor. The writes and deletes made under the lock
    go through it, so a folder renamed or replaced after the lock gets none of them;
    reads stay by path.
    """
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise InputValidationError(
                f"another voices name, forget, calibrate or scan is using {folder}; "
                "run this again after it"
            ) from None
        token = _HELD_LIBRARY.set(descriptor)
        try:
            yield descriptor
        finally:
            _HELD_LIBRARY.reset(token)
    finally:
        os.close(descriptor)


def _library_files(folder: Path) -> list[Path]:
    """Return each regular file in `folder` named *.voice*.json but *.voices.json, entries first.

    A scan's voices files are in it when it is also a folder of transcripts.
    """
    return [
        path
        for path in sorted(folder.iterdir(), key=lambda each: (not is_entry_name(each.name), each))
        if ".voice" in path.name
        and path.name.endswith(".json")
        and not path.name.endswith(".voices.json")
        and path.is_file()
    ]


def _library_entries(paths: Sequence[Path]) -> list[tuple[str, VoiceEntry]]:
    """Return every entry among a folder's `_library_files` `paths` with its file name.

    One that does not parse is one stderr line and is skipped.

    Raises:
        InputValidationError: A file cannot be read, so whose voice it holds is unknown.
    """
    found: list[tuple[str, VoiceEntry]] = []
    for path in paths:
        data = read_regular_bytes(path, "the entry")
        try:
            found.append((path.name, VoiceEntry.model_validate_json(data)))
        # ValueError covers pydantic's ValidationError.
        except ValueError as exc:
            _warn(f"voices: skipped {path.name}: {exc}")
    return found


def _held_library(folder: Path) -> list[Path]:
    """Return each file in `folder` an output must not be written through, sorted.

    Conflict copies too: a sync client's copy can be the only file left of an entry. A
    transcript kept in the library folder is none, though its name holds ".voice".
    """
    copies = [path for path in _library_files(folder) if not is_turns_name(path.name)]
    return sorted({*library_files(folder), *copies})


def _refuse_held_name(stored: VoicesFile, target: Path, who: str) -> None:
    """Refuse `who` while a record of `stored` holds it.

    A name apply matched has no entry, so the library checks of `voices name` cannot see it.
    """
    for each in stored.speakers:
        if each.named is not None and fold(each.named.name) == fold(who):
            raise InputValidationError(
                f"{each.label} of {target} is already named {each.named.name}"
            )


def _enrolled_file(
    folder: Path,
    locked: int,
    stored: VoicesFile,
    target: Path,
    record: VoicesSpeaker,
    who: str,
    found: Sequence[tuple[str, VoiceEntry]],
) -> tuple[str, VoiceEntry]:
    """Return the library file name of `who`'s entry of `record` and the entry it holds.

    The entry is written unless one is held.
    """
    # Its rewrite refuses a link: refused after the entry write, the entry would stay.
    _refuse_irregular_voices(target)
    label = record.label
    vector = record.centroid
    if vector is None:
        raise InputValidationError(f"{label} has no stored voice in {target}")
    source = VoiceSource(
        transcript=target.name,
        audio_sha256=stored.audio.sha256,
        label=label,
        intervals=record.intervals,
    )
    entry = VoiceEntry(
        schema_version=1,
        name=who,
        kind="named",
        model=stored.model,
        package=stored.package,
        dimension=stored.dimension,
        vector=vector,
        seconds=record.seconds,
        segments=record.segments,
        source=source,
        enrolled_at=now(),
        host=this_host(),
    )
    kept = next(
        ((each, held) for each, held in found if is_entry_name(each) and _same_entry(held, entry)),
        None,
    )
    if kept is not None:
        _refuse_replaced_entry(folder, locked, kept, stored)
        return kept
    _refuse_entry_clash(folder, found, who, stored)
    file_name, wrote = write_entry(folder, entry, dir_fd=locked)
    # Anything else at the name would leave the cleared centroid with no readable copy.
    if not wrote:
        raise InputValidationError(
            f"{folder / file_name} exists and is no entry of {who} from {label} "
            "of this recording; nothing was changed"
        )
    return file_name, entry


def _same_entry(held: VoiceEntry, entry: VoiceEntry) -> bool:
    """Whether `held` is `entry` as an earlier run wrote it, which is kept, never rewritten.

    It or the transcript can be renamed since: when, where and from which file it was
    written may differ.
    """
    written = {"enrolled_at": True, "host": True, "source": {"transcript": True}}
    return held.model_dump(exclude=written) == entry.model_dump(exclude=written)


def _refuse_entry_clash(
    folder: Path, found: Sequence[tuple[str, VoiceEntry]], who: str, stored: VoicesFile
) -> None:
    """Refuse `who` when `found` holds an entry of that name, recording and model.

    One entry of a name per recording and model, though the earlier one was renamed since.
    """
    for each, held in found:
        mine = (fold(held.name), held.source.audio_sha256, held.model)
        if is_entry_name(each) and mine == (fold(who), stored.audio.sha256, stored.model):
            raise InputValidationError(
                f"{who} already has an entry from {held.source.label} of this recording in "
                f"{folder / each}; nothing was changed"
            )


def _refuse_replaced_entry(
    folder: Path, locked: int, enrolled: tuple[str, VoiceEntry], stored: VoicesFile
) -> None:
    """Refuse `enrolled` unless its file in the folder `locked` still holds it or one like it.

    A sync can put another label's entry of the same name under the same file name.
    """
    file_name, entry = enrolled
    now = _entry_at(folder, file_name, locked)
    if not any(_same_entry(held, entry) for _, held in now):
        # A rerun cannot get past another entry of the name and recording: name it instead.
        _refuse_entry_clash(folder, now, entry.name, stored)
        raise InputValidationError(f"the library {folder} changed while name read it; run it again")


def _refuse_library_clash(
    found: Sequence[tuple[str, VoiceEntry]],
    stored: VoicesFile,
    record: VoicesSpeaker,
    who: str,
    was: str | None,
    *,
    reembeds: bool,
) -> None:
    """Refuse `who` for `record` when the library's entries clash with it.

    `was` is the name a match gave the record: its entries hold the voice it matched.
    `reembeds` is whether the record's voice was embedded again (a matched or cleared label).
    """
    if any(held.kind == "self" and fold(held.name) == fold(who) for _, held in found):
        raise InputValidationError(f"{who} is the name of a self entry")
    for _, held in found:
        if fold(held.name) != fold(who):
            if was is not None and fold(held.name) == fold(was):
                continue
            # A run stopped before its voices file write leaves the centroid stored, or for a
            # re-embedded label (matched or cleared) an entry of its intervals: a re-embed can
            # differ from that entry.
            source = (held.source.audio_sha256, held.source.label)
            mine = source == (stored.audio.sha256, record.label)
            if held.model == stored.model and (
                held.vector == record.centroid or (reembeds and mine)
            ):
                raise InputValidationError(f"{record.label} is already enrolled as {held.name}")
            continue
        if unicodedata.normalize("NFC", held.name) != who:
            raise InputValidationError(f"{who} differs from the library's {held.name} only in case")
        if held.source.audio_sha256 == stored.audio.sha256 and held.source.label != record.label:
            raise InputValidationError(f"{who} already has an entry from this recording")


def _matched_name(record: VoicesSpeaker) -> str | None:
    """Return the name a match gave `record`, which then holds no voice; None otherwise."""
    named = record.named
    if record.centroid is not None or named is None:
        return None
    match named.by:
        case "matched":
            return named.name
        case "enrolled":
            return None
        case _:
            assert_never(named.by)


def _forgotten_voice(record: VoicesSpeaker) -> bool:
    """Whether a forget or purge cleared `record`'s centroid: its stored intervals remain."""
    match record.reason:
        case "forgotten" | "purged":
            return record.centroid is None
        case "thin" | "named" | None:
            return False
        case _:
            assert_never(record.reason)


def _reembedded(source: Source, turns: Path, record: VoicesSpeaker) -> VoicesSpeaker:
    """Return `record`'s label with its stored intervals embedded again, in one worker run.

    Raises:
        InputValidationError: The recording is gone or changed, or the voice is thin.
    """
    audio, sha256 = _scan_audio(source, turns)
    heard = _embed_private(audio, sha256, record.intervals)
    again = speaker_record(record.label, record.intervals, heard.embeddings)
    if again.centroid is None:
        raise InputValidationError(f"{record.label} is thin")
    return again


def _refuse_changed(turns: Path, loaded: Transcript, target: Path, stored: VoicesFile) -> None:
    """Refuse turns.json or the voices file that no longer holds what was read or written there.

    A relabel or another write meanwhile: the writes after it would undo it.
    """
    if _read_turns(turns) != loaded:
        raise InputValidationError(f"{turns} changed while name read it; run it again")
    if _read_voices(target) != stored:
        raise InputValidationError(f"{target} changed while name read it; run it again")


def _refuse_moved_outputs(
    folder: Path,
    locked: int,
    stored: VoicesFile,
    loaded: Transcript,
    outputs: Mapping[str, Path],
    who: str,
) -> None:
    """Refuse an output changed from `loaded` or `stored`, or one whose write lands amiss.

    Amiss is on a pipe, a recording, a library file or `who`'s new entry: the markdown and
    turns.json are written through a link, as apply writes them.
    """
    _refuse_special("the markdown", outputs["the markdown"])
    here, mine = folder.stat(), os.fstat(locked)
    # The files listed by path below would not be the ones the entry write lands beside.
    if (here.st_dev, here.st_ino) != (mine.st_dev, mine.st_ino):
        raise InputValidationError(
            f"the library {folder} was replaced while name read it; run it again"
        )
    library = {f"the library file {path}": path for path in _held_library(folder)}
    plan_outputs(outputs, {**_recordings(outputs["turns.json"], loaded), **library})
    entry = entry_file_name(who, stored.audio.sha256, stored.model)
    _refuse_entry_links(outputs, folder, locked, entry)
    # Last: an edit made while the library is listed would be undone too.
    _refuse_changed(outputs["turns.json"], loaded, outputs["the voices file"], stored)


def _corrected_turns(loaded: Transcript, stored: VoicesFile, current: VoicesFile) -> Transcript:
    """Return `loaded`, as `current`'s names render the turns `stored`'s names rendered."""
    back = rendered_labels(stored, loaded.turns)
    scanned = [
        turn.model_copy(update={"speaker": back.get(turn.speaker, turn.speaker)})
        for turn in loaded.turns
    ]
    # The render's params go with its names: one that renders none leaves no count of them.
    params = {
        key: value for key, value in loaded.engine.params.items() if not key.startswith("voices")
    }
    engine = loaded.engine.model_copy(update={"params": params})
    unrendered = loaded.model_copy(update={"turns": scanned, "engine": engine})
    return render(unrendered, current) or unrendered


def _write_corrected(
    folder: Path,
    locked: int,
    outputs: Mapping[str, Path],
    loaded: Transcript,
    stored: VoicesFile,
    current: VoicesFile,
    who: str,
) -> None:
    """Write `current` over the voices file `stored` was read from, then the turns it renders.

    Each write is checked again just before it: a link or an edit made during the write before
    would take it or be undone.
    """
    _refuse_moved_outputs(folder, locked, stored, loaded, outputs, who)
    _rewrite_voices(outputs["the voices file"], current)
    shown = _corrected_turns(loaded, stored, current)
    # The markdown first, in apply's order.
    writes = {
        "the markdown": _merge_line_of(outputs["the markdown"]) + to_markdown(shown),
        "turns.json": shown.model_dump_json(indent=2) + "\n",
    }
    for key, text in writes.items():
        _refuse_moved_outputs(folder, locked, current, loaded, outputs, who)
        _write_artifact(outputs[key], text)


def _write_enrolled(
    folder: Path,
    locked: int,
    outputs: Mapping[str, Path],
    loaded: Transcript,
    stored: VoicesFile,
    current: VoicesFile,
    enrolled: tuple[str, VoiceEntry],
) -> None:
    """Write `current`, naming the entry `enrolled`, over the voices file `stored` was read from.

    A sync during the entry write, such as another label's purge, would be undone.
    """
    _refuse_changed(outputs["turns.json"], loaded, outputs["the voices file"], stored)
    # Last: a sync during those reads can put another label's entry under the file name.
    _refuse_replaced_entry(folder, locked, enrolled, stored)
    _rewrite_voices(outputs["the voices file"], current)


@voices_app.command(name="name")
def voices_name(
    transcript: Path = typer.Argument(..., help="The .md, .turns.json or .voices.json path."),
    label: str = typer.Argument(..., help='The speaker record, such as "Speaker 1".'),
    person: str = typer.Argument(..., help="Who the speaker is."),
) -> None:
    """Enroll one speaker's stored voice as PERSON, then clear it from the voices file.

    A label a match named holds no voice: its intervals are embedded again, and the
    turns and markdown are rendered with PERSON. So is one a forget or purge cleared,
    which has no name to replace: its voices file is rewritten and its turns kept.

    Run again after a failure between the two writes, it keeps the entry written
    and finishes the voices file.
    """
    try:
        folder = library_dir(os.environ)
        who = person_name(person)
        target = companion(transcript, ".voices.json")
        with _library_held(folder) as locked:
            stored = _read_voices(target)
            # A relabel since the scan moves a label onto another voice.
            turns = companion(transcript, ".turns.json")
            loaded = Transcript.load(turns)
            if not fits(stored, loaded.turns):
                raise InputValidationError(f"{target} is stale; run scribe voices scan {turns}")
            # Another recording's voices file can hold the same turns.
            scope = _pass_scope(loaded)
            if scope is None or scope.source.sha256 != stored.audio.sha256:
                raise InputValidationError(f"{target} is of other audio than {turns}")
            # A name a label renders as stands for that label.
            stored_label = rendered_labels(stored, loaded.turns).get(label, label)
            record = next((each for each in stored.speakers if each.label == stored_label), None)
            was = None if record is None else _matched_name(record)
            reembeds = was is not None or (record is not None and _forgotten_voice(record))
            if record is None or (record.centroid is None and not reembeds):
                raise InputValidationError(f"{label} has no stored voice in {target}")
            _refuse_held_name(stored, target, who)
            markdown = companion(transcript, ".md")
            outputs = {"the voices file": target, "turns.json": turns, "the markdown": markdown}
            matched = record.match
            if reembeds:
                # A name a match gave, or a forget, holds no voice: embed its intervals again.
                _refuse_special("the markdown", markdown)
                _refuse_special("turns.json", turns)
                record = _reembedded(scope.source, turns, record)
            listed = _library_files(folder)
            found = _library_entries(listed)
            _refuse_library_clash(found, stored, record, who, was, reembeds=reembeds)
            if reembeds:
                # After the worker run and the library read, either of which a change can outlast.
                _refuse_moved_outputs(folder, locked, stored, loaded, outputs, who)
                # The checks of the entry write saw only the entries listed: a sync can move one.
                if _library_files(folder) != listed:
                    raise InputValidationError(
                        f"the library {folder} changed while name read it; run it again"
                    )
            enrolled = _enrolled_file(folder, locked, stored, target, record, who, found)
            named = VoicesNamed(name=who, by="enrolled", entry=enrolled[0])
            # A corrected name keeps how it was scored, now as an enrolled name.
            match = (
                matched.model_copy(update={"decision": "enrolled", "name": who})
                if was is not None and matched is not None
                else None
            )
            cleared = record.model_copy(
                update={"centroid": None, "reason": "named", "named": named, "match": match}
            )
            speakers = [cleared if each.label == stored_label else each for each in stored.speakers]
            current = stored.model_copy(update={"speakers": speakers})
            if was is None:
                _write_enrolled(folder, locked, outputs, loaded, stored, current, enrolled)
            else:
                _write_corrected(folder, locked, outputs, loaded, stored, current, who)
    except (AppError, OSError) as exc:
        _fail(AppError(str(exc)))
    spoken = f"{record.segments} segments, {record.seconds:.1f} s"
    _warn(f"enrolled {who} from {label} of {transcript}: {spoken}.")


def _voices_files(folders: Sequence[Path]) -> tuple[list[Path], list[Path]]:
    """Return every *.voices.json file directly in each folder, sync conflict copies included.

    With them, the temporary files killed writes left there.
    """
    found: list[Path] = []
    left: list[Path] = []
    for folder in folders:
        try:
            listed = sorted(folder.iterdir())
            found += [
                path for path in listed if path.name.endswith(".voices.json") and path.is_file()
            ]
        except OSError as exc:
            raise InputValidationError(f"cannot read {folder}: {exc}") from exc
        left += [path for path in listed if is_temporary(path.name)]
    return found, left


def _calibration_in_use(library: Path, *, strict: bool = False) -> Calibration | None:
    """Return the calibration every decision uses, None when the library holds none.

    Strict, a calibration file that cannot be read or parsed is refused, not skipped.
    """
    found = calibration_in_use(library, None if strict else _warn)
    return None if found is None else found[1]


# A forgotten name's unit means and vectors per model key and vector length. A self name has
# the mean of its counted self entries too: held ones can pull the mean of all away from it.
type _Cuts = Mapping[tuple[str, int], tuple[Sequence[Sequence[float]], Sequence[list[float]]]]


def _forgets(centroid: list[float] | None, model: str, cuts: _Cuts | None, cut: float) -> bool:
    """Whether a stored centroid is cleared: any one when `cuts` is None, else one at `cut`.

    One at `cut` against any of the means is cleared, and so is a copy of one of the vectors:
    the mean of several can score it lower.
    """
    if centroid is None:
        return False
    if cuts is None:
        return True
    means, vectors = cuts.get((model, len(centroid)), ((), ()))
    if centroid in vectors:
        return True
    return any(math.sumprod(mean, centroid) >= cut for mean in means)


def _still_current(path: Path, stored: VoicesFile, cleared: VoicesFile) -> VoicesFile:
    """Return `cleared`, current for the turns beside `path` where `stored` is current for them.

    A name cleared no longer maps the label a render gave its turns back to the scanned one,
    so the turns would read as changed, and the rescan that follows puts back every voice
    the clear removed.
    """
    try:
        turns_path = companion(path, ".turns.json")
        turns = _read_turns(turns_path)
    except AppError:
        return cleared
    if not same_turns(stored, turns.turns):
        return cleared
    fingerprint = turns_fingerprint(turns.turns, rendered_labels(cleared, turns.turns))
    return cleared.model_copy(update={"turns_fingerprint": fingerprint})


def _refuse_amiss(
    path: Path,
    stored: VoicesFile,
    loaded: Transcript,
    outputs: Mapping[str, Path],
    folders: Collection[Path],
) -> dict[Path, Path]:
    """Refuse a write to `outputs` that lands amiss, or the turns or `path` changed since read.

    Amiss is on a recording, a pipe, or through a link into the library or one of `folders`,
    where the other calls' files and every entry, a missing one too, are. A change since
    `loaded` and `stored` were read would be undone. Return the file each output lands on.
    """
    # Read first: a link made while they read is still looked at below.
    if _read_turns(outputs["turns.json"]) != loaded:
        raise InputValidationError(f"{outputs['turns.json']} changed while forget read it")
    if _read_voices(path) != stored:
        raise InputValidationError(f"{path} changed while forget read it")
    library = library_dir(os.environ)
    held = {f"the library file {each}": each for each in library_files(library)}
    plan_outputs(
        {"the voices file": path, **outputs}, {**_recordings(outputs["turns.json"], loaded), **held}
    )
    # Written last, it refuses a link: the outputs written before would show a name it keeps.
    if not stat.S_ISREG(path.lstat().st_mode):
        raise InputValidationError(f"the voices file {path} is not a regular file")
    locked = _HELD_LIBRARY.get()
    shut = [each.stat() for each in (library, *folders)]
    shut += [] if locked is None else [os.fstat(locked)]
    for label, target in outputs.items():
        _refuse_special(label, target)
        hop = target
        # Each step: another call's own link out of its folder leads to its recording.
        for _ in range(_MAX_LINKS):
            if not hop.is_symlink():
                break
            hop = hop.parent / os.readlink(hop)  # noqa: PTH115 - Path.readlink drops a trailing "/"
            # A step that cannot be found takes no write.
            with suppress(OSError):
                parent = hop.parent.stat()
                if any((parent.st_dev, parent.st_ino) == (it.st_dev, it.st_ino) for it in shut):
                    raise InputValidationError(
                        f"{label} {target} links into the library or a folder forget reads: {hop}"
                    )
    return {target: _destination(target) for target in outputs.values()}


def _unrendered(
    path: Path, stored: VoicesFile, kept: VoicesFile, folders: Collection[Path]
) -> tuple[VoicesFile, dict[Path, str], Callable[[], Mapping[Path, Path]]]:
    """Return `kept`, each output beside `path` it changes with its text, and the outputs' check.

    The markdown comes first, and each write runs the check, `_refuse_amiss`, before it and
    goes to the file the check found it lands on. The turns that `stored` rendered take their
    scanned labels again where `kept` renders no name for them; the names it still renders
    stay, and `kept` takes the fingerprint of the turns so written, which is the scan's where
    no name renders. No output where the turns do not read or are not the ones `stored` was
    scanned from, or `kept` leaves them as they are.

    Raises:
        InputValidationError: `_refuse_amiss` refuses the writes.
    """
    try:
        turns_path = companion(path, ".turns.json")
        loaded = _read_turns(turns_path)
    except AppError:
        return kept, {}, dict
    if not same_turns(stored, loaded.turns):
        return kept, {}, dict
    # Only a name the turns show is shown again: with no calibration, apply and name show none.
    showing = set(rendered_labels(stored, loaded.turns).values())
    speakers = [
        each if each.label in showing else each.model_copy(update={"named": None})
        for each in kept.speakers
    ]
    shown = _corrected_turns(loaded, stored, kept.model_copy(update={"speakers": speakers}))
    if shown == loaded:
        return kept, {}, dict
    outputs = {"turns.json": turns_path, "the markdown": companion(turns_path, ".md")}
    check = partial(_refuse_amiss, path, stored, loaded, outputs, folders)
    check()
    # The markdown first, in apply's order.
    fingerprint = turns_fingerprint(shown.turns, rendered_labels(kept, shown.turns))
    return (
        kept.model_copy(update={"turns_fingerprint": fingerprint}),
        {
            outputs["the markdown"]: _merge_line_of(outputs["the markdown"]) + to_markdown(shown),
            turns_path: shown.model_dump_json(indent=2) + "\n",
        },
        check,
    )


def _put_back(written: Mapping[Path, tuple[bytes | None, str]]) -> None:
    """Return each file `written` names to the bytes it held, or remove it if it held none.

    Only one that still holds the text this run wrote: a change made since is kept. One that
    held text that is not UTF-8 is left.
    """
    for landed, (previous, text) in written.items():
        with suppress(OSError, ValueError):
            if landed.read_bytes() != text.encode():
                continue
            if previous is None:
                landed.unlink()
            else:
                _write_artifact(landed, previous.decode())


def _clear_centroids(
    files: Sequence[Path],
    folders: Collection[Path],
    reason: Literal["forgotten", "purged"],
    cuts: _Cuts | None,
    calibration: Calibration | None,
    folded: str | None = None,
) -> int:
    """Null each centroid `_forgets` picks in `files`, from `folders`; return how many it nulled.

    The cut is `forget_cut` of `calibration` in a file of its model, else of None: T is a
    score of that model alone. A record named as `folded` is marked with `reason` too, and
    names nobody after.
    Clearing all, a file that does not parse is one stderr line and is skipped.

    Raises:
        InputValidationError: A file cannot be read, or does not parse while
            clearing a name's voice; the forget deletes no entry, so a rerun
            still finds what it would clear.
    """
    cleared = 0
    # Links last: one to a file cleared before it then needs no rewrite, which a link refuses.
    for path in sorted(files, key=Path.is_symlink):
        data = read_regular_bytes(path, "the voices file")
        try:
            stored = VoicesFile.model_validate_json(data)
        # ValueError covers pydantic's ValidationError.
        except ValueError as exc:
            if cuts is not None:
                raise InputValidationError(f"{path} is not a voices file: {exc}") from exc
            _warn(f"voices forget: skipped {path}: {exc}")
            continue
        mine = calibration is not None and calibration.model == stored.model
        cut = forget_cut(calibration if mine else None)
        speakers = [
            speaker.model_copy(
                update={"centroid": None, "reason": reason, "named": None, "match": None}
            )
            if _forgets(speaker.centroid, stored.model, cuts, cut)
            or (speaker.named is not None and fold(speaker.named.name) == folded)
            else speaker
            for speaker in stored.speakers
        ]
        changed = [
            old for new, old in zip(speakers, stored.speakers, strict=True) if new is not old
        ]
        if changed:
            kept = _still_current(path, stored, stored.model_copy(update={"speakers": speakers}))
            # Before any write: a refused output leaves the call as it was.
            for alias in files:
                # A link to this file reads it cleared, so its own turns would keep the name:
                # `_unrendered` refuses a link whose turns it would write back.
                if alias.is_symlink() and alias.samefile(path):
                    _unrendered(alias, stored, kept, folders)
            kept, unrendered, check = _unrendered(path, stored, kept, folders)
            written: dict[Path, tuple[bytes | None, str]] = {}
            try:
                # The voices file last: until it is written, a rerun finds the name to clear
                # and writes the outputs again.
                for target, text in unrendered.items():
                    # Where the check found it lands: a link made since takes no write.
                    landed = check()[target]
                    previous = None
                    with suppress(FileNotFoundError):
                        previous = landed.read_bytes()
                    written[landed] = previous, text
                    _write_artifact(landed, text)
                # A change made since would leave the outputs stale, or be undone.
                for target, text in unrendered.items():
                    if read_regular_bytes(target, "the output") != text.encode():
                        raise InputValidationError(f"{target} changed while forget wrote it")
                if _read_voices(path) != stored:
                    raise InputValidationError(f"{path} changed while forget wrote it")
                _rewrite_voices(path, kept)
            except (AppError, OSError) as exc:
                _put_back(written)
                raise InputValidationError(f"cannot rewrite {path}: {exc}") from exc
            cleared += sum(old.centroid is not None for old in changed)
    return cleared


def _entries_named(
    folder: Path, folded: str
) -> tuple[list[Path], list[HeldVoice], list[tuple[str, VoiceEntry]]]:
    """Return each `_library_files` file whose `name` folds to `folded` or is a broken temporary.

    With it, the entries among those files, an entry file before its conflict copies:
    a copy may hold the only vector a scanned centroid repeats. Last, the entries
    `read_entries` returns, from the same bytes: a second read can lose a self entry
    that decides which count, and the forget deletes what this read found.

    Raises:
        InputValidationError: A file cannot be read, or one of the name holds no
            vector that reads, so its voice is unknown.
    """
    paths: list[Path] = []
    found: list[HeldVoice] = []
    kept: dict[tuple[str, str, str, str], tuple[str, VoiceEntry]] = {}
    for path in _library_files(folder):
        data = read_regular_bytes(path, "the entry")
        try:
            entry = VoiceEntry.model_validate_json(data) if is_entry_name(path.name) else None
        # ValueError covers pydantic's ValidationError; read_entries skips the file too.
        except ValueError:
            entry = None
        if entry is not None:
            key = (entry.kind, fold(entry.name), entry.source.audio_sha256, entry.model)
            first = kept.get(key)
            # As in read_entries: a key's entry is its first sized one, else its first.
            if first is None or (is_sized(entry) and not is_sized(first[1])):
                kept[key] = (path.name, entry)
        try:
            held = NamedFile.model_validate_json(data)
        # ValueError covers pydantic's ValidationError.
        except ValueError as exc:
            # A write killed part way: its voice was never enrolled, and part of it is here.
            if is_temporary(path.name):
                paths.append(path)
            else:
                _warn(f"voices forget: kept {path.name}, which names nobody: {exc}")
            continue
        if fold(held.name) == folded:
            paths.append(path)
            try:
                found.append(HeldVoice.model_validate_json(data))
            except ValueError as exc:
                raise InputValidationError(f"cannot read the voice in {path}: {exc}") from exc
    return paths, found, list(kept.values())


@voices_app.command(name="forget")
def voices_forget(
    name: str | None = typer.Argument(None, help="The name to forget."),
    unnamed: bool = typer.Option(False, "--unnamed", help="Clear every stored centroid instead."),
    folders: list[Path] = typer.Option(
        ..., "--in", metavar="FOLDER", help="A folder whose voices files are cleared. Repeatable."
    ),
) -> None:
    """Delete a name's entries and clear each stored centroid that matches it, or clear them all.

    Copies may remain in the synced folder's trash and version history.
    """
    try:
        if (name is None) != unnamed:
            raise InputValidationError("give exactly one of NAME and --unnamed")
        library = library_dir(os.environ)
        with _library_held(library) as locked:
            # Listed under the lock: an apply or scan holding it may be writing a voices file.
            files, left = _voices_files(folders)
            # A scan writing one now fails that transcript, and a rerun writes it again.
            for path in left:
                path.unlink(missing_ok=True)
            if name is None:
                cleared = _clear_centroids(files, folders, "purged", None, None)
                _warn(f"voices forget: cleared {cleared} centroids")
                return
            folded = fold(name.strip())
            paths, found, entries = _entries_named(library, folded)
            # Keyed by the vector's length too: only vectors of one length average.
            grouped: dict[tuple[str, int], tuple[dict[str, list[float]], list[list[float]]]] = {}
            for entry in found:
                averaged, every = grouped.setdefault((entry.model, len(entry.vector)), ({}, []))
                every.append(entry.vector)
                # An entry and its conflict copies of one length are one enrollment in the mean.
                averaged.setdefault(entry.source.audio_sha256, entry.vector)
            # A skipped file could hold a lower T, and a rerun lacks the entries deleted here.
            calibration = _calibration_in_use(library, strict=True)
            means = {
                key: [mean] if (mean := unit_mean(list(averaged.values()))) is not None else []
                for key, (averaged, _) in grouped.items()
            }
            current = current_entries(entries)
            if any(not is_named(entry) and fold(entry.name) == folded for entry in current):
                by_key: dict[tuple[str, int], list[VoiceEntry]] = {}
                try:
                    for entry in counted_self(current, calibration)[0]:
                        if fold(entry.name) == folded:
                            by_key.setdefault((entry.model, len(entry.vector)), []).append(entry)
                    selves = {key: self_prototype(mine) for key, mine in by_key.items()}
                # Self entries that cannot be counted add no mean, so the forget still deletes them.
                except InputValidationError:
                    selves = {}
                for key, prototype in selves.items():
                    if key in means:
                        means[key].append(prototype)
            cuts = {key: (means[key], every) for key, (_, every) in grouped.items()}
            cleared = _clear_centroids(files, folders, "forgotten", cuts, calibration, folded)
            for path in paths:
                with naming_folder(library):
                    os.unlink(path.name, dir_fd=locked)
            deleted = len(paths)
    except (AppError, OSError) as exc:
        _fail(AppError(str(exc)))
    _warn(
        f"voices forget: deleted {deleted} entries and cleared {cleared} centroids; copies "
        "may remain in the synced folder's trash and version history"
    )


@voices_app.command(name="list")
def voices_list() -> None:
    """Print one line per name in the library: its entries and seconds of speech."""
    try:
        library = library_dir(os.environ)
        entries = current_entries(read_entries(library, _warn))
        held = counted_self(entries, _calibration_in_use(library))[1]
    except (AppError, OSError) as exc:
        _fail(AppError(str(exc)))
    named: list[VoiceEntry] = []
    selves: list[VoiceEntry] = []
    for entry in entries:
        match entry.kind:
            case "named":
                named.append(entry)
            case "self":
                selves.append(entry)
            case _:
                assert_never(entry.kind)
    for of_kind, suffix in ((named, ""), (selves, " (self)")):
        shown = display_names(of_kind)
        for folded in sorted(shown):
            mine = [entry for entry in of_kind if fold(entry.name) == folded]
            noun = "entry" if len(mine) == 1 else "entries"
            seconds = sum(entry.seconds for entry in mine)
            line = f"{shown[folded]}{suffix}: {len(mine)} {noun}, {seconds:.1f} s of speech"
            reasons = [why for entry, why in held if any(entry is each for each in mine)]
            for why in dict.fromkeys(reasons):
                line += f"; {reasons.count(why)} held: {why}"
            typer.echo(line)


_SHOWN_WORDS = 12
_TOP_NAMES = 3


@voices_app.command(name="show")
def voices_show(
    transcript: Path = typer.Argument(..., help="The .md, .turns.json or .voices.json path."),
) -> None:
    """Print each speaker record: its speech, state, closest library names and longest turn."""
    try:
        library = read_entries(library_dir(os.environ), _warn)
        stored = _read_voices(companion(transcript, ".voices.json"))
        loaded = companion(transcript, ".turns.json")
        turns = Transcript.load(loaded).turns
        if not same_turns(stored, turns):
            raise InputValidationError(f"{loaded} changed since its scan; run scribe voices scan")
    except (AppError, OSError) as exc:
        _fail(AppError(str(exc)))
    # An entry of this recording would score its own speaker, and a centroid of
    # another model is not comparable with this model's entries.
    others = [
        entry
        for entry in current_entries(library)
        if entry.source.audio_sha256 != stored.audio.sha256 and stored.model == model_key()
    ]
    shown = display_names(others)
    means = prototypes(others)
    # A render gave the turns of a named record's label its name.
    spoken_as = {label: name for name, label in rendered_labels(stored, turns).items()}
    for record in stored.speakers:
        match record.reason:
            case None:
                state = "unnamed"
            case "named":
                state = "named" if record.named is None else f"named {record.named.name}"
            case "thin" | "forgotten" | "purged":
                state = record.reason
            case _:
                assert_never(record.reason)
        if record.match is not None:
            state += f", decision {record.match.decision}"
        centroid = record.centroid
        scores = [
            (math.sumprod(mean, centroid), folded)
            for folded, mean in means.items()
            if centroid is not None and len(mean) == len(centroid)
        ]
        best = sorted(scores, key=lambda pair: (-pair[0], pair[1]))[:_TOP_NAMES]
        top = ", ".join(f"{shown[folded]} {score:.2f}" for score, folded in best) or "none"
        heard = spoken_as.get(record.label, record.label)
        mine = [turn for turn in turns if turn.speaker == heard]
        longest = max(mine, key=lambda turn: turn.end - turn.start, default=None)
        words = " ".join(longest.text.split()[:_SHOWN_WORDS]) if longest else ""
        spoken = f"{record.seconds:.1f} s, {record.segments} segments"
        typer.echo(f'{record.label}: {spoken}, {state}; top {top}; "{words}"')


@voices_app.command(name="calibrate")
def voices_calibrate(
    folders: list[Path] = typer.Argument(
        ..., metavar="FOLDER...", help="A folder whose voices files are read."
    ),
) -> None:
    """Write the threshold T and margin M from the library's entries and the voices files.

    T is 0.02 above the highest impostor score used, never below 0.60 under 200 certain
    impostor pairs, and 0.60 with none used. Certain pairs are used; with none, pairs of one
    voices file's centroids at or below the median split_half. M is 0.05 under 20 certain
    genuine pairs, then the 5th percentile genuine margin, never below 0. M stays 0.05 while
    fewer than 2 entries have a margin: an entry has one when its name and another name both
    have entries of other recordings. The file is written once into the library, and the one
    with most certain pairs is used. The self entries are counted with the new T: the seed
    host's counted ones join the genuine pairs, their prototype's scores against the voices
    files that have a mic record are the echo, and each other host's scores against it are
    cross_host_self.
    """
    try:
        for folder in folders:
            if not is_folder(folder):
                raise InputValidationError(f"{folder} is not a folder")
        library = library_dir(os.environ)
        with _library_held(library) as locked:
            everyone = current_entries(read_entries(library, _warn))
            entries = [entry for entry in everyone if is_named(entry)]
            files: list[VoicesFile] = []
            # A file named twice, by a repeated folder or a link, would weigh twice in the median.
            seen: set[tuple[int, int]] = set()
            for path in _voices_files(folders)[0]:
                held = path.stat()
                identity = (held.st_dev, held.st_ino)
                if is_conflict_copy(path.name) or identity in seen:
                    continue
                seen.add(identity)
                stored = _read_voices(path)
                if stored.model != model_key():
                    continue
                # The scan reruns such a file; scored, two short centroids would set T.
                if not is_sized_file(stored):
                    raise InputValidationError(
                        f"cannot calibrate from a stored vector: {path} is not of dimension "
                        f"{DIMENSION}; scan it again"
                    )
                files.append(stored)
            certain = certain_impostor_pairs(entries)
            proxies = proxy_impostor_pairs(files)
            # An overflowed score counts as a pair, though no statistic of the file need show it.
            require_finite([*certain, *proxies])
            cut = proxy_cut(files)
            # Over-split speakers read as impostors that are not; with a certain pair, none is used.
            used = certain or [score for score in proxies if cut is None or score <= cut]
            dropped = 0 if certain else len(proxies) - len(used)
            top, ruled = threshold(certain, used)
            # T uses no self entry. No cross-host measurement precedes this file:
            # only home ones count.
            counted = count_self(everyone, top, ())[0]
            pairs, margins = genuine_scores(entries, counted)
            prototype = self_prototype(counted) if counted else None
            echo = (
                []
                if prototype is None
                else [
                    math.sumprod(prototype, speaker.centroid)
                    for stored in files
                    if stored.mic is not None
                    for speaker in stored.speakers
                    if speaker.centroid is not None
                ]
            )
            elsewhere = cross_host_scores(everyone, counted)
            require_finite([*pairs, *margins, *echo])
            spread, percentile = margin(pairs, margins)
            made_at = now()
            calibration = Calibration(
                schema_version=1,
                model=model_key(),
                rule_version=1,
                made_at=made_at,
                host=this_host(),
                T=top,
                M=spread,
                certain_pairs=len(certain) + len(pairs),
                kinds=CalibrationKinds(
                    certain_impostor=stats(certain),
                    proxy_impostor=stats(proxies),
                    certain_genuine=stats(pairs),
                    margin=stats(margins),
                    echo=stats(echo),
                ),
                proxy_dropped=dropped,
                cross_host_self=elsewhere,
                # The entries that make pairs; cross_host_self counts the ones it scores.
                inputs=CalibrationInputs(
                    voices_files=len(files), entries=len(entries) + len(counted)
                ),
            )
            text = calibration.model_dump_json(indent=2) + "\n"
            written = calibration_name(made_at, text)
            write_once(library, written, text, dir_fd=locked)
    except (AppError, OSError) as exc:
        _fail(AppError(str(exc)))
    # Finite but huge margins overflow the 5th percentile past what Calibration holds.
    except ValueError as exc:
        _fail(InputValidationError(f"cannot calibrate from a stored vector: {exc}"))
    _warn(
        f"calibrated {model_key()}: T {top:.3f} ({'rule' if ruled else 'floor'}), "
        f"M {spread:.3f} ({'5th percentile' if percentile else 'fixed'}), "
        f"{calibration.certain_pairs} certain pairs; wrote {written}"
    )


@app.command(name="call-watch")
def call_watch_command(
    session: str = typer.Option("Call", "--session", help="The Audio Hijack session to run."),
    apps: list[str] | None = typer.Option(
        None,
        "--app",
        metavar="PREFIX",
        help="A bundle ID prefix that counts as a call app. Repeatable; replaces the default list.",
    ),
) -> None:
    """Run an Audio Hijack session while a call app holds the microphone (macOS).

    Starts the session 3 s after a call app takes the microphone and stops it 30 s
    after the last one lets go. Needs Audio Hijack's "Allow execution of external
    scripts" setting. Runs until killed.
    """
    # Imported here so no other command pays for what it loads.
    from scribe import call_watch  # noqa: PLC0415  # see above

    configure()
    try:
        call_watch.require_macos(sys.platform)
        if not session.strip():
            raise InputValidationError("--session needs a name")
        if apps is not None and not all(prefix.strip() for prefix in apps):
            raise InputValidationError("--app needs a bundle ID prefix")
        call_watch.watch(
            session_terms.state_dir(os.environ, home=Path.home()) / "call-watch",
            session=session,
            apps=tuple(apps) if apps else call_watch.DEFAULT_APPS,
            sessions_plist=call_watch.sessions_plist(Path.home()),
        )
    except AppError as exc:
        _fail(exc)


@app.command(name="call-publish")
def call_publish_command(
    mic_path: Path = typer.Argument(..., metavar="MIC", help="The call's microphone stem."),
    app_path: Path = typer.Argument(..., metavar="APP", help="The call's app stem."),
    to: Path | None = typer.Option(
        None,
        "--to",
        metavar="DIR",
        help="The folder to move both stems into. Default: leave them where they are.",
    ),
) -> None:
    """Publish a finished call's two stems with a sidecar, and print their two paths.

    MIC and APP are Audio Hijack's "Call YYYYMMDD HHMM mic.mp4" and "... app.mp4".
    With --to, both stems arrive in DIR whole or not at all, keeping their times,
    and each source is moved into "published/" beside it, kept and never
    deleted, once both copies are in place. A name in DIR that holds another
    recording is never overwritten: the pair takes the next free number, as in
    "... mic 2.mp4". The sidecar, "Call
    YYYYMMDD HHMM.json" beside the stems, gives each stem's size, md5 and length.
    Prints the mic path and then the app path, one per line. Run again after a
    failure, it finishes what the failed run left. Exits 3, with nothing done,
    when another publish holds the lock for 300 s.
    """
    # Imported here so no other command pays for what it loads.
    from scribe import call_publish  # noqa: PLC0415  # see above

    configure()
    try:
        paths = call_publish.publish(mic_path, app_path, to)
    except PublishBusyError as exc:
        typer.echo(f"scribe: {_one_line(exc)}", err=True)
        raise typer.Exit(_EXIT_BUSY) from exc
    except AppError as exc:
        _fail(exc)
    # A log line stderr did not take would fail again at shutdown and exit 120.
    _drop_unwritable_stderr()
    for path in paths:
        typer.echo(str(path))


def _call_with_defaults(command: Callable[..., None], **given: object) -> None:
    """Call a command function as typer would: each parameter not given takes its declared default.

    Called as a plain function, a command receives its typer.Option or
    typer.Argument placeholder, not the value behind it.
    """
    kwargs: dict[str, object] = {}
    for name, parameter in inspect.signature(command).parameters.items():
        default = cast("object", parameter.default)
        if name in given:
            kwargs[name] = given[name]
        elif isinstance(default, ParameterInfo):
            kwargs[name] = default.default
    command(**kwargs)


@app.command(name="call-finish")
def call_finish_command(
    mic_path: Path = typer.Argument(..., metavar="MIC", help="The call's microphone stem."),
    app_path: Path = typer.Argument(..., metavar="APP", help="The call's app stem."),
    to: Path | None = typer.Option(
        None,
        "--to",
        metavar="DIR",
        help="The folder to move both stems into. Default: leave them where they are.",
    ),
    receipt: Path | None = typer.Option(
        None,
        "--receipt",
        metavar="FILE",
        hidden=True,
        help="The call's published receipt, which call-sweep passes.",
    ),
) -> None:
    """Finish a call: publish its stems, transcribe both, merge them and write the turns.

    Publishes the pair as call-publish does, then transcribes the mic stem with
    --no-diarize and the app stem with the defaults, merges the two transcripts
    and runs turns on the merged file. Exits 0 when every step succeeds, or at
    once when "<mic stem>.merged.json" is a file newer than the call's
    "*.published.json" receipt, which call-sweep passes, or, with no receipt, newer
    than the mic stem (when the mic stem is newer than that file, it must still be the
    one the file was built from: its sha256 is the one in the file's mic track, or, when
    the file has none, its md5 is the receipt's). Exits 3,
    with nothing done, when another publish holds the lock. Exits 2 before any
    step when a transcript, the merged file, or the merged markdown and turns file
    it would write is a directory, a stem, the original this publish held under
    "published/", or another's path, and before the merge
    when one has become so while the stems were transcribed. A call that would exit
    0 at once exits 2 when its merged file, markdown or turns file is one of these.
    The same checks exit 2 when a Parakeet transcript, disputes list or speakers file a
    step would write is the original this publish held. A transcript, a Parakeet transcript,
    disputes list, merged file, markdown or turns file that a step finds linked to that
    original, made after those checks, is not written: the step exits 2 and the original is as
    it was. A held original that cannot be looked up again just after the publish makes the
    command exit 2 before any step.
    With --receipt, the originals under the receipt's folder "published/" whose md5 is the
    receipt's are held as well, so a retry on the published stems refuses an output linked to one.
    A file there under the call's name whose md5 cannot be read is held too.
    A publish that fails
    otherwise is logged, and the steps go on with the stems where they are. A
    failing step stops the chain and the command exits with that step's code.
    With SCRIBE_VOICES_DIR set, voices apply then runs on the turns, and its failure does not
    change the exit code: an error it reports prints its own "scribe: <cause>" line to stderr,
    and any other failure, a bad setting included, prints one "scribe: voices: <cause>" line.
    When neither transcript has words, "<mic stem>.merged.md" is written first,
    holding one line that says so, and merge then refuses with exit 2 as before:
    call-sweep reads that file as a published call finished, and still retries a
    wordless pair whose publish failed. Before that line is written, an earlier
    recording's merged.json and the turns files call-finish wrote from it are removed.
    A redo renders again the ".merged.srt" and ".merged.vtt" files that already exist.
    A caption that is a symlink or has a second hard link is rendered only when the file it
    names already begins as a caption of its format. One that it cannot write, or that is a
    stem, a transcript or another file the call writes, is left as it is.
    When the mic stem's inode, size or mtime differs after the app transcribe from what it
    was before the mic transcribe, or the mic stem cannot be looked at, nothing is merged,
    one line says so, and the command exits 1: call-sweep then finds the call due again.
    A ".merged.json" that is there but cannot be looked at, an I/O error say, makes the command
    exit 2 before any step: call-sweep finds the call due again at the next Stop.
    """
    # Imported here so no other command pays for what it loads.
    from scribe import call_publish, call_sweep  # noqa: PLC0415  # see above

    configure()
    # A publish holds each moved source under `published/` beside it, a recording that the
    # outputs, named after the published stems, must not reach through a link.
    sources = {"the held MIC": mic_path, "the held APP": app_path}
    held = {label: path.parent / call_publish.HELD / path.name for label, path in sources.items()}
    before = {label: (_file_id(held[label]), _file_id(path)) for label, path in sources.items()}
    published: dict[Literal["mic", "app"], _FileId] = {}
    try:
        mic_path, app_path = call_publish.publish(mic_path, app_path, to, held=published)
    except PublishBusyError as exc:
        typer.echo(f"scribe: {_one_line(exc)}", err=True)
        raise typer.Exit(_EXIT_BUSY) from exc
    # Any other failure, an unreadable folder or an unknown ~user included,
    # leaves the stems where they were, so the steps go on with them.
    except Exception as exc:  # noqa: BLE001  # see above
        typer.echo(f"scribe: publish failed: {_one_line(exc)}", err=True)
    held, unreadable, files = _with_receipt_originals(
        _held_by_publish(held, before), receipt, published
    )
    # The writers each step runs refuse these, whatever link is made at an output meanwhile.
    ids: dict[_FileId | Path, str] = {**files}
    for label, path in held.items():
        # Just found: one out of sight now, such as moved aside by a release, can be back while
        # a step writes, and the writers could not tell it.
        if (found := _file_id(path)) is None:
            _fail(InputValidationError(f"cannot look up {label} {path}"))
        ids[found] = ids[path.resolve()] = label
    token = _HELD_ORIGINALS.set(ids)
    try:
        try:
            # Only a file is a merge's output; anything else there is refused below.
            skip = call_sweep.finished(_merge_to_look_at(mic_path), mic_path, receipt)
        # A stem with no name, or a missing file, is not merged: the mic transcribe
        # reports what is wrong with it.
        except (OSError, ValueError):
            skip = False
        # Planned before the transcribes, which are paid for, and on a call already merged
        # too, so a stem at an output path is refused either way.
        _plan_call_outputs(
            mic_path,
            app_path,
            merged=skip,
            held=held,
            unreadable=unreadable,
            files=files,
        )
        if skip:
            typer.echo(f"scribe: skip: {mic_path} is already merged", err=True)
            return
        note = _wordless_note(mic_path, app_path)
        # Only this run's transcripts can say the call has no words: a note an earlier run left
        # would end call-sweep's retries even when this run fails or hears a word.
        if note is not None and _holds_wordless_note(note):
            with suppress(OSError):
                note.unlink()
        mic_before = _fingerprint(mic_path)
        _call_with_defaults(transcribe, audio_path=mic_path, diarize=False)
        _call_with_defaults(transcribe, audio_path=app_path)
        # A mic replaced meanwhile would be merged from its old words and then look finished to
        # call-sweep, which compares the merge's mtime to the mic's: stop, and the sweep redoes it.
        if mic_before is None or _fingerprint(mic_path) != mic_before:
            typer.echo(
                f"scribe: {mic_path} changed while it was transcribed; nothing merged", err=True
            )
            raise typer.Exit(1)
        # A link made at an output during the transcribes would have the merge or turns write
        # a stem.
        _plan_call_outputs(
            mic_path,
            app_path,
            merged=False,
            held=held,
            unreadable=unreadable,
            files=files,
        )
        mic_transcript = mic_path.with_suffix(".transcript.json")
        app_transcript = app_path.with_suffix(".transcript.json")
        if note is not None:
            _mark_wordless_call(note, mic_path, app_path)
        _call_with_defaults(merge, mic_path=mic_transcript, app_path=app_transcript)
        # A caption an earlier `turns --format srt` or `--format vtt` wrote from an old merge holds
        # its words, so a redo renders it again; one that is absent is not created.
        formats = [*_DEFAULT_FORMATS, *_captions_to_render(mic_path, app_path)]
        _turns_and_voices(mic_path, just_merged=True, formats=formats)
    finally:
        _HELD_ORIGINALS.reset(token)


def _merge_to_look_at(mic_path: Path) -> Path:
    """Return `mic_path`'s ".merged.json", or exit 2 when it is there but cannot be looked at.

    call_sweep.finished reads such a file as not finished, so a transcribe would be paid for
    again. Absence is no reason to stop, and the next sweep looks at the file again.
    """
    merged = mic_path.with_suffix(".merged.json")
    try:
        merged.stat()
    except FileNotFoundError:
        pass
    except OSError as exc:
        _fail(InputValidationError(f"cannot look up {merged}: {exc}"))
    return merged


def _plan_call_outputs(
    mic_path: Path,
    app_path: Path,
    *,
    merged: bool,
    held: Mapping[str, Path],
    unreadable: Mapping[str, Path],
    files: Mapping[_FileId, str],
) -> None:
    """Exit 2 when an output of call-finish is a directory, a stem, a held stem or another output.

    `held` names the originals this call's publish holds under `published/`. A Parakeet
    transcript, disputes list or speakers file a step writes is refused only when it is one
    of them: the step plans it against its own inputs, which hold none. `files` names the held
    originals by the file each was found to be once the publish was done, or, for one whose path
    failed to be looked up then for a reason other than absence, by the file its source was
    before the publish: no output is one of those files either, whatever a later lookup says.
    `unreadable` names each such held path, which no output may resolve to.

    A mic with no name has no outputs: its transcribe reports it before any upload. An
    app with no name has no transcript, but the mic's outputs are still checked. A
    merged call writes no transcript, so its transcript paths are not checked.
    """
    if not mic_path.name:
        return
    outputs: dict[str, Path] = {}
    if not merged:
        outputs["the mic transcript"] = mic_path.with_suffix(".transcript.json")
        if app_path.name:
            outputs["the app transcript"] = app_path.with_suffix(".transcript.json")
    outputs |= {
        "the merged transcript": mic_path.with_suffix(".merged.json"),
        "the merged markdown": mic_path.with_suffix(".merged.md"),
        "the turns file": mic_path.with_suffix(".merged.turns.json"),
    }
    stems = {"MIC": mic_path, "APP": app_path, **held}
    failed: OSError | None = None
    try:
        # Each output alone first: one that cannot be looked up, such as a name too
        # long, would stop the joint plan before it reached a stem at another.
        for label, path in outputs.items():
            with suppress(OSError):
                plan_outputs({label: path}, stems)
        plan_outputs(outputs, stems)
    except AppError as exc:
        _fail(exc)
    # Raised only after the checks below, which can still find the output a held original.
    except OSError as exc:
        failed = exc
    sidecars = {"the speakers file": mic_path.with_suffix(".merged.speakers.json")}
    for side in ("mic", "app"):
        if (transcript := outputs.get(f"the {side} transcript")) is not None:
            sidecars[f"the {side} Parakeet transcript"] = sibling(transcript, ".parakeet.json")
            sidecars[f"the {side} disputes list"] = sibling(transcript, ".disputes.md")
    originals = {found: label for label, path in held.items() if (found := _file_id(path))}
    originals |= files
    named = {_resolved(path): label for label, path in {**held, **unreadable}.items()}
    for label, path in (outputs | sidecars).items():
        if (found := _file_id(path)) is not None and found in originals:
            _fail(InputValidationError(f"{label} {path} is {originals[found]}"))
        # A link names a held path whether or not that path can be looked up.
        if (target := _resolved(path)) in named:
            _fail(InputValidationError(f"{label} {path} is {named[target]}"))
    # A link the plan cannot follow is no reason to stop a merged call, which writes nothing.
    if failed is not None and not merged:
        raise failed


def _with_receipt_originals(
    found: tuple[dict[str, Path], dict[str, Path], dict[_FileId, str]],
    receipt: Path | None,
    published: Mapping[Literal["mic", "app"], _FileId],
) -> tuple[dict[str, Path], dict[str, Path], dict[_FileId, str]]:
    """Add to the held paths in `found` the originals under the receipt's folder `published/`.

    A retry on the published stems finds no original beside them: the receipt's folder holds
    them, and the receipt's md5 says which. A label already held keeps its path, and an
    original another path holds it for is held under a label that names its own path.

    `published` gives the file the publish itself held for each side. The source is read before
    the publish, which holds whatever file has its name once it takes the lock, so the file
    held for a label whose held path cannot be looked up is one the plan refuses an output to be.
    A held path that is absent has its file given up, and no output is refused for it.
    """
    # Imported here so no other command pays for what it loads.
    from scribe import call_publish  # noqa: PLC0415  # see above

    held, unreadable, files = found
    files |= {
        identity: label
        for side, identity in published.items()
        if (label := f"the held {side.upper()}") in unreadable
    }
    if receipt is not None:
        for side, path in call_publish.held_by_receipt(receipt):
            label = f"the held {side.upper()}"
            if path not in held.values():
                held[f"{label} {path}" if label in held else label] = path
    return held, unreadable, files


def _held_by_publish(
    held: Mapping[str, Path], before: Mapping[str, tuple[_FileId | None, _FileId | None]]
) -> tuple[dict[str, Path], dict[str, Path], dict[_FileId, str]]:
    """Keep each held path whose file the publish put there, or that is its source's file.

    `before` gives the file at each held path and the file its source was, before the publish.
    The publish keeps a source whose held name another file has, so a file already there
    stays out, as does a held path that cannot be looked up, such as a link loop. The publish
    holds whatever file has the source's name once it takes the lock, which need not be the
    file read before.

    A held path that fails to be looked up is read again, which tells absence (no file, or a
    name above it that is no folder) from another error, and a file found then is judged as
    above. One that still fails for a reason other than absence (an I/O error, say) may hold the
    source all the same: the second map gives each such path by its label. The third gives the
    held label of each file found at a kept path, and of the source's file before the publish
    for such a path, for the plan to refuse an output that is one of them.
    """
    kept: dict[str, Path] = {}
    unreadable: dict[str, Path] = {}
    files: dict[_FileId, str] = {}
    for label, path in held.items():
        was, source = before[label]
        now = _file_id(path)
        if now is None:
            # _file_id hides the cause: a second read tells absence from an error, or finds a file.
            try:
                found = path.stat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                unreadable[label] = path
                if source is not None:
                    files[source] = label
                continue
            now = found.st_dev, found.st_ino
        # A publish that stopped after its link left the source's file at the held name.
        if now != was or now == source:
            kept[label] = path
            files[now] = label
    return kept, unreadable, files


type _FileId = tuple[int, int]


def _resolved(path: Path) -> Path:
    """Return `path` with its links followed, or as it is when it is a link loop."""
    try:
        return path.resolve()
    # Before Python 3.13 a loop raises here; later ones return it unresolved.
    except RuntimeError:
        return path


def _file_id(path: Path) -> _FileId | None:
    """Return the device and inode of the file at `path`, or None when it cannot be looked up."""
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_dev, found.st_ino


def _turns_and_voices(mic_path: Path, *, just_merged: bool = False, **given: object) -> None:
    """Run turns on the call's merged file, then the voices step on the turns it wrote.

    A retry of the speaker pass that fails the same chunks runs no voices step.
    """
    merged = mic_path.with_suffix(".merged.json")
    # A speakers file there just after the merge is of an earlier merge, whatever its date.
    failed_before = [] if just_merged else _failed_chunks_of(merged)
    said: list[AppError] = []
    token = _REFUSALS_SAID.set(said)
    skipping = _SKIP_ABSENT_CAPTIONS.set(True)
    try:
        _call_with_defaults(turns, input_path=merged, **given)
    finally:
        _SKIP_ABSENT_CAPTIONS.reset(skipping)
        _REFUSALS_SAID.reset(token)
    if said or (failed_before and _failed_chunks_of(merged) == failed_before):
        return
    _voices_after_turns(mic_path.with_suffix(".merged.turns.json"))


def _failed_chunks_of(merged: Path) -> list[object]:
    """Return the failed chunks the last speaker pass over `merged` listed.

    A speakers file older than `merged` is of an earlier merge, and one beside a markdown or turns
    rendered from another merge is of that one, so neither lists this one's.
    """
    from scribe import call_sweep  # noqa: PLC0415  # imported only by the call commands

    speakers = merged.with_suffix(".speakers.json")
    try:
        if speakers.stat().st_mtime_ns < merged.stat().st_mtime_ns:
            return []
    except OSError:
        return []
    failed = call_sweep.failed_chunks(speakers)
    # A render of an earlier merge can end after this merge, so its list can be the newer file.
    if failed and call_sweep.rendered_from_another(merged):
        return []
    # turns lists whole numbers; a true or 1.0 it never wrote would equal the 1 of its next list.
    return failed if all(type(chunk) is int for chunk in failed) else []


def _voices_after_turns(turns_path: Path) -> None:
    """Run `voices apply` on a call's turns when the voice library is set; never fail the call.

    The transcript is the call's product and names are an addition: a failure here is one
    stderr line and no exit code.
    """
    try:
        if configured(os.environ) is None:
            return
        # voices apply holds the library's lock itself; a second hold here would refuse it.
        _call_with_defaults(voices_apply, turns_path=_turns_to_apply(turns_path))
    # voices apply printed its own line before it raised this.
    except typer.Exit:
        return
    except Exception as exc:  # noqa: BLE001  # any failure here is a line, not an exit code
        # A stderr nobody reads any more (a closed stream or pipe) must not fail the call either.
        with suppress(OSError, ValueError):
            typer.echo(f"scribe: voices: {_one_line(exc)}", err=True)
    finally:
        _drop_unwritable_stderr()


def _drop_unwritable_stderr() -> None:
    """Point stderr at /dev/null when a flush of it fails.

    The line it holds would fail again at interpreter shutdown, which exits 120.
    """
    stream = sys.stderr
    # A process started with no stderr has None here, and nothing waits to be written.
    if stream is None:
        return
    with suppress(OSError, ValueError):
        try:
            stream.flush()
        except OSError:
            descriptor = stream.fileno()
            devnull = os.open(os.devnull, os.O_WRONLY)
            # A closed stderr's descriptor is the lowest free one, so /dev/null can open there.
            if devnull != descriptor:
                try:
                    os.dup2(devnull, descriptor)
                finally:
                    os.close(devnull)
            stream.flush()


def _turns_to_apply(path: Path) -> Path:
    """Refuse a FIFO or a device at `path` or at its markdown, each of which apply opens.

    turns writes either as a stream, and opening it again waits for the other end.
    """
    for each in (path, companion(path, ".md")):
        if each.exists() and not each.is_file():
            raise InputValidationError(f"{each} is not a regular file")
    return path


# How a caption file begins, as turns writes it, after any byte-order mark an editor adds.
_CAPTION_STARTS = {
    Format.srt: re.compile(rb"(?:\xef\xbb\xbf)?\d+\r?\n\d+:\d\d:\d\d,\d\d\d --> "),
    Format.vtt: re.compile(rb"(?:\xef\xbb\xbf)?WEBVTT(?:\s|$)"),
}


def _captions_to_render(mic_path: Path, app_path: Path) -> list[Format]:
    """The caption formats, srt then vtt, whose file beside the merge a redo renders again.

    Through a link or a second name the write lands on a file other paths reach, a held
    recording or a receipt among them, so such a caption counts only when that file already
    begins as a caption of its format. A stem or a transcript at a caption's path would be
    replaced by the caption, and one caption turns refuses fails its whole run: neither is
    rendered.
    """
    merged = mic_path.with_suffix(".merged.json")
    # No speakers sidecar: a link there is removed by a turns run that names no speakers.
    others: dict[str, Path] = {
        "MIC": mic_path,
        "APP": app_path,
        "the mic transcript": mic_path.with_suffix(".transcript.json"),
        "the app transcript": app_path.with_suffix(".transcript.json"),
        "the input": merged,
        **{fmt: merged.with_name(f"{merged.stem}{_SUFFIXES[fmt]}") for fmt in _DEFAULT_FORMATS},
    }
    found: list[Format] = []
    for fmt in (Format.srt, Format.vtt):
        caption = merged.with_name(f"{merged.stem}{_SUFFIXES[fmt]}")
        try:
            info = caption.stat()
            if not stat.S_ISREG(info.st_mode):
                continue
            if caption.is_symlink() or info.st_nlink > 1:
                # Non-blocking: a FIFO put there since the stat would wait for a writer.
                with os.fdopen(os.open(caption, os.O_RDONLY | os.O_NONBLOCK), "rb") as handle:
                    if _CAPTION_STARTS[fmt].match(handle.read(64)) is None:
                        continue
            # Checked alone: a clash among the other paths, such as the markdown linked to the
            # merge, is not the caption's, and only the caption is opened to prove it writable.
            prove_writable(plan_outputs({fmt: caption}, others))
            found.append(fmt)
        # OSError: no caption, a link loop, or a link into a directory that cannot be searched.
        # RuntimeError: a link loop met while resolving.
        except (AppError, OSError, RuntimeError):
            continue
    return found


_WORDLESS_NOTE = b"Neither side of this call has words, so there is nothing to merge.\n"


def _wordless_note(mic_path: Path, app_path: Path) -> Path | None:
    """Return "<mic stem>.merged.md", or None when it is a file the call reads or writes."""
    try:
        note = mic_path.with_suffix(".merged.md")
        # A stem can be that path, or a link to it, and the note would replace its recording.
        plan_outputs(
            {"the wordless note": note},
            {
                "MIC": mic_path,
                "APP": app_path,
                "the mic transcript": mic_path.with_suffix(".transcript.json"),
                "the app transcript": app_path.with_suffix(".transcript.json"),
                "the merged transcript": mic_path.with_suffix(".merged.json"),
            },
        )
    # OSError: a link into a directory that cannot be searched fails the lookup.
    # RuntimeError: resolving a link that loops raises it. ValueError: a stem with no name.
    except (AppError, OSError, RuntimeError, ValueError):
        return None
    return note


def _mark_wordless_call(note: Path, mic_path: Path, app_path: Path) -> None:
    """Write `note` when neither transcript has words: call-sweep reads it as done.

    A call with no words never gets a merged.json or turns, so without this file call-sweep
    would finish it again at every stop for the length of a receipt. The merged.json and the
    files call-finish's turns wrote from it go first: an earlier recording's words are in them.
    A caption file stays, since a call with no words never renders one. Either transcript
    unreadable, or one of those files that cannot go, leaves it to merge to report.
    """
    mic_transcript = mic_path.with_suffix(".transcript.json")
    app_transcript = app_path.with_suffix(".transcript.json")
    try:
        if Transcript.load(mic_transcript).words or Transcript.load(app_transcript).words:
            return
    except AppError:
        return
    merged = mic_path.with_suffix(".merged.json")
    ends = (*(_SUFFIXES[fmt] for fmt in _DEFAULT_FORMATS), ".speakers.json")
    try:
        # The note replaces its own path. A link goes, never what it points to.
        earlier = {
            f"the earlier {path.name}": path
            for path in (merged, *(merged.with_name(f"{merged.stem}{end}") for end in ends))
            if path != note and (path.is_symlink() or path.is_file())
        }
        # A stem or a transcript at one of those paths stays, and the call is not done.
        plan_outputs(
            earlier,
            {
                "MIC": mic_path,
                "APP": app_path,
                "the mic transcript": mic_transcript,
                "the app transcript": app_transcript,
            },
        )
        for path in earlier.values():
            path.unlink(missing_ok=True)
        handle, name = tempfile.mkstemp(prefix=f".{note.name}.", dir=note.parent)
        os.close(handle)
        temporary = Path(name)
        try:
            # Whole or not at all: a note cut short would still read as the call finished.
            temporary.write_bytes(_WORDLESS_NOTE)
            temporary.replace(note)
        finally:
            temporary.unlink(missing_ok=True)
    # A note or an earlier file that cannot be written or removed costs only a later retry;
    # merge reports the call's own failure. RuntimeError: resolving a link that loops.
    except (AppError, OSError, RuntimeError):
        return


def _holds_wordless_note(path: Path) -> bool:
    try:
        found = path.stat()
        # Sized first, so a recording or a FIFO at the path is never read.
        return (
            stat.S_ISREG(found.st_mode)
            and found.st_size == len(_WORDLESS_NOTE)
            and path.read_bytes() == _WORDLESS_NOTE
        )
    except OSError:
        return False


def _reinstall_held(folder: Path) -> None:
    """Install again each gone published stem of a receipt in `folder`, then release its originals.

    For call-sweep: a receipt whose reinstall failed releases nothing, and still has its held
    pair named when Drive has not confirmed it.
    """
    # Imported here so no other command pays for what it loads.
    from scribe import call_publish  # noqa: PLC0415  # see above

    try:
        # Not glob, which passes over a folder it cannot list without a word.
        names = sorted(folder.iterdir())
        receipts = [path for path in names if path.name.endswith(call_publish.RECEIPT_SUFFIX)]
    except OSError as exc:
        typer.echo(f"scribe: call-sweep: cannot list {folder}: {exc}", err=True)
        return
    for receipt in receipts:
        failed = False
        try:
            call_publish.reinstall_held(receipt)
            call_publish.release_held(receipt)
        except (AppError, OSError) as exc:
            failed = True
            typer.echo(f"scribe: call-sweep: {receipt}: {_one_line(exc)}", err=True)
        # Its own try, so a reinstall that raised (Drive's folder gone) still names the pair.
        try:
            waiting = call_publish.unconfirmed_held(receipt)
        except (AppError, OSError) as exc:
            # One error line per receipt: the first try already named it when it failed.
            if not failed:
                typer.echo(f"scribe: call-sweep: {receipt}: {_one_line(exc)}", err=True)
            continue
        if waiting is not None and waiting[2]:
            name, hours, sides = waiting
            typer.echo(
                f"scribe: call-sweep: held {name} for {hours} h: "
                f"{' and '.join(sides)} not confirmed by Drive",
                err=True,
            )


@app.command(name="call-sweep")
def call_sweep_command(
    folder: Path = typer.Argument(..., metavar="FOLDER", help="The recorder's folder."),
    to: Path = typer.Option(
        ..., "--to", metavar="DIR", help="The folder to publish stranded pairs into."
    ),
    session: str = typer.Option(
        "Call", "--session", help="The call-watch session whose recording is left alone."
    ),
) -> None:
    """Finish the calls FOLDER left unfinished, one call-finish each.

    A pair of "Call * mic.mp4" and "... app.mp4" stems whose mic stem was last
    modified at least 10 min ago is finished with --to, unless the call-watch marker of
    --session says its recording is on. A "*.published.json" receipt at most 7 days
    old whose published mic stem has no done "<mic stem>.merged.md", or has a merged.json that is
    not done, is finished with its published paths: an output counts as done when it is newer than
    the receipt and, when the mic stem is newer than the output, the mic stem is still the one
    the merged.json was built from (its sha256 is the one in that file's mic track, the
    merged.turns.json beside a merged.md names no other mic sha256, and the output is the
    markdown of a merged.turns.json that names this sha256 or is not older than the merged.json;
    or, when that file has none, its md5 is the receipt's). When the
    mic stem call-finish leaves has a done
    merged.json and no done merged.md, turns runs on that merged.json, and renders again the
    srt and vtt captions that are beside it, then voices apply on its
    turns when SCRIBE_VOICES_DIR is set. A retry of the speaker pass that recovers no chunk runs
    no voices apply. One that fails another chunk as well runs it, unless every chunk failed:
    turns then exits 4.
    A call whose merged.json, merged.md or
    merged.turns.json is the same file as its mic or app stem runs no step: one stderr line says
    "<output> is MIC" (or "is APP"). After a
    stranded pair publishes and its call-finish succeeds, the transcripts, merged.json and merged.md
    a failed publish left beside it are removed. One call's failure is logged, keeps those files,
    and the sweep goes on. A published stem missing from its folder is copied back from its held
    original in FOLDER/published/ when that file's md5 is the receipt's, whatever the receipt's
    age; the held originals stay. After that, the held originals of a receipt of any age are
    deleted when both of its published stems carry a Drive item id and have the receipt's md5;
    otherwise they stay. One stderr line per held pair says "held <mic file> for <hours> h:
    <side> not confirmed by Drive" (side: mic, app, or mic and app). Exits 0,
    or 2 when FOLDER cannot be listed.
    """
    # Imported here so no other command pays for what it loads.
    from scribe import call_sweep, call_watch  # noqa: PLC0415  # see above

    configure()
    marker = call_watch.marker_path(
        session_terms.state_dir(os.environ, home=Path.home()) / "call-watch", session
    )

    def recording() -> bool:
        try:
            raw: bytes | None = marker.read_bytes()
        except OSError:
            # No marker, or none readable: no call is known to be on.
            raw = None
        match raw:
            case b"sent" | b"confirmed":
                return True
            case b"stopping" | None:
                return False
            case _:
                typer.echo(f"scribe: call-sweep: {marker} is not a call-watch marker", err=True)
                return False

    try:
        jobs = call_sweep.find(
            folder.expanduser().absolute(), now_ns=time.time_ns(), recording=recording()
        )
    # RuntimeError: expanduser finds no home for a ~user.
    except (OSError, RuntimeError) as exc:
        _fail(InputValidationError(f"cannot list {folder}: {exc}"))
    for job in jobs:
        # Each call-finish before this one can take minutes, in which a call can start, a stem
        # be written, or another Stop finish this call.
        if not call_sweep.due(job, now_ns=time.time_ns(), recording=recording()):
            continue
        # An output that is a stem is never a step's output, and a step would write through it.
        clash = next(
            (
                (output, label)
                for output in (
                    job.mic.with_suffix(".merged.json"),
                    job.mic.with_suffix(".merged.md"),
                    job.mic.with_suffix(".merged.turns.json"),
                )
                if (label := call_sweep.aliased(job, output)) is not None
            ),
            None,
        )
        if clash is not None:
            typer.echo(f"scribe: call-sweep: {clash[0]} is {clash[1]}", err=True)
            continue
        try:
            _call_with_defaults(
                call_finish_command,
                mic_path=job.mic,
                app_path=job.app,
                to=to if job.stranded else None,
                receipt=job.receipt,
            )
            # call-finish skips a call whose merge is done, so turns it left undone are run here.
            if call_sweep.unrendered(job):
                _turns_and_voices(
                    job.mic,
                    formats=[*_DEFAULT_FORMATS, *_captions_to_render(job.mic, job.app)],
                )
        # A call-finish that fails after its publish leaves the in-place outputs the only
        # transcript of the call, so they are kept.
        except typer.Exit as exc:
            if exc.exit_code:
                typer.echo(f"scribe: call-sweep: {job.mic} exited {exc.exit_code}", err=True)
                continue
        # Any failure of one call, an OSError call-finish lets through included, stops only it.
        except Exception as exc:  # noqa: BLE001  # see above
            typer.echo(f"scribe: call-sweep: {job.mic}: {_one_line(exc)}", err=True)
            continue
        if job.stranded and call_sweep.gone(job.mic):
            for leftover in call_sweep.leftovers(job):
                try:
                    leftover.unlink(missing_ok=True)
                except OSError as exc:
                    typer.echo(f"scribe: call-sweep: cannot remove {leftover}: {exc}", err=True)
    # After the finishes, so a stem installed again changes no job of this run.
    _reinstall_held(folder.expanduser().absolute())


@app.command(name="serve")
def serve_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Loopback address to listen on."),
    port: int = typer.Option(8765, "--port", help="Port to listen on."),
    terms: Path | None = typer.Option(
        None,
        "--terms",
        metavar="FILE",
        help="Terms file. Default: $XDG_CONFIG_HOME/scribe/terms.txt, if it exists.",
    ),
    override_terms: Path | None = typer.Option(
        None,
        "--override-terms",
        metavar="FILE",
        # Click checks readability before TermsFile sees the path; an unreadable file must
        # not stop serve (it is logged as a failed read and retried when it changes).
        readable=False,
        help="Your own terms file, ahead of --terms; never fatal, re-read when it changes.",
    ),
    keep: Path | None = typer.Option(
        None,
        "--keep",
        metavar="DIR",
        help="Where each dictation is kept. Default: $XDG_STATE_HOME/scribe/serve.",
    ),
    no_keep: bool = typer.Option(False, "--no-keep", help="Keep no dictation."),
    session_terms_hosts: list[str] | None = typer.Option(
        None,
        "--session-terms-host",
        metavar="HOST",
        help="Also take session terms from HOST's hook, read over ssh. Repeatable.",
    ),
    no_session_terms: bool = typer.Option(
        False, "--no-session-terms", help="Send no session terms, local or remote."
    ),
    no_focus: bool = typer.Option(
        False, "--no-focus", help="Never ask Ghostty which tab is focused (macOS)."
    ),
    voiceink_dictionary: Path | None = typer.Option(
        None,
        "--voiceink-dictionary",
        metavar="FILE",
        help="VoiceInk's Dictionary store. Default: VoiceInk's own, under your home.",
    ),
    no_voiceink_dictionary: bool = typer.Option(
        False, "--no-voiceink-dictionary", help="Send no VoiceInk Dictionary words."
    ),
) -> None:
    """Serve an OpenAI-compatible transcription endpoint for dictation apps.

    POST audio to /v1/audio/transcriptions; it goes to xAI with the terms file's
    terms as keyterms, and comes back as {"text": ...} with the file's aliases
    and identifier spellings applied. Needs XAI_API_KEY. Only loopback clients
    that are not web pages are served. Each dictation (audio, xAI's reply and a
    record of the result) is kept under --keep, newest 1000.

    The terms of your live Claude Code sessions follow the file's, as written by
    `scribe terms hook` here and on each --session-terms-host, which is polled
    over ssh in the background; GET /health shows each source's counts. On
    macOS, the session in the focused Ghostty tab goes first, unless --no-focus.

    The words in VoiceInk's Dictionary, read afresh for each dictation, follow
    the file's terms and come before any session's. VoiceInk sends them to its
    built-in providers only, never to a custom model such as this one.

    An --override-terms file, in the same format, comes before the terms file:
    its aliases are tried first and its terms are sent first. A missing or bad
    one never stops the server; a bad edit keeps its last good read, and
    GET /health shows its state.
    """
    # Imported here so no other command pays for loading the server stack.
    from scribe import focus, session_sources, voiceink  # noqa: PLC0415  # see above
    from scribe.serve import is_loopback  # noqa: PLC0415  # see above
    from scribe.serve import run as run_server  # noqa: PLC0415  # see above

    configure()
    hosts = list(dict.fromkeys(session_terms_hosts or []))
    state = session_terms.state_dir(os.environ, home=Path.home())
    try:
        if not is_loopback(host):
            raise InputValidationError(f"--host {host} is not a loopback address")
        if keep is not None and no_keep:
            raise InputValidationError("--keep and --no-keep cannot both be given")
        if hosts and no_session_terms:
            raise InputValidationError(
                "--session-terms-host and --no-session-terms cannot both be given"
            )
        if voiceink_dictionary is not None and no_voiceink_dictionary:
            raise InputValidationError(
                "--voiceink-dictionary and --no-voiceink-dictionary cannot both be given"
            )
        for name in hosts:
            session_sources.check_host(name)
        api_key = resolve_api_key()
        default_terms = _xdg_home("XDG_CONFIG_HOME", ".config") / "scribe" / "terms.txt"
        vocab = TermsFile(terms or default_terms, required=terms is not None)
    except AppError as exc:
        _fail(exc)
    sources = [
        session_sources.local_source(state / "terms" / "current.txt"),
        *(
            session_sources.remote_source(name, runner=session_sources.run_program)
            for name in hosts
        ),
    ]
    # Off elsewhere without an error: Ghostty's AppleScript exists only on macOS.
    watch = (
        None if no_focus or no_session_terms or sys.platform != "darwin" else focus.ghostty_focus()
    )
    run_server(
        api_key=api_key,
        terms=vocab,
        session_terms=session_sources.SessionTerms(
            [] if no_session_terms else sources, focus=watch
        ),
        dictionary=None
        if no_voiceink_dictionary
        else voiceink.Dictionary(voiceink_dictionary or voiceink.default_path(Path.home())),
        keep=None if no_keep else keep or state / "serve",
        host=host,
        port=port,
        override_terms=None
        if override_terms is None
        else TermsFile(override_terms, required=False, lenient=True),
    )
