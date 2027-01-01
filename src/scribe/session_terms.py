"""Session vocabulary and the prompt log, kept by a Claude Code hook.

Each hook event rebuilds one session's term record from the tail of its
transcript; every update then rewrites `current.txt`, one block of terms per
recently active session, which a dictation server merges into xAI keyterms.
Every submitted prompt is also logged, as truth for a later bake-off.
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
import re
import socket
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import cache
from importlib import resources
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, ValidationError

from scribe.errors import InputValidationError
from scribe.xai_stt import MAX_KEYTERM_CHARS, MAX_KEYTERMS, check_keyterms

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping
    from typing import BinaryIO

TAIL_BYTES = 256 * 1024
MERGED_CAP = 60
MIN_TERM_CHARS = 3
MIN_NAME_CHARS = 4
# Mid-sentence uses an event's texts must hold before a plain word counts as a name.
NAME_USES = 2
# A terminal tab can lag a re-title, so a few earlier titles still identify the session.
MAX_TITLES = 5
WINDOW = timedelta(minutes=30)
# How far back `current.txt` reaches: a block past its expiry still lets the focused
# tab's title find its session, which may be prompted again hours later.
REACH = timedelta(hours=24)
RETENTION = timedelta(days=7)
# The most a remote host reads of `current.txt`, so the hook writes no more.
MAX_FETCH_BYTES = 2**20
LOG_LIMIT = 1024 * 1024
# A prompts.jsonl past this many bytes moves aside to prompts.jsonl.1 before the next prompt.
PROMPTS_LIMIT = 64 * 1024 * 1024

# The events that are the operator's own activity, which rank a session.
_ACTIVE_EVENTS = frozenset({"UserPromptSubmit", "SessionStart"})
# Interactive sessions; any other entrypoint (such as "sdk-cli") is a headless worker.
_INTERACTIVE = "cli"

# Em and en dashes join prose words, never identifiers.
_SPLIT = re.compile(r"[\s\u2013\u2014]+")
# Also cuts at the "](" of a markdown link whose target holds a "." or "/" before any blank
# or bracket, as a file does and code such as "rows[a_b](n)" does not. The lookahead stops
# at a bracket, so the match stays linear.
_LINK_SPLIT = re.compile(_SPLIT.pattern + r"|\]\((?=[./]|[\w~<][^\s\u2013\u2014()\[\]{}<>./]*[./])")
_LEAD = "\"'`([{<*\u201c\u2018"
_TRAIL = "\"'`)]}>*\u201d\u2019.,;:!?"
# "xAI's" would otherwise sit beside "xAI" as a term of its own.
_POSSESSIVE = re.compile(r"['\u2019]s$")
# An identifier or path alphabet: code fragments, shell syntax, and the "=>" and
# leading "#" a terms file reads as an alias or a comment all fall outside it.
_TERM = re.compile(r"[A-Za-z0-9_.\-/~@+:]+")
# A call written with its arguments, such as "run_hook(payload": the name before the "(".
# Matched at the start of a token only, so that it stays linear.
_CALL = re.compile(r"([A-Za-z_](?:[A-Za-z0-9_.]*[A-Za-z0-9_])?)\((?=[^\s():])")
# An escape, a word with its apostrophe, a quoted text that hides no bracket, a short year such
# as '24 or the 's of B's that no later quote closes, or one character. Any other "'" after a
# string's prefix, such as the r of r'a', is a quote, as is one with an f-string's "{" after it.
_PART = re.compile(
    r"""\\.|(?![bfrtuBFRTU]{1,2}')\w+'?|(["'`])(?:(?!\1)[^()\[\]{}\\])*\1(?!\1)"""
    r"""|(?:(?<!\w)'\d\ds?|(?<=\w)'s)(?!\w)(?![^'{]*(?:\{|'(?!\w)))|."""
)
_DIGIT_LED = re.compile(r"[~$]?\d")
# Abbreviations of ordinary prose, lower-cased, without their last point. A closed list:
# a pattern for letters joined by points would refuse file names such as "a.c" or "x.h".
_ABBREVIATIONS = frozenset({"e.g", "i.e", "a.m", "p.m", "and/or"})
# A citation's line, line and column, or line range, as in "cli.py:133:7" or "notes.md:12-20".
# DIVERGE: 6 digits at most; a run of 7 is a hash shape, which `_HEX_RUN` refuses.
_LINE_NUMBER = re.compile(r":\d{1,6}(?:[:-]\d{1,6})?\Z")
# A "." and a letter, which with "/" tells a cited file from a host and its port.
_EXTENSION = re.compile(r"\.[A-Za-z]")
# At an end of a name, one of these hides a key from the credential test.
_MARKS = ".~+"
_NAME_JOINS = re.compile(r"[/:@]")
# No key holds one of these, so a key beside one ends there.
_KEY_ENDS = re.compile(r"[:@.~]")
# Joined up, a path such as "Projects/Scribe2/src" is as mixed as a key. These marks of a
# random run, a digit before a letter or a capital that starts no word, tell most keys from it.
_KEY_PIECE = re.compile(r"\d[A-Za-z]|[a-z][A-Z](?![a-z])")
# Case-uniform, as a hash or id prints; a digit is required so that words
# spelled only in a-f, such as "defaced", are not taken for one.
_HEX_RUN = re.compile(r"(?=[a-f]*\d)[\da-f]{7,}|(?=[A-F]*\d)[\dA-F]{7,}")
# A whole run between other characters, as a Nix store hash or a lower-case key prints.
# DIVERGE: 20 characters, as `_OPAQUE`; 3 digits keep a long word with a version digit.
_LOWERCASE_RUN = re.compile(r"(?<![A-Za-z\d])(?=(?:[a-z]*\d){3})[a-z\d]{20,}(?![A-Za-z\d])")
# A known key prefix followed by key material; "xai-stt" is not a key.
# A Hugging Face key holds no "_" or "-" after its prefix, so "hf_hub_download" is not one.
_KEY_PREFIX = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:gh[opusr]_|github_pat_|sk-|xai-|AKIA|xox[a-z]-)[A-Za-z0-9_-]{16,}"
    r"|hf_[A-Za-z0-9]{30,})"
)
_OPAQUE = re.compile(r"[A-Za-z0-9_-]{20,}")
# A key with no lower-case letter, such as an AWS temporary key id or a base32 TOTP secret.
_CAPITALS_KEY = re.compile(r"(?=[A-Z]*\d)(?=\d*[A-Z])[A-Z\d]{16,}")
_JOINS = re.compile(r"[:@]")
# Marks between a label and what follows it. "./", "../" and "~/" start a path, and stay.
_LABEL_MARKS = re.compile(r"(?<=[:@])[.~+]+(?=[A-Za-z\d_-])")
_BLOCK_HEADER = re.compile(
    r"# session (?P<id>\S+) ranked (?P<ranked>\S+) expires (?P<expires>\S+) (?P<about>\{.*\})"
)
_SESSION_ID = r"^[A-Za-z0-9_-]{1,128}$"
# A whole token, as `_SPLIT` cuts them, that may trim to a capitalized word.
_CAPITALIZED = re.compile(
    r"(?<![^\s\u2013\u2014])[\"'`(\[{<*\u201c\u2018]*[A-Z][a-z]{3}[^\s\u2013\u2014]*"
)
_SEPARATORS = "\u2013\u2014"
_LINE_BREAKS = "\n\r\u2028\u2029"
# A bullet, heading, quote or table marker, or a list label, which no sentence continues past.
_MARKER = re.compile(r"[^A-Za-z0-9]+|\d{1,3}[.)]|[A-Za-z][.)]")
# Sentence-ending punctuation, then any closing quotes or brackets.
_ENDS = re.compile(r"[.!?:][\"'`)\]}>*\u201d\u2019]*$")


class HookInput(BaseModel):
    """The fields of a Claude Code hook's stdin this hook reads."""

    # DIVERGE: extra="ignore", not "forbid": Claude Code adds hook input fields over
    # time, and a refused event would silently stop the vocabulary and the prompt log.
    model_config = ConfigDict(extra="ignore", frozen=True)

    # It names a file, so nothing that could leave the sessions directory.
    session_id: str = Field(pattern=_SESSION_ID)
    hook_event_name: str
    cwd: str
    transcript_path: str | None = None
    prompt: str | None = None
    last_assistant_message: str | None = None


class TermCount(BaseModel):
    """One term of a session, with what ranks it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    term: str
    count: int
    last_seen: AwareDatetime


class SessionRecord(BaseModel):
    """One session's terms, best first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str
    cwd: str
    updated: AwareDatetime
    ranked: AwareDatetime | None = None
    # The newest operator prompt in the tail a hook has counted: when it was written, a
    # digest of its text, and how many prompts up to it match both, as two prompts can share
    # a time and a text; None before any. The next hook compares them to tell a prompt
    # already counted from a repeat.
    prompt_at: AwareDatetime | None = None
    prompt_key: str | None = None
    prompt_copies: int = 0
    # A digest of the prompt whose hook ran before the tail held it.
    pending: str | None = None
    entrypoint: str | None = None
    terms: list[TermCount]
    # Newest first; a title record can fall out of the tail, so both carry over.
    custom_titles: list[str] = Field(default_factory=list[str])
    ai_titles: list[str] = Field(default_factory=list[str])


class _Part(BaseModel):
    # DIVERGE: extra="ignore": transcript records are Claude Code's internal format.
    model_config = ConfigDict(extra="ignore", frozen=True)

    type: str
    text: str | None = None
    tool_input: dict[str, JsonValue] | None = Field(default=None, alias="input")


class _Message(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    content: str | list[_Part] | None = None


class _Origin(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    kind: str | None = None


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    type: str = ""
    is_meta: bool = Field(default=False, alias="isMeta")
    git_branch: str | None = Field(default=None, alias="gitBranch")
    entrypoint: str | None = None
    origin: _Origin | None = None
    timestamp: datetime | None = None
    message: JsonValue = None
    custom_title: str | None = Field(default=None, alias="customTitle")
    ai_title: str | None = Field(default=None, alias="aiTitle")


@dataclass
class _Transcript:
    texts: list[tuple[datetime | None, str]] = field(default_factory=list)
    branch: str | None = None
    entrypoint: str | None = None
    drifted: int = 0
    # Every operator prompt in the tail, oldest first: where it sits in `texts`, its record's
    # timestamp (taken as UTC when it names no zone) and its text.
    prompts: list[tuple[int, datetime | None, str]] = field(default_factory=list)
    # Where in `texts` the assistant's own texts sit, oldest first, blank ones left out.
    replies: list[int] = field(default_factory=list[int])
    # Each user record of any origin and each tool call, oldest first: how many of `texts` came
    # before it, and whether it is a tool call.
    breaks: list[tuple[int, bool]] = field(default_factory=list[tuple[int, bool]])
    # Oldest first, as the transcript holds them.
    custom_titles: list[str] = field(default_factory=list[str])
    ai_titles: list[str] = field(default_factory=list[str])


@dataclass(frozen=True)
class SessionBlock:
    """One session's terms in `current.txt`, best first, with its place in the window."""

    session_id: str
    ranked: datetime
    expires: datetime
    terms: tuple[str, ...]
    cwd: str
    titles: tuple[str, ...]


class _About(BaseModel):
    """What a block header says of its session beyond its times."""

    # DIVERGE: hosts upgrade at different times; an added header field must not black out a source
    model_config = ConfigDict(extra="ignore", frozen=True)

    cwd: str
    titles: list[str]


def xdg_home(environ: Mapping[str, str], variable: str, fallback: str, *, home: Path) -> Path:
    """Return an XDG base directory: `variable` if it is absolute, else `home / fallback`."""
    # The XDG spec has a relative value ignored, as if unset.
    configured = Path(environ.get(variable, ""))
    return configured if configured.is_absolute() else home / fallback


def state_dir(environ: Mapping[str, str], *, home: Path) -> Path:
    """Return scribe's state directory under the XDG base directory rules."""
    return xdg_home(environ, "XDG_STATE_HOME", ".local/state", home=home) / "scribe"


def _block_time(text: str) -> datetime | None:
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


def format_block(block: SessionBlock) -> str:
    """Render one block of `current.txt`: its header line, then a line per term."""
    # ASCII JSON escapes every line break and control character a title can hold.
    about = json.dumps({"cwd": block.cwd, "titles": list(block.titles)}, ensure_ascii=True)
    header = (
        f"# session {block.session_id} ranked {block.ranked.astimezone(UTC).isoformat()}"
        f" expires {block.expires.astimezone(UTC).isoformat()} {about}"
    )
    return "".join(f"{line}\n" for line in (header, *block.terms))


def parse_blocks(text: str) -> list[SessionBlock]:
    """Parse `current.txt`: per session, a `# session` header line, then its terms.

    A term that `_secret_shaped` or `_abbreviation` refuses is left out: a hook
    older than this reader, as on a host not yet upgraded, still writes one. So
    is a line over `MAX_KEYTERM_CHARS`, which only a corrupt file holds and xAI
    would refuse.

    Raises:
        InputValidationError: a `# session` line is malformed, or a term comes
            before any header, as in a file an older hook wrote. The message
            quotes nothing from the text.

    """
    # Each header with the terms read after it; a block is built once, at the end.
    parts: list[tuple[SessionBlock, list[str]]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if line.startswith("# session "):
            header = _BLOCK_HEADER.fullmatch(line)
            ranked = expires = about = None
            if header is not None and re.fullmatch(_SESSION_ID, header["id"]) is not None:
                ranked, expires = _block_time(header["ranked"]), _block_time(header["expires"])
                with suppress(ValidationError):
                    about = _About.model_validate_json(header["about"])
            if header is None or ranked is None or expires is None or about is None:
                raise InputValidationError(f"line {number}: malformed session header")
            head = SessionBlock(header["id"], ranked, expires, (), about.cwd, tuple(about.titles))
            parts.append((head, []))
        elif line and not line.startswith("#"):
            if not parts:
                raise InputValidationError(f"line {number}: a term before any session header")
            # Length first: `_HEX_RUN` takes quadratic time, and a match blocks every thread.
            if len(line) > MAX_KEYTERM_CHARS or _secret_shaped(line) or _abbreviation(line):
                continue
            parts[-1][1].append(line)
    return [replace(head, terms=tuple(terms)) for head, terms in parts]


def _opaque(term: str) -> bool:
    return bool(_OPAQUE.fullmatch(term)) and all(
        any(test(char) for char in term) for test in (str.isupper, str.islower, str.isdigit)
    )


def _credential_shaped(term: str) -> bool:
    if _KEY_PREFIX.search(term):
        return True
    # A label or a host joined by ":" or "@" would hide the key beside it, as would a
    # mark between the two.
    for part in _JOINS.split(_LABEL_MARKS.sub("", term)):
        # Base64 key material holds "/" and "+", so a secret can pass for a path.
        joined = part.replace("/", "").replace("+", "")
        if _opaque(joined) or any(_opaque(segment) for segment in part.split("/")):
            return True
        # Segments only: joined, a path of short capital directories would look like a key.
        if any(_CAPITALS_KEY.fullmatch(segment) for segment in part.split("/")):
            return True
    return False


def _secret_shaped(term: str) -> bool:
    """Tell whether `term` holds a hash run or is shaped like a key."""
    return (
        _HEX_RUN.search(term) is not None
        or _LOWERCASE_RUN.search(term) is not None
        or _credential_shaped(term)
    )


def _may_hold_key(term: str) -> bool:
    """Tell whether `term` may hold a key beside text that hides it from `_credential_shaped`."""
    runs = [run for run in _KEY_ENDS.split(term) if _KEY_PIECE.search(run)]
    return any(map(_credential_shaped, (*runs, *re.split(r"[^A-Za-z\d]+", term))))


def _abbreviation(term: str) -> bool:
    # `_trim` leaves the last point before a "(", and a basename keeps the one before a "/".
    return term.rstrip(_TRAIL).lower() in _ABBREVIATIONS


def _admissible(term: str) -> bool:
    return (
        MIN_TERM_CHARS <= len(term) <= MAX_KEYTERM_CHARS
        and _TERM.fullmatch(term) is not None
        and any(char.isalpha() for char in term)
        # Flags, and all-caps words, which as keyterms pull ordinary speech toward them.
        and not term.startswith("-")
        and not (term.isalpha() and term.isupper())
        and _DIGIT_LED.match(term) is None
        and not _abbreviation(term)
        and not _secret_shaped(term)
    )


def _admissible_cited(term: str, cited: str) -> bool:
    """Tell whether `term`, which the text holds as `cited`, may be a term."""
    # Only length or a quote may have refused `cited`, whatever key it held. A `cited`
    # that is a term itself gives nothing new without its number.
    return _admissible(term) and (_admissible(cited) or not _may_hold_key(term))


def _identifier_shaped(term: str) -> bool:
    return not term.isalpha() or any(char.isupper() for char in term[1:])


def _trim(raw: str) -> str:
    token = _POSSESSIVE.sub("", raw.lstrip(_LEAD).rstrip(_TRAIL)).rstrip(_TRAIL)
    # A call keeps its name: "run_hook()" arrives here as "run_hook(".
    return token.removesuffix("(")


def _outside(text: str) -> str:
    """Return `text` without what stands in its "(...)" and "[...]", or "" if a string does.

    The string may hold a ")" that closes nothing, so what follows it may be an argument.
    """
    kept: list[str] = []
    opened: list[str] = []
    for part in _PART.finditer(text):
        read = part.group()
        if opened and read in {'"', "'", "`"}:
            return ""
        if not opened:
            kept.append(read)
        if read in {"(", "["}:
            opened.append(read)
        elif opened and opened[-1] + read in {"()", "[]"}:
            opened.pop()
    return "".join(kept)


def _called(raw: str, target: str) -> str:
    """Return `raw` trimmed, or only its name if it is a call written with its arguments.

    `target` is that of the link whose text `raw` ends, or "".
    """
    token = _trim(raw)
    # Not `token`: the trim takes arguments of punctuation alone, such as ("."), and last quotes.
    shown = raw.lstrip(_LEAD)
    call = _CALL.match(shown)
    if call is None:
        return token
    outside = _outside(shown[call.end(1) :])
    # A "/" outside the "(...)" is a path's, as in "docs(old)/notes.md", which is no call.
    # An extension after it is a file's only with a line number, as in "data(1).csv:12":
    # "data(1).csv" alone may be a call and its attribute.
    end = _trim(outside.rpartition("(")[2])
    if "/" in outside or (_LINE_NUMBER.search(end) and _EXTENSION.search(end)):
        return token
    # So is a link's text that its target holds or, as with a "%28" there, only ends as.
    path = target.partition("#")[0].rstrip(_TRAIL)
    if ("(" in token and token in path) or ("." in end and path.endswith(end)):
        return token
    # "<key>.d" passes the credential test, which reads the name as a whole.
    return "" if _may_hold_key(call[1]) else call[1]


def _tokens(text: str) -> Iterator[str]:
    """Yield the tokens of `text`, trimmed, a call written with its arguments as its name."""
    for word in _SPLIT.split(text):
        first, *rest = _LINK_SPLIT.split(word)
        yield _called(first, rest[0] if rest else "")
        # After a "](" stands a link's target or a part of a call's arguments, never a call.
        yield from map(_trim, rest)


def extract_terms(text: str) -> list[str]:
    """Return the identifier-shaped terms of `text`, in order, repeats included."""
    terms: list[str] = []
    for cited in _tokens(text):
        token = cited
        if "://" in token or token.lower().startswith("www."):
            continue
        bare, numbered = _LINE_NUMBER.subn("", token)
        if numbered and ("/" in bare or _EXTENSION.search(bare)):
            # What stood before the number now ends the token, and a "." there would hide a key.
            # Not `_trim`: it takes a "(" off last, which leaves the "." before it.
            token = bare.rstrip(_TRAIL)
            readings = [name.strip(_MARKS) for name in _NAME_JOINS.split(token)]
            # What follows a label is no path, so its last part may be a piece of the key.
            labeled = _JOINS.search(token) and _KEY_PIECE.search(token)
            if labeled:
                readings.append(token.rstrip(_MARKS + "/"))
            if any(map(_credential_shaped, readings)):
                continue
            if labeled and not _admissible(cited) and _may_hold_key(token):
                continue
        if "/" in token:
            if _credential_shaped(token):
                continue
            path = token.rstrip("/")
            base = path.rsplit("/", 1)[-1]
            # A capitalized basename such as "Makefile" needs no other identifier
            # shape; a lowercase one such as "null" or "status" is an ordinary word.
            cited_base = cited.rstrip("/").rsplit("/", 1)[-1]
            # The "or:" of "and/or:(" would pass as a name.
            if (
                not _abbreviation(path)
                and _admissible_cited(base, cited_base)
                and (base[0].isupper() or _identifier_shaped(base))
            ):
                terms.append(base)
            if _admissible_cited(token, cited):
                terms.append(token)
        elif _admissible_cited(token, cited) and _identifier_shaped(token):
            terms.append(token)
    return terms


def _separator(char: str) -> bool:
    return char.isspace() or char in _SEPARATORS


def _sentence_initial(text: str, start: int) -> bool:
    """Whether the token at `start` begins a text, a line, or a sentence."""
    end = start
    while end and _separator(text[end - 1]):
        end -= 1
    if not end or any(char in _LINE_BREAKS for char in text[end:start]):
        return True
    begin = end
    while begin and not _separator(text[begin - 1]):
        begin -= 1
    previous = text[begin:end]
    return _ENDS.search(previous) is not None or _MARKER.fullmatch(previous) is not None


def _capitalized_words(text: str) -> list[tuple[str, bool]]:
    """Each title-case ASCII word of `text` and whether it begins a sentence there."""
    found: list[tuple[str, bool]] = []
    for match in _CAPITALIZED.finditer(text):
        word = _trim(match.group())
        if len(word) >= MIN_NAME_CHARS and word.isascii() and word.isalpha() and word.istitle():
            found.append((word, _sentence_initial(text, match.start())))
    return found


@cache
def _common_words() -> frozenset[str]:
    # At Zipf 3.0, 23 of the 24 words admitted from 60 measured sessions were names.
    data = resources.files("scribe").joinpath("data/common_en.txt.gz").read_bytes()
    return frozenset(gzip.decompress(data).decode().split())


def _names(texts: list[str], terms: set[str]) -> list[list[str]]:
    """Per text, its uses of the plain names the texts use mid-sentence at least twice.

    A capitalized word starting a sentence may be any word, so only later uses
    show a name; a word that is one of `terms` or a common word is not one.
    """
    found = [_capitalized_words(text) for text in texts]
    uses = Counter(word for words in found for word, initial in words if not initial)
    names = {
        word
        for word, count in uses.items()
        if count >= NAME_USES and word not in terms and _admissible(word)
    }
    # Loaded only once a word passes the shape and count tests.
    if names:
        names = {word for word in names if word.lower() not in _common_words()}
    return [[word for word, _ in words if word in names] for words in found]


def read_tail(path: Path) -> list[str]:
    """Return the complete lines of the last `TAIL_BYTES` of `path`."""
    with path.open("rb") as handle:
        start = max(0, handle.seek(0, os.SEEK_END) - TAIL_BYTES)
        # One byte early, so a line starting exactly at the cut is seen as complete.
        handle.seek(max(0, start - 1))
        data = handle.read(TAIL_BYTES + 1)
    if start:
        data = data[data.find(b"\n") + 1 :] if b"\n" in data else b""
    # Bytes split on newline only: JSON strings may hold U+2028, which splitlines breaks on.
    return [line.decode("utf-8", errors="replace") for line in data.split(b"\n") if line]


def repo_name(cwd: Path) -> str:
    """Return the basename of the git toplevel holding `cwd`, else of `cwd` itself."""
    for directory in (cwd, *cwd.parents):
        if (directory / ".git").exists():
            return directory.name
    return cwd.name


def _strings(value: JsonValue) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _record_texts(record: _Record) -> list[tuple[bool, list[str]]]:
    """The texts of each part of `record`, with whether the part is what the assistant said."""
    if record.type not in {"user", "assistant"} or record.is_meta:
        return []
    # The operator's prompts carry origin kind "human"; task notifications carry
    # another kind, and peer sessions' messages carry no origin at all.
    if record.type == "user" and (record.origin is None or record.origin.kind != "human"):
        return []
    content = _Message.model_validate(record.message).content
    if isinstance(content, str):
        return [(False, [content])] if record.type == "user" else []
    parts: list[tuple[bool, list[str]]] = []
    for part in content or []:
        if part.type == "text" and part.text is not None:
            parts.append((record.type == "assistant", [part.text]))
        elif part.type == "tool_use":
            parts.append((False, list(_strings(part.tool_input))))
    return parts


def _read_transcript(lines: list[str]) -> _Transcript:
    found = _Transcript()
    for line in lines:
        try:
            record = _Record.model_validate_json(line)
            parts = _record_texts(record)
        except ValidationError as exc:
            # The newest line may still be half written; that is not drift.
            if all(error["type"] != "json_invalid" for error in exc.errors()):
                found.drifted += 1
            continue
        when = record.timestamp
        if when is not None and when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        start = len(found.texts)
        if record.type == "user":
            found.breaks.append((start, False))
        for is_reply, texts in parts:
            if not is_reply:
                found.breaks.append((len(found.texts), record.type == "assistant"))
            elif texts[0].strip():
                found.replies.append(len(found.texts))
            found.texts.extend((when, text) for text in texts)
        if record.type == "user" and len(found.texts) > start:
            found.prompts.append((len(found.texts) - 1, when, found.texts[-1][1]))
        if record.type == "custom-title" and record.custom_title:
            found.custom_titles.append(record.custom_title)
        elif record.type == "ai-title" and record.ai_title:
            found.ai_titles.append(record.ai_title)
        found.branch = record.git_branch or found.branch
        found.entrypoint = record.entrypoint or found.entrypoint
    return found


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode(errors="backslashreplace")).hexdigest()


def _rank(
    tallies: Counter[str], seen: dict[str, datetime], order: dict[str, int]
) -> list[TermCount]:
    terms = sorted(tallies, key=lambda term: (seen[term], tallies[term], order[term]), reverse=True)
    return [
        TermCount(term=term, count=tallies[term], last_seen=seen[term])
        for term in terms[:MAX_KEYTERMS]
    ]


def _transcript(hook: HookInput, terms_dir: Path, now: datetime) -> _Transcript:
    if not hook.transcript_path:
        return _Transcript()
    path = Path(hook.transcript_path)
    try:
        if not path.is_file():
            # Claude Code may not have written the transcript yet when a session starts.
            if hook.hook_event_name != "SessionStart" or path.exists():
                log_failure(terms_dir, now, f"transcript unreadable: no file at {path}")
            return _Transcript()
        found = _read_transcript(read_tail(path))
    except OSError as exc:
        log_failure(terms_dir, now, f"transcript unreadable: {exc}")
        return _Transcript()
    if found.drifted:
        log_failure(terms_dir, now, f"{found.drifted} transcript records had an unknown shape")
    return found


def _previous(path: Path) -> SessionRecord | None:
    try:
        return SessionRecord.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None


def _recent(seen: list[str], carried: list[str]) -> list[str]:
    """The newest distinct titles: `seen` oldest first, then `carried` newest first."""
    return list(dict.fromkeys([*reversed(seen), *carried]))[:MAX_TITLES]


def _match_prompts(
    prompts: list[tuple[int, datetime | None, str]],
    previous: SessionRecord | None,
    prompt: str | None,
) -> tuple[int | None, tuple[datetime | None, str | None], int, str | None]:
    """Where in `texts` the tail holds the hook's `prompt`, and what the record holds next.

    A counted prompt is not blanked, so a repeat of it counts. The tail is only appended to
    and a prompt's hook runs after those of the prompts sent before it, so the prompts after
    the one the previous hook held are new (all are, once it left the tail). The first new
    one with the pending prompt's text is that prompt, and the first after it with the hook's
    prompt is the hook's own; each is counted with every prompt before it, and later ones
    wait for their own hooks.
    """
    rows = [(when, _digest(text)) for _, when, text in prompts]
    held = (previous.prompt_at, previous.prompt_key) if previous is not None else (None, None)
    copies = previous.prompt_copies if previous is not None else 0
    pending = previous.pending if previous is not None else None
    # Fewer copies than recorded means the older ones left the tail.
    equal = [i + 1 for i, row in enumerate(rows) if held[0] is not None and row == held]
    counted = equal[min(copies, len(equal)) - 1] if equal else 0
    match = next((i for i in range(counted, len(rows)) if rows[i][1] == pending), None)
    if match is not None:
        counted, pending = match + 1, None
    own = None
    if prompt is not None:
        key = _digest(prompt)
        own = next((i for i in range(counted, len(rows)) if rows[i][1] == key), None)
        # Every prompt the tail holds was sent before one it does not hold yet.
        counted, pending = (len(rows), key) if own is None else (own + 1, None)
    if counted:
        held, copies = rows[counted - 1], rows[:counted].count(rows[counted - 1])
    return (prompts[own][0] if own is not None else None), held, copies, pending


def _past(reply: str, blocks: list[str]) -> str | None:
    """What follows `blocks` in `reply`; None unless `reply` begins with them."""
    for block in blocks:
        reply = reply.lstrip()
        if not reply.startswith(block):
            return None
        reply = reply.removeprefix(block)
    return reply


def _unwritten(found: _Transcript, reply: str) -> str:
    """The part of `reply` the tail does not hold, which counts beside the tail's own copy.

    No user record or tool call splits a reply, and the transcript is written in order. So only
    the assistant's newest unbroken texts can be a copy. They are every block of `reply`, or some
    of them while nothing follows, or its last ones where the tail starts inside it. Any other
    text that begins or ends `reply` ("Done.") is an earlier reply's.
    """
    if not found.replies:
        return reply
    newest = found.replies[-1]
    start = max((at for at, _ in found.breaks if at <= newest), default=None)
    called = next((is_call for at, is_call in found.breaks if at > newest), None)
    if called:
        # A turn's last reply comes after its tool calls.
        return reply
    is_last = called is None
    blocks = [found.texts[at][1].strip() for at in found.replies if at >= (start or 0)]
    # What separates two blocks in `reply` is not documented. Where nothing does, a block shows
    # only by ending a sentence.
    for index in range(len(blocks) if is_last else 0):
        past = _past(reply, blocks[index:])
        if past is not None and (not past or past[0].isspace() or _ENDS.search(blocks[-1])):
            return past
    rest = unwritten = reply
    for index in reversed(range(len(blocks))):
        rest = rest.rstrip()
        if not rest.endswith(blocks[index]):
            break
        rest = rest.removesuffix(blocks[index])
        if not rest:
            return ""
        gap = rest[len(rest.rstrip()) :]
        is_cut = index == 0 and start is None and not found.prompts
        # With its first blocks missing, a last block is told from an earlier text by its line.
        is_line = "\n" in gap or (not gap and _ENDS.search(rest) is not None)
        if (is_last and is_line) or (is_cut and (gap or is_line)):
            unwritten = rest
    return unwritten


def _session_record(
    hook: HookInput, terms_dir: Path, now: datetime, previous: SessionRecord | None
) -> SessionRecord:
    found = _transcript(hook, terms_dir, now)
    known = [when for when, _ in found.texts if when is not None]
    current = known[0] if known else now
    texts: list[tuple[datetime, str]] = []
    for when, text in found.texts:
        current = when if when is not None else current
        texts.append((current, text))
    # The hook runs async, so the tail may already hold the prompt it was given: the hook's
    # copy counts, at `now`, and the tail's is blanked.
    own, held, copies, pending = _match_prompts(found.prompts, previous, hook.prompt)
    if own is not None:
        texts[own] = (texts[own][0], "")
    # Claude Code writes the transcript behind the conversation, so Stop hands over the
    # reply itself. On StopFailure the field holds an API error.
    if hook.hook_event_name == "Stop":
        texts.append((now, _unwritten(found, (hook.last_assistant_message or "").strip())))
    texts.append((now, hook.prompt or ""))
    extracted = [extract_terms(text) for _, text in texts]
    named = [repo_name(Path(hook.cwd)), *([found.branch] if found.branch else [])]
    named = [term for term in named if _admissible(term) and _identifier_shaped(term)]
    read = [text for _, text in texts]
    try:
        names = _names(read, {*named, *chain.from_iterable(extracted)})
    except Exception as exc:  # noqa: BLE001 - names are extra; their failure must not cost the terms
        log_failure(terms_dir, now, f"names: {type(exc).__name__}: {exc}")
        names = [list[str]() for _ in texts]
    sources = [
        (when, [*terms, *uses])
        for (when, _), terms, uses in zip(texts, extracted, names, strict=True)
    ]
    sources.insert(-1, (now, named))

    tallies: Counter[str] = Counter()
    seen: dict[str, datetime] = {}
    order: dict[str, int] = {}
    for position, (when, term) in enumerate((when, t) for when, terms in sources for t in terms):
        tallies[term] += 1
        seen[term] = max(when, seen.get(term, when))
        order[term] = position
    # A large tool result can push every identifier out of the tail, so earlier
    # terms carry over; the filter drops shapes an older version still admitted.
    carried = [t for t in previous.terms if _mergeable(t.term)] if previous is not None else []
    for position, kept in enumerate(carried):
        tallies[kept.term] = max(tallies[kept.term], kept.count)
        seen[kept.term] = max(kept.last_seen, seen.get(kept.term, kept.last_seen))
        order.setdefault(kept.term, -1 - position)
    ranked = previous.ranked if previous is not None else None
    if hook.hook_event_name in _ACTIVE_EVENTS:
        ranked = now if ranked is None else max(ranked, now)
    return SessionRecord(
        session_id=hook.session_id,
        cwd=hook.cwd,
        updated=now,
        ranked=ranked,
        prompt_at=held[0],
        prompt_key=held[1],
        prompt_copies=copies,
        pending=pending,
        entrypoint=found.entrypoint or (previous.entrypoint if previous is not None else None),
        terms=_rank(tallies, seen, order),
        custom_titles=_recent(found.custom_titles, previous.custom_titles if previous else []),
        ai_titles=_recent(found.ai_titles, previous.ai_titles if previous else []),
    )


def _replace_atomically(path: Path, text: str) -> None:
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _write_line(descriptor: int, line: str) -> None:
    data = memoryview(f"{line}\n".encode(errors="backslashreplace"))
    while data:
        data = data[os.write(descriptor, data) :]


def _append_line(path: Path, line: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        # The lock keeps two sessions' lines whole even if a write comes back short.
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        _write_line(descriptor, line)
    finally:
        os.close(descriptor)


def _rotate_prompts(path: Path, line: str) -> None:
    """Start a new prompt log holding `line`, moving the old one aside over the last."""
    # The successor is written before anything moves, so with no inode or block left for it
    # the old log stays and takes the line in its last block. Its name is fixed and visible,
    # so a move cut short leaves no hidden copy of a prompt, and the next move reuses it.
    successor = path.with_name(path.name + ".new")
    try:
        descriptor = os.open(successor, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            _write_line(descriptor, line)
        finally:
            os.close(descriptor)
        path.replace(path.with_name(path.name + ".1"))
        successor.replace(path)
    except BaseException:
        successor.unlink(missing_ok=True)
        raise


def _append_prompt(path: Path, line: str) -> OSError | None:
    """Append `line` to the prompt log, first moving a log past `PROMPTS_LIMIT` aside.

    Returns why a due move failed; the line is logged either way.
    """
    with ExitStack() as stack:
        try:
            # Every hook sizes, moves and appends under this lock on a file that never moves,
            # so none can make or write a log while another moves it.
            stack.enter_context(_locked(path.with_name(f".{path.name}.lock")))
            with suppress(FileNotFoundError):
                if path.stat().st_size > PROMPTS_LIMIT:
                    _rotate_prompts(path, line)
                    return None
        except OSError as exc:
            _append_line(path, line)
            return exc
        _append_line(path, line)
        return None


def log_failure(terms_dir: Path, now: datetime, message: str) -> None:
    """Append one line naming a failure to the hook log; never raise."""
    log = terms_dir / "hook.log"
    try:
        terms_dir.mkdir(parents=True, exist_ok=True)
        if log.exists() and log.stat().st_size > LOG_LIMIT:
            log.unlink(missing_ok=True)
        _append_line(log, f"{now.isoformat()} {' '.join(message.split())}")
    except OSError:
        pass


@contextmanager
def _locked(path: Path) -> Generator[None]:
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _mergeable(term: str) -> bool:
    try:
        check_keyterms([term])
    except InputValidationError:
        return False
    return _admissible(term)


def write_merged(terms_dir: Path, *, now: datetime) -> None:
    """Rewrite `current.txt` from the recently active sessions; drop week-old records.

    One block per interactive session ranked within `REACH`, newest rank time
    first: a header `# session <id> ranked <time> expires <time> {"cwd": ...,
    "titles": [...]}`, the expiry being when the session leaves the window,
    which may be past, then up to `MERGED_CAP` of its terms, best first. A
    block that would take the file past `MAX_FETCH_BYTES` is left out.
    """
    sessions = terms_dir / "sessions"
    records: list[SessionRecord] = []
    for path in sorted(sessions.iterdir()) if sessions.is_dir() else []:
        try:
            modified = path.stat().st_mtime
        except FileNotFoundError:
            continue  # removed by a concurrent run of the hook
        if modified < (now - RETENTION).timestamp():
            path.unlink(missing_ok=True)
        # A record is written when it is updated, after its rank time, so an old
        # file cannot be within reach and need not be parsed.
        elif path.suffix == ".json" and modified >= (now - REACH).timestamp():
            try:
                records.append(SessionRecord.model_validate_json(path.read_bytes()))
            except ValidationError as exc:
                log_failure(terms_dir, now, f"{path.name} unreadable: {exc.error_count()} errors")
    live = sorted(
        (
            (record.ranked, record)
            for record in records
            if record.ranked is not None
            and record.ranked >= now - REACH
            # Unknown is not interactive: a headless worker's first events can
            # come before its transcript, and later ones may never run.
            and record.entrypoint == _INTERACTIVE
        ),
        key=lambda live: live[0],
        reverse=True,
    )
    blocks: list[str] = []
    size = 0
    for ranked, record in live:
        best = sorted(record.terms, key=lambda t: (t.last_seen, t.count), reverse=True)
        # Without a later hook nothing rewrites the file, so each block says when
        # its session leaves the window; a terms file reads the header as a comment.
        block = SessionBlock(
            session_id=record.session_id,
            ranked=ranked,
            expires=ranked + WINDOW,
            terms=tuple([t.term for t in best if _mergeable(t.term)][:MERGED_CAP]),
            cwd=record.cwd,
            titles=tuple(dict.fromkeys(record.custom_titles + record.ai_titles))[:MAX_TITLES],
        )
        text = format_block(block)
        # Skipped rather than ending the file: an older block may be smaller and still fit.
        if size + len(text.encode()) > MAX_FETCH_BYTES:
            continue
        size += len(text.encode())
        blocks.append(text)
    terms_dir.mkdir(parents=True, exist_ok=True)
    _replace_atomically(terms_dir / "current.txt", "".join(blocks))


def _refusal(exc: ValidationError) -> str:
    # Field locations and rules only: the input itself may be a private prompt.
    causes = (
        f"{'.'.join(str(part) for part in error['loc']) or 'input'}: {error['msg']}"
        for error in exc.errors(include_input=False, include_url=False)
    )
    return "hook input refused: " + "; ".join(causes)


def run_hook(
    raw: bytes, *, state: Path, now: datetime, clock: Callable[[], datetime], host: str
) -> None:
    """Log the prompt, rebuild the session's terms and the merged list; never raise.

    `now` is when the event happened; `clock` gives the time the merge runs at,
    read once the lock is held.
    """
    terms_dir = state / "terms"
    try:
        hook = HookInput.model_validate_json(raw)
    except ValidationError as exc:
        log_failure(terms_dir, now, _refusal(exc))
        return
    # The hook must exit 0 with nothing on stdout whatever happens; the log is its only voice.
    try:
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        log_failure(terms_dir, now, f"state directory unusable: {exc}")
        return
    if hook.hook_event_name == "UserPromptSubmit" and hook.prompt is not None:
        entry = {
            "ts": now.isoformat(),
            "host": host,
            "session_id": hook.session_id,
            "cwd": hook.cwd,
            "prompt": hook.prompt,
        }
        try:
            unmoved = _append_prompt(state / "prompts.jsonl", json.dumps(entry))
        except Exception as exc:  # noqa: BLE001 - a lost prompt line must not cost the terms
            log_failure(terms_dir, now, f"prompt log: {type(exc).__name__}: {exc}")
        else:
            if unmoved is not None:
                detail = f"{type(unmoved).__name__}: {unmoved}"
                log_failure(terms_dir, now, f"prompt log rotation: {detail}")
    try:
        (terms_dir / "sessions").mkdir(parents=True, exist_ok=True)
        record_path = terms_dir / "sessions" / f"{hook.session_id}.json"
        # One writer at a time, so a slower merge cannot overwrite a newer one.
        with _locked(terms_dir / ".lock"):
            previous = _previous(record_path)
            # Events can arrive out of order; an older one would erase newer terms.
            if previous is not None and now < previous.updated:
                return
            record = _session_record(hook, terms_dir, now, previous)
            _replace_atomically(record_path, record.model_dump_json())
            # Another session's hook may have merged after this event was taken;
            # merging at the event's time would restore what that merge expired.
            write_merged(terms_dir, now=clock())
    except Exception as exc:  # noqa: BLE001 - any failure becomes one log line, never an exit
        log_failure(terms_dir, now, f"{type(exc).__name__}: {exc}")


def main(stdin: BinaryIO, environ: Mapping[str, str]) -> None:
    """Run the hook on one JSON object read from `stdin`."""
    state = state_dir(environ, home=Path.home())
    now = datetime.now(UTC)
    try:
        raw = stdin.read()
    except OSError as exc:
        log_failure(state / "terms", now, f"stdin unreadable: {exc}")
        return
    run_hook(
        raw,
        state=state,
        now=now,
        clock=lambda: datetime.now(UTC),
        host=socket.gethostname().split(".")[0],
    )
