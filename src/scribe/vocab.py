"""The dictation vocabulary: a terms file, its aliases, and the rewrites they drive."""

from __future__ import annotations

import re
import stat
import unicodedata
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import structlog

from scribe.errors import InputValidationError
from scribe.xai_stt import check_keyterms

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from structlog.stdlib import BoundLogger

# The most words one alias or snap can rewrite at once.
MAX_RUN_WORDS = 4
# Shorter keys spell ordinary words ("c", "us", "it") too often to be snapped to.
MIN_SNAP_KEY = 3
# `#` after whitespace, not inside a term: "C#" is a term, "herdr # mine" a comment.
_COMMENT = re.compile(r"(?:^|\s)#.*")
# Attached to its word: an "'s" heard as a word of its own stays apart.
_POSSESSIVE = re.compile(r"(?<=\S)['\u2019]s$")


@dataclass(frozen=True)
class Alias:
    """An operator's rewrite of what the engine hears into what was meant."""

    heard: str
    written: str


@dataclass(frozen=True)
class Vocab:
    """The terms sent to the engine as keyterms, and the aliases applied after it."""

    terms: tuple[str, ...]
    aliases: tuple[Alias, ...]


@dataclass(frozen=True)
class Edit:
    """One rewrite of a run of delivered words."""

    rule: Literal["alias", "snap"]
    before: str
    after: str


def _logger() -> BoundLogger:
    return structlog.get_logger(__name__)  # pyright: ignore[reportAny]  # structlog.get_logger is Any


def parse_terms(text: str, *, where: str) -> Vocab:
    """Parse a terms file: one term per line, `#` comments, `heard => written` aliases.

    A comment is a `#` that starts a line or follows whitespace, to the line's end.

    Args:
        text: The file's contents.
        where: How errors name the file.

    Returns:
        The terms, repeats dropped, and the aliases, in file order.

    Raises:
        InputValidationError: an alias line is malformed, a term is past xAI's
            keyterm limits, or there are too many terms; named by line number.

    """
    terms: list[str] = []
    aliases: list[Alias] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _COMMENT.sub("", raw).strip()
        if not line:
            continue
        try:
            if "=>" in line:
                aliases.append(_parse_alias(line))
            else:
                check_keyterms([line])
                terms.append(line)
        except InputValidationError as exc:
            raise InputValidationError(f"{where}:{number}: {exc}") from exc
    unique = tuple(dict.fromkeys(terms))
    try:
        check_keyterms(unique)
    except InputValidationError as exc:
        raise InputValidationError(f"{where}: {exc}") from exc
    return Vocab(terms=unique, aliases=tuple(aliases))


def _parse_alias(line: str) -> Alias:
    sides = line.split("=>")
    if len(sides) != 2:  # noqa: PLR2004  # an alias has exactly two sides
        raise InputValidationError("an alias line holds exactly one '=>'")
    heard, written = (" ".join(side.split()) for side in sides)
    if not heard or not written:
        raise InputValidationError("an alias needs words on both sides of '=>'")
    if len(heard.split()) > MAX_RUN_WORDS:
        raise InputValidationError(f"an alias hears at most {MAX_RUN_WORDS} words")
    return Alias(heard=heard, written=written)


def deliver(words: Sequence[str], vocab: Vocab) -> tuple[list[str], list[Edit]]:
    """Apply the aliases, then snap the result to the terms.

    Returns:
        The delivered words and every edit made, in order.

    """
    heard: dict[str, list[tuple[str, str, Alias]]] = {}
    for alias in vocab.aliases:
        lead, core, trail = _edges(alias.heard)
        heard.setdefault(core.lower(), []).append((lead, trail, alias))
    aliased, alias_edits = _rewrite(
        words, "alias", lambda run, before, after: _alias(run, before, after, heard)
    )
    snapped, snap_edits = snap(aliased, vocab.terms)
    return snapped, alias_edits + snap_edits


def snap(words: Sequence[str], terms: Sequence[str]) -> tuple[list[str], list[Edit]]:
    """Respell each run of 1-4 words whose letters and digits spell an identifier term.

    Only a term ordinary speech cannot spell is a target (see `_target`), and a
    run is only ever replaced by a term with its exact letters and digits, and
    only when the term holds, in order, the punctuation inside the run. Of terms
    sharing letters and digits, the first is the target, and a run already
    spelled exactly as any term is left as it is. A run no term matches whole is
    tried again without its possessive "'s", which is then put back as heard.

    Returns:
        The snapped words and the edits made, in order.

    """
    targets: dict[str, str] = {}
    for term in terms:
        if _target(term):
            targets.setdefault(_key(term), term)
    exact = frozenset(terms)
    spellings: dict[str, list[tuple[str, str]]] = {}
    for term in terms:
        lead, core, trail = _edges(term)
        spellings.setdefault(core, []).append((lead, trail))

    def spelled_as_term(run: str) -> bool:
        # A term's own edge punctuation is part of its spelling: "bashrc" is not ".bashrc".
        lead, core, trail = _edges(run)
        return any(
            lead.endswith(term_lead) and trail.startswith(term_trail)
            for term_lead, term_trail in spellings.get(core, ())
        )

    def match(run: str) -> str | None:
        term = targets.get(_key(run))
        # Punctuation the term lacks is a boundary the speaker made: "my voice. Ink".
        if term is None or not _in_order(_inner_punctuation(run), _inner_punctuation(term)):
            return None
        # Two terms can share a key; one heard already spelled as written stays.
        if _edges(run)[1] in exact:
            return run
        return _wrap(run, term, term)

    def respell(run: str) -> str | None:
        # Whole first: a term may itself end in a possessive.
        whole = match(run)
        # `_edges` reads the whole run, so only a run that may hold a possessive is split.
        if whole is not None or ("'s" not in run and "\u2019s" not in run):
            return whole
        lead, core, trail = _edges(run)
        possessive = _POSSESSIVE.search(core)
        if possessive is None:
            return None
        stem = lead + core[: possessive.start()]
        # A run or stem spelled as a term stays. `match` misses that when an earlier
        # term owns the letters, or when the spelling has edge punctuation.
        if spelled_as_term(run) or spelled_as_term(stem):
            return run
        snapped = match(stem)
        return None if snapped is None else snapped + possessive[0] + trail

    return _rewrite(words, "snap", lambda run, _before, _after: respell(run))


def _spelled(char: str) -> bool:
    """True for a letter, a digit, or a combining mark: what a word is spelled with."""
    return char.isalnum() or unicodedata.category(char).startswith("M")


def _key(text: str) -> str:
    # NFC, and marks kept, so "café" never keys like "cafe", nor "İ" like "i".
    return "".join(char for char in unicodedata.normalize("NFC", text).lower() if _spelled(char))


def _target(term: str) -> bool:
    """True for a term shaped like an identifier, which ordinary speech does not spell.

    Its core (edge punctuation aside) holds a digit, a capital right after a
    lowercase letter, or punctuation; it has a letter; and its key is at least
    `MIN_SNAP_KEY` long. "TODO", "c++", ".NET", "pull request" and "2.0" are not.
    """
    _, core, _ = _edges(term)
    joint = (
        any(char.isdigit() for char in core)
        or any(left.islower() and right.isupper() for left, right in pairwise(core))
        or bool(_inner_punctuation(term))
    )
    return joint and any(char.isalpha() for char in core) and len(_key(term)) >= MIN_SNAP_KEY


def _inner_punctuation(text: str) -> list[str]:
    _, core, _ = _edges(text)
    return [char for char in core if not _spelled(char) and not char.isspace()]


def _in_order(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    rest = iter(haystack)
    return all(char in rest for char in needle)


def _edges(text: str) -> tuple[str, str, str]:
    """Split `text` into leading punctuation, a core, and trailing punctuation."""
    spelled = [index for index, char in enumerate(text) if _spelled(char)]
    if not spelled:
        return text, "", ""
    return text[: spelled[0]], text[spelled[0] : spelled[-1] + 1], text[spelled[-1] + 1 :]


def _wrap(run: str, matched: str, replacement: str) -> str:
    """Put the run's edge punctuation, less what `matched` itself carries, around `replacement`."""
    lead, _, trail = _edges(run)
    matched_lead, _, matched_trail = _edges(matched)
    if lead.endswith(matched_lead):
        lead = lead[: len(lead) - len(matched_lead)]
    if trail.startswith(matched_trail):
        trail = trail[len(matched_trail) :]
    return lead + replacement + trail


def _alias(
    run: str, before: str, after: str, heard: Mapping[str, Sequence[tuple[str, str, Alias]]]
) -> str | None:
    """Rewrite `run` by the first alias heard as it, keyed by lowercased core.

    A run no alias matches whole is tried again without its possessive "'s",
    which is then put back as heard. One the alias writes itself is not doubled:
    it takes the apostrophe that was heard, or is left out when punctuation parts
    the one heard from the name. The run stays as heard when the word `before` or
    `after` it shows that the alias's written side was itself said.
    """
    lead, core, trail = _edges(run)
    # Whole first: an alias may itself hear a possessive.
    whole = _first_alias(lead, core, trail, heard)
    if whole is not None:
        return _wrap(run, whole.heard, whole.written)
    possessive = _POSSESSIVE.search(core)
    if possessive is None:
        return None
    stem = lead + core[: possessive.start()]
    stem_edges = _edges(stem)
    alias = _first_alias(*stem_edges, heard)
    if alias is None:
        return None
    between = stem_edges[2].removeprefix(_edges(alias.heard)[2])
    # The "'s" is in a later word than the name, so it is not the name's: 'herder ("'s")'.
    if " " in between:
        return None
    # The run may hold punctuation heard as words of its own after the "'s".
    following = [*trail.split(" ")[1:], after][0]
    if _said_in_full(alias.written, before, following):
        return run
    written, mark = alias.written, possessive[0]
    own_lead, own, own_trail = _edges(written)
    # Lowercased, as an alias may write its possessive in capitals: "WENDY'S". Sliced
    # from the end, as lowercasing can change the length of what comes before.
    if _POSSESSIVE.search(own.lower()):
        name = own_lead + own[:-2]
        if between:
            written = name + own_trail
        else:
            written, mark = name + mark[0] + own[-1] + own_trail, ""
    return _wrap(stem, alias.heard, written) + mark + trail


def _first_alias(
    lead: str,
    core: str,
    trail: str,
    heard: Mapping[str, Sequence[tuple[str, str, Alias]]],
) -> Alias | None:
    """Return the first alias heard as `core` whose own edge punctuation is there too."""
    for heard_lead, heard_trail, alias in heard.get(core.lower(), ()):
        if lead.endswith(heard_lead) and trail.startswith(heard_trail):
            return alias
    return None


def _said_in_full(written: str, before: str, after: str) -> bool:
    """True when a word beside a possessive is one `written` has beside its own."""
    words = written.split()
    names = [_plain(word) for word in words]
    previous, following = _plain(before), _plain(after)
    return any(
        _POSSESSIVE.search(_edges(word)[1].lower()) is not None
        # Any word before it, as the name can be more words written than heard, or fewer.
        and (previous in names[:index] or following in names[index + 1 : index + 2])
        for index, word in enumerate(words)
    )


def _plain(word: str) -> str:
    """Drop what one word can differ in: edges, case, possessive, and apostrophe."""
    core = _edges(word)[1] or word
    return _POSSESSIVE.sub("", core.lower()).replace("\u2019", "'")


def _rewrite(
    words: Sequence[str],
    rule: Literal["alias", "snap"],
    replace: Callable[[str, str, str], str | None],
) -> tuple[list[str], list[Edit]]:
    """Replace runs leftmost-longest, never overlapping, wherever `replace` matches one.

    `replace` is given the run, and the words before and after it, "" where there is none.
    """
    out: list[str] = []
    edits: list[Edit] = []
    start = 0
    while start < len(words):
        for size in range(min(MAX_RUN_WORDS, len(words) - start), 0, -1):
            run = words[start : start + size]
            before = " ".join(run)
            # A punctuation-only run has no letters to match, so any match would invent them.
            if not _key(before):
                continue
            end = start + size
            after = replace(
                before,
                words[start - 1] if start else "",
                words[end] if end < len(words) else "",
            )
            if after is not None:
                out.extend(after.split())
                if after != before:
                    edits.append(Edit(rule=rule, before=before, after=after))
                start += size
                break
        else:
            out.append(words[start])
            start += 1
    return out, edits


# The most a lenient (--override-terms) file may hold: it is re-read during requests.
MAX_PERSON_BYTES = 1 << 20


class TermsFile:
    """A terms file, re-read whenever its mtime, ctime, size, inode or mode changes."""

    def __init__(self, path: Path, *, required: bool, lenient: bool = False) -> None:
        """Read the file now.

        Args:
            path: The terms file.
            required: Whether a missing file is an error rather than no terms.
            lenient: Never raise: a file that is not a regular file, is over
                MAX_PERSON_BYTES, or is unreadable or malformed, logs one
                error and keeps the last good read, which at the start is no
                terms.

        Raises:
            InputValidationError: the file is required and missing, or not
                lenient and unreadable or malformed.

        """
        self.path = path
        self._required = required and not lenient
        self._lenient = lenient
        self._vocab = Vocab(terms=(), aliases=())
        self._state: Literal["ok", "missing", "failed"] = "ok"
        self._signature = self._stat()
        if lenient:
            self._reread("serve.terms_read_failed")
        else:
            self._vocab = self._read()

    def _stat(self) -> tuple[int, int, int, int, int, bool] | None:
        try:
            info = self.path.stat()
        except OSError:
            return None
        # ctime moves on every write, rename and chmod, even one that restores the
        # old mtime and size (cp -p, rsync -t); the inode covers a rename over the path.
        return (
            info.st_mtime_ns,
            info.st_size,
            info.st_ino,
            info.st_ctime_ns,
            info.st_mode,
            stat.S_ISREG(info.st_mode),
        )

    def _read(self) -> Vocab:
        # The checks below need a stat, so a lenient read never opens a file whose stat fails.
        if self._lenient and self._signature is None:
            self._signature = self._stat()
            if self._signature is None:
                try:
                    self.path.stat()
                except FileNotFoundError:
                    self._state = "missing"
                    return Vocab(terms=(), aliases=())
                except OSError as exc:
                    raise InputValidationError(
                        f"cannot read terms file {self.path}: {exc}"
                    ) from exc
                raise InputValidationError(f"cannot stat terms file {self.path}")
        # Opening a FIFO or a device can block the event loop that calls `current`.
        if self._lenient and self._signature is not None and not self._signature[5]:
            raise InputValidationError(f"terms file {self.path} is not a regular file")
        # A hand-kept file is a few KB; a huge one would stall each request that re-reads it.
        if self._lenient and self._signature is not None and self._signature[1] > MAX_PERSON_BYTES:
            raise InputValidationError(
                f"terms file {self.path} is {self._signature[1]} bytes; at most {MAX_PERSON_BYTES}"
            )
        try:
            # utf-8-sig: a byte order mark some editors write is not part of a term.
            text = self.path.read_text(encoding="utf-8-sig")
        except FileNotFoundError as exc:
            self._state = "missing"
            if not self._required:
                return Vocab(terms=(), aliases=())
            raise InputValidationError(f"terms file {self.path} does not exist") from exc
        # ValueError too: a non-UTF-8 file raises UnicodeDecodeError, not OSError.
        except (OSError, ValueError) as exc:
            raise InputValidationError(f"cannot read terms file {self.path}: {exc}") from exc
        vocab = parse_terms(text, where=str(self.path))
        self._state = "ok"
        return vocab

    def _reread(self, event: str) -> None:
        try:
            self._vocab = self._read()
        except InputValidationError as exc:
            self._state = "failed"
            _logger().error(event, error=str(exc))

    def current(self) -> Vocab:
        """Return the vocabulary, re-reading the file first if it changed.

        A bad re-read logs one error and keeps the previous vocabulary.
        """
        signature = self._stat()
        if signature != self._signature:
            self._signature = signature
            self._reread("serve.terms_reload_failed")
        return self._vocab

    def health(self) -> dict[str, object]:
        """The file's path, the last read's state, and the terms and aliases in use."""
        return {
            "path": str(self.path),
            "state": self._state,
            "terms": len(self._vocab.terms),
            "aliases": len(self._vocab.aliases),
        }
