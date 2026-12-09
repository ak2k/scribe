"""Check a cleaned transcript against its input: speakers kept, content unchanged.

Both sides are folded the way the number check reads them and reduced by the
edits cleanup is asked to make, then aligned word by word. A word matched
across a speaker change is a move; any other difference is a content edit,
except a restart: a few words deleted right beside the same word said again,
where the speaker went back and resumed. A move cleanup also reordered past
kept speech is found only as a run of `_MOVE_WORDS` or more within
`_MOVE_REACH` turns: shorter runs of common words recur by chance, and pairing
them would report moves nobody made. The reach does not bind a run that is every
word of one input turn: with keyed replies, a whole turn's words land under
another speaker only through a wrong id, at any distance.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import groupby, pairwise
from typing import TYPE_CHECKING, assert_never

from pydantic import BaseModel, ConfigDict, Field

from scribe.cleanup import (
    DEFAULT_CHUNK_WORDS,
    chunk_turns,
    final_speakers,
    folded_words,
    label_prefix,
    spoken_values,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from difflib import Match

    from scribe.cleanup import CleanupRequest

# Folded words before "like" that make it the verb ("we like it", "I'd like").
# Not "to" or "do": in speech "to like keep" and "do like a refactor" are filler.
_LIKE_SUBJECTS = frozenset(
    [
        "i",
        "we",
        "they",
        "he",
        "she",
        "you",
        "id",
        "wed",
        "theyd",
        "youd",
        "hed",
        "shed",
        "would",
        "dont",
        "doesnt",
        "didnt",
    ]
)
# "kind of" and "sort of" are filler before one of these ("kind of a mess") or
# at the end of a line; anywhere else they qualify what follows ("kind of
# agree") or name a type ("that kind of budget"), and dropping them is an edit.
_DETERMINERS = frozenset(
    [
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "some",
        "my",
        "your",
        "his",
        "her",
        "its",
        "our",
        "their",
    ]
)


def _always(_before: str | None, _after: str | None) -> bool:
    return True


def _like_is_filler(before: str | None, _after: str | None) -> bool:
    return before not in _LIKE_SUBJECTS


def _hedge_is_filler(_before: str | None, after: str | None) -> bool:
    return after is None or after in _DETERMINERS


# The fillers SYSTEM_PROMPT rule 2 names, as folded words, each with when
# removing it is allowed, judged on its neighbors once the fillers before it
# are gone. "you know" and "i mean" mark discourse rather than qualify a claim,
# so they are allowed wherever they stand. "like" comes before the hedges so
# that "sort of like a" is read as two fillers.
_FILLERS: tuple[tuple[tuple[str, ...], Callable[[str | None, str | None], bool]], ...] = (
    (("um",), _always),
    (("uh",), _always),
    (("er",), _always),
    (("you", "know"), _always),
    (("i", "mean"), _always),
    (("like",), _like_is_filler),
    (("sort", "of"), _hedge_is_filler),
    (("kind", "of"), _hedge_is_filler),
)
# Longer repeats than this are a speaker restating, not a stutter.
_REPEAT_WORDS = 4
# A stutter's cut-off start, written with a hyphen and begun again by the next
# word ("bu- budget"). A whole word the next one begins with ("no nobody") is
# speech, and dropping it would hide its deletion.
_FRAGMENT = re.compile(r"(?<!\S)([^\W_]+)-(?=\s+\1)", re.IGNORECASE)
# A reordered move is found as this many words in a row, no further than this
# many turns from where they were said. Reach counts diarized turns, not the
# pieces a long turn is sent as: a turn cut in five is still one turn away
# from the speaker after it. A run that is every word of one input turn is a
# move at any distance: no chance pairing returns a whole turn under another speaker.
_MOVE_WORDS = 3
_MOVE_REACH = 2
# Enough of a span to find it again in the input, and no more of the meeting.
_SPAN_WORDS = 8
_SPANS_KEPT = 20


class MovedSpan(BaseModel):
    """Consecutive words of one input turn that cleanup put under another speaker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The id cleanup sent the turn under: from 1, a split turn's pieces each
    # their own.
    turn: int
    from_speaker: str
    to_speaker: str
    words: str


class ContentSpan(BaseModel):
    """One content edit: input words replaced, deleted or inserted near `turn`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # An id, as in `MovedSpan`.
    turn: int
    before: str
    after: str


class Fidelity(BaseModel):
    """What the alignment of cleaned text to input turns found.

    Counts are of folded words left after the allowed edits are taken out of
    both sides. Cleanup takes every label from the input, so a real move in
    `moved_words` is text the reply returned under another turn's id; the
    word-alone match can still pair common words across speakers and report a
    move nobody made.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # A count, like `numbers_checked`: zero moves over zero words is no evidence.
    words_checked: int = 0
    moved_words: int = 0
    moved_spans: list[MovedSpan] = Field(default_factory=list)
    content_edit_words: int = 0
    content_edits_per_1000: float = 0.0
    content_spans: list[ContentSpan] = Field(default_factory=list)


def _spoken_words(text: str) -> list[str]:
    return [word for word, _ in folded_words(spoken_values(_FRAGMENT.sub("", text)))]


def _grams(words: Sequence[str]) -> set[tuple[str, ...]]:
    return {(word,) for word in words} | set(pairwise(words))


def _reachable(
    pieces: Iterable[Sequence[str]], glossary: Sequence[tuple[list[str], list[str]]]
) -> list[tuple[list[str], list[str]]]:
    """Each pair whose left side a piece can hold once any of the pairs are made, in any order.

    A piece is tracked as the words and adjacent word pairs it can hold: a superset of
    every left side some order reaches, whose size does not grow with the orders.
    """
    grams = set[tuple[str, ...]]().union(*map(_grams, pieces))
    size = 0
    while size < len(grams):
        size = len(grams)
        for wrong, right in glossary:
            if wrong and _grams(wrong) <= grams:
                before = {gram[0] for gram in grams if gram[1:] == (wrong[0],)}
                after = {gram[-1] for gram in grams if gram[:-1] == (wrong[-1],)}
                grams |= _grams(right) | {(word, x) for word in before for x in right[:1] or after}
                grams |= {(x, word) for x in right[-1:] or before for word in after}
    return [pair for pair in glossary if _grams(pair[0]) <= grams]


def _fold(text: str, glossary: Sequence[tuple[list[str], list[str]]]) -> list[str]:
    words = _spoken_words(text)
    for wrong, right in glossary:
        words = _replace(words, wrong, right)
    return _tidy(words)


type _Said = tuple[str | None, list[str]]
"""A sent piece or an output line: the label it is read under and its words."""


def _fold_where_held(
    lines: Sequence[_Said], pieces: Sequence[_Said], glossary: Sequence[tuple[list[str], list[str]]]
) -> list[list[str]]:
    """Each output line with a pair made only where the input words it replaced can hold it.

    The output words are aligned to the input words, each side with every pair made, and
    an occurrence of a left side folds when `_reachable` over the input words its own
    words were aligned to, each sent piece read alone as the input side is folded, holds
    that pair, so the same pair written backward beside one made elsewhere stays. Words
    aligned to no input word (added in the output) fold no pair.
    """
    said = [word for _, piece in pieces for word in piece]
    owner = [number for number, (_, piece) in enumerate(pieces) for _ in piece]
    anchors = _anchors(lines, pieces, glossary)
    held: dict[tuple[int, int], list[tuple[list[str], list[str]]]] = {}
    out: list[list[str]] = []
    start = 0
    for _, line in lines:
        words = list(line)
        places = anchors[start : start + len(line)]
        start += len(line)
        for wrong, right in glossary:
            index = 0
            while wrong and index < len(words):
                end = index + len(wrong)
                if words[index:end] != wrong:
                    index += 1
                    continue
                spans = [place for place in places[index:end] if place]
                if not spans:
                    index += 1
                    continue
                span = (min(p[0] for p in spans), max(p[1] for p in spans))
                if span not in held:
                    # One piece at a time: grams of two pieces together can hold a left
                    # side neither piece holds.
                    held[span] = [
                        pair
                        for _, group in groupby(range(*span), key=lambda at: owner[at])
                        for pair in _reachable([[said[at] for at in group]], glossary)
                    ]
                if (wrong, right) not in held[span]:
                    index += 1
                    continue
                words[index:end] = right
                places[index:end] = [span] * len(right)
                index += len(right)
        out.append(words)
    return out


def _anchors(
    lines: Sequence[_Said], pieces: Sequence[_Said], glossary: Sequence[tuple[list[str], list[str]]]
) -> list[tuple[int, int] | None]:
    """The range of input words each output word was aligned to, or None for an added word.

    Both sides are aligned with every pair made, so an output word meets the input words
    it was made from or stands for, not a pair made elsewhere. Words are matched with
    their speaker first, as the folded words are, so a word another speaker also said
    meets its own speaker's copy; what is left is matched on words alone, where a moved
    word still meets its input and a replaced run its whole input range.
    """
    said_by = [label for label, piece in pieces for _ in piece]
    shown_by = [label for label, line in lines for _ in line]
    source = [
        (said_by[span[0]], word, span) for word, span in _traced([w for _, w in pieces], glossary)
    ]
    target = [
        (shown_by[span[0]], word, span) for word, span in _traced([w for _, w in lines], glossary)
    ]
    anchors: list[tuple[int, int] | None] = [None] * len(shown_by)
    left = (list(range(len(source))), list(range(len(target))))
    for keyed in (True, False):
        old, new = left
        left = (list[int](), list[int]())
        matcher = SequenceMatcher(
            None,
            [(source[at][0] if keyed else None, source[at][1]) for at in old],
            [(target[at][0] if keyed else None, target[at][1]) for at in new],
            autojunk=False,
        )
        for tag, low, high, out_low, out_high in matcher.get_opcodes():
            match tag:
                case "equal":
                    spans = [source[at][2] for at in old[low:high]]
                case "replace" | "insert" | "delete" if keyed:
                    left[0].extend(old[low:high])
                    left[1].extend(new[out_low:out_high])
                    continue
                # A run whose input words are not adjacent has no one range to stand for.
                case "replace" if old[high - 1] - old[low] == high - low - 1:
                    whole = (source[old[low]][2][0], source[old[high - 1]][2][1])
                    spans = [whole] * (out_high - out_low)
                case "replace" | "insert" | "delete":
                    continue
                case _:
                    assert_never(tag)
            for (first, end), at in zip(spans, new[out_low:out_high], strict=True):
                for index in range(*target[at][2]):
                    prior = anchors[index] or (first, end)
                    anchors[index] = (min(prior[0], first), max(prior[1], end))
    return anchors


def _traced(
    pieces: Sequence[list[str]], glossary: Sequence[tuple[list[str], list[str]]]
) -> list[tuple[str, tuple[int, int]]]:
    """Each piece's words with the pairs made, each word with the range of words it came from.

    The range counts words across all pieces. A word a pair keeps at either end of its
    left side came from its own word; a word it changes, from the whole left side, which it
    needs to be made. The words a pair with no right side removes
    join the range of each word beside them, so a pair they parted is traced to them and
    an output that keeps them still meets them; with no word beside them they stay.
    """
    out: list[tuple[str, tuple[int, int]]] = []
    first = 0
    for piece in pieces:
        words = [(word, (first + at, first + at + 1)) for at, word in enumerate(piece)]
        first += len(piece)
        for wrong, right in glossary:
            if not wrong:
                continue
            made: list[tuple[str, tuple[int, int]]] = []
            index = 0
            while index < len(words):
                end = index + len(wrong)
                if [word for word, _ in words[index:end]] != wrong:
                    made.append(words[index])
                    index += 1
                    continue
                low, high = words[index][1][0], words[end - 1][1][1]
                if right:
                    spans = [span for _, span in words[index:end]]
                    made += zip(right, _right_spans(wrong, right, spans), strict=True)
                elif not made and end == len(words):
                    made += words[index:end]
                else:
                    if made:
                        made[-1] = (made[-1][0], (made[-1][1][0], high))
                    if end < len(words):
                        words[end] = (words[end][0], (low, words[end][1][1]))
                index = end
            words = made
        out += words
    return out


def _right_spans(
    wrong: Sequence[str], right: Sequence[str], spans: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    size = min(len(wrong), len(right))
    head = next((at for at in range(size) if wrong[at] != right[at]), size)
    tail = next((at for at in range(size - head) if wrong[~at] != right[~at]), size - head)
    whole = (spans[0][0], spans[-1][1])
    return [*spans[:head], *[whole] * (len(right) - head - tail), *spans[len(spans) - tail :]]


def _tidy(words: list[str]) -> list[str]:
    for filler, allowed in _FILLERS:
        words = _drop_filler(words, list(filler), allowed)
    return _collapse_repeats(words)


def _drop_filler(
    words: list[str], filler: list[str], allowed: Callable[[str | None, str | None], bool]
) -> list[str]:
    out: list[str] = []
    index = 0
    while index < len(words):
        end = index + len(filler)
        if words[index:end] == filler and allowed(
            out[-1] if out else None, words[end] if end < len(words) else None
        ):
            index = end
        else:
            out.append(words[index])
            index += 1
    return out


def _replace(words: list[str], old: list[str], new: list[str]) -> list[str]:
    if not old:
        return words
    out: list[str] = []
    index = 0
    while index < len(words):
        if words[index : index + len(old)] == old:
            out.extend(new)
            index += len(old)
        else:
            out.append(words[index])
            index += 1
    return out


def _collapse_repeats(words: list[str]) -> list[str]:
    """Keep one copy of a run of up to `_REPEAT_WORDS` words said twice in a row."""
    out: list[str] = []
    for word in words:
        out.append(word)
        for size in range(1, _REPEAT_WORDS + 1):
            if len(out) >= 2 * size and out[-size:] == out[-2 * size : -size]:
                del out[-size:]
                break
    return out


def _is_glued_stutter(word: str, kept: str) -> bool:
    """Whether `word` is copies of a start of `kept`, glued to `kept` ("tototally").

    Only a stutter of letters: digits cut from a numeral change a value folded
    from one or more words ("twenty two" is "22"), which the number check judges.
    """
    stutter = word[: len(word) - len(kept)]
    if not stutter.isalpha() or not word.endswith(kept):
        return False
    return any(
        stutter == kept[:size] * (len(stutter) // size)
        for size in range(1, min(len(stutter), len(kept)) + 1)
        if len(stutter) % size == 0
    )


def _output_lines(text: str, labels: Sequence[str]) -> Iterator[tuple[str | None, str]]:
    """Each line of cleaned text with the label it is read under, prefix removed.

    A line with no label of its own continues the one above it, as a reader
    takes it. Cleanup's text opens with a label; a line before any has None,
    and its words are never read as moved.
    """
    by_name = {label.lower(): label for label in labels}
    current: str | None = None
    for line in text.split("\n"):
        prefix = label_prefix(line, labels)
        if prefix:
            current = by_name.get(prefix.strip(" \t*:").lower())
        yield current, line[len(prefix) :]


type _Word = tuple[str | None, str, int]
"""A folded word: the label it is read under, the word, and its turn's id or line index."""


def _joined(words: Sequence[_Word]) -> str:
    return " ".join(word for _, word, _ in words[:_SPAN_WORDS])


class _Findings:
    """Running counts, with the first `_SPANS_KEPT` spans of each kind.

    A content span that only deletes input words is always kept: a dropped
    phrase can be a negation, and a report that stops at the cap hides it.
    """

    def __init__(self) -> None:
        self.moved = 0
        self.moved_spans: list[MovedSpan] = []
        self.edited = 0
        self.content_spans: list[ContentSpan] = []

    def move(self, turn: int, origin: str, target: str, words: list[_Word]) -> None:
        self.moved += len(words)
        if len(self.moved_spans) < _SPANS_KEPT:
            self.moved_spans.append(
                MovedSpan(turn=turn, from_speaker=origin, to_speaker=target, words=_joined(words))
            )

    def edit(self, turn: int, removed: list[_Word], added: list[_Word]) -> None:
        self.edited += max(len(removed), len(added))
        if not added or len(self.content_spans) < _SPANS_KEPT:
            self.content_spans.append(
                ContentSpan(turn=turn, before=_joined(removed), after=_joined(added))
            )


@dataclass
class _Leftover:
    """What one aligned region removed and added that nothing matched.

    `turn` is where it is reported when no removed word says where; `first` is
    the index in the input words of the first removed word.
    """

    turn: int
    removed: list[_Word]
    added: list[_Word]
    first: int = 0


def _record_moves(pairs: Iterable[tuple[_Word, _Word]], findings: _Findings) -> None:
    """Record each matched (input, output) pair whose output label is another speaker's."""
    for (turn, origin, target), group in groupby(
        pairs, key=lambda pair: (pair[0][2], pair[0][0], pair[1][0])
    ):
        if origin is not None and target is not None and origin != target:
            findings.move(turn, origin, target, [word for word, _ in group])


def _unmatched_by_speaker(
    removed: Sequence[_Word], added: Sequence[_Word]
) -> list[tuple[int, int, int, int]]:
    """The regions left unmatched when a word matches only under its own speaker."""
    matcher = SequenceMatcher(
        None,
        [(label, word) for label, word, _ in removed],
        [(label, word) for label, word, _ in added],
        autojunk=False,
    )
    return [opcode[1:] for opcode in matcher.get_opcodes() if opcode[0] != "equal"]


def _has_run(words: Sequence[str], run: Sequence[str]) -> bool:
    return bool(run) and any(
        list(words[start : start + len(run)]) == list(run)
        for start in range(len(words) - len(run) + 1)
    )


def _written_backward(
    old: Sequence[_Word], new: Sequence[_Word], glossary: Sequence[tuple[list[str], list[str]]]
) -> bool:
    """Whether some pair's right side is a run of `old` and its left side a run of `new`."""
    removed = [word for _, word, _ in old]
    added = [word for _, word, _ in new]
    return any(_has_run(removed, right) and _has_run(added, wrong) for wrong, right in glossary)


def _compare_words(
    removed: list[_Word],
    added: list[_Word],
    turn: int,
    findings: _Findings,
    offset: int,
    glossary: Sequence[tuple[list[str], list[str]]],
) -> list[_Leftover]:
    """Match what speaker-aware alignment left over on the words alone.

    `turn` is the turn of the input word before `removed`, where an insertion
    with no input word of its own before it is reported; `offset` is the index
    in the input words of `removed[0]`. A region that only respaces a compound is
    not counted, unless a glossary pair reads backward across it: the pair's right
    side a run of the removed words and its left side a run of the added words.

    Returns:
        What still matched nothing.

    """
    matcher = SequenceMatcher(
        None, [word for _, word, _ in removed], [word for _, word, _ in added], autojunk=False
    )
    leftovers: list[_Leftover] = []
    for tag, low, high, out_low, out_high in matcher.get_opcodes():
        old, new = removed[low:high], added[out_low:out_high]
        if tag == "equal":
            _record_moves(zip(old, new, strict=True), findings)
        # A compound joined or split ("follow up", "follow-up") is punctuation.
        elif "".join(word for _, word, _ in old) != "".join(
            word for _, word, _ in new
        ) or _written_backward(old, new, glossary):
            where = old[0][2] if old else removed[low - 1][2] if low else turn
            leftovers.append(_Leftover(where, old, new, offset + low))
    return leftovers


type _Run = tuple[int, list[_Word], int]
"""Consecutive unmatched words, the index of the leftover they belong to, and the
index in the input words of the first (0 for added words, where it is not read)."""


def _longest_move(
    leftovers: Sequence[_Leftover],
    removed: Sequence[_Run],
    added: Sequence[_Run],
    origin: Mapping[int, int],
    turn_words: Mapping[int, int],
) -> tuple[int, int, Match] | None:
    """The longest removed run found again under other speakers only.

    The run is within reach of where it was said, unless it is every word of one
    input turn. `origin` maps each id to the diarized turn it was cut from, and
    `turn_words` each diarized turn to its number of words.
    """
    best: tuple[int, int, Match] | None = None
    for low, (_, old, _) in enumerate(removed):
        if len(old) < _MOVE_WORDS:
            continue
        for out_low, (owner, new, _) in enumerate(added):
            where = origin[leftovers[owner].turn]
            if len(new) < _MOVE_WORDS:
                continue
            match = SequenceMatcher(
                None, [word for _, word, _ in old], [word for _, word, _ in new], autojunk=False
            ).find_longest_match()
            if match.size < max(_MOVE_WORDS, best[2].size + 1 if best else 0):
                continue
            said = old[match.a : match.a + match.size]
            shown = new[match.b : match.b + match.size]
            home = origin[said[0][2]]
            whole = match.size == turn_words[home] and all(origin[w[2]] == home for w in said)
            if (whole or abs(home - where) <= _MOVE_REACH) and all(
                target is not None and target != origin
                for (origin, _, _), (target, _, _) in zip(said, shown, strict=True)
            ):
                best = (low, out_low, match)
    return best


def _is_restart(
    before: Sequence[_Word], first: int, words: Sequence[_Word], origin: Mapping[int, int]
) -> bool:
    """Whether the deleted run `words`, at index `first` in `before`, is a restart.

    A restart is at most `_REPEAT_WORDS` words of one turn whose last word is
    the input word right before the run, or whose first word is the one right
    after it, that word being in the same turn. That word needs no check that
    the output kept it: an unmatched run is bounded by matched words.
    """
    if not 0 < len(words) <= _REPEAT_WORDS:
        return False
    turn = origin[words[0][2]]
    if any(origin[turn_id] != turn for _, _, turn_id in words):
        return False
    for index, word in ((first - 1, words[-1]), (first + len(words), words[0])):
        if 0 <= index < len(before):
            _, said, turn_id = before[index]
            if said == word[1] and origin[turn_id] == turn:
                return True
    return False


def _settle(
    leftovers: list[_Leftover],
    findings: _Findings,
    origin: Mapping[int, int],
    before: Sequence[_Word],
) -> None:
    """Find moves cleanup reordered past kept speech; count the rest as content edits.

    A run only deleted is judged a restart once the moves are settled, so a run
    long enough to be a move is offered to the move search first.
    """
    removed: list[_Run] = [
        (index, item.removed, item.first) for index, item in enumerate(leftovers)
    ]
    added: list[_Run] = [(index, item.added, 0) for index, item in enumerate(leftovers)]
    turn_words = Counter(origin[turn_id] for _, _, turn_id in before)
    while (found := _longest_move(leftovers, removed, added, origin, turn_words)) is not None:
        low, out_low, match = found
        (owner, old, first), (out_owner, new, _) = removed[low], added[out_low]
        end, out_end = match.a + match.size, match.b + match.size
        _record_moves(zip(old[match.a : end], new[match.b : out_end], strict=True), findings)
        removed[low : low + 1] = [(owner, old[: match.a], first), (owner, old[end:], first + end)]
        added[out_low : out_low + 1] = [
            (out_owner, new[: match.b], 0),
            (out_owner, new[out_end:], 0),
        ]
    old_left: defaultdict[int, list[_Word]] = defaultdict(list)
    new_left: defaultdict[int, list[_Word]] = defaultdict(list)
    for index, words, _ in added:
        new_left[index].extend(words)
    for index, words, first in removed:
        if new_left[index] or not _is_restart(before, first, words, origin):
            old_left[index].extend(words)
    for index, item in enumerate(leftovers):
        old, new = old_left[index], new_left[index]
        if old or new:
            findings.edit(old[0][2] if old else item.turn, old, new)


def check_fidelity(
    request: CleanupRequest, text: str, *, max_words: int = DEFAULT_CHUNK_WORDS
) -> Fidelity:
    """Align cleaned text to the request's turns; find moved and edited words.

    Allowed edits are taken out of both sides before aligning: the fillers the
    prompt lists, except a hedge or a "like" that carries meaning, stutter
    fragments, a run repeated in a row, case and punctuation, value rewrites
    the number check accepts, glossary substitutions (a pair written backward, the
    right side of the input read as its left side, is not one), and a restart: up to
    `_REPEAT_WORDS` words of one turn deleted right beside the same word said
    again in that turn, judged once moves are settled. Words are matched
    with their speaker first, so a word repeated across a turn boundary pairs
    with the copy under its own speaker. Then a stutter of letters glued to the
    word cleanup kept ("tototally") is taken out too, but only in a region left
    unmatched with as many words on each side, where the glued word and the
    kept word stand at the same place, and the words of that region are matched
    with their speaker again. Only what is left is matched on words alone, where a match
    under another label is a move, first inside each region and then, for
    longer runs, across nearby regions.

    Args:
        request: The turns cleanup was given, with its relabel key and glossary.
        text: The cleaned text, without the provenance header.
        max_words: The word ceiling cleanup chunked the turns under, so that
            each span names the id its turn, or the piece of a split turn,
            was sent under.

    Returns:
        Counts and spans of moved and content-edited words; spans are capped,
        except a content span that only deletes words.

    """
    glossary = [
        (
            [word for word, _ in folded_words(spoken_values(wrong))],
            [word for word, _ in folded_words(spoken_values(right))],
        )
        for wrong, right in request.glossary.items()
    ]
    # Each piece cleanup sent, in order, with the diarized turn it was cut from.
    sent = [
        (index, piece)
        for index, whole in enumerate(request.turns)
        for chunk in chunk_turns([whole], max_words=max_words)
        for piece in chunk
    ]
    origin = {turn_id: index for turn_id, (index, _) in enumerate(sent, start=1)}
    before: list[_Word] = [
        (request.speaker_key.get(turn.speaker, turn.speaker), word, turn_id)
        for turn_id, (_, turn) in enumerate(sent, start=1)
        for word in _fold(turn.text, glossary)
    ]
    # A pair folds an output word only where the input words it replaced can hold its
    # left side, as said or once other pairs are made, since the output may make each
    # pair or not: an output that writes the left side over input words that read the
    # right side is a pair written backward, an edit to count, even where another place
    # in the request can hold that left side.
    lines = list(_output_lines(text, final_speakers(request)))
    made = _fold_where_held(
        [(label, _spoken_words(line)) for label, line in lines],
        [
            (request.speaker_key.get(turn.speaker, turn.speaker), _spoken_words(turn.text))
            for _, turn in sent
        ],
        glossary,
    )
    after: list[_Word] = [
        (label, word, index)
        for index, ((label, _), words) in enumerate(zip(lines, made, strict=True))
        for word in _tidy(words)
    ]
    findings = _Findings()
    leftovers: list[_Leftover] = []
    for low, high, out_low, out_high in _unmatched_by_speaker(before, after):
        regions = [(low, high, out_low, out_high)]
        if high - low == out_high - out_low:
            # A stutter glued to the word cleanup kept is a stutter removed.
            for offset in range(high - low):
                label, word, turn_id = before[low + offset]
                kept = after[out_low + offset][1]
                if _is_glued_stutter(word, kept):
                    before[low + offset] = (label, kept, turn_id)
            # Matched again inside this region only, the kept word pairs with its
            # own speaker's copy first and no pair the first match made is undone.
            regions = [
                (low + start, low + end, out_low + out_start, out_low + out_end)
                for start, end, out_start, out_end in _unmatched_by_speaker(
                    before[low:high], after[out_low:out_high]
                )
            ]
        for start, end, out_start, out_end in regions:
            turn = before[max(start - 1, 0)][2] if before else 1
            leftovers += _compare_words(
                before[start:end], after[out_start:out_end], turn, findings, start, glossary
            )
    _settle(leftovers, findings, origin, before)
    return Fidelity(
        words_checked=len(before),
        moved_words=findings.moved,
        moved_spans=findings.moved_spans,
        content_edit_words=findings.edited,
        content_edits_per_1000=round(1000 * findings.edited / len(before), 1) if before else 0.0,
        content_spans=findings.content_spans,
    )
