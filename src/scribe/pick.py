"""Pick, where two transcripts of one recording disagree, which reading was said.

A spot is where the transcript's words and a reference's differ in what was
said. The two are aligned token by token as the vote aligns them, save that
tokens of the same text pair however far apart the band allows; a spot starts
as a maximal run of unmatched steps holding tokens of both sides, such runs
MERGE_GAP matched steps apart or fewer joined: words only one side heard are
the fill's to handle, so a run of them is never joined into a spot. It then
widens until it holds whole words on both sides. A spot whose readings match
once numbers, contractions, fillers, stutters, spacing and accents are
set aside, or where one side holds only fillers, is not a disagreement worth
asking about.

A model is shown the transcript around each spot, both readings marked in
place, and picks one of the two or neither; it is never asked for words of its
own. A reply is used whole or not at all: one that breaks its format keeps the
transcript's words at every spot its chunk asked about.
"""

from __future__ import annotations

import bisect
import json
import math
import random
import re
import unicodedata
from dataclasses import dataclass
from itertools import pairwise, product
from typing import TYPE_CHECKING, Literal, Protocol

import anyio
import structlog
from pydantic import BaseModel, ConfigDict, NonNegativeInt

from scribe.errors import AppError, InputValidationError
from scribe.schema import Word
from scribe.speakers import DEFAULT_CONCURRENCY, SpeakerBackend, ask_all, cut_points, render
from scribe.spoken_numbers import ORDINAL_DIGITS, ORDINAL_WORDS, WORD_ORDINAL, digitize
from scribe.vote import (
    BAND_S,
    FILLERS,
    align_words,
    first_decrease,
    nearest,
    norm_tokens,
    recorded_diarized,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence

    from structlog.stdlib import BoundLogger

    from scribe.claude_cli import Completion
    from scribe.schema import Transcript

# Recorded beside every pick: the pass is nondeterministic, so a result is only
# comparable to one made with the same prompt.
PICK_PROMPT_VERSION = "pick-1"
DEFAULT_PICK_MODEL = "opus"
TARGET_WORDS = 1500
MAX_WORDS = 2000
CONTEXT_WORDS = 200

# Differences one matched word apart ("we saw the cat" against "he saw a cat")
# are one reading, not two.
MERGE_GAP = 1
# Matched tokens on each side of a spot that its readings are compared with, so
# a repeat or a number across the spot's edge collapses as it does inside.
CONTEXT_TOKENS = 2
# A reference reading this many spoken words shorter than the transcript's is
# not applied when picked: a wrong removal loses speech the fill never puts back.
GUARDED_DROP = 5
# A reference reading this many words longer than the transcript's, counted as
# said so a number in words counts each word and fillers and repeats add none,
# is applied wherever the model answered, whatever it answered: keeping the
# transcript's loses speech the fill never puts back. It must also hold more
# spoken words, since one word can count as two ("won't", "ice-cream").
RESTORED_ADD = 10
# Words, as compared, a stretch only the reference heard needs to be listed.
UNHEARD_WORDS = 3  # DIVERGE: shorter ones are mostly fragments that would swell the list

# fmt: off
_CONTRACTIONS = {
    "gonna": "going to", "wanna": "want to", "gotta": "got to", "hafta": "have to",
    "kinda": "kind of", "sorta": "sort of", "lemme": "let me", "gimme": "give me",
    "dunno": "do not know", "cuz": "because", "coz": "because",
    "y'all": "you all", "it's": "it is", "that's": "that is",
    "there's": "there is", "here's": "here is", "what's": "what is", "who's": "who is",
    "where's": "where is", "how's": "how is", "he's": "he is", "she's": "she is",
    "let's": "let us", "i'm": "i am", "we're": "we are", "they're": "they are",
    "you're": "you are", "i've": "i have", "we've": "we have", "you've": "you have",
    "they've": "they have", "i'll": "i will", "we'll": "we will", "you'll": "you will",
    "they'll": "they will", "it'll": "it will", "that'll": "that will", "he'll": "he will",
    "she'll": "she will", "i'd": "i would", "we'd": "we would", "you'd": "you would",
    "they'd": "they would", "he'd": "he would", "she'd": "she would", "it'd": "it would",
    "that'd": "that would", "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "can not", "cannot": "can not", "won't": "will not", "wouldn't": "would not",
    "shouldn't": "should not", "couldn't": "could not", "isn't": "is not", "aren't": "are not",
    "wasn't": "was not", "weren't": "were not", "haven't": "have not", "hasn't": "has not",
    "hadn't": "had not", "ain't": "is not", "there're": "there are", "what're": "what are",
    "should've": "should have", "could've": "could have", "would've": "would have",
    "might've": "might have", "must've": "must have", "mustn't": "must not",
    "who'll": "who will", "there'll": "there will", "needn't": "need not",
    "shan't": "shall not", "mightn't": "might not", "what'll": "what will",
    "this'll": "this will",
    "gotcha": "got you", "alright": "all right", "ok": "okay", "yeah": "yes",
    "yep": "yes", "yup": "yes", "yea": "yes", "yah": "yes", "nope": "no", "nah": "no",
}
# Written with an apostrophe these are contractions; without one they are words ("root
# cause", "ask Em", "section K"). `norm_tokens` strips the apostrophe, so `_unclipped` expands
# them first for the comparison.
_CLIPPED = {"cause": "because", "cos": "because", "em": "them", "til": "until"}
# The restore counts words as said, so a bare form still counts as its expansion: "ya know" is a
# filler pair and "cause because" a repeat.
_COUNTED = {**_CLIPPED, "ya": "you", "k": "okay", "till": "until"}
# Any run of single quotes is the apostrophe: an opening quote can stand before it, and
# autocorrect writes it as a left quote. As many after the word close a quotation around it
# ("'Em'"), and a quote then a letter after it are in the word ("'em's"). The case fold is ASCII
# only: a Unicode one matches a dotless i or a long s, which no key holds.
_CLIPPED_AT = re.compile(
    r"(?<![\w'\u2018\u2019])(['\u2018\u2019]+)(?ai:(cause|cos|em|til))"
    r"(?=(['\u2018\u2019]*))(?!['\u2018\u2019]*\w)"
)
# fmt: on
_FILLERS = FILLERS | {"uhm", "umm", "uhh", "mhm", "mmhmm", "er", "erm", "ah", "oh", "like"}
_FILLER_PAIRS = frozenset({("you", "know"), ("i", "mean"), ("mm", "hmm"), ("uh", "huh")})
# A one-letter token ("a" before "about") is a word too often to be a false start.
_FALSE_START_LETTERS = 2
# A run of up to this many tokens said twice running is a stutter wherever it is.
_STUTTER_TOKENS = 2
# A word written apart in this many tokens ("every day") said running with the word is a repeat.
_SPLIT_TOKENS = 2
# The number reader's Unicode and no-break hyphens split words as "-" does.
_HYPHENS = str.maketrans("\u2010\u2011", "--")
_OH = re.compile(r"(?<![a-z])oh(?![a-z])")
# The unit separator, which no word holds and `WORD_ORDINAL` reads as a space.
_WORD_APART = "\x1f"
# An "&" inside a word ("AT&T"), not one that stands alone or ends a word.
_AMPERSAND = re.compile(r"(?<=\w)&(?=\w)")
# A title or "versus" written short, with or without its point. All in capitals the letters are
# other words ("VS Code"), and "dr" reads only as "doctor".
_SHORT_FORM = re.compile(r"\b(?:[Mm]r|[Dd]r|[Vv]s)\b")
_LONG_FORMS = {"mr": "mister", "dr": "doctor", "vs": "versus"}
_WRITTEN = re.compile(r"\w+")


@dataclass(frozen=True)
class Spot:
    """A disagreement: the transcript's words and the reference's there, by index."""

    transcript: range
    reference: range


def _filler_free(tokens: Sequence[str]) -> list[int]:
    """Return the indices of the tokens that are no filler and in no filler pair."""
    kept: list[int] = []
    index = 0
    while index < len(tokens):
        if tuple(tokens[index : index + 2]) in _FILLER_PAIRS:
            index += 2
            continue
        if tokens[index] not in _FILLERS:
            kept.append(index)
        index += 1
    return kept


def _stutter(
    kept: Sequence[str],
    foldable: Sequence[bool],
    runs: Collection[tuple[str, ...]] = (),
    whole: Sequence[bool] | None = None,
) -> tuple[int, int] | None:
    """Find the shortest run said twice running, else a false start the next word begins.

    Returns (start, length). A run longer than a pair is one of `runs`. A false start folds only
    where both tokens are `foldable`, and only once no repeat is left: "can" in "we can we can
    cancel" is the pair's. Given `whole`, a false start is also a token it marks whole: "not" of
    "don't" is no false start of "note".
    """
    longer = (len(run) for run in runs if len(run) > _STUTTER_TOKENS)
    for length in sorted({*range(1, _STUTTER_TOKENS + 1), *longer}):
        run = next(
            (
                index
                for index in range(len(kept) - 2 * length + 1)
                if kept[index : index + length] == kept[index + length : index + 2 * length]
                and (length <= _STUTTER_TOKENS or tuple(kept[index : index + length]) in runs)
            ),
            None,
        )
        if run is not None:
            return run, length
    start = next(
        (
            index
            for index in range(len(kept) - 1)
            if foldable[index]
            and foldable[index + 1]
            and (whole is None or whole[index])
            and len(kept[index]) >= _FALSE_START_LETTERS
            and kept[index + 1].startswith(kept[index])
        ),
        None,
    )
    return None if start is None else (start, 1)


def _compound_repeat(kept: Sequence[str]) -> tuple[int, int] | None:
    """Find a word said running with its split form: "everyday every day", "every day everyday".

    Returns (start, length) of the split run, the copy to drop. A run holding "a", "an" or "the"
    is no split of the word ("therapist", "the rapist"), as `_respaced` reads it.
    """
    size = _SPLIT_TOKENS
    for index in range(len(kept) - size):
        for word, run in ((index, index + 1), (index + size, index)):
            split = kept[run : run + size]
            if kept[word] == "".join(split) and not _ARTICLES.intersection(split):
                return run, size
    return None


def _marks_kept(prefixed: Sequence[bool], kept: Sequence[int]) -> list[bool]:
    """Return the `prefixed` marks of the `kept` indices, sorted, once the others go.

    A mark holds only where every token dropped before the next kept one was marked too, so that
    token is still of its written word: "not" of "not-uh notice" begins no word once "uh" goes.
    """
    return [all(prefixed[index:stop]) for index, stop in pairwise([*kept, len(prefixed)])]


def _without_stutters(
    tokens: Sequence[str],
    own: range | None = None,
    runs: Collection[tuple[str, ...]] = (),
    whole: Sequence[bool] | None = None,
    written: Collection[tuple[str, ...]] = (),
    prefixed: Sequence[bool] = (),
) -> list[str]:
    """Drop a word said twice running, a false start the next word begins, and a repeated run.

    A word said running with its split form ("everyday every day") is said twice: the split
    copy goes.

    Given `own`, a false start and the word it begins must both be among those
    tokens: "not" and "no" before a matched "note" would otherwise both drop,
    and two different readings compare the same. Given `whole`, a run of `written` is held as a
    contraction's parts once the repeats in it fold: "do not not know" reads as "dunno". A run
    holding a token `prefixed` marks is not.
    """
    kept = list(tokens)
    mine = [own is None or index in own for index in range(len(kept))]
    whole = None if whole is None else list(whole)
    prefixed = list(prefixed) or [False] * len(kept)
    while (
        found := _compound_repeat(kept)
        or _stutter(kept, mine, runs, whole and _as_contracted(kept, whole, written, prefixed))
    ) is not None:
        start, length = found
        # Of a repeat the second copy goes: a false start before it began the first.
        if kept[start : start + length] == kept[start + length : start + 2 * length]:
            start += length
        del kept[start : start + length], mine[start : start + length]
        prefixed = _marks_kept(prefixed, [*range(start), *range(start + length, len(prefixed))])
        if whole is not None:
            del whole[start : start + length]
    return kept


def _folded(token: str) -> str:
    # Only the accents go: dropping every non-ASCII letter would make any two
    # Cyrillic or Greek readings equal.
    decomposed = unicodedata.normalize("NFKD", token.replace("'", ""))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _unclipped(text: str) -> str:
    return _CLIPPED_AT.sub(
        lambda found: (
            found[0] if len(found[3]) >= len(found[1]) else f" {_CLIPPED[found[2].lower()]} "
        ),
        text,
    )


def _unclipped_words(words: Sequence[Word], percent: Collection[int]) -> list[Word]:
    # Parakeet writes some punctuation as a word: a quote alone can be the apostrophe of the
    # word after it, or close a quotation around the word before it.
    quotes = ["", *("" if word.text.strip("'\u2018\u2019") else word.text for word in words), ""]
    return [
        word.model_copy(
            update={
                "text": "percent"
                if index in percent
                else _unclipped(quotes[index] + word.text + quotes[index + 2])
            }
        )
        for index, word in enumerate(words)
    ]


def _percents_apart(words: Sequence[Word]) -> set[int]:
    """Return the words that are a "%" written apart ("%", "%."): they give no token."""
    return {
        index for index, word in enumerate(words) if "%" in word.text and not norm_tokens(word.text)
    }


def _read_marked(text: str) -> tuple[list[str], list[bool]]:
    """Return `_read`'s tokens, and for each whether a part before a "-" of its word gave it.

    "not" of "not-notice" is marked; "notice" is not, nor is "not" of "not-", which no later
    part follows. `norm_tokens` splits words only at whitespace and dashes, so reading word by
    word gives the tokens it gives the whole text.
    """
    tokens: list[str] = []
    marked: list[bool] = []
    for word in digitize(_unclipped(text).replace("%", " percent")).split():
        found = norm_tokens(word)
        counts = [len(norm_tokens(part)) for part in word.split("-")]
        # Where the parts read apart give another count than the word, no mark is placed.
        last = max((index for index, count in enumerate(counts) if count), default=0)
        before = sum(counts[:last]) if sum(counts) == len(found) else 0
        tokens += found
        marked += [index < before for index in range(len(found))]
    return tokens, marked


def _read(text: str) -> list[str]:
    """Split text into the tokens the comparison sees, before fillers go: "%" reads as "percent"."""
    return _read_marked(text)[0]


def _parts(token: str) -> list[str]:
    return _CONTRACTIONS.get(token, ORDINAL_WORDS.get(token, token)).split()


def _in_digits(said: Sequence[str]) -> list[str]:
    """Write each ordinal in words through "ninety-ninth" in digits: "twenty", "first" as "21st"."""
    # Each word led by the separator splits back out as one, and an empty reading stays empty.
    joined = WORD_ORDINAL.sub(
        lambda found: ORDINAL_DIGITS[(found[3] or f"{found[1]} {found[2]}").lower()],
        "".join(_WORD_APART + text for text in said),
    )
    return joined.split(_WORD_APART)[1:]


def _spoken_whole(text: str) -> tuple[list[str], list[bool], list[bool]]:
    """Return `_spoken`'s tokens, and two flags for each.

    The first is whether its written word gave no other token, the second whether a part before
    a "-" of its written word gave it, as `_read_marked` marks.
    """
    tokens: list[str] = []
    whole: list[bool] = []
    prefixed: list[bool] = []
    for token, marked in zip(*_read_marked(text), strict=True):
        parts = _parts(token)
        tokens += parts
        whole += [len(parts) == 1] * len(parts)
        prefixed += [marked] * len(parts)
    free = _filler_free(tokens)
    return (
        [tokens[index] for index in free],
        [whole[index] for index in free],
        _marks_kept(prefixed, free),
    )


def _spoken(text: str) -> list[str]:
    return _spoken_whole(text)[0]


def _zeros(text: str) -> str:
    """Write "0" for each "oh" of lower-case `text` the number reader reads into a number.

    Each is marked in turn, upper case, and is a zero where the reader takes the mark: "six oh
    five" is a time, "six. Oh, five" no number. Any other "oh" stays; the length is kept.
    """
    spelled = text
    for oh in _OH.finditer(text):
        start, end = oh.span()
        if "OH" not in digitize(f"{text[:start]}OH{text[end:]}"):
            spelled = f"{spelled[:start]}0 {spelled[end:]}"
    return spelled


def _settled(said: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """Drop repeats, then fillers, until neither is left: either can part or hide the other.

    Of a word or a pair said twice, the copy left is the reading's only where both copies were.
    """
    while True:
        tokens = [token for token, _ in said]
        found = _stutter(tokens, [False] * len(tokens))
        if found is not None:
            start, length = found
            gone, left = said[start : start + length], said[start + length : start + 2 * length]
            kept = [(token, own and was) for (token, own), (_, was) in zip(left, gone, strict=True)]
            said = [*said[:start], *kept, *said[start + 2 * length :]]
            continue
        free = _filler_free(tokens)
        if len(free) == len(said):
            return said
        said = [said[index] for index in free]


def _as_said(before: str, reading: str, after: str) -> int:
    """Count `reading`'s tokens as said, read between `before` and `after`.

    A number word counts one each and no false start folds. A filler, a filler pair, a word said
    twice running and a repeated pair count none, across the reading's edges as well.
    """
    pieces = [
        piece.lower().translate(_HYPHENS).replace("%", " percent")
        for piece in (before, reading, after)
    ]
    spelled = _zeros(" ".join(pieces))
    start = len(pieces[0]) + 1
    stop = start + len(pieces[1])
    cut = ((spelled[:start], False), (spelled[start:stop], True), (spelled[stop:], False))
    said = [(token, own) for text, own in cut for token in norm_tokens(text)]
    # Fillers and repeats go before contractions expand as well as after: "dunno
    # dunno" is three words twice, and "you um know" a filler pair once "um" goes.
    expanded = [
        (part, own) for token, own in _settled(said) for part in _parts(_COUNTED.get(token, token))
    ]
    return sum(own for _, own in _settled(expanded))


def normalized(text: str) -> list[str]:
    """Return the tokens two readings are compared by: what was said, not how it was written."""
    return [_folded(token) for token in _without_stutters(_spoken(text))]


def _contracted(said: Sequence[str]) -> set[tuple[str, ...]]:
    """Return the runs of words the contractions in `said` read as: "do not" of "don't"."""
    return {tuple(parts) for token in _read(" ".join(said)) if len(parts := _parts(token)) > 1}


def _as_contracted(
    tokens: Sequence[str],
    whole: Sequence[bool],
    written: Collection[tuple[str, ...]],
    prefixed: Sequence[bool],
) -> list[bool]:
    """Return `whole` with every run of `written` in `tokens` marked as a contraction's parts.

    A `prefixed` token of a run is no part: "not" of "do not-notice" was written as the start
    of a longer word, so it can be a false start of "notice". The run's other tokens are parts:
    "of" of "kind-of".
    """
    flags = list(whole)
    for start in range(len(tokens)):
        for parts in written:
            stop = start + len(parts)
            if tuple(tokens[start:stop]) == parts:
                flags[start:stop] = [
                    flag and mark
                    for flag, mark in zip(flags[start:stop], prefixed[start:stop], strict=True)
                ]
    return flags


def _held_apart(
    tokens: Sequence[str], prefixed: Sequence[bool], written: Collection[tuple[str, ...]]
) -> list[str]:
    """Write "-" before each `prefixed` false start inside a run of `written` in `tokens`.

    As said, "do not-notice" reads as "do not notice", the parts of "don't notice"; but its "not"
    is the false start `_without_stutters` drops, so the two readings must not compare the same.
    """
    apart = list(tokens)
    for start in range(len(tokens)):
        for parts in written:
            if tuple(tokens[start : start + len(parts)]) != parts:
                continue
            for index in range(start, min(start + len(parts), len(tokens) - 1)):
                token = tokens[index]
                if (
                    prefixed[index]
                    and len(token) >= _FALSE_START_LETTERS
                    and tokens[index + 1].startswith(token)
                ):
                    apart[index] = "-" + token
    return apart


def _in_context(
    said: Sequence[str],
    before: Sequence[str],
    after: Sequence[str],
    written: Collection[tuple[str, ...]],
    *,
    fold: bool = True,
) -> list[str]:
    """Normalize a reading with the matched tokens around it, so a number can span its edge.

    A run of `written` ("do not") is held as the parts of its contraction, which are no false
    start. With `fold` off, a repeat stays: two readings written apart are compared as said, save
    a false start `_held_apart` writes apart.
    """
    tokens, whole, prefixed = _spoken_whole(" ".join([*before, *said, *after]))
    # Tokens cannot be traced through `digitize`, so the neighbors' are counted
    # apart: off only where a number or a filler pair sits at an edge.
    own = range(len(_spoken(" ".join(before))), len(tokens) - len(_spoken(" ".join(after))))
    # A repeat is found only once contractions expand and accents fold ("dunno"
    # against "don't know", "José" against "Jose"). It is longer than a pair only
    # where one or two words read as it ("dunno", "go 5%"): no clause is a stutter.
    pieces = [*before, *said, *after]
    runs = {
        tuple(_folded(token) for token in _spoken(" ".join(pieces[index : index + size])))
        for size in (1, 2)
        for index in range(len(pieces))
    }
    folded = [_folded(token) for token in tokens]
    if not fold:
        return _held_apart(folded, prefixed, written)
    return _without_stutters(folded, own, runs, whole, written, prefixed)


def _fillers_only(said: Sequence[str]) -> bool:
    text = " ".join(said)
    # A reading left with nothing once "like" goes can still be the verb: "I
    # like cats" against "I hate cats".
    return not normalized(text) and "like" not in norm_tokens(text)


def _same(first: Sequence[str], second: Sequence[str]) -> bool:
    # Equal lists are the same words said only because every repeat folded before any
    # false start, and a folded repeat kept its first copy: a false start before a
    # repeat began that copy ("we can cancel now now", "we can we can cancel now").
    return list(first) == list(second) or _respaced(first, second)


def alike(
    first: Sequence[str], second: Sequence[str], before: Sequence[str], after: Sequence[str]
) -> bool:
    """Whether two readings between the same matched tokens say the same, as spots compare them."""
    compared: set[tuple[tuple[str, ...], ...]] = set()
    for form in _written_forms(first, second, before, after):
        # A form no rule rewrote equals one already compared, and `_alike` answers it the same.
        texts = tuple(tuple(side) for side in form)
        if texts in compared:
            continue
        compared.add(texts)
        if _alike(*form):
            return True
    return False


def _written_forms(
    first: Sequence[str], second: Sequence[str], before: Sequence[str], after: Sequence[str]
) -> Iterator[tuple[Sequence[str], Sequence[str], Sequence[str], Sequence[str]]]:
    """Yield the four sides in each form `alike` compares, each built only when reached."""
    sides = (first, second, before, after)
    yield sides
    # A count stays a word before an ordinal in words ("two twelfth") and is read as a number before
    # one in digits ("2 12th"), so readings are also compared with every ordinal in digits, as one
    # token the number reader joins to no time or year ("two twenty first" reads as "2:20 first").
    yield _in_digits(first), _in_digits(second), _in_digits(before), _in_digits(after)
    # One engine writes "AT&T" where the other writes "AT and T", and the "&" gives no token, so
    # readings are also compared with each "&" inside a word as " and ". Only as a further
    # comparison: rewritten in all of them, "AT&T" against "AT T" would be a spot.
    one, other, left, right = ([_AMPERSAND.sub(" and ", text) for text in side] for side in sides)
    yield one, other, left, right
    one, other, left, right = (
        [_SHORT_FORM.sub(_long_form, text) for text in side] for side in sides
    )
    yield one, other, left, right
    # As matched, a "Dr." beside the readings still folds a "DR" they start or end with.
    yield one, other, before, after


def _long_form(short: re.Match[str]) -> str:
    return _LONG_FORMS[short[0].lower()]


def _alike(
    first: Sequence[str], second: Sequence[str], before: Sequence[str], after: Sequence[str]
) -> bool:
    # Words written out are a contraction's parts only where a contraction of either reading
    # reads as them: "do not note" keeps "not" against "don't note" and folds it against "do
    # note", and "to" of "have to-today" folds beside "did not" against "didn't".
    written = _contracted([*first, *second])
    if _spelled(first, second) or _spelled(second, first):
        return True
    return _same(
        _in_context(first, before, after, written), _in_context(second, before, after, written)
    ) or _respaced(
        # A repeat folds on one side only where the other side's copy is split ("the Nixflake,
        # the Nixflake" against "the Nix flake, the Nix flake"): as said, they differ in spacing.
        _in_context(first, before, after, written, fold=False),
        _in_context(second, before, after, written, fold=False),
    )


_ARTICLES = frozenset({"a", "an", "the"})


def _spelled(whole: Sequence[str], letters: Sequence[str]) -> bool:
    """Whether `whole` is one token that the two or more one-letter tokens of `letters` join to.

    An acronym said letter by letter ("LLM", "L L M"; "API", "A P I"). It is checked before any
    repeat folds or article splits, so a doubled letter is no stutter and "a" before two or more
    letters is no article. Only letters count: "3 3 5" against "335" is no spelling. Written in
    lower case, "a" before one letter is the article ("a D" can be a grade, not "ad"); a capital
    "A" there is a letter ("A I", "AI").
    """
    word, parts = _read(" ".join(whole)), _read(" ".join(letters))
    return (
        len(word) == 1
        and (parts[:-1] != ["a"] or letters[0] != "a")
        and len(parts) > 1
        and all(len(part) == 1 and part.isalpha() for part in parts)
        and "".join(parts) == word[0]
    )


def _respaced(first: Sequence[str], second: Sequence[str]) -> bool:
    """Whether two readings differ only in words written apart ("everyday", "every day").

    Each place they differ is one token on one side against tokens that join to it on the
    other, matched words between places allowed: MERGE_GAP joins two places one matched
    word apart into one spot. The same letters split at another boundary ("an ice",
    "a nice") can be other words, and so can a word split off as an article ("therapist",
    "the rapist"): a split side holding "a", "an" or "the" is no respacing.
    """
    one, other = list(first), list(second)
    i = j = 0
    while i < len(one) and j < len(other):
        if one[i] == other[j]:
            i, j = i + 1, j + 1
            continue
        # One token against the tokens that join to it, whichever side is split.
        places = [(one[i : i + n], other[j : j + 1]) for n in range(2, len(one) - i + 1)] + [
            (one[i : i + 1], other[j : j + n]) for n in range(2, len(other) - j + 1)
        ]
        place = next((p for p in places if "".join(p[0]) == "".join(p[1])), None)
        if place is None or _ARTICLES.intersection(max(place, key=len)):
            return False
        i, j = i + len(place[0]), j + len(place[1])
    return i == len(one) and j == len(other)


@dataclass(frozen=True)
class _Alignment:
    """The token alignment, one entry per step in each list."""

    # The transcript token a matched step consumes; None on any other step.
    matched: list[str | None]
    # The token each step consumes of each side; None where it consumes none of that side.
    transcript_tokens: list[str | None]
    reference_tokens: list[str | None]
    transcript: list[int | None]
    reference: list[int | None]
    # Each word's steps, [first, last + 1), on each side.
    transcript_extents: dict[int, tuple[int, int]]
    reference_extents: dict[int, tuple[int, int]]

    @classmethod
    def of(cls, transcript: Sequence[Word], reference: Sequence[Word]) -> _Alignment:
        # Paired only within TOLERANCE_S, words a reference heard a second late
        # would go unmatched, and picking its reading would retime words both heard.
        steps = align_words(transcript, reference, far_matches=True)
        # align_words consumes each token of either side once, in order.
        said_tokens = iter([token for word in transcript for token in norm_tokens(word.text)])
        heard_tokens = iter([token for word in reference for token in norm_tokens(word.text)])
        matched: list[str | None] = []
        mine: list[str | None] = []
        theirs: list[str | None] = []
        for kind, said, heard in steps:
            mine.append(None if said is None else next(said_tokens))
            theirs.append(None if heard is None else next(heard_tokens))
            matched.append(mine[-1] if kind == "match" else None)
        return cls.over(
            matched,
            mine,
            theirs,
            [word for _, word, _ in steps],
            [word for _, _, word in steps],
        )

    @classmethod
    def over(
        cls,
        matched: list[str | None],
        transcript_tokens: list[str | None],
        reference_tokens: list[str | None],
        transcript: list[int | None],
        reference: list[int | None],
    ) -> _Alignment:
        said, heard = _extents(transcript), _extents(reference)
        return cls(matched, transcript_tokens, reference_tokens, transcript, reference, said, heard)

    def held(self, side: Sequence[int | None]) -> set[int]:
        """Return the words of `side`, one of this alignment's lists, that a matched step takes."""
        return {
            word
            for token, word in zip(self.matched, side, strict=True)
            if token is not None and word is not None
        }

    def runs(self) -> list[tuple[int, int]]:
        """Return each maximal run of unmatched steps."""
        runs: list[tuple[int, int]] = []
        for index, token in enumerate(self.matched):
            if token is not None:
                continue
            if runs and runs[-1][1] == index:
                runs[-1] = (runs[-1][0], index + 1)
            else:
                runs.append((index, index + 1))
        return runs

    def _both(self, start: int, stop: int) -> bool:
        """Whether steps [start, stop) consume words of both sides."""
        return any(word is not None for word in self.transcript[start:stop]) and any(
            word is not None for word in self.reference[start:stop]
        )

    def _whole(self, start: int, stop: int) -> tuple[int, int]:
        """Widen steps [start, stop) until every word they touch on either side is inside."""
        sides = (
            (self.transcript, self.transcript_extents),
            (self.reference, self.reference_extents),
        )
        while True:
            low, high = start, stop
            for side, extent in sides:
                for word in side[start:stop]:
                    if word is not None:
                        low, high = min(low, extent[word][0]), max(high, extent[word][1])
            if (low, high) == (start, stop):
                return start, stop
            start, stop = low, high

    def throughout(self, words: set[int], extents: dict[int, tuple[int, int]]) -> set[int]:
        """Return the words of `words` whose steps, first to last by `extents`, all match.

        So must the rest of each word they touch: "AT&T" is not the "AT and T" of "AT and T-Mobile".
        """
        return {
            word for word in words if None not in self.matched[slice(*self._whole(*extents[word]))]
        }

    def joined(self, said: Sequence[Word], heard: Sequence[Word]) -> _Alignment:
        """Give a name written apart on both sides, and matched with itself, its own tokens.

        `said` and `heard` are the words as read, each "&" as written. Where both have it, the
        name is one token, as to the spots around it.
        """
        matched = self.matched[:]
        mine, theirs = self.transcript_tokens[:], self.reference_tokens[:]
        transcript, reference = self.transcript[:], self.reference[:]
        for name in sorted(_names(said) & self.transcript_extents.keys(), reverse=True):
            start, stop = self.transcript_extents[name]
            other = self.reference[start]
            if other is None or self.reference_extents[other] != (start, stop):
                continue
            own = norm_tokens(said[name].text)
            if None not in self.matched[start:stop] and own == norm_tokens(heard[other].text):
                matched[start:stop] = mine[start:stop] = theirs[start:stop] = own
                transcript[start:stop] = [name] * len(own)
                reference[start:stop] = [other] * len(own)
        return _Alignment.over(matched, mine, theirs, transcript, reference)

    def facing(self, said: Sequence[Word], heard: Sequence[Word]) -> _Alignment:
        """Pair words anew where that brings a name beside the part of it the other side has.

        `said` and `heard` are the words aligned. "at AT&T" against "at AT" takes as few edits
        with its "at" paired with the "AT", and the other "at" and the name then lie apart in
        two one-sided runs, which make no spot.
        """
        aligned = self
        # The second round, on the steps reversed, looks past the words after a run as the first
        # does past those before it, and turns the steps back.
        for _ in range(2):
            # One repair can free the part of another name. Each pairs words nearer the start of
            # these steps, so the tries end.
            before = None
            while aligned != before:
                before = aligned
                aligned = aligned._faced(said, heard)._faced(heard, said)
            aligned = _Alignment.over(
                aligned.matched[::-1],
                aligned.transcript_tokens[::-1],
                aligned.reference_tokens[::-1],
                aligned.transcript[::-1],
                aligned.reference[::-1],
            )
        return aligned

    def _faced(self, mine: Sequence[Word], theirs: Sequence[Word]) -> _Alignment:
        """Do so from each run with words of the reference; swap the sides.

        The words matched between it and a later run of the transcript alone, before the next such
        run, pair with as many of the reference's from inside it. The rest then lie beside the
        later run.
        """
        matched = self.matched[:]
        side, other = self.transcript[:], self.reference[:]
        said, heard = self.transcript_tokens[:], self.reference_tokens[:]
        my_names, their_names = _name_tokens(mine), _name_tokens(theirs)
        alone: list[tuple[int, int]] = []
        # From the last run to the first: a step added moves no run still to be handled.
        for bound, first in reversed(self.runs()):
            if all(word is None for word in other[bound:first]):
                alone.append((bound, first))
                continue
            if not alone:
                continue
            run = side[bound:first]
            before = best = _beside(mine, theirs, (run, other[bound:first]))
            chosen: tuple[int, list[int], list[int], list[int]] | None = None
            for low, high in alone:
                held = [at for at in range(first, low) if matched[at] is not None]
                own, between = _at(matched, held), len(held)
                there = [at for at in range(bound, low) if other[at] is not None]
                tokens = _at(heard, there)
                for index in reversed(range(len(there) - between)):
                    if tokens[index : index + between] != own:
                        continue
                    taken, left = there[index : index + between], there[index + between :]
                    words = _at(other, left)
                    if not (
                        _holds(my_names, side[low:high], _said(theirs, words, _at(heard, left)))
                        or _holds(their_names, words, _said(mine, side[low:high], said[low:high]))
                    ):
                        continue
                    pairs, partners = _at(side, held), _at(other, taken)
                    # No farther apart than the aligner pairs two words.
                    if any(
                        abs(mine[one].start - theirs[two].start) > BAND_S
                        for one, two in zip(pairs, partners, strict=True)
                        if one is not None and two is not None
                    ):
                        continue
                    spots, parts = _beside(
                        mine, theirs, (run, other[bound : taken[0]]), (side[low:high], words)
                    )
                    # A word matched as written weighs as much as a part beside its name, so that
                    # neither is given up for the other. Of starts that fit as well, the nearest.
                    fit = (
                        spots,
                        parts
                        + _as_written(mine, theirs, pairs, partners)
                        - _as_written(mine, theirs, pairs, _at(other, held)),
                    )
                    if parts >= before[1] and fit > best:
                        best, chosen = fit, (low, held, taken, left)
            alone = []
            if chosen is None:
                continue
            low, held, taken, left = chosen
            start = taken[0]
            # This side's words before the ones matched then stand alone.
            order = [at for at in range(start, low) if side[at] is not None]
            partner = dict(zip(held, taken, strict=True))
            ours = [*order, *(None for _ in left)]
            others = [*(partner.get(at) for at in order), *left]
            matched[start:low] = _at(matched, ours)
            side[start:low], said[start:low] = _at(side, ours), _at(said, ours)
            other[start:low], heard[start:low] = _at(other, others), _at(heard, others)
        return _Alignment.over(matched, heard, said, other, side)

    def spans(self) -> list[tuple[int, int]]:
        """Return the step ranges of the spots, before any is judged a difference in form."""
        spans: list[tuple[int, int]] = []
        for first, last in self.runs():
            if not self._both(first, last):
                continue
            start, stop = self._whole(first, last)
            # Joined to the spot before when MERGE_GAP steps apart or fewer, or
            # when widening reaches it, unless a one-sided run lies between: a
            # reference pick would drop or add its words, which only the fill may.
            while (
                spans
                and start - spans[-1][1] <= MERGE_GAP
                and all(token is not None for token in self.matched[spans[-1][1] : start])
            ):
                before = spans.pop()
                start, stop = self._whole(min(start, before[0]), max(stop, before[1]))
            spans.append((start, stop))
        return spans

    def context(
        self, start: int, stop: int, said: Sequence[Word], heard: Sequence[Word]
    ) -> tuple[list[str], list[str]]:
        """Return the matched tokens among the CONTEXT_TOKENS steps before and after a span.

        `said` and `heard` are the words as read, for `_long_at`.
        """
        sides = (
            (self.transcript, self.transcript_extents, said),
            (self.reference, self.reference_extents, heard),
        )

        def near(first: int, last: int) -> list[str]:
            return [
                _cased(token, *(_long_at(step, *side) for side in sides))
                for step, token in enumerate(self.matched[first:last], first)
                if token is not None
            ]

        return near(max(0, start - CONTEXT_TOKENS), start), near(stop, stop + CONTEXT_TOKENS)


def _cased(token: str, *long: str | None) -> str:
    """Return `token`, a matched one, in capitals if one of `long` is not `token` written out.

    `long` is what `_long_at` gives for each side. Tokens are in lower case, so a "vs" can be the
    "VS" of "VS Code"; written out it would fold a "versus" said beside it.
    """
    written = _SHORT_FORM.sub(_long_form, token)
    return token if all(each == written for each in long) else token.upper()


def _long_at(
    step: int,
    side: Sequence[int | None],
    extents: dict[int, tuple[int, int]],
    words: Sequence[Word],
) -> str | None:
    """Return the token `side` takes at `step`, with the short forms of its word written out."""
    word = side[step]
    if word is None:
        return None
    first, last = extents[word]
    text = _SHORT_FORM.sub(_long_form, words[word].text)
    tokens = norm_tokens(text)
    # A name aligned as written apart takes a step for each of its words ("R", "and", "D").
    if len(tokens) != side[first:last].count(word):
        tokens = norm_tokens(_AMPERSAND.sub(" and ", text))
    return tokens[side[first:step].count(word)]


def _extents(side: Sequence[int | None]) -> dict[int, tuple[int, int]]:
    """Map each word to the steps its tokens take, [first, last + 1)."""
    extents: dict[int, tuple[int, int]] = {}
    for index, word in enumerate(side):
        if word is not None:
            extents[word] = (extents.get(word, (index, index))[0], index + 1)
    return extents


def _holds(
    names: dict[int, tuple[float, set[str]]],
    side: Sequence[int | None],
    said: Sequence[tuple[str, float]],
) -> bool:
    """Whether `said`, tokens and their starts, holds a part of a name of `names` in `side`.

    The part is more than the name's "and", and no farther from the name than the aligner pairs
    two words. Fillers aside, any other word with it must leave them too few for an unheard
    stretch.
    """
    kept = [said[index] for index in _filler_free([token for token, _ in said])]
    return any(
        any(token in name - {"and"} and abs(start - at) <= BAND_S for token, start in kept)
        and (len(kept) < UNHEARD_WORDS or name.issuperset(token for token, _ in kept))
        for at, name in (names[word] for word in side if word in names)
    )


def _beside(
    mine: Sequence[Word],
    theirs: Sequence[Word],
    *runs: tuple[Sequence[int | None], Sequence[int | None]],
) -> tuple[int, int]:
    """Count the `runs` with a name beside a part of it, and the names with a part of their own.

    Any case will do for the first. For the second the part is written as in the name: "AT" is a
    part of "AT&T", and "at" may be another word.
    """
    spots, parts = 0, set[tuple[int, int]]()
    used = set[int]()
    for side, other in runs:
        said = {at: _written(mine[at]) for at in side if at is not None}
        heard = {at: _written(theirs[at]) for at in other if at is not None}
        near = {
            (one, two)
            for (one, my), (two, their) in product(said.items(), heard.items())
            if (my.name or their.name) and not my.lower.isdisjoint(their.lower)
        }
        parts |= {(one, two) for one, two in near if said[one].tokens & heard[two].tokens}
        # Two runs with tokens of one word are one spot.
        spots += any(two not in used for _, two in near)
        used |= {two for _, two in near}
    # The most parts in the order said that share no word: the longest rising run of `two`,
    # which takes one pair at most of each `one`, as those come in falling order.
    chain: list[int] = []
    for _, two in sorted(parts, key=lambda pair: (pair[0], -pair[1])):
        at = bisect.bisect_left(chain, two)
        chain[at : at + 1] = [two]
    return spots, len(chain)


@dataclass(frozen=True)
class _Written:
    """A word's tokens as written, the same in lower case, and whether it is a name."""

    tokens: set[str]
    lower: set[str]
    name: bool


def _written(word: Word) -> _Written:
    tokens = set[str](_WRITTEN.findall(word.text))
    name = _AMPERSAND.search(word.text) is not None
    return _Written(tokens, {token.lower() for token in tokens}, name)


def _as_written(
    mine: Sequence[Word],
    theirs: Sequence[Word],
    side: Sequence[int | None],
    other: Sequence[int | None],
) -> int:
    """Count the steps that pair two words written the same."""
    return sum(
        _written(mine[one]) == _written(theirs[two])
        for one, two in zip(side, other, strict=True)
        if one is not None and two is not None
    )


def _at[T](steps: Sequence[T | None], order: Iterable[int | None]) -> list[T | None]:
    """Return what `steps` holds at each step of `order`, None at a None."""
    return [None if at is None else steps[at] for at in order]


def _said(
    words: Sequence[Word], side: Sequence[int | None], tokens: Sequence[str | None]
) -> list[tuple[str, float]]:
    """Return the tokens of the steps in `side`, each with the start of its word in `words`."""
    said = [
        (word, token)
        for word, token in zip(side, tokens, strict=True)
        if word is not None and token is not None
    ]
    # In the order said on reversed steps too, so that "you know" reads as a filler.
    said.sort(key=lambda each: each[0])
    return [(token, words[word].start) for word, token in said]


def _words(side: Sequence[int | None]) -> range:
    held = [word for word in side if word is not None]
    return range(held[0], held[-1] + 1)


def _names(words: Sequence[Word]) -> set[int]:
    """Return the words holding an "&" inside them."""
    return {index for index, word in enumerate(words) if _AMPERSAND.search(word.text)}


def _written_apart(words: Sequence[Word], names: Collection[int]) -> list[Word]:
    """Write each "&" inside the words of `names` as " and "."""
    return [
        word.model_copy(update={"text": _AMPERSAND.sub(" and ", word.text)})
        if index in names
        else word
        for index, word in enumerate(words)
    ]


def _name_tokens(words: Sequence[Word]) -> dict[int, tuple[float, set[str]]]:
    """Map each name in `words` to its start and its tokens as written apart."""
    names = _names(words)
    apart = _written_apart(words, names)
    return {name: (words[name].start, set(norm_tokens(apart[name].text))) for name in names}


def _aligned(
    transcript: Sequence[Word], reference: Sequence[Word]
) -> tuple[_Alignment, list[Word], list[Word]]:
    """Align the two transcripts as compared; return the alignment and each side as read."""
    # "R&D" is one token, so the aligner pairs an "and" beside it with the one in "R and D". A
    # name left unmatched is aligned again as written apart, and kept so only where every step
    # of it matches: "AT&T" against "AT" stays a spot. Doing so can unmatch a name matched
    # before, so names are looked for again until no new one is unmatched. The ones left out
    # before are tried with it, as the words beside them can now pair another way.
    said_and, heard_and = set[int](), set[int]()
    said_tried, heard_tried = set[int](), set[int]()
    while True:
        aligned, said_as, heard_as = _aligned_apart(transcript, reference, said_and, heard_and)
        said_whole = aligned.throughout(said_and, aligned.transcript_extents)
        heard_whole = aligned.throughout(heard_and, aligned.reference_extents)
        if said_whole != said_and or heard_whole != heard_and:
            said_and, heard_and = said_whole, heard_whole
            continue
        said_lost = _names(said_as) - aligned.held(aligned.transcript)
        heard_lost = _names(heard_as) - aligned.held(aligned.reference)
        if said_lost <= said_tried and heard_lost <= heard_tried:
            break
        said_and |= said_lost
        heard_and |= heard_lost
        said_tried |= said_lost
        heard_tried |= heard_lost
    if said_and and heard_and:
        aligned = aligned.joined(said_as, heard_as)
    if said_lost or heard_lost:
        aligned = aligned.facing(said_as, heard_as)
    return aligned, said_as, heard_as


def _aligned_apart(
    transcript: Sequence[Word],
    reference: Sequence[Word],
    said_and: Collection[int],
    heard_and: Collection[int],
) -> tuple[_Alignment, list[Word], list[Word]]:
    """Align as `_aligned` does, with the names at `said_and` and `heard_and` written apart."""
    # Aligned and read as compared: the name "Em" and "'em" do not match, and "'cause" and
    # "because" do. A "%" written apart reads as "percent", as `_read` reads it, where that token
    # matches the other side. Matched nowhere it would join the spot beside it, and a pick would
    # drop or double it: there it has no token, as a "%" on its number ("5%") has none.
    said_on, heard_on = _percents_apart(transcript), _percents_apart(reference)
    while True:
        said_as = _unclipped_words(transcript, said_on)
        heard_as = _unclipped_words(reference, heard_on)
        aligned = _Alignment.of(
            _written_apart(said_as, said_and), _written_apart(heard_as, heard_and)
        )
        said_held, heard_held = aligned.held(aligned.transcript), aligned.held(aligned.reference)
        if said_on <= said_held and heard_on <= heard_held:
            break
        said_on, heard_on = said_on & said_held, heard_on & heard_held
    return aligned, said_as, heard_as


def _percent(words: Sequence[Word]) -> int:
    """Return how many words from the first say "percent" or "per cent", fillers among them."""
    for count in range(1, len(words) + 1):
        said = "".join(normalized(_joined(words[:count])))
        if said == "percent":
            return count
        if not "percent".startswith(said):
            break
    return 0


def unheard(
    transcript: Sequence[Word], reference: Sequence[Word]
) -> list[tuple[float, float, str]]:
    """Find the stretches of UNHEARD_WORDS or more words only the reference heard.

    A stretch is a run of unmatched steps holding no transcript word, with any "%"
    written apart beside it, less the reference words a matched step or a spot holds
    and a percent the transcript has on the number before it.

    Returns:
        Each stretch's start, end and words, in order; the end is no earlier than
        the start, and neither is before 0.

    """
    aligned, _, _ = _aligned(transcript, reference)
    taken = aligned.held(aligned.reference)
    # A spot widened over a word can reach into a run; its row already quotes those words.
    taken.update(at for spot in find_spots(transcript, reference) for at in spot.reference)
    # A "%" written apart that matches nothing has no step, so a run leaves out one at its edge.
    loose, signs = _percents_apart(reference), _percents_apart(transcript)
    stretches: list[tuple[float, float, str]] = []
    for start, stop in aligned.runs():
        if any(word is not None for word in aligned.transcript[start:stop]):
            continue
        run = _words(aligned.reference[start:stop])
        low, high = run.start, run.stop
        before = aligned.transcript[max(start - 1, 0)]
        if run[0] not in taken:
            if before is not None and ("%" in transcript[before].text or before + 1 in signs):
                # The transcript has the percent of the number before the run ("5%", "5 %"), so
                # one the reference writes out is not unheard.
                low += _percent(reference[low:high])
            else:
                while low - 1 in loose:
                    low -= 1
        if run[-1] not in taken:
            while high in loose:
                high += 1
        held = [reference[at] for at in range(low, high) if at not in taken]
        text = _joined(held)
        if len(normalized(text)) >= UNHEARD_WORDS:
            first = held[0].start
            end = max(first, *(word.end for word in held))
            # A recognizer can time a word before 0, and the record's readers refuse such a time.
            stretches.append((max(0.0, first), max(0.0, end), text))
    return stretches


def find_spots(transcript: Sequence[Word], reference: Sequence[Word]) -> list[Spot]:
    """Find where two transcripts of one recording disagree in what was said.

    Args:
        transcript: The words a pick can change.
        reference: The other transcript's words, in start order.

    Returns:
        The spots, disjoint and in order on both sides, each holding words of
        both. Readings the same once normalized, with up to CONTEXT_TOKENS
        matched tokens on each side, are left out: equal, or words written apart
        on the other side (never split off as "a", "an" or "the"), or an acronym
        against its letters said one at a time ("LLM", "L L M"), or an "&" inside
        a word against "and" ("AT&T", "AT and T"), or "Mr", "Dr" or "vs", not all
        in capitals, against "mister", "doctor" or "versus". So is a spot where
        either side holds only fillers other than "like".

    """
    return list(spot_contexts(transcript, reference))


def spot_contexts(
    transcript: Sequence[Word], reference: Sequence[Word]
) -> dict[Spot, tuple[list[str], list[str]]]:
    """Find the spots `find_spots` does, each with the matched tokens before and after it."""
    aligned, said_as, heard_as = _aligned(transcript, reference)
    spots: dict[Spot, tuple[list[str], list[str]]] = {}
    for start, stop in aligned.spans():
        spot = Spot(_words(aligned.transcript[start:stop]), _words(aligned.reference[start:stop]))
        said = [word.text for word in said_as[spot.transcript.start : spot.transcript.stop]]
        heard = [word.text for word in heard_as[spot.reference.start : spot.reference.stop]]
        if _fillers_only(said) or _fillers_only(heard):
            continue
        before, after = aligned.context(start, stop, said_as, heard_as)
        if not alike(said, heard, before, after):
            spots[spot] = (before, after)
    return spots


Side = Literal["transcript", "reference", "unsure", "failed", "guarded", "restored"]
Label = Literal["A", "B", "unsure"]
# Why a reply is unusable, in the order they are checked: the first that holds.
Cause = Literal[
    "max_tokens",
    "no_out_block",
    "unclosed_out_block",
    "bad_json",
    "foreign_id",
    "repeated_id",
    "missing_id",
]

_SYSTEM = """\
You are checking a machine transcript of a recorded conversation. Two speech
recognizers transcribed the same audio; the text shows one recognizer's words,
which may themselves hold errors. Where the two heard something different, the
spot is marked in place as [#N A: <one reading> | B: <the other>], N being the
spot's id; which recognizer is A varies from spot to spot. Each speaker
turn starts with a tag like <spk:0>; <spk:?> marks words with no known speaker.

For each marked spot, decide which reading the speaker more likely said, from
the conversation: its topic, names and terms used elsewhere in it, grammar,
and what is said before and after. Either recognizer can be the one that is
right, and both often garble names and jargon. Both readings came from the
same audio, so each reflects real sounds.
- "A" or "B": the reading that fits the conversation better.
- "unsure" when neither fits better or you cannot tell.
Fillers, repeats and false starts alone never decide a spot. Never propose
other words. BEFORE and AFTER are neighboring text for reference; they hold
no spots.

Reply with one JSON object between <out> and </out>, and nothing else:
{"picks": [{"id": N, "pick": "A", "reason": "..."}]}
with one entry per marked spot, each id exactly once, "pick" one of "A", "B",
"unsure", and "reason" at most 15 words.
"""

# Kept symmetric, as the measured pickers were: it favors a name or term from
# the background, never one recognizer.
_BACKGROUND = (
    "Background on this recording: names of people at it and terms used in it. "
    "A reading that matches one of these names or terms, or sounds like one, is "
    "more likely right. Never add any of it to the transcript:\n"
)

_USER = """\
<before>
{before}
</before>

<target>
{target}
</target>

<after>
{after}
</after>
"""

_START = "(start of recording)"
_END = "(end of recording)"
_OUT = re.compile(r"<out>(.*)</out>", re.DOTALL)
_FENCE = re.compile(r"```[^\n]*\n(.*?)\n?```", re.DOTALL)
# A reply cut off at the output limit can still parse, with picks for only
# the spots it reached.
_TRUNCATED = "max_tokens"


def _logger() -> BoundLogger:
    return structlog.get_logger(__name__)  # pyright: ignore[reportAny]  # structlog.get_logger is Any


class PickBackend(SpeakerBackend, Protocol):
    """Whatever answers one prompt, naming the model it asks for the provenance."""

    model: str


# Strict: an id of true or "1" would otherwise be read as spot 1.
class _Pick(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: int
    pick: Label
    reason: str


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    picks: list[_Pick]


# Strict: a pick_context_chars of true would otherwise be read as 1. Extra keys
# are ignored, as a pick's engine params also hold its engine's own and its counts.
class PickedBy(BaseModel):
    """The model, prompt version and background length a pick records in its engine params."""

    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    pick_model: str
    pick_prompt_version: str
    pick_context_chars: NonNegativeInt


@dataclass(frozen=True)
class ChunkPick:
    """How one call went."""

    index: int
    # The ids of the spots it asked about.
    spots: tuple[int, ...]
    # Why its reply went unused: a Cause, the backend's AppError class, or
    # "error: <class>" for any other exception. None when it was used.
    reason: str | None = None


@dataclass(frozen=True)
class Picking:
    """The transcript with the picks applied, and what each spot and call came to."""

    transcript: Transcript
    spots: tuple[Spot, ...]
    # One per spot: whose reading it keeps, or "unsure" or "failed" for the
    # transcript's kept without a pick. "guarded" is the transcript's kept where
    # the reference's was picked, GUARDED_DROP spoken words shorter or more.
    # "restored" is the reference's put in where it was not picked, RESTORED_ADD
    # words longer or more as said, fillers and repeats aside.
    picked: tuple[Side, ...]
    chunks: tuple[ChunkPick, ...]
    # The engine params recorded with the picks, pick_record aside.
    params: Mapping[str, float | int | bool | str]

    @property
    def failed(self) -> tuple[ChunkPick, ...]:
        """The calls whose reply went unused."""
        return tuple(chunk for chunk in self.chunks if chunk.reason is not None)


def system_prompt(context: str | None = None) -> str:
    """Build the system prompt, with a background section when `context` holds any text."""
    background = (context or "").strip()
    return f"{_SYSTEM}\n{_BACKGROUND}{background}\n" if background else _SYSTEM


def reference_first(spot_id: int, said: str, heard: str) -> bool:
    """Whether a spot shows the reference's reading as A: drawn per spot, the same on every run.

    Shown transcript first every time, a model unsure between the two could
    lean toward the transcript's reading.
    """
    # A str seed is hashed with SHA-512, so the draw is the same in every
    # process, which `hash()` is not.
    draw = random.Random(f"{spot_id}:{said}|{heard}").random()  # noqa: S311  # an order, not a secret
    return draw < 0.5  # noqa: PLR2004  # even odds


def chunk_spans(
    texts: Sequence[str],
    spots: Sequence[Spot],
    *,
    target: int = TARGET_WORDS,
    max_words: int = MAX_WORDS,
) -> list[tuple[int, int]]:
    """Split word offsets into calls' chunks, as `speakers.cut_points` does, cutting no spot.

    A cut inside a spot moves to the spot's first word, so the spot goes whole
    to the later chunk; a cut that would so leave a chunk with no words is
    dropped instead.

    Returns:
        (start, end) word offsets, end exclusive, covering every word once.

    """
    inside = {
        index: spot.transcript.start
        for spot in spots
        for index in range(spot.transcript.start + 1, spot.transcript.stop)
    }
    cuts = [0]
    for start, _ in cut_points(texts, target=target, max_words=max_words)[1:]:
        cut = inside.get(start, start)
        if cut > cuts[-1]:
            cuts.append(cut)
    return list(pairwise([*cuts, len(texts)]))


def _parsed(text: str) -> _Reply | Cause:
    if "<out>" not in text:
        return "no_out_block"
    found = _OUT.search(text)
    if found is None:
        return "unclosed_out_block"
    body = found.group(1).strip()
    fenced = _FENCE.fullmatch(body)
    try:
        return _Reply.model_validate_json(fenced.group(1) if fenced else body)
    # ValidationError is a ValueError; so is text UTF-8 cannot encode.
    except ValueError:
        return "bad_json"


def read_reply(answer: Completion, asked: Collection[int]) -> dict[int, Label] | Cause:
    """Read a reply's pick for each spot id asked, or the first cause that makes it unusable.

    The picks are the JSON object in the reply's `<out>` block, which may sit
    in one ``` fence, holding each id asked exactly once and no other.
    """
    reply: _Reply | Cause = (
        "max_tokens" if answer.stop_reason == _TRUNCATED else _parsed(answer.text)
    )
    if isinstance(reply, str):
        return reply
    ids = [each.id for each in reply.picks]
    # In order: the first that holds names the failure.
    checks: tuple[tuple[bool, Cause], ...] = (
        (not set(ids) <= set(asked), "foreign_id"),
        (len(set(ids)) < len(ids), "repeated_id"),
        (len(ids) < len(asked), "missing_id"),
    )
    found: Cause | None = next((cause for failed, cause in checks if failed), None)
    return {each.id: each.pick for each in reply.picks} if found is None else found


def _joined(words: Sequence[Word]) -> str:
    return " ".join(word.text for word in words)


def _spoken_count(words: Sequence[Word], held: range) -> int:
    """Count the words held that were said: Parakeet writes some punctuation as a word.

    A word counts when the comparison (`_spoken`) sees a token in it, fillers included.
    """
    return sum(1 for index in held if _read(words[index].text))


def surplus(mine: str, theirs: str) -> int:
    """Count the tokens the reference's reading has beyond the transcript's, as spots compare them.

    Fillers, filler pairs and repeats never decide a spot, so they add none.
    """
    return len(normalized(theirs)) - len(normalized(mine))


def guarded(said: Sequence[Word], heard: Sequence[Word], spot: Spot) -> bool:
    """Whether the reference's reading at `spot` is GUARDED_DROP or more spoken words shorter."""
    dropped = _spoken_count(said, spot.transcript) - _spoken_count(heard, spot.reference)
    return dropped >= GUARDED_DROP


def _nearest(words: Sequence[Word], *, last: bool) -> str:
    """Join the words at the end of `words` (`last`) or its start that hold CONTEXT_TOKENS as said.

    A filler pair holds none, so the context reaches past it to the word a repeat across the
    spot's edge repeats. Short of that many, it is all of `words`.
    """
    reach = CONTEXT_TOKENS
    while True:
        held = _joined(words[-reach:] if last else words[:reach])
        if reach >= len(words) or _as_said("", held, "") >= CONTEXT_TOKENS:
            return held
        reach *= 2


def restored(said: Sequence[Word], heard: Sequence[Word], spot: Spot) -> bool:
    """Whether the reference's reading at `spot` is RESTORED_ADD or more words longer.

    Counted as said (`_as_said`), and it must hold more spoken words too.
    """
    longer = _spoken_count(heard, spot.reference) > _spoken_count(said, spot.transcript)
    start, stop = spot.transcript.start, spot.transcript.stop
    # Both readings are read between the same transcript words, so a word repeated
    # across the spot's edge counts none, and only their own words are counted.
    before, after = _nearest(said[:start], last=True), _nearest(said[stop:], last=False)
    mine = _joined(said[start:stop])
    theirs = _joined(heard[spot.reference.start : spot.reference.stop])
    added = _as_said(before, theirs, after) - _as_said(before, mine, after)
    return longer and added >= RESTORED_ADD


def _target(words: Sequence[Word], start: int, end: int, marks: dict[int, tuple[int, str]]) -> str:
    """Render words [start, end), each spot as its mark, under its first word's speaker."""
    texts: list[str] = []
    ids: list[int | None] = []
    index = start
    while index < end:
        stop, mark = marks.get(index, (index + 1, words[index].text))
        texts.append(mark)
        ids.append(words[index].speaker)
        index = stop
    return render(texts, ids)


def _user(words: Sequence[Word], start: int, end: int, marks: dict[int, tuple[int, str]]) -> str:
    before, after = words[max(0, start - CONTEXT_WORDS) : start], words[end : end + CONTEXT_WORDS]
    return _USER.format(
        before=render([word.text for word in before], [word.speaker for word in before])
        if before
        else _START,
        target=_target(words, start, end, marks),
        after=render([word.text for word in after], [word.speaker for word in after])
        if after
        else _END,
    )


def _apply(
    transcript: Sequence[Word],
    reference: Sequence[Word],
    spots: Sequence[Spot],
    picked: Sequence[Side],
) -> list[Word]:
    """Put the reference's words in place of the transcript's at every spot picked or restored.

    A word put in keeps its text; its start is held between the starts of the
    nearest kept words on either side, and its end no earlier than its start.
    A word put in takes the speaker of the replaced word nearest it in time,
    save in a reading restored or long enough to be, whichever side chose it,
    which takes none: the words it replaces are too few to say who spoke the
    many put in.
    """
    at = {
        spot.transcript.start: (spot, side)
        for spot, side in zip(spots, picked, strict=True)
        if side in {"reference", "restored"}
    }
    gone = {index for spot, _ in at.values() for index in spot.transcript}
    kept = [index for index in range(len(transcript)) if index not in gone]
    words: list[Word] = []
    index = 0
    while index < len(transcript):
        found = at.get(index)
        if found is None:
            words.append(transcript[index])
            index += 1
            continue
        spot, side = found
        after = bisect.bisect_left(kept, index)
        low = transcript[kept[after - 1]].start if after else -math.inf
        high = transcript[kept[after]].start if after < len(kept) else math.inf
        replaced = transcript[spot.transcript.start : spot.transcript.stop]
        unspoken = side == "restored" or restored(transcript, reference, spot)
        for word in reference[spot.reference.start : spot.reference.stop]:
            start = min(max(word.start, low), high)
            closest = None if unspoken else nearest(replaced, word.start)
            words.append(
                Word(
                    text=word.text,
                    start=start,
                    end=max(word.end, start),
                    speaker=None if closest is None else closest.speaker,
                )
            )
        index = spot.transcript.stop
    return words


def _raised(index: int, error: Exception) -> str:
    """Name what a call raised, logged without the call's text."""
    if isinstance(error, AppError):
        reason = type(error).__name__
        _logger().info("pick.chunk_failed", chunk=index, reason=reason, error=str(error))
        return reason
    # Its message may quote the call's input or output, so only the class is logged.
    reason = f"error: {type(error).__name__}"
    _logger().info("pick.chunk_failed", chunk=index, reason=reason)
    return reason


def _side(label: Label, *, reference_is_a: bool) -> Side:
    if label == "unsure":
        return "unsure"
    return "reference" if (label == "A") == reference_is_a else "transcript"


def pick_readings(
    transcript: Transcript,
    reference: Transcript,
    backend: PickBackend,
    *,
    context: str | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> Picking:
    """Ask the backend which reading was said at each spot, and apply its picks.

    Args:
        transcript: The transcript whose words are kept except where a pick
            names the reference's reading.
        reference: Another transcript of the same audio.
        backend: Answers each chunk's prompt; called from worker threads.
        context: Background on the recording, such as who was at it; blank
            is none.
        concurrency: Calls in flight at most.

    Returns:
        The picking. Its transcript has the reference's words at each spot
        picked for them, `_apply`'s way, save where they hold GUARDED_DROP
        or more fewer spoken words than the transcript's, a word of bare
        punctuation other than "%" not being one: that pick is guarded and
        keeps the transcript's. Where the chunk's reply was used and they hold
        RESTORED_ADD or more words more as said, fillers and repeats aside, and
        more spoken words too, they are put in whatever was picked: the spot is
        restored. Every other word is as it was, its text rebuilt from its
        words and no turns; its engine params record the model, the prompt
        version, the reference, the counts, and each spot as [start, end,
        transcript words, reference words, picked], its start and end the
        transcript words' own, from 0 on. A chunk whose call raised or whose
        reply is unusable keeps the transcript's words at all its spots.

    Raises:
        ValueError: A word of either transcript starts before the word ahead of it.
        InputValidationError: `transcript`'s pick_diarized is not true or false.

    """
    # assemble refuses it too, but only after the calls, which are paid for.
    recorded_diarized(transcript.engine.params)
    said, heard = transcript.words, reference.words
    spots = _spots(transcript, reference)
    readings = [
        (
            _joined(said[spot.transcript.start : spot.transcript.stop]),
            _joined(heard[spot.reference.start : spot.reference.stop]),
        )
        for spot in spots
    ]
    # A spot's id is its place in the transcript, from 1.
    orders = [reference_first(number, *pair) for number, pair in enumerate(readings, 1)]
    marks: dict[int, tuple[int, str]] = {}
    for number, (spot, (mine, theirs), flipped) in enumerate(
        zip(spots, readings, orders, strict=True), 1
    ):
        first, second = (theirs, mine) if flipped else (mine, theirs)
        marks[spot.transcript.start] = (
            spot.transcript.stop,
            f"[#{number} A: {first} | B: {second}]",
        )
    starts = [spot.transcript.start for spot in spots]
    spans = [
        (
            start,
            end,
            tuple(range(bisect.bisect_left(starts, start), bisect.bisect_left(starts, end))),
        )
        for start, end in chunk_spans([word.text for word in said], spots)
    ]
    # A chunk with no spot has nothing to ask.
    spans = [(start, end, tuple(index + 1 for index in held)) for start, end, held in spans if held]
    system = system_prompt(context)
    asked = [(system, _user(said, start, end, marks)) for start, end, _ in spans]
    answers = anyio.run(ask_all, backend, asked, concurrency)

    picked: list[Side] = ["failed"] * len(spots)
    chunks: list[ChunkPick] = []
    for index, ((_, _, ids), answer) in enumerate(zip(spans, answers, strict=True)):
        if isinstance(answer, Exception):
            chunks.append(ChunkPick(index, ids, _raised(index, answer)))
            continue
        labels = read_reply(answer, ids)
        if isinstance(labels, str):
            _logger().info(
                "pick.chunk_failed", chunk=index, reason=labels, stop_reason=answer.stop_reason
            )
            chunks.append(ChunkPick(index, ids, labels))
            continue
        for number in ids:
            side = _side(labels[number], reference_is_a=orders[number - 1])
            spot = spots[number - 1]
            if side == "reference" and guarded(said, heard, spot):
                side = "guarded"
            elif side != "reference" and restored(said, heard, spot):
                side = "restored"
            picked[number - 1] = side
        chunks.append(ChunkPick(index, ids))

    params = _params(
        reference,
        picked,
        chunks,
        model=backend.model,
        version=PICK_PROMPT_VERSION,
        context_chars=len((context or "").strip()),
    )
    delivered = assemble(transcript, reference, spots, picked, params)
    return Picking(delivered, tuple(spots), tuple(picked), tuple(chunks), params)


def replay_readings(
    transcript: Transcript,
    reference: Transcript,
    record: Sequence[tuple[float, float, str, str, Side]],
    *,
    model: str,
    version: str,
    context_chars: int,
    replayed_from: str,
) -> Picking:
    """Take each spot's side from `record`, a pick_record of the same two transcripts; ask nothing.

    Args:
        transcript: As `pick_readings` takes it.
        reference: As `pick_readings` takes it.
        record: The pick_record whose sides are taken as they stand: its
            guard and restore are not decided again.
        model: The model that picked `record`'s sides.
        version: The prompt version it was asked with.
        context_chars: How long the background it was given was.
        replayed_from: The file `record` was read from, recorded as pick_replayed_from.

    Returns:
        The picking `pick_readings` returns for those sides, with no chunk:
        nothing was asked.

    Raises:
        ValueError: A word of either transcript starts before the word ahead of it.
        InputValidationError: `record` does not hold the spots these
            transcripts have, each with its start, end and readings.

    """
    spots = _spots(transcript, reference)
    if len(record) != len(spots):
        raise InputValidationError(
            f"the record holds {len(record)} spots where these transcripts have {len(spots)}"
        )
    for number, (row, spot) in enumerate(zip(record, spots, strict=True), 1):
        found = _row(transcript.words, reference.words, spot)
        if tuple(row[:4]) != found:
            raise InputValidationError(
                f"its spot {number} is {json.dumps(row[:4])}, "
                f"where these transcripts have {json.dumps(found)}"
            )
    sides: list[Side] = [row[4] for row in record]
    params = _params(
        reference, sides, (), model=model, version=version, context_chars=context_chars
    )
    params["pick_replayed_from"] = replayed_from
    delivered = assemble(transcript, reference, spots, sides, params)
    return Picking(delivered, tuple(spots), tuple(sides), (), params)


def _spots(transcript: Transcript, reference: Transcript) -> list[Spot]:
    for role, words in (("transcript", transcript.words), ("reference", reference.words)):
        if (index := first_decrease(words)) is not None:
            raise ValueError(f"{role} word {index} starts before word {index - 1}")
    return find_spots(transcript.words, reference.words)


def _params(
    reference: Transcript,
    picked: Sequence[Side],
    chunks: Sequence[ChunkPick],
    *,
    model: str,
    version: str,
    context_chars: int,
) -> dict[str, float | int | bool | str]:
    engine = reference.engine
    return {
        "pick_model": model,
        "pick_prompt_version": version,
        "pick_reference": engine.name if engine.model is None else f"{engine.name} {engine.model}",
        "pick_context_chars": context_chars,
        "pick_spots": len(picked),
        "pick_to_reference": picked.count("reference"),
        "pick_guarded": picked.count("guarded"),
        "pick_restored": picked.count("restored"),
        "pick_unsure": picked.count("unsure"),
        "pick_failed": picked.count("failed"),
        "pick_chunks": len(chunks),
        "pick_chunks_failed": sum(chunk.reason is not None for chunk in chunks),
    }


def _row(said: Sequence[Word], heard: Sequence[Word], spot: Spot) -> tuple[float, float, str, str]:
    """Return a spot's pick_record row but its side: start, end, transcript and reference words.

    The start and end are the transcript words' own, from 0 on.
    """
    held = said[spot.transcript.start : spot.transcript.stop]
    # A word can end before it starts; the row still ends no earlier than it starts.
    # A recognizer can time a word before 0, and the record's readers refuse such a time.
    return (
        max(0.0, held[0].start),
        max(0.0, held[0].start, *(word.end for word in held)),
        _joined(held),
        _joined(heard[spot.reference.start : spot.reference.stop]),
    )


def assemble(
    transcript: Transcript,
    reference: Transcript,
    spots: Sequence[Spot],
    sides: Sequence[Side],
    params: Mapping[str, float | int | bool | str],
) -> Transcript:
    """Deliver each spot's final side, recording `params` and the spots.

    Returns:
        `transcript` with the reference's words at each spot whose side puts
        them in, `_apply`'s way, its text rebuilt from its words and no turns.
        Its engine params are its own, then `params`, then pick_diarized (true
        when any word of `transcript` has a speaker, or an earlier pick said
        so), then pick_record: each spot as [start, end, transcript words,
        reference words, side], its start and end the transcript words' own, from
        0 on, then pick_unheard: each stretch `unheard` finds as [start, end,
        words], its start and end the reference words' own, from 0 on.

    Raises:
        InputValidationError: `transcript`'s own pick_diarized is not true or false.

    """
    said, heard = transcript.words, reference.words
    words = _apply(said, heard, spots, sides)
    record = [[*_row(said, heard, spot), side] for spot, side in zip(spots, sides, strict=True)]
    # With every word restored, no word has a speaker left to say the source was
    # diarized, and `scribe turns` would label them all one known speaker.
    diarized = recorded_diarized(transcript.engine.params) or any(
        word.speaker is not None for word in said
    )
    recorded = (
        transcript.engine.params
        | dict(params)
        | {
            "pick_diarized": diarized,
            "pick_record": json.dumps(record),
            "pick_unheard": json.dumps(unheard(said, heard)),
        }
    )
    return transcript.model_copy(
        update={
            "engine": transcript.engine.model_copy(update={"params": recorded}),
            "text": _joined(words),
            "words": words,
            "turns": [],
        }
    )
