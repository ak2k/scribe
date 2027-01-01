"""Light-touch LLM cleanup of a diarized transcript.

The model is asked for a clean verbatim edit, never a rewrite, and returns each
turn under the id it was sent with. A chunk's reply is used only when it is
well formed: finished, nothing but one tag for each of the chunk's turns in
order, and holding words enough, even for a chunk of fillers alone. Its text is
then rebuilt from those tags, every label taken from the input. Any other reply
is set aside whole: its chunk keeps its input text and is reported. The result
is checked by code: every numeric token in the input has to survive.
"""

from __future__ import annotations

import html
import json
import os
import re
import stat
import time
import unicodedata
from bisect import bisect
from collections import Counter
from dataclasses import dataclass, field, replace
from decimal import Context, Decimal
from functools import lru_cache, partial
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from scribe.claude_cli import DEFAULT_MODEL, Completion
from scribe.errors import InputValidationError
from scribe.schema import Turn
from scribe.spoken_numbers import (
    LONGER_ORDINAL,
    MEASURES,
    MONTH_NAME,
    ORDINAL_WORDS,
    PUNCTUATION,
    RANGE_END,
    RATE_SIGN,
    WORD_ORDINAL,
    WRITTEN_DAY,
    digitize,
    ends_in_quantifier,
    part_counted_halves,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from datetime import datetime
    from pathlib import Path

    from scribe.schema import Engine, Source

DEFAULT_CLEANUP_MODEL = DEFAULT_MODEL
# Words per chunk, under the 8,000 the prior art found workable, leaving the reply
# and the carried-over tail room inside the same context.
DEFAULT_CHUNK_WORDS = 6000

# Recorded beside every cleaned transcript: the pass is nondeterministic, so a
# result is only comparable to one made with the same prompt.
CLEANUP_PROMPT_VERSION = "verbatim-3"

SYSTEM_PROMPT = """\
You are a professional transcript editor. You receive a raw automatic speech
recognition (ASR) transcript of a recorded conversation, meeting, call or talk,
and you return a clean verbatim version of it. Faithful words and the right
speaker matter more than polish.

Rules:
1. Clean verbatim, not a copy-edit: do not correct the speakers' grammar or
   word choice, and never rewrite or summarize. Keep the speakers' own words
   and their order. When in doubt, keep the original wording.
2. Always remove "um", "uh", "er" and stutters. Remove "you know", "like",
   "I mean", "sort of" and "kind of" only where they carry no meaning. Keep a
   hedge that qualifies a claim.
3. Remove a false start only when it adds no information; keep one that does.
   A complete sentence is not a false start.
4. If a passage makes no sense, leave its words as they were recognized, apart
   from the glossary substitutions in rule 7. Do not guess what was meant.
5. Add punctuation, sentence boundaries and paragraph breaks at natural
   transitions. Add nothing else: no headings, no bullets, no markup other
   than the turn tags described below.
6. Each turn's speaker is kept from its id: never write a speaker label, and
   never move words from one turn to another.
7. Apply the glossary substitutions below wherever the ASR garbled a name or a
   term.
8. Preserve every number, date, amount, percentage, time and identifier exactly
   as it appears, even when it looks implausible or wrong. Never round, convert
   or correct one.
9. Do not add, remove or rephrase substantive content, and never add commentary
   of your own.

The transcript arrives as turns, each written as <t id=N speaker="Label">text</t>,
with ids numbered from 1 across the whole recording. Return every turn exactly
once, in the order given, as <t id=N>cleaned text</t> with the same id. Never
merge two turns, split a turn, drop a turn or add one; a turn with no words left
after cleaning comes back as <t id=N></t>. Paragraph breaks inside a turn are
allowed. Text shown before the turns as context has no id: never return it or
any part of it.

Output only the tagged turns, with nothing outside the tags:
no preamble, no headings, no analysis."""

PRIOR_TAIL_HEADER = "(context from the previous section, already cleaned, do not repeat)"

# Below this, measured against the WHOLE transcript, the ratio test is noise: in
# a handful of words, fillers alone can account for the shortfall a truncated
# reply would show.
_RATIO_FLOOR_WORDS = 50
_TRUNCATION_RATIO = 0.6
_PRIOR_TAIL_PARAGRAPHS = 2
# Two paragraphs are enough to pick up mid-thought, but a turn with no blank
# lines is one paragraph, and a split monologue would then carry a whole chunk.
_PRIOR_TAIL_WORDS = 200

# Above the kernel's default lease-break-time (45 s), by which a holder that
# ignores the break has lost its lease. A holder that takes the lease back after
# each break would otherwise keep the retries going without end.
_LEASE_WAIT_SECONDS = 60.0

# One returned turn. Loose where a model varies without meaning anything (a
# quoted id, a copied speaker attribute) and strict where it matters: the text
# cannot run across another turn's opening tag, so an unclosed tag takes no
# other turn's words with it. A self-closing tag is an empty turn; the body form
# is tried first, so "<t id=N/>text</t>" is still read as that text. A self-closing
# tag holds only its id, bare or in one pair of quotes, and name=value attributes:
# "<t id=2a/>", "<t id=2/3/>" or "<t id=2 the words/>" is not an empty turn 2. The
# body form takes the same id rule (digits, bare or in one matching pair of quotes,
# then whitespace or the tag's end), so "<t id=2a>text</t>" is no turn 2 either.
_TAG = re.compile(
    r"<t\s+id\s*=\s*(?P<quote>['\"]?)(?P<id>\d+)"
    r"(?:(?P=quote)(?=[\s>]|/>)[^<>]*>(?P<text>(?:(?!<t[\s>]|</t>).)*)</t>"
    r"|(?P=quote)(?:\s+[A-Za-z_:][\w:.-]*\s*=\s*(?:\"[^\"<>]*\"|'[^'<>]*'|[^\s\"'<>/=]+))*"
    r"\s*/\s*>)",
    re.S,
)
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
# Words after a cut that are read with the piece before it, to tell whether the
# cut parts a value ("twenty | five dollars").
_NUMBER_WINDOW = 12
_NON_SPACE = re.compile(r"\S+")
_NOT_ALNUM = re.compile(r"[\W_]+")
# The blanks digitize reads a bare "hundred", or the unit after a "one", across
# (spoken_numbers' _BLANK).
_SCALE_GAP = r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+"
# A no-break space counts only before "or" and "minus", where `_SPOKEN_SIGN` looks
# behind; elsewhere it can group digits ("1\u00a0100"). Tried once per run of blanks,
# or a long run takes time in the square of its length.
_BLANKS = re.compile(rf"(?<!\s){_SCALE_GAP}(?=(?i:or|minus)\b)|[ \t]+")
# A minus is a sign only where nothing but a space or "(" precedes it: between
# two numbers ("5-10", "2026-09-09") it joins a range or a date.
_SIGN = r"(?:(?<![^\s(])[-\N{MINUS SIGN}])"
# "C$" and "A$" are other currencies than "$", so a letter prefix stays in the
# token; `_normalize` folds "US$" back to "$".
_CURRENCY = r"(?:(?<![A-Za-z])[A-Z]{1,2}(?=\$))?[$€£] ?"
# A clock time first: otherwise the number branch matches "10" out of "10:30" and
# leaves ":30" behind. The optional spaces let a copy-edit insert one after a
# currency symbol or before a percent sign without it reading as a lost number.
_NUMERIC_TOKEN = re.compile(
    rf"\d{{1,2}}:\d{{2}}|{_SIGN}?(?:{_CURRENCY})?\d[\d,]*(?:\.\d+)?(?: ?%)?"
)
# An ordinal with its suffix ("10th") or a day after its month. A signed number, a number with a
# unit sign and a part of a time or of a longer number are none, whatever suffix they have.
_ORDINAL_IN_DIGITS = re.compile(
    rf"(?<![\d.,/])(?<!\d:)(?<!{_SIGN})"
    rf"\d{{1,2}}(?i:st|nd|rd|th)(?=[\s{PUNCTUATION}/&+\u2010\u2011-]|\Z)(?!{RATE_SIGN})"
    rf"(?![.,:]\d)|{WRITTEN_DAY.pattern}"
)
_SUFFIX = re.compile(r"(?i:st|nd|rd|th)(?![^\W\d_])")
_SHORT_NUMBER = re.compile(r"(?<![\w.,:/])\d{1,2}(?![^\W_]|[.,:]\d)")
_DAY_IN_WORDS = dict(enumerate(ORDINAL_WORDS.values(), 1))
# `_fold_amount` puts this after a price that is one word. A noncharacter, which is
# no letter, digit or blank; `spoken_values` takes it out of the text it is given.
_ONE_WORD = "\ufdd0"
# It puts this after a decimal that a scale makes a number of one or two digits ("0.01K"),
# which can be no day. Only the ordinals are read with it in the text.
_SCALED = "\ufdd1"
_DAY_DIGITS = 2
# Turns are joined with a blank line, so a newline in the gap is a turn boundary
# and a repeat across it is two values, not a stutter. A hyphen or slash is
# how cleanup writes a spoken "fifty fifty", which collapses the same way.
_STUTTER_GAP = re.compile(rf"[ \t,/{_ONE_WORD}-]*")
# A false start folds only across blanks and commas: a hyphen or slash joins
# the two ends of a range or fraction ("1-100", "1/100"), each its own value, and
# `_ONE_WORD` ends a price.
_FALSE_START_GAP = re.compile(r"[ \t,]*")
# A sentence end alone between two numbers. A newline is a turn boundary, so none.
_SENTENCE_GAP = re.compile(r"[.?!][ \t]+")
# What follows the count of trillions in an amount.
_AFTER_TRILLIONS = re.compile(r"(?<=\d)\d{12}\Z")
# The scale of an amount of a trillion, as `_scale` counts.
_TRILLION_SCALE = 4
_FRACTION_ZEROS = re.compile(r"(\.\d*?)0+(?=%?$)")
# A spoken "negative" always signs the number after it, also right after a number
# ("five negative three" is 5 and -3). A spoken "minus" signs it too ("minus five"
# is "-5"), except as subtraction after an amount ("$10 minus $5", "5% minus 3%")
# or in a tolerance ("plus or minus 5%"). Any other word before it ("zero or
# negative five") leaves it a sign. It runs after amount folding, so "ten dollars"
# already reads "$10" and one rule covers both sides.
_SPOKEN_SIGN = re.compile(
    rf"\b(?:(?<![\d%{_SCALED}][ \t])(?<!\d{_ONE_WORD}[ \t])"
    r"(?<!\b(?i:plus)[ \t])(?<!\b(?i:plus[ \t]or)[ \t])(?i:minus)"
    r"|(?i:negative))"
    rf"(?:{_SCALE_GAP}|[-\u2010\u2011])(?=(?:{_CURRENCY})?\d)"
)
# Cleanup may rewrite "2 million dollars" as "$2M" or "ten percent" as "10%";
# both sides fold to one form of the value ("$2000000", "10%") so a faithful
# rewrite compares equal and a changed value still differs. One unspaced hyphen
# joins a unit or a scale word as blanks do ("a two-dollar bill", "$5-million"); a
# spaced one is a dash. A "T" is a trillion only after a currency sign: "a 3T
# scanner" holds no amount. A scale word is ASCII, as `digitize` reads one:
# without the "a" flag, "i" also matches a dotless or dotted I, and `_MULTIPLIERS`
# has no such key.
_SUFFIXES = r"[kK]|M|B|bn"
_SCALE_JOIN = rf"(?:{_SCALE_GAP}|[-\u2010\u2011])"
_MEASURE = rf"(?:{'|'.join(sorted(MEASURES))})\b"
# The fillers rule 2 of the prompt removes, less "sort of" and "kind of", which before
# a measure word qualify it.
_FILLER = r"(?:um|uh|er|like|you know|I mean)"
_FILLERS = rf"(?:[ \t,]+{_FILLER})+[ \t,]+"
# A turn boundary, a word, or what cleanup drops without a loss: a filler, a word cut off and
# begun again ("d- day") and one said twice ("page, page").
_SPOKEN_WORD = re.compile(
    rf"(?P<turn>\n\s*\n)|(?:{_FILLER}|(?:sort|kind) of)\b"
    rf"|(?P<cut>[^\W\d_]++)[-\u2010\u2011](?:[ \t,]|{_FILLER}\b)*+(?=(?P=cut))"
    rf"|(?P<twice>[^\W\d_]++)(?:[ \t,]|{_FILLER}\b)++(?=(?P=twice)\b)"
    r"|(?P<word>[^\W\d_]++(?:['\u2019][^\W\d_]++)*+)",
    re.IGNORECASE,
)
# A sentence end right after a word.
_SENTENCE_END = re.compile(r"[^\w\n]*?[.?!]")


# The word after an ordinal, across all that cleanup can add or drop between the two. "p. m."
# and "U.S." are one word each, and a hyphen or an apostrophe ends one. A stutter is the start of
# the word after its hyphen and any fillers ("w- uh, we"). None comes from the next speaker.
def _next_word_before(turn_end: str) -> re.Pattern[str]:
    skipped = rf"(?!{turn_end})(?:[\s{PUNCTUATION}]|-(?=\s)|(?:{_FILLER}|(?:sort|kind) of)\b)"
    return re.compile(
        rf"(?:{skipped}|(?P<cut>[^\W\d_]+)[-\u2010\u2011](?:{skipped})*(?=(?P=cut)))*+"
        rf"(?P<word>[ap]\.?{_SCALE_GAP}m\b|(?:[^\W\d_]\.)+[^\W\d_]\b"
        rf"|[^\s{PUNCTUATION}\u2010\u2011-]*)",
        re.IGNORECASE,
    )


_BREAK = r"\n[^\S\n]*\n"
# The blanks between the words of a glossary entry: any, short of a blank line.
_WORD_GAP = r"(?:[^\S\n]|\n(?![^\S\n]*\n))+"
_NEXT_IN_TURN = _next_word_before(_BREAK)
# For a cleaned text with a turn cut in chunks: a break with no end of a sentence can be the cut.
_NEXT_IN_CHUNKS = _next_word_before(rf"[.!?\u2026][^\w\n]{{0,20}}{_BREAK}")
# A sign after a number, unless a number follows it ("May 10 $5 million").
_SIGN_AFTER = re.compile(r"[^\S\n]{0,8}(?P<sign>[^\w\s])(?![^\S\n]?\.?\d)")
_ONE_LAST = re.compile(rf"\bone{_SCALE_JOIN}\Z", re.IGNORECASE)
_MONTH_LAST = re.compile(rf"{MONTH_NAME}\Z")
# A quote mark alone ends no phrase: it can be a foot or an inch ("10' boards"). Nor does an em
# dash right before a word, which can stand for a hyphen ("10\u2014year loans").
_QUOTES = r"'\"\u2018\u2019\u201c\u201d"
_PHRASE_ENDS = re.compile(
    rf"(?:[^\S\n]|[{_QUOTES}])*+(?!\u2014(?!{RANGE_END})[^\W_])(?:[{PUNCTUATION}\n]|-\s|\Z)"
)
# A number after a measure word makes a reference of the two ("6, page 2 for details"),
# unless that number is a percentage or itself the size of what follows ("3 day 2 person
# trips"). A hyphen or one of these words shows that, or a hyphen before the measure word.
_REFERENCE = (
    rf"(?:feet|{'|'.join(sorted(MEASURES))})s?{_SCALE_GAP}(?:\d++(?:[.,]\d+)*+|one\b)"
    r"(?! ?%|[-\u2010\u2011][a-z]|[ \t\u00a0-]+(?:night|hour|minute|person"
    rf"|{'|'.join(sorted(MEASURES))})\b)"
)
# A comparison of periods has no size, also after a hyphen ("5-year over year").
_PERIODS = (
    rf"(?P<period>{_MEASURE}){_SCALE_JOIN}(?:(?:over|on|upon|by|after|to|for|in|against|versus"
    rf"|vs){_SCALE_JOIN}(?P=period)|to{_SCALE_JOIN}date)\b"
)
# After a blank or a filler a measure word can also open another phrase of its own: a
# determiner, a pronoun, a title, "of" or "number" follows it ("6, page the doctor"). A
# capital or a hyphen makes the word a name or part of one ("US bonds", "A-rated bonds"),
# and "a day a week" is a rate.
_OWN_PHRASE = (
    rf"{_MEASURE}{_SCALE_GAP}(?:(?:(?:numbers?|no\.?){_SCALE_GAP}|\#)(?:\d|one\b)"
    rf"|(?-i:an?\b(?!{_SCALE_GAP}{_MEASURE})|(?:any|every|some)(?:one|body)?|the|this|that"
    r"|these|those|each|my|your|his|her|its|our|their|me|him|them|us|it|you|[Dd]r|[Mm]rs?|Ms"
    r"|of)\b(?![-\u2010\u2011/]\w))"
)
# What follows a number that is the size in a measure ("10" in "10-year loans").
_HYPHEN_MEASURE = re.compile(
    rf"(?<=\d)[-\u2010\u2011](?!{_PERIODS}){_MEASURE}", re.ASCII | re.IGNORECASE
)
_BLANK_MEASURE = re.compile(
    rf"(?:(?<=\d){_SCALE_GAP}|{_FILLERS})(?!{_PERIODS}|{_REFERENCE}|{_OWN_PHRASE}){_MEASURE}",
    re.ASCII | re.IGNORECASE,
)
# The same measure in any form ("5 pages", "3 feet").
_ANY_MEASURE = rf"(?!{_PERIODS})(?P<measure>feet|{'|'.join(sorted(MEASURES))})s?\b"
_TIE = re.compile(
    rf"(?:(?<=\d)[-\u2010\u2011]|(?:(?<=\d){_SCALE_GAP}|{_FILLERS})(?!{_REFERENCE}|{_OWN_PHRASE}))"
    rf"{_ANY_MEASURE}",
    re.ASCII | re.IGNORECASE,
)
# The other text can tie the number to a measure word next to it whatever follows the two.
_MEASURE_NEXT = re.compile(
    rf"(?:(?<=\d){_SCALE_JOIN}|{_FILLERS}){_ANY_MEASURE}", re.ASCII | re.IGNORECASE
)
# A measure word before the next number, in the same turn: the other text can tie it to the
# number before ("five five, page reports" cleaned to "five five-page reports").
_MEASURE_LATER = re.compile(rf"(?:(?!\n\s*\n)\D)*?\b{_ANY_MEASURE}", re.ASCII | re.IGNORECASE)
# The end of a calendar year said twice, and the word that goes with a year across a
# blank ("2020 year end"). "2,000" and "2020 year old" hold no year.
_YEAR_TWICE = re.compile(
    rf"(?P<when>\b(?:in|since|by|during|until|till|from|after|before|through){_SCALE_GAP}"
    rf"(?:[a-z]+{_SCALE_GAP})?)?"
    r"(?P<year>(?:19|20)\d\d)(?:[ \t,/-]+(?P=year))+,*\Z",
    re.ASCII | re.IGNORECASE,
)
_YEARS_SHOWN = 48
_CALENDAR_WORD = re.compile(
    rf"(?:{_SCALE_GAP}|{_FILLERS})(?:day|week|month|year)\b(?!{_SCALE_JOIN}old\b)",
    re.ASCII | re.IGNORECASE,
)
# The one phrase in which "two thousand" said twice is a year: anywhere else it is a count.
_PERIOD_END = re.compile(
    rf"(?:{_SCALE_GAP}|{_FILLERS})(?:month|year){_SCALE_JOIN}end\b", re.ASCII | re.IGNORECASE
)
_SCALE_WORD = rf"{_SCALE_JOIN}(?P<scale>(?ai:hundred|thousand|million|billion|trillion))\b"
# `digitize` reads a bare "hundred" after a number across blanks only, so it gets a
# blank for that hyphen, also after a decimal in words ("two point five-hundred").
# Inside the decimal a spaced hyphen is a pause ("two point - five-hundred"), as
# `digitize` reads it. Without the possessive "++", a run of blanks takes time
# exponential in its length.
_HUNDRED_HYPHEN = re.compile(
    rf"(\d|\b(?ai:point)(?:{_SCALE_JOIN}++"
    r"(?ai:zero|oh|one|two|three|four|five|six|seven|eight|nine))+)"
    r"([-\u2010\u2011])(?=(?ai:hundred)\b)"
)
_DECIMAL_END = re.compile(r"\d\.\d+\Z")
_UNIT = (
    rf"(?:(?P<gap>{_SCALE_GAP}|(?P<hyphen>[-\u2010\u2011]))"
    rf"(?P<unit>(?i:dollars?|bucks|percent|per(?:{_SCALE_GAP}|[-\u2010\u2011])cent))\b)"
)
_AMOUNT = re.compile(
    rf"(?P<sign>{_SIGN})?(?P<currency>{_CURRENCY})?(?P<number>\d[\d,]*(?:\.\d+)?)"
    rf"(?:(?P<suffix>{_SUFFIXES}|(?(currency)T|(?!)))(?![A-Za-z])|{_SCALE_WORD})?"
    rf"{_UNIT}?"
)
# A written ".5%" is "0.5%". Only a decimal that `_AMOUNT` or a percent sign
# gives a unit takes the zero: a bare ".45" (a caliber) stays as it is.
_BARE_POINT = re.compile(
    r"(?<![^\W_])(?<![.,])(?=\.\d+"
    rf"(?: ?%|(?:(?:{_SUFFIXES})(?![A-Za-z])|{_SCALE_WORD})?{_UNIT}"
    rf"|{_SCALE_JOIN}(?ai:million|billion|trillion)\b|(?:M|B|bn)(?![A-Za-z])))"
)
# The blank, if any, between a currency symbol and the point of an amount with no zero.
_NO_ZERO = re.compile(r"(?<=[$€£])( ?)(?=\.\d)")
# The unit in words of an amount of money or an hour, across all that cleanup can drop before it.
_UNIT_IN_WORDS = (
    rf"(?:{_SCALE_GAP}|[,\u2010\u2011-]|{_FILLER}\b"
    r"|(?P<cut>[^\W\d_]++)[-\u2010\u2011][ \t,]*+(?=(?P=cut))){0,20}+"
    r"(?:(?P<cent>cents?\b|¢)|(?P<pence>pence\b)|(?P<euro>euros?\b)|(?P<pound>pounds?\b)"
    r"|(?P<dollar>(?:dollar|buck)s?\b)|(?P<clock>o['\u2019]clock\b|[ap]\.?m\b))"
)
_UNIT_AFTER = re.compile(_UNIT_IN_WORDS, re.IGNORECASE)
# The forms in digits of a number with each unit: {0} is the number, {1} a hundredth of it.
_FORMS = {
    "cent": ("${1}", "€{1}"),
    "pence": ("£{1}",),
    "euro": ("€{0}",),
    "pound": ("£{0}",),
    "dollar": ("${0}",),
    "clock": ("{0}:00",),
}
# `digitize` leaves a "one" or an "a" before most of these units in words.
_ONE_UNIT = re.compile(rf"\b(?:one|an?)(?={_UNIT_IN_WORDS})", re.IGNORECASE)
_NO_UNIT = re.compile(r"(?P<minus>-?)(?P<digits>\d+(?:\.\d+)?)")
_MULTIPLIERS = {
    "hundred": 100,
    "k": 1_000,
    "thousand": 1_000,
    "m": 1_000_000,
    "million": 1_000_000,
    "b": 1_000_000_000,
    "bn": 1_000_000_000,
    "billion": 1_000_000_000,
    "t": 1_000_000_000_000,
    "trillion": 1_000_000_000_000,
}


class CleanupRequest(BaseModel):
    """Everything the prompts are rendered from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turns: list[Turn]
    speaker_key: dict[str, str] = Field(default_factory=dict)
    glossary: dict[str, str] = Field(default_factory=dict)
    context: str | None = None


# Why a reply was set aside, one name per rule, in the order the rules are
# checked.
MalformedCause = Literal[
    "max_tokens",
    "outside_text",
    "foreign_id",
    "repeated_id",
    "missing_id",
    "out_of_order",
    "wordless",
    "short",
]


class MalformedChunk(BaseModel):
    """A chunk whose reply was set aside, with the first rule the reply broke."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk: int
    cause: MalformedCause


class CleanResult(BaseModel):
    """The cleaned text and what producing it cost and risked."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    completions: list[Completion]
    # Chunks whose reply was not well formed, in order: each keeps its input
    # text, uncleaned.
    malformed_chunks: list[MalformedChunk] = Field(default_factory=list)
    # Turns a well-formed reply returned empty, which leave no line.
    emptied_turns: int = 0
    # Speaker labels a well-formed reply wrote inside a turn, dropped: the
    # input names the speaker.
    stripped_labels: int = 0
    # Each turn that left a line, with that line's text, in order. A turn cut
    # to fit a chunk is kept once per piece, each piece with the turn's times.
    kept: tuple[tuple[Turn, str], ...] = ()

    @property
    def chunks(self) -> int:
        """How many chunks were sent: one completion each."""
        return len(self.completions)

    @property
    def truncated_chunks(self) -> list[int]:
        """Indexes of the chunks whose reply was set aside."""
        return [item.chunk for item in self.malformed_chunks]


class NumberDiff(BaseModel):
    """Numeric tokens that did not survive cleanup, and ones it invented.

    Entries are normalized tokens ("$10000", "6:30"). `missing` holds values
    `after` lacks entirely, each repeated as often as `before` carried it;
    `reduced` holds, once each, values `after` keeps but fewer times;
    `added` holds each surplus copy `after` carries.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    missing: list[str] = Field(default_factory=list)
    # Cleanup merging a restated phrase keeps the value once; that is a
    # fidelity signal, not a lost number.
    reduced: list[str] = Field(default_factory=list)
    added: list[str] = Field(default_factory=list)
    # How many the input carried. An empty `missing` over a `checked` of zero is
    # no evidence; over a count it is a check that ran and found nothing.
    checked: int = 0

    @property
    def drifted(self) -> bool:
        """Whether a number did not survive, or cleanup invented one.

        A count drop alone is a merged restatement. A value `after` carries
        that `before` lacks is invented, with or without a loss beside it
        ("about half" to "about 50%"), so it fails like a missing value.
        """
        return bool(self.missing) or bool(self.added)


class CleanupBackend(Protocol):
    """One completion per chunk. `clean` needs nothing else from a model."""

    def complete(self, system: str, user: str) -> Completion:
        """Answer `user` under the instructions in `system`.

        Raises:
            ExternalServiceError: the backend failed, or replied unusably.

        """
        ...


def final_speakers(request: CleanupRequest) -> list[str]:
    """Labels the user prompt will carry, in order of first appearance."""
    return list(
        dict.fromkeys(request.speaker_key.get(turn.speaker, turn.speaker) for turn in request.turns)
    )


def render_system_prompt(request: CleanupRequest) -> str:
    """Build the system prompt: the rules, then the request's labeled sections.

    Args:
        request: Turns, relabel key, glossary and optional context.

    Returns:
        The prompt text. The relabel key is never handed over as a substitution
        to perform — only the final labels appear, because `render_user_prompt`
        has already applied the key.

    """
    sections = [SYSTEM_PROMPT]
    speakers = final_speakers(request)
    if speakers:
        listed = "\n".join(f"- {name}" for name in speakers)
        sections.append(f"Speakers, as the turns name them:\n{listed}")
    if request.glossary:
        listed = "\n".join(
            f'- "{wrong}" is written as "{right}"' for wrong, right in request.glossary.items()
        )
        sections.append(f"Glossary of ASR garbles to correct:\n{listed}")
    if request.context:
        sections.append(
            "Background on this recording, to disambiguate what you hear. Never add "
            f"any of it to the transcript:\n{request.context.strip()}"
        )
    return "\n\n".join(sections) + "\n"


def render_user_prompt(
    request: CleanupRequest, *, prior_tail: str | None = None, first_id: int = 1
) -> str:
    """Render each turn as `<t id=N speaker="Label">text</t>`, relabel key applied.

    Args:
        request: Turns to clean, with the relabel key to apply to them.
        prior_tail: Already-cleaned text closing the previous chunk, so the
            model can pick up mid-thought without being asked to repeat it. It
            carries no id, so nothing the reply says under an id can be it.
        first_id: Id of the first turn: ids number every turn of the recording
            from 1, so a later chunk starts where the one before it stopped.

    Returns:
        The user prompt text. Text is escaped as in XML, so no turn's words can
        open or close a tag, and a `"` in a label cannot end its attribute.

    """
    body = "\n\n".join(
        f'<t id={turn_id} speaker="{_escape(turn_label(request, turn), quote=True)}">'
        f"{_escape(turn.text)}</t>"
        for turn_id, turn in enumerate(request.turns, start=first_id)
    )
    if prior_tail:
        return f"{PRIOR_TAIL_HEADER}\n\n{_escape(prior_tail.strip())}\n\n{body}\n"
    return f"{body}\n"


def turn_label(request: CleanupRequest, turn: Turn) -> str:
    """The label `turn` is written under: its speaker, renamed by the relabel key."""
    return request.speaker_key.get(turn.speaker, turn.speaker)


def _escape(text: str, *, quote: bool = False) -> str:
    # Only `"` needs escaping inside the attribute; escaping `'` there too would
    # show "O'Brien" to the model as "O&#x27;Brien".
    escaped = html.escape(text, quote=False)
    return escaped.replace('"', "&quot;") if quote else escaped


def _word_cut(text: str, words: Sequence[re.Match[str]], ceiling: int) -> int:
    """The index to cut `words` of `text` at, at most `ceiling`, that falls inside no spoken number.

    A cut inside "twenty | five" leaves "20" and "5" where the transcript says
    "25", and the number check reports a faithful cleanup as changed. A cut
    holds when the number check finds the same values in the two sides as in
    the text uncut, so a unit, a sign or a spaced symbol stays with its number
    ("twenty five | dollars", "minus | five", "$ | twenty"), and a repeat it
    could count once stays in one piece. It reads the text as written, since a line
    break already parts "twenty" from a "five" after it. The piece is read from
    its first word: read from inside a value, its end can read differently
    ("point one four ... nine | thirty" as "9:30"). The digitized text has to
    stay the same as well: the number check reads a lone "one" as no value, so
    it alone would pass "one | hundred". The cut moves back to the value's
    first word; a value longer than the ceiling is still cut.
    """

    def parts_nothing(cut: int, stop: int) -> bool:
        first, left, right, last = (
            words[0].start(),
            words[cut - 1].end(),
            words[cut].start(),
            words[stop - 1].end(),
        )
        whole, before, after = text[first:last], text[first:left], text[right:last]
        # A false start reads as a value of its own: the number check takes it
        # as said on either side of a cut, and a cut after it lets the value it
        # starts fit a piece whole.
        values = [spoken_values(part) for part in (whole, before, after)]
        # A repeat also stays whole where it is the size in a measure: the paragraph
        # break of a cut parts the two, and the number check then reads one more value.
        for is_size in (_is_size, _never_size):
            spoken, head, tail = (
                _value_tokens(part, false_starts=False, is_size=is_size) for part in values
            )
            if spoken != head + tail:
                return False
        return digitize(whole) == digitize(before) + text[left:right] + digitize(after)

    def parts_day(cut: int, stop: int) -> bool:
        if not _MONTH_LAST.search(words[cut - 1].group()):
            return False
        after = _marked_values(text[words[cut].start() : words[stop - 1].end()])
        return bool(WORD_ORDINAL.match(after) or WRITTEN_DAY.match(f"May {after}"))

    def beyond(stop: int) -> int:
        return min(stop + _NUMBER_WINDOW, len(words))

    # The number check reads a day only beside its month, but a cut there parts no value.
    after_month: int | None = None
    for cut in range(ceiling, 0, -1):
        stop = beyond(cut)
        # The window ends where it parts no value either: a value it cuts short
        # can read as a repeat of the one before the cut.
        while stop < len(words) and not parts_nothing(stop, beyond(stop)):
            stop = beyond(stop)
        if parts_nothing(cut, stop):
            if not parts_day(cut, stop):
                return cut
            after_month = after_month or cut
    return after_month or ceiling


def _split_turn(turn: Turn, max_words: int) -> list[Turn]:
    """Cut a turn over `max_words` into pieces under it, each keeping the label."""
    text = turn.text
    if len(text.split()) <= max_words:
        return [turn]
    bounds = [0, *(end for gap in _SENTENCE_BREAK.finditer(text) for end in gap.span()), len(text)]
    pieces: list[list[re.Match[str]]] = [[]]
    for start, end in zip(bounds[::2], bounds[1::2], strict=True):
        words = list(_NON_SPACE.finditer(text, start, end))
        if len(pieces[-1]) + len(words) <= max_words:
            pieces[-1].extend(words)
            continue
        # A sentence over the ceiling on its own, or text with no sentence
        # punctuation at all, can only be cut between words.
        while len(words) > max_words:
            cut = _word_cut(text, words, max_words)
            pieces.extend([words[:cut], []])
            words = words[cut:]
        pieces.append(words)
    # A piece keeps the turn's own text between its words: a line break inside
    # it still parts the values on either side.
    return [
        turn.model_copy(update={"text": text[piece[0].start() : piece[-1].end()]})
        for piece in pieces
        if piece
    ]


def _word_count(turns: Iterable[Turn]) -> int:
    return sum(len(turn.text.split()) for turn in turns)


def chunk_turns(turns: Sequence[Turn], *, max_words: int = DEFAULT_CHUNK_WORDS) -> list[list[Turn]]:
    """Group turns into chunks of at most `max_words` words.

    Args:
        turns: Turns in transcript order.
        max_words: Word ceiling per chunk.

    Returns:
        Chunks in transcript order, split on turn boundaries. A turn longer than
        `max_words` is first cut between sentences, or between words where a
        sentence alone is too long, into pieces that each keep its label.

    """
    chunks: list[list[Turn]] = []
    current: list[Turn] = []
    words = 0
    for turn in (piece for whole in turns for piece in _split_turn(whole, max_words)):
        length = len(turn.text.split())
        if current and words + length > max_words:
            chunks.append(current)
            current = []
            words = 0
        current.append(turn)
        words += length
    if current:
        chunks.append(current)
    return chunks


def label_prefix(paragraph: str, labels: Sequence[str]) -> str:
    """The `Label:` prefix opening `paragraph`'s first line, as written, or ""."""
    first_line = paragraph.split("\n", 1)[0]
    return first_line[: len(first_line) - len(strip_speaker_labels(first_line, labels))]


def _prior_tail(text: str, labels: Sequence[str]) -> str | None:
    paragraphs = [block.strip() for block in _PARAGRAPH_BREAK.split(text.strip()) if block.strip()]
    if not paragraphs:
        return None
    reply = "\n\n".join(paragraphs)
    first = max(len(paragraphs) - _PRIOR_TAIL_PARAGRAPHS, 0)
    start = sum(len(paragraph) + 2 for paragraph in paragraphs[:first])
    words = list(_NON_SPACE.finditer(reply, start))
    if len(words) > _PRIOR_TAIL_WORDS:
        start = words[-_PRIOR_TAIL_WORDS].start()
    line_start = reply.rfind("\n", 0, start) + 1
    own = label_prefix(reply[line_start:], labels)
    # Starting on or inside its own line's label, the tail keeps that label whole.
    if start < line_start + len(own):
        return reply[line_start:]
    # Only the first line of a turn is labeled, so a tail that opens mid-turn
    # takes the label of the last labeled line before it.
    label = own or next(
        (
            prefix
            for line in reversed(reply[:line_start].split("\n"))
            if (prefix := label_prefix(line, labels))
        ),
        "",
    )
    return f"{label.rstrip()} {reply[start:]}" if label else reply[start:]


def folded_words(text: str) -> list[tuple[str, int]]:
    """Each word lowercased to its letters and digits, with the offset it ends at.

    A copy-edit re-cases and re-punctuates, so only this much of a word says
    whether two passages are the same words. Punctuation alone folds to nothing
    and is not a word.
    """
    return [
        (folded, match.end())
        for match in _NON_SPACE.finditer(text)
        if (folded := _NOT_ALNUM.sub("", match.group().lower()))
    ]


@dataclass(frozen=True)
class _Reply:
    """A well-formed reply's text for each turn of its chunk, in input order."""

    # Labels dropped, trimmed; "" for a turn returned empty.
    texts: list[str]
    stripped_labels: int


def _read_reply(
    completion: Completion,
    chunk: Sequence[Turn],
    ids: range,
    labels: Sequence[str],
    *,
    apply_ratio: bool,
) -> _Reply | MalformedCause:
    # Nothing of a reply that breaks a rule is read: which of its words are
    # which turn's would be a guess, and a wrong guess loses or doubles speech.
    if completion.stop_reason == "max_tokens":
        return "max_tokens"
    if _TAG.sub("", completion.text).strip():
        return "outside_text"
    matches = list(_TAG.finditer(completion.text))
    broken = _id_rule([match.group("id") for match in matches], ids)
    if broken is not None:
        return broken
    texts: list[str] = []
    stripped = 0
    for match, turn in zip(matches, chunk, strict=True):
        # The input names the speaker. A label written inside the turn, read in
        # place, would pass for a change of speaker at that line, and one can
        # stand behind another, so labels go until none opens a line.
        text, count = html.unescape(match.group("text") or ""), 1
        # A label the input turn itself opens with is that turn's speech, not
        # one the reply added: returned in place, it stays and is not counted.
        own = label_prefix(turn.text.lstrip(), labels)
        indent = len(text) - len(text.lstrip())
        kept_head = text[: indent + len(own)] if own and text[indent:].startswith(own) else ""
        text = text[len(kept_head) :]
        while count:
            text, count = _strip_labels(text, labels)
            stripped += count
        texts.append(_paragraphs(kept_head + text))
    # A chunk of fillers alone is held to these too: a filler can be a glossary
    # term, and a chunk with no words to keep would accept any reply at all.
    words = sum(len(text.split()) for text in texts)
    if not words:
        return "wordless"
    if apply_ratio and words < _TRUNCATION_RATIO * _word_count(chunk):
        return "short"
    return _Reply(texts=texts, stripped_labels=stripped)


def _id_rule(digits: list[str], ids: range) -> MalformedCause | None:
    """The first id rule the returned `digits` break: each of `ids` once, in order, and no other."""
    try:
        returned = [int(turn_id) for turn_id in digits]
    except ValueError:
        # More digits than int() reads: no id of a chunk is that long.
        return "foreign_id"
    if any(turn_id not in ids for turn_id in returned):
        return "foreign_id"
    if len(set(returned)) < len(returned):
        return "repeated_id"
    if len(returned) < len(ids):
        return "missing_id"
    if returned != list(ids):
        return "out_of_order"
    return None


def _paragraphs(text: str) -> str:
    return "\n\n".join(block.strip() for block in _PARAGRAPH_BREAK.split(text) if block.strip())


def clean(
    request: CleanupRequest,
    backend: CleanupBackend,
    *,
    max_words: int = DEFAULT_CHUNK_WORDS,
) -> CleanResult:
    """Clean a transcript one chunk at a time.

    A chunk's text is rebuilt from its reply's turns, in input order and under
    the input's labels, only when the reply is well formed. Any other reply is
    set aside whole and the chunk keeps its input text, so no reply can lose or
    repeat a word of the input, or mix cleaned and uncleaned turns in a chunk.

    Args:
        request: Turns to clean, with the relabel key, glossary and context.
        backend: Model to send each chunk to.
        max_words: Word ceiling per chunk.

    Returns:
        The joined cleaned text, one `Completion` per chunk, each chunk whose
        reply was set aside with the first rule that reply broke, what the
        well-formed replies returned empty or labeled, and each turn that
        left a line, with that line's text. A set-aside chunk is
        reported, not retried: re-splitting it is the caller's decision.

    Raises:
        ExternalServiceError: the backend failed on a chunk.

    """
    system = render_system_prompt(request)
    labels = final_speakers(request)
    # A reply can write the label a turn had before the key renamed it.
    strip = [*labels, *(turn.speaker for turn in request.turns)]
    # Decided once for the transcript, never per chunk, so a small chunk size
    # cannot switch the check off for every chunk at once.
    apply_ratio = _word_count(request.turns) >= _RATIO_FLOOR_WORDS
    completions: list[Completion] = []
    malformed: list[MalformedChunk] = []
    emptied = 0
    stripped = 0
    kept: list[tuple[Turn, str]] = []
    prior_tail: str | None = None
    first_id = 1
    for index, chunk in enumerate(chunk_turns(request.turns, max_words=max_words)):
        ids = range(first_id, first_id + len(chunk))
        first_id = ids.stop
        section = request.model_copy(update={"turns": chunk})
        completion = backend.complete(
            system, render_user_prompt(section, prior_tail=prior_tail, first_id=ids.start)
        )
        completions.append(completion)
        reply = _read_reply(completion, chunk, ids, strip, apply_ratio=apply_ratio)
        if isinstance(reply, _Reply):
            texts = reply.texts
            emptied += texts.count("")
            stripped += reply.stripped_labels
        else:
            malformed.append(MalformedChunk(chunk=index, cause=reply))
            texts = [_paragraphs(turn.text) for turn in chunk]
        chunk_kept = [(turn, text) for turn, text in zip(chunk, texts, strict=True) if text]
        chunk_lines = [f"{turn_label(request, turn)}: {text}" for turn, text in chunk_kept]
        kept += chunk_kept
        prior_tail = _prior_tail("\n\n".join(chunk_lines), labels)
    return CleanResult(
        text="\n\n".join(f"{turn_label(request, turn)}: {text}" for turn, text in kept) + "\n",
        completions=completions,
        malformed_chunks=malformed,
        emptied_turns=emptied,
        stripped_labels=stripped,
        kept=tuple(kept),
    )


def _normalize(token: str) -> str:
    # Thousands separators, an inserted space and a trailing period are
    # typography, not value: "$ 1,234.56." and "$1234.56" have to compare equal.
    plain = token.replace(",", "").replace(" ", "").rstrip(".,")
    # Only the time branch produces a colon, and an hour keeps its value when a
    # copy-edit drops its leading zero.
    if ":" in plain:
        hour, _, minute = plain.partition(":")
        return f"{hour.lstrip('0') or '0'}:{minute}"
    sign = "-" if plain[0] in "-\N{MINUS SIGN}" else ""
    plain = plain.removeprefix(plain[0]) if sign else plain
    plain = plain.removeprefix("US") if plain.startswith("US$") else plain
    # Money and a percentage have no dotted-time reading, so "$5.00" is "$5";
    # a bare "10.30" keeps its zero, since it may be a time written with a dot.
    if not plain[0].isdigit() or plain.endswith("%"):
        plain = _FRACTION_ZEROS.sub(lambda zeros: zeros.group(1).rstrip("."), plain)
    return f"{sign}{plain}"


def _fold_amount(match: re.Match[str]) -> str:
    sign, currency, number, suffix, scale, hyphen, unit = match.group(
        "sign", "currency", "number", "suffix", "scale", "hyphen", "unit"
    )
    multiplier = suffix or scale
    # "a few hundred-dollar bills" counts bills of a 100, not a "$100"; "a few
    # 100 million-dollar homes" holds one larger number, which keeps its unit.
    bare_100 = number == "100" and multiplier is None
    if hyphen and bare_100 and ends_in_quantifier(match.string[: match.start()]):
        unit = None
    if multiplier is None and unit is None:
        return match.group()
    if multiplier is not None:
        factor = _MULTIPLIERS[multiplier.lower()]
        # Room for every digit of the product: the caller's precision would
        # round "$2.001T" to the amount of "$2T".
        exact = Context(prec=len(number) + len(str(factor)))
        value = exact.multiply(Decimal(number.replace(",", "")), factor)
        number = f"{exact.normalize(value):f}"
        if unit is None and len(number) <= _DAY_DIGITS:
            number += _SCALED
    unit = (unit or "").lower()
    if unit.startswith("per"):
        return f"{sign or ''}{currency or ''}{number}%"
    # A hyphen or a no-break space makes one word of a price. It is marked, so
    # "1-dollar, 1.50-dollar" does not read as a false start and its longer value.
    whole = _ONE_WORD if unit and match.group("gap") != " " else ""
    if unit:
        currency = currency or "$"
    return f"{sign or ''}{currency or ''}{number}{whole}"


def _join_hundreds(text: str) -> str:
    """Put a blank for each hyphen that joins "hundred" to the number it sizes."""
    pieces = _HUNDRED_HYPHEN.split(text)
    for index in range(2, len(pieces), 3):
        before, number = pieces[index - 2 : index]
        # Only `digitize` tells a decimal's "point" from a noun, after which
        # "zero-hundred" is a range ("at this point zero-hundred dollars").
        if number.isdecimal() or _DECIMAL_END.search(digitize(before + number)):
            pieces[index] = " "
    return "".join(pieces)


def spoken_values(text: str) -> str:
    """Rewrite every value in `text` to the one form both sides are compared in."""
    return _marked_values(text).replace(_SCALED, "")


def _marked_values(text: str) -> str:
    """`spoken_values`, with `_SCALED` after each number it stands for."""
    # One blank between words, so the sign rule's fixed-width look-behinds see
    # "plus  or minus" as the tolerance it is.
    joined = _join_hundreds(re.sub(f"[{_ONE_WORD}{_SCALED}]", "\ufffd", text))
    spaced = _BLANKS.sub(" ", digitize(joined))
    zeroed = _BARE_POINT.sub("0", spaced)
    return _SPOKEN_SIGN.sub("-", _AMOUNT.sub(_fold_amount, zeroed))


def _scale(token: str) -> int:
    """The scale of a number's whole part: 0 below a thousand, 1 thousand, 2 million."""
    return (len(re.sub(r"\D", "", token.partition(".")[0])) - 1) // 3


def _begins(start: str, value: str) -> bool:
    """Whether `value` can be the number a speaker began as `start`.

    A trillion is begun only by its count ("2, 2 trillion"): "$2B, $2T" is two
    amounts, though written out in zeros the second begins with the first. Below
    a trillion an amount of a thousand or more is likewise no start of one at
    another scale ("$20M, $2B"), while the same scale ("$2M, $200M") or a count
    below a thousand ("86, 86 million") can be. When neither is a round thousand
    they can be one account number, begun anywhere.
    """
    if start.endswith("000") or value.endswith("000"):
        scale = _scale(value)
        if scale < _TRILLION_SCALE and _scale(start) not in (0, scale):
            return False
        value = _AFTER_TRILLIONS.sub("", value)
    return value.startswith(start)


def _is_size(digits: str, end: int) -> bool:
    """Whether the repeat ending there is the size in a measure, so no stutter."""
    if _HYPHEN_MEASURE.match(digits, end):
        return True
    if _BLANK_MEASURE.match(digits, end) is None:
        return False
    # A blank ties a number less than a hyphen: the repeat can be a calendar year.
    year = _YEAR_TWICE.search(digits, max(0, end - _YEARS_SHOWN), end)
    if year is None:
        return True
    if year["year"].endswith("00"):
        return _PERIOD_END.match(digits, end) is None
    return year["when"] is None and _CALENDAR_WORD.match(digits, end) is None


def _never_size(_digits: str, _end: int) -> bool:
    return False


@dataclass(frozen=True)
class _Number:
    """A number in a text, and whether it says the number before it again."""

    value: str
    start: int
    end: int
    repeats: bool


def _is_suffixed(digits: str, number: re.Match[str]) -> bool:
    """Whether the number is an ordinal from 1st to 99th in digits."""
    suffix = _SUFFIX.match(digits, number.end())
    return suffix is not None and f"{number[0]}{suffix[0]}".lower() in ORDINAL_WORDS


# One comparison reads each of its two texts many times.
@lru_cache(maxsize=2)
def _numbers(digits: str) -> tuple[_Number, ...]:
    numbers: list[_Number] = []
    for match in _NUMERIC_TOKEN.finditer(digits):
        value = _normalize(match.group())
        repeats = (
            bool(numbers)
            and numbers[-1].value == value
            and _STUTTER_GAP.fullmatch(digits, numbers[-1].end, match.start()) is not None
            # The first number counts the second ("3 3rd-party loans").
            and not _is_suffixed(digits, match)
        )
        numbers.append(_Number(value, match.start(), match.end(), repeats))
    return tuple(numbers)


def _value_tokens(
    digits: str, *, false_starts: bool = True, is_size: Callable[[str, int], object] = _is_size
) -> list[str]:
    tokens: list[str] = []
    previous_end = 0
    for number in _numbers(digits):
        token = number.value
        # Speech disfluency repeats a value ("six, six, six"); cleanup removing
        # the stutter is not a dropped number, so a repeat counts once. Not before a
        # measure: in "ten ten-year loans" the first number counts the loans.
        stutter = number.repeats and not is_size(digits, number.end)
        # A false start of the value said next ("86, 86,400") is a stutter of
        # its leading part: the longer value stands for both, but only when it
        # adds two or more characters to the number ("2, 25%" is two values).
        false_start = (
            false_starts
            and bool(tokens)
            and len(token.removesuffix("%")) >= len(tokens[-1]) + 2
            and _begins(tokens[-1], token)
            and _FALSE_START_GAP.fullmatch(digits, previous_end, number.start) is not None
            and not digits.startswith(_ONE_WORD, number.end)
        )
        if false_start:
            tokens[-1] = token
        elif not stutter:
            tokens.append(token)
        previous_end = number.end
    return tokens


def verify_numbers(
    before: str, after: str, *, glossary: Mapping[str, str] | None = None
) -> NumberDiff:
    """Compare the numeric tokens of two texts, with multiplicity.

    Args:
        before: Text as spoken.
        after: Text as cleaned.
        glossary: Wrong to right. Right after an ordinal, a wrong side counts as the
            first word of its right side.

    Returns:
        Tokens `before` carries that `after` lacks entirely (missing), tokens
        `after` keeps fewer times (reduced), and surplus tokens `after`
        carries (added), each in order of first appearance, with how many
        `before` carried in all. Two "10" in and one out reports "10"
        reduced; two in and none out reports two missing.

    """
    before = part_counted_halves(before, after)
    # "$.50" stands for ".50 dollars", and also for "fifty cents", whose number is a
    # 50 with no unit: of the two readings the one that differs less was meant.
    zeroed = [_NO_ZERO.sub(r"\g<1>0", text) for text in (before, after)]
    entries = _glossary_entries(glossary or {})
    compared = _compare(*zeroed, glossary=entries)
    # A repeat hides no copy here. The copies are no part of the choice, which would favor the
    # reading that hides more of them.
    fewer, more = _changed_copies(compared.said, compared.kept)
    if zeroed != [before, after]:
        bare = _compare(before, after, glossary=entries).diff()
        differs, differs_bare = (
            len(diff.missing + diff.reduced + diff.added) for diff in (compared.diff(), bare)
        )
        if differs_bare < differs:
            return _with_copies(bare, replace(compared, lost=fewer, new=more).diff())
    return replace(compared, lost=compared.lost | fewer, new=compared.new | more).diff()


def _tie(digits: str, number: _Number, *, hyphen: bool = False) -> re.Match[str] | None:
    """The measure word the number stands before, unless it is a stutter.

    With `hyphen`, only where a hyphen joins the two.
    """
    tie = _TIE.match(digits, number.end)
    if tie is None or (number.repeats and not _is_size(digits, number.end)):
        return None
    return None if hyphen and digits[number.end] not in "-\u2010\u2011" else tie


def _ties(digits: str, *, hyphen: bool = False) -> Counter[tuple[str, str]]:
    """How often each value stands before each measure word, as `_tie` finds them."""
    return Counter(
        (number.value, _measure(tie))
        for number in _numbers(digits)
        if (tie := _tie(digits, number, hyphen=hyphen)) is not None
    )


def _measure(match: re.Match[str]) -> str:
    word = match["measure"].lower()
    return "foot" if word == "feet" else word


def _measures_after(digits: str, end: int, *, later: bool) -> Iterator[str]:
    """The measure word next to the number ending there, or with `later` each one after it."""
    pattern = _MEASURE_LATER if later else _MEASURE_NEXT
    while (word := pattern.match(digits, end)) is not None:
        yield _measure(word)
        end = word.end()


def _phrases(digits: str) -> dict[tuple[str, str], list[_Number]]:
    """The numbers of each value by the first measure word after them in the turn, in order."""
    phrases: dict[tuple[str, str], list[_Number]] = {}
    for number in _numbers(digits):
        measure = next(_measures_after(digits, number.end, later=True), None)
        if measure is not None:
            phrases.setdefault((number.value, measure), []).append(number)
    return phrases


def _twins(text: str, other: str) -> dict[int, _Number]:
    """The number of `other` in the same phrase, for the end of each number in `text`.

    Cleanup keeps the order of what was said. So where both texts have a value as often
    before a measure word, the first is the first there, and so on.
    """
    theirs = _phrases(other)
    return {
        number.end: twin
        for phrase, ours in _phrases(text).items()
        if len(ours) == len(theirs.get(phrase, ()))
        for number, twin in zip(ours, theirs[phrase], strict=True)
    }


def _size_in(text: str, other: str, *, hyphen: bool = False) -> Callable[[str, int], bool]:
    """Whether a repeat in `text` can be the size in a measure where the text is `other`.

    It can where `other` ties the number of the same phrase to its measure word. Where the
    phrases do not pair up, it can where `other` ties its value to a measure word that
    follows it here: each tie that `other` has more than `text` stands for one repeat, so a
    stutter elsewhere gets none.
    With `hyphen`, the word comes next here and `other` has the hyphen: the repeat then is
    a size, also where the words alone read as a year ("2020 2020 page binders").
    """
    twins = _twins(text, other)
    left = _ties(other, hyphen=hyphen) - _ties(text)
    sizes: set[int] = set()
    for number in _numbers(text):
        if not number.repeats:
            continue
        after = _measures_after(text, number.end, later=not hyphen)
        ties = ((number.value, measure) for measure in after)
        twin = twins.get(number.end)
        if hyphen and _MEASURE_NEXT.match(text, number.end) is None:
            twin = None
        if _is_size(text, number.end):
            sizes.add(number.end)
        elif twin is not None:
            if _tie(other, twin, hyphen=hyphen) is not None:
                sizes.add(number.end)
        elif (tie := next((tie for tie in ties if left[tie] > 0), None)) is not None:
            left[tie] -= 1
            sizes.add(number.end)

    def is_size(_digits: str, end: int) -> bool:
        return end in sizes

    return is_size


def _surplus(
    digits: str,
    other: str,
    *,
    false_starts: bool,
    twice: Callable[[str, int], object] = _is_size,
) -> Counter[str]:
    """The copies of each value that `digits` carries and `other` lacks.

    A repeat before a measure can be a count or a stutter, and cleanup can part it from
    the measure or tie the two. So a copy is a surplus where every repeat counted once
    says so and no repeat that `twice` keeps in `other` covers it, or where the repeats
    that are sizes for certain say so and no repeat that can be a size in `other` covers it.
    """

    def count(text: str, is_size: Callable[[str, int], object]) -> Counter[str]:
        return Counter(_value_tokens(text, false_starts=false_starts, is_size=is_size))

    possible = count(digits, _size_in(digits, other))
    folded = (count(digits, _never_size) - count(other, _never_size)) & (
        possible - count(other, twice)
    )
    certain = count(digits, _size_in(digits, other, hyphen=True))
    return folded | (certain - count(other, _size_in(other, digits)))


@dataclass(frozen=True)
class _Ordinal:
    """An ordinal from 1st to 99th that a text has in words or in digits."""

    words: str
    start: int
    end: int
    # The word after it.
    after: str
    # Whether it needs no word after it to be told from an amount: it is in words, has a
    # suffix or ends its phrase.
    marked: bool = True
    # Whether it is the end of a longer ordinal in words ("one hundred and tenth").
    longer: bool = False
    # Whether "one" comes right before it: "one tenth" is 110th, or a count of one.
    after_one: bool = False


# A glossary entry as the check reads it: where its wrong side stands, and its right side.
_Entry = tuple[re.Pattern[str], str]


class _Reader(Protocol):
    """Reads the word after the place `end` in a text, by default through the glossary."""

    def __call__(self, text: str, end: int, *, glossary: Sequence[_Entry] = ...) -> str: ...


def _glossary_entries(glossary: Mapping[str, str]) -> list[_Entry]:
    """The entries with a word on each side, the longest wrong side first."""
    pairs = [
        (wrong.split(), right)
        for wrong, right in glossary.items()
        if _word_after(right, 0, _NEXT_IN_TURN)
    ]
    pairs.sort(key=lambda pair: len(" ".join(pair[0])), reverse=True)
    return [
        (re.compile(_WORD_GAP.join(map(re.escape, words)) + r"(?!\w)", re.IGNORECASE), right)
        for words, right in pairs
        if words
    ]


def _word_after(text: str, end: int, pattern: re.Pattern[str]) -> str:
    found = pattern.match(text, end)
    word = re.sub(r"[.\s]", "", found["word"]).lower() if found else ""
    # "3rd" and "third" follow alike.
    return ORDINAL_WORDS.get(word, word).partition(" ")[0]


def _next_word(text: str, end: int, *, pattern: re.Pattern[str], glossary: Sequence[_Entry]) -> str:
    """The word after `end`, or where a glossary entry stands there, the word it is corrected to."""
    found = pattern.match(text, end)
    if found:
        for wrong, right in glossary:
            if wrong.match(text, found.start("word")):
                return _word_after(right, 0, pattern)
    return _word_after(text, end, pattern)


def _is_after_one(text: str, start: int) -> bool:
    return _ONE_LAST.search(text, max(0, start - 12), start) is not None


def _in_words(text: str, next_word: _Reader) -> list[_Ordinal]:
    leads = {lead.end(): lead.start() for lead in LONGER_ORDINAL.finditer(text)}
    ordinals: list[_Ordinal] = []
    for found in WORD_ORDINAL.finditer(text):
        start, end = found.span()
        lead = leads.get(start)
        # A window as wide as a quantifier and a few blanks, so a long text is not read again.
        longer = lead is not None and not ends_in_quantifier(text[max(0, lead - 20) : lead])
        # "one sixty fifth" counts nothing, so only an ordinal of one word can follow a count.
        after_one = bool(found[3]) and _is_after_one(text, start)
        words = (found[3] or f"{found[1]} {found[2]}").lower()
        after = next_word(text, end)
        ordinals.append(_Ordinal(words, start, end, after, longer=longer, after_one=after_one))
    return ordinals


def _is_priced(text: str, start: int, end: int) -> bool:
    """Whether a currency sign is next to the number, across a few blanks at most."""
    signs = text[max(0, start - 9) : start].rstrip()[-1:]
    after = _SIGN_AFTER.match(text, end)
    signs += after["sign"] if after else ""
    return any(unicodedata.category(sign) == "Sc" for sign in signs)


def _in_digits(text: str, next_word: _Reader) -> list[_Ordinal]:
    ordinals: list[_Ordinal] = []
    for found in _ORDINAL_IN_DIGITS.finditer(text):
        day = found["day"]
        words = _DAY_IN_WORDS.get(int(day)) if day else ORDINAL_WORDS.get(found[0].lower())
        start, end = found.span("day" if day else 0)
        # "11st" and "May 0" are none, and "$10th" is an amount.
        if words is None or _is_priced(text, start, end):
            continue
        after = next_word(text, end)
        # A sign with no value of its own can belong to the day across a comma ("10,%"),
        # also where the glossary has a word for it.
        stands = next_word(text, end, glossary=())
        ended = _PHRASE_ENDS.match(text, end) and (not stands or any(map(str.isalnum, stands)))
        ordinals.append(
            _Ordinal(
                words,
                start,
                end,
                after,
                marked=not day or bool(ended),
                after_one=_is_after_one(text, start),
            )
        )
    return ordinals


def _plain_places(text: str, ordinals: list[_Ordinal], next_word: _Reader) -> set[tuple[str, str]]:
    """The value and the next word of each number to 99 that is no ordinal, as `places` has them."""
    starts = {ordinal.start for ordinal in ordinals}
    return {
        (words, next_word(text, found.end()))
        for found in _SHORT_NUMBER.finditer(text)
        if found.start() not in starts and (words := _DAY_IN_WORDS.get(int(found[0])))
    }


def _split(ordinals: list[_Ordinal]) -> tuple[list[_Ordinal], list[_Ordinal]]:
    """The ordinals that end no longer one, and those that may, right after a "one"."""
    whole = [ordinal for ordinal in ordinals if not ordinal.longer]
    return whole, [ordinal for ordinal in ordinals if ordinal.longer and ordinal.after_one]


def _ordinals_in_words(text: str, other: str, ours: _Reader, theirs: _Reader) -> str:
    """Put in words the ordinals that `text` has in digits and `other` in words.

    An ordinal in words is no number to the check, but the 10 of "10th" is. One is put in
    words only while `other` has more of it in words and fewer in digits: without the first
    limit an invented "10th" would go unreported, without the second a day `other` lost.
    Cleanup keeps the words and their order, so a day before a word that does not follow the
    ordinal in `other` is an amount or a time ("May 10 euros", "May 10 people"). The end of a
    longer ordinal is none of its own, but "one tenth" is where the digits keep its "one".
    Of equal ordinals the first to go in words is one before the same word as in `other`, and the
    last is one that `other` has in digits: a stutter after it ("May 10, 10 people") still folds.
    `ours` and `theirs` read the word after an ordinal in `text` and in `other`.
    """
    said, kept = _in_words(other, theirs), _in_words(text, ours)
    digits, others = _in_digits(text, ours), _in_digits(other, theirs)

    def places(ordinals: Iterable[_Ordinal]) -> Counter[tuple[str, str]]:
        return Counter((ordinal.words, ordinal.after) for ordinal in ordinals)

    def count(ordinals: Iterable[_Ordinal]) -> Counter[str]:
        return Counter(ordinal.words for ordinal in ordinals)

    whole, ones = _split(said)
    amounts = set(places(ordinal for ordinal in digits if not ordinal.marked))
    told, unchanged = places(whole) - places(kept), places(others)
    amounts -= set(told)
    amounts -= set(places(ordinal for ordinal in others if ordinal.marked))
    # Cleanup can also put a comma between the month and the amount ("In May, 10 euros").
    others_amounts = amounts | _plain_places(text, digits, ours)

    def is_day(ordinal: _Ordinal) -> bool:
        return ordinal.marked or (ordinal.words, ordinal.after) not in amounts

    def is_others_day(ordinal: _Ordinal) -> bool:
        return ordinal.marked or (ordinal.words, ordinal.after) not in others_amounts

    counted = count(ones) & count(ordinal for ordinal in digits if ordinal.after_one)
    # Cleanup can make a kept ordinal the end of a longer one ("a tenth" as "one tenth"), so
    # the words also have to be fewer with those ends counted.
    due = (count(whole) + counted - count(_split(kept)[0])) & (count(said) - count(kept))
    due &= count(filter(is_day, digits)) - count(filter(is_others_day, others))

    def rank(ordinal: _Ordinal) -> tuple[bool, bool]:
        place = (ordinal.words, ordinal.after)
        return place not in told, place in unchanged

    chosen: list[_Ordinal] = []
    for ordinal in sorted(filter(is_day, digits), key=rank):
        if due[ordinal.words]:
            due[ordinal.words] -= 1
            chosen.append(ordinal)
    pieces, start = list[str](), 0
    for ordinal in sorted(chosen, key=lambda ordinal: ordinal.start):
        pieces += (text[start : ordinal.start], ordinal.words)
        start = ordinal.end
    return "".join((*pieces, text[start:])).replace(_SCALED, "")


@dataclass(frozen=True)
class _Words:
    """The words of a text in order, the numbers among them as their values."""

    # Each with the number of its turn, or 0 where the turns do not count.
    keys: list[tuple[int, str]]
    # The offset each ends at.
    ends: list[int]
    # The numbers by their index.
    numbers: dict[int, _Number]


def _words(digits: str, *, by_turn: bool) -> _Words:
    words = _Words([], [], {})
    turn = start = 0
    for number in (*_numbers(digits), None):
        for found in _SPOKEN_WORD.finditer(digits, start, number.start if number else len(digits)):
            if found["turn"]:
                turn += by_turn
            elif found["word"]:
                words.keys.append((turn, found["word"].lower()))
                words.ends.append(found.end())
        if number:
            words.numbers[len(words.keys)] = number
            words.keys.append((turn, number.value))
            words.ends.append(number.end)
            start = number.end
    return words


def _aligned(
    ours: Sequence[tuple[int, str]], theirs: Sequence[tuple[int, str]]
) -> list[int | None]:
    """The index in `theirs` of each word of `ours`, where as many as can be keep their order.

    A row has a bit for each word of `ours`. It is 0 where the words up to that one have one
    more in common with those of `theirs` read so far than the words before it have.
    """
    places: dict[tuple[int, str], int] = {}
    for at, word in enumerate(ours):
        places[word] = places.get(word, 0) | 1 << at
    every = (1 << len(ours)) - 1
    rows = [every]
    for word in theirs:
        same = rows[-1] & places.get(word, 0)
        rows.append((rows[-1] + same | rows[-1] - same) & every)
    found: list[int | None] = [None] * len(ours)
    row = len(theirs)
    for at in reversed(range(len(ours))):
        if rows[row] >> at & 1:
            continue
        while not rows[row - 1] >> at & 1:
            row -= 1
        row -= 1
        found[at] = row
    return found


def _is_parted_size(digits: str, count: _Number, size: _Number) -> bool:
    """Whether a sentence end parts a count from its equal size, which a hyphen ties."""
    return (
        count.value == size.value
        and _SENTENCE_GAP.fullmatch(digits, count.end, size.start) is not None
        and _HYPHEN_MEASURE.match(digits, size.end) is not None
    )


def _window(found: Sequence[int | None], first: int, last: int, size: int) -> tuple[int, int, int]:
    """Where the other text can have the words from `first` to `last`: from, to, words added before.

    That is between the nearest words around them that it has. `size` is its number of words.
    """
    before, after = first - 1, last + 1
    while before >= 0 and found[before] is None:
        before -= 1
    while after < len(found) and found[after] is None:
        after += 1
    low = found[before] if before >= 0 else None
    high = found[after] if after < len(found) else None
    return 0 if low is None else low + 1, size if high is None else high, first - 1 - before


def _join_sizes(kept: str, said: str) -> str:
    """`kept` with a comma for a sentence end between a count and its equal size.

    Cleanup can write "five five page reports" as "5. 5-page reports". The comma makes the
    two a repeat, where `said` has one. A hyphen must tie the second to its measure word.
    The words of the two texts are aligned, turn by turn where both have as many turns, and
    each number of the value has to be said in its place. If one was not, no pair of that
    value is joined: a number that cleanup dropped would hide it.
    """
    if not any(_is_parted_size(kept, *pair) for pair in pairwise(_numbers(kept))):
        return kept
    turns, pieces = (len(_PARAGRAPH_BREAK.findall(text)) for text in (said, kept))
    ours, theirs = (_words(text, by_turn=turns == pieces) for text in (kept, said))
    found = _aligned(ours.keys, theirs.keys)
    dropped = Counter(number.value for number in theirs.numbers.values())
    dropped.subtract(n.value for at, n in ours.numbers.items() if found[at] is not None)
    places: dict[str, list[list[int]]] = {}
    for at, number in ours.numbers.items():
        same = places.setdefault(number.value, [])
        if same and same[-1][-1] == at - 1:
            same[-1].append(at)
        else:
            same.append([at])

    def is_said(place: list[int]) -> bool:
        """Whether `said` has as many numbers there, each stutter counted once."""
        if len(place) == 1:
            # A new number is counted as one, unless a dropped one stands for it.
            return found[place[0]] is not None or not dropped[ours.numbers[place[0]].value]
        apart = sum(not ours.numbers[at].repeats for at in place[1:])
        low, high, _ = _window(found, place[0], place[-1], len(theirs.keys))
        return any(
            theirs.keys[start : start + len(place)] == [ours.keys[at] for at in place]
            and sum(not theirs.numbers[start + at].repeats for at in range(1, len(place))) >= apart
            for start in range(low, high - len(place) + 1)
        )

    def is_said_size(place: list[int]) -> bool:
        """Whether `said` has the numbers there right before the measure word of the last."""
        pair = [ours.numbers[at] for at in place[-2:]]
        if len(pair) == 1 or not _is_parted_size(kept, *pair):
            return False
        first, measure = place[0], place[-1] + 1
        low, high, added = _window(found, first, measure, len(theirs.keys))
        phrase = ours.keys[first : measure + 1]
        ended = _SENTENCE_END.match(kept, ours.ends[measure])
        new = None
        if measure + 1 < len(found) and found[measure + 1] is None:
            new = ours.keys[measure + 1]
        # Words added before the numbers and said after them show that cleanup moved the two.
        before = ours.keys[first - added : first]
        moved = added > 0 and not set(theirs.keys[low:]).isdisjoint(before)
        for last in range(low + len(phrase) - 1 + (added if moved else 0), high):
            if theirs.keys[last + 1 - len(phrase) : last + 1] != phrase:
                continue
            # A size that ends its sentence takes no noun from the next ("five foot. Boards").
            if _SENTENCE_END.match(said, theirs.ends[last]) and not ended:
                continue
            # A word can stand for another one, if not for one of a phrase that was dropped,
            # after a size for certain ("page the doctor" has none).
            if new is None:
                if last + 1 == high:
                    return True
            elif (
                last + 1 < high
                and new not in theirs.keys[low:high]
                and _is_size(said, theirs.ends[last - 1])
            ):
                return True
        return False

    chars = list(kept)
    for value_places in places.values():
        ends: list[int] = []
        for place in value_places:
            if is_said(place):
                continue
            if not is_said_size(place):
                break
            ends.append(ours.ends[place[-2]])
        else:
            for end in ends:
                chars[end] = ","
    return "".join(chars)


def _whole_numbers(digits: str) -> Counter[str]:
    """How often a text has each value, with every repeat of it but no false start."""
    # The tokens with each repeat counted once are the numbers that repeat none, less the false
    # starts. A false start is never equal to the token after it.
    tokens = iter(_value_tokens(digits, is_size=_never_size))
    token = next(tokens, None)
    whole: Counter[str] = Counter()
    is_whole = False
    for number in _numbers(digits):
        if not number.repeats:
            is_whole = number.value == token
            if is_whole:
                token = next(tokens, None)
        whole[number.value] += is_whole
    return whole


def _forms(digits: str, number: _Number) -> tuple[str, ...]:
    """The values that a number with its unit in words has when it is written in digits."""
    unit = _UNIT_AFTER.match(digits, number.end)
    plain = _NO_UNIT.fullmatch(number.value)
    if unit is None or plain is None:
        return ()
    hundredth = f"{Decimal(plain['digits']).scaleb(-2):f}"
    return tuple(
        _normalize(plain["minus"] + form.format(plain["digits"], hundredth))
        for form in _FORMS[unit.lastgroup or ""]
    )


@dataclass(frozen=True)
class _Counted:
    """How often a text or a turn has each number."""

    plain: Counter[str] = field(default_factory=Counter)
    # Those with a unit in words, each with its forms in digits.
    worded: Counter[tuple[str, tuple[str, ...]]] = field(default_factory=Counter)


def _pair_forms(said: _Counted, kept: _Counted) -> None:
    """Count a number with its unit in words as the form in digits that the other text has more of.

    One that both texts have in words is left as it is.
    """
    for ours, theirs in ((said, kept), (kept, said)):
        for word in ours.worded:
            for form in word[1]:
                over = ours.worded[word] - theirs.worded[word]
                paired = max(0, min(over, theirs.plain[form] - ours.plain[form]))
                ours.worded[word] -= paired
                ours.plain[form] += paired


def _changed_copies(said: str, kept: str) -> tuple[Counter[str], Counter[str]]:
    """How many fewer and how many more of each value `kept` has, with every repeat counted.

    Cleanup writes no stutter, so each copy it has over what was said is new. Where both texts
    have as many numbers, it removed none either, so each copy it has fewer is lost, unless
    that is a false start. A number with its unit in words is equal to its form in digits.
    """
    said_each, kept_each = (
        Counter(number.value for number in _numbers(text)) for text in (said, kept)
    )
    fewer, more = said_each - kept_each, kept_each - said_each
    texts = [_ONE_UNIT.sub("1", text) for text in (said, kept)]
    breaks = [[found.start() for found in _PARAGRAPH_BREAK.finditer(text)] for text in texts]
    by_turn = len(breaks[0]) == len(breaks[1])
    turns: dict[int, tuple[_Counted, _Counted]] = {}
    for side, text in enumerate(texts):
        for number in _numbers(text):
            turn = bisect(breaks[side], number.start) if by_turn else 0
            counted = turns.setdefault(turn, (_Counted(), _Counted()))[side]
            if forms := _forms(text, number):
                counted.worded[number.value, forms] += 1
            else:
                counted.plain[number.value] += 1
    # Turn by turn first: "fifty cents" can be of a dollar in one turn and of a euro in the next.
    # Then across turns, since a turn that is gone and a new paragraph leave as many of them.
    whole = _Counted(), _Counted()
    for pair in turns.values():
        _pair_forms(*pair)
        for total, counted in zip(whole, pair, strict=True):
            total.plain.update(counted.plain)
            total.worded.update(counted.worded)
    _pair_forms(*whole)
    # Numbers that share a form are counted together ("a dollar", "100 cents").
    names: dict[str, tuple[str, ...]] = {}
    for value, forms in (*whole[0].worded, *whole[1].worded):
        shared = [token for name in (value, *forms) for token in names.get(name, (name,))]
        tokens = tuple(dict.fromkeys(shared))
        names.update(dict.fromkeys(tokens, tokens))
    # What still differs has changed. A count above that is a number written in its other form.
    for count, ours, theirs in ((fewer, *whole), (more, *reversed(whole))):
        change = ours.plain - theirs.plain
        left: Counter[str] = Counter()
        for (value, _), times in (ours.worded - theirs.worded).items():
            left[value] += times
        for tokens in dict.fromkeys(names.values()):
            spare = sum(count[token] - change[token] - left[token] for token in tokens)
            for token in tokens:
                surplus = max(0, min(spare, count[token] - change[token]))
                count[token] -= surplus
                spare -= surplus
    if fewer.total() != more.total():
        return Counter(), more
    return fewer & (_whole_numbers(said) - _whole_numbers(kept)), more


@dataclass(frozen=True)
class _Compared:
    """Two texts in the form they are compared in, and the values that one has more often."""

    said: str
    kept: str
    lost: Counter[str]
    new: Counter[str]

    def diff(self) -> NumberDiff:
        spoken, written = Counter(_value_tokens(self.said)), Counter(_value_tokens(self.kept))
        each = Counter(number.value for number in _numbers(self.kept))
        return NumberDiff(
            missing=[
                token for token in spoken.elements() if self.lost[token] and token not in written
            ],
            reduced=[token for token in spoken if self.lost[token] and token in written],
            added=list((each & self.new).elements()),
            checked=spoken.total(),
        )


def _with_copies(diff: NumberDiff, copies: NumberDiff) -> NumberDiff:
    """The diff of the reading of "$.50" as a 50, with the changed copies it does not list."""
    lost, added = Counter(diff.missing + diff.reduced), Counter(diff.added)

    def unlisted(tokens: list[str], listed: Counter[str]) -> list[str]:
        rest: list[str] = []
        for token in tokens:
            _, _, decimals = token.partition("0.")
            same = next((t for t in (token, decimals, f"{decimals}0") if listed[t]), None)
            if same is None:
                rest.append(token)
            else:
                listed[same] -= 1
        return rest

    return NumberDiff(
        missing=diff.missing + unlisted(copies.missing, lost),
        reduced=diff.reduced + unlisted(copies.reduced, lost),
        added=diff.added + unlisted(copies.added, added),
        checked=diff.checked,
    )


def _compare(before: str, after: str, *, glossary: Sequence[_Entry]) -> _Compared:
    said, kept = _marked_values(before), _marked_values(after)
    turns, pieces = (len(_PARAGRAPH_BREAK.findall(text)) for text in (said, kept))
    spoken_next, kept_next = (
        partial(_next_word, pattern=pattern, glossary=glossary)
        for pattern in (_NEXT_IN_TURN, _NEXT_IN_CHUNKS if pieces > turns else _NEXT_IN_TURN)
    )
    said, kept = (
        _ordinals_in_words(said, kept, spoken_next, kept_next),
        _ordinals_in_words(kept, said, kept_next, spoken_next),
    )
    kept = _join_sizes(kept, said)
    # One side can fold a false start the other keeps apart ("86, um, 86,400"
    # cleaned to "86, 86,400"), so a value is lost only when both sides read
    # alike say so: every false start folded, and none folded. Cleanup drops
    # false starts and writes none, so a value new with none folded is new. It drops
    # stutters too, so a spoken repeat covers two copies apart only when a hyphen ties it.
    lost = _surplus(said, kept, false_starts=True) & _surplus(said, kept, false_starts=False)
    new = _surplus(kept, said, false_starts=False, twice=_HYPHEN_MEASURE.match)
    return _Compared(said, kept, lost, Counter(_value_tokens(kept, false_starts=False)) & new)


def strip_speaker_labels(text: str, names: Iterable[str]) -> str:
    """Drop a leading `Label:` prefix from every line carrying one.

    A label is not speech: "Speaker 1" would otherwise put a "1" on the cleaned
    side of the number check that the spoken side never had.

    Args:
        text: Cleaned transcript text.
        names: Speaker labels to strip.

    Returns:
        The text with those prefixes removed.

    """
    return _strip_labels(text, names)[0]


def _strip_labels(text: str, names: Iterable[str]) -> tuple[str, int]:
    """`strip_speaker_labels`, with how many prefixes it removed."""
    # Longest first, so "Ann Lee" is stripped whole where "Ann" also matches.
    ordered = sorted(set(names), key=len, reverse=True)
    if not ordered:
        return text, 0
    label = "(?:" + "|".join(re.escape(name) for name in ordered) + ")"
    # Asterisks after the label are taken only when they close the ones that
    # opened it, before or after the colon: emphasis opening the speech is
    # speech. A model may also upper-case the label.
    forms = rf"(\*{{0,2}}){label}\1[ \t]*:|(\*{{1,2}}){label}[ \t]*:\2"
    return re.subn(rf"^[ \t]*(?:{forms})[ \t]*", "", text, flags=re.M | re.I)


def _yaml_scalar(value: str) -> str:
    # JSON is a subset of YAML 1.2, so json.dumps quotes and escapes exactly as a
    # double-quoted YAML scalar needs — without a YAML dependency.
    return json.dumps(value)


def provenance_header(
    *,
    title: str,
    source: Source,
    engine: Engine,
    backend_name: str,
    backend_model: str,
    speaker_key: dict[str, str],
    number_diff: NumberDiff,
    generated_at: datetime,
) -> str:
    """Render the YAML front matter that heads a cleaned transcript.

    Args:
        title: Human title for the document.
        source: Where the audio came from.
        engine: Which engine transcribed it.
        backend_name: Which cleanup backend edited it.
        backend_model: Which model that backend was configured with.
        speaker_key: Relabel key that was applied, recorded as given.
        number_diff: Result of the number check.
        generated_at: Timestamp to record; injected so callers can pin it.

    Returns:
        The front matter, delimiters included, ending in a newline.

    """
    lines = [
        "---",
        f"title: {_yaml_scalar(title)}",
        f"source_kind: {_yaml_scalar(source.kind)}",
        f"source_ref: {_yaml_scalar(source.ref)}",
        f"stt_engine: {_yaml_scalar(engine.name)}",
        f"stt_model: {'null' if engine.model is None else _yaml_scalar(engine.model)}",
        f"cleanup_backend: {_yaml_scalar(backend_name)}",
        f"cleanup_model: {_yaml_scalar(backend_model)}",
        f"cleanup_prompt_version: {_yaml_scalar(CLEANUP_PROMPT_VERSION)}",
        f"generated_at: {_yaml_scalar(generated_at.isoformat())}",
    ]
    if speaker_key:
        lines.append("speakers:")
        lines.extend(
            f"  {_yaml_scalar(raw)}: {_yaml_scalar(name)}" for raw, name in speaker_key.items()
        )
    else:
        lines.append("speakers: {}")
    lines.extend(
        [
            # A count, not a flag: zero says the clean bill below rests on
            # nothing, which a bare `true` over an empty document would hide.
            f"numbers_checked: {number_diff.checked}",
            f"numbers_missing: {json.dumps(number_diff.missing)}",
            f"numbers_reduced: {json.dumps(number_diff.reduced)}",
            f"numbers_added: {json.dumps(number_diff.added)}",
            "---",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_pairs(items: Iterable[str], option: str) -> dict[str, str]:
    """Parse `KEY=VALUE` strings into a mapping.

    Args:
        items: Raw `KEY=VALUE` strings.
        option: Option name to name in an error message.

    Returns:
        The mapping, later items winning.

    Raises:
        InputValidationError: an item carries no `=`, an empty key, or an
            empty value.

    """
    pairs: dict[str, str] = {}
    for item in items:
        # First `=` only: a replacement value may contain one.
        key, separator, value = item.partition("=")
        if not separator or not key.strip() or not value.strip():
            raise InputValidationError(f"{option} expects KEY=VALUE, got {item!r}")
        pairs[key.strip()] = value.strip()
    return pairs


def read_regular_bytes(path: Path, option: str) -> bytes:
    """Read a regular file's bytes, refusing a FIFO, device or directory.

    Args:
        path: File to read.
        option: Option name to name in an error message.

    Returns:
        The file's bytes.

    Raises:
        InputValidationError: the file is unreadable or not a regular file.

    """
    try:
        deadline = time.monotonic() + _LEASE_WAIT_SECONDS
        while True:
            try:
                # O_NONBLOCK: opening a FIFO with no writer would block forever.
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                break
            except BlockingIOError:
                # Linux refuses that open of a file another process holds a
                # lease on and starts breaking the lease, which the kernel ends
                # within lease-break-time. A special file may refuse every
                # non-blocking open, so only a regular file is tried again.
                if not stat.S_ISREG(path.stat().st_mode):
                    raise InputValidationError(
                        f"cannot read {option} {path}: not a regular file"
                    ) from None
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        try:
            # Checked on the descriptor before any read: a FIFO or /dev/zero
            # never ends, and fdopen of a directory raises with fd still open.
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise InputValidationError(f"cannot read {option} {path}: not a regular file")
            with os.fdopen(fd, "rb", closefd=False) as handle:
                return handle.read()
        finally:
            os.close(fd)
    except OSError as exc:
        raise InputValidationError(f"cannot read {option} {path}: {exc}") from exc


def read_pairs_file(path: Path, option: str) -> dict[str, str]:
    """Read a `KEY=VALUE` per line file, skipping blanks and `#` comments.

    Args:
        path: File to read.
        option: Option name to name in an error message.

    Returns:
        The mapping.

    Raises:
        InputValidationError: the file is unreadable, not a regular file, not
            UTF-8, or malformed.

    """
    try:
        # utf-8-sig: a byte order mark some editors write is not part of a key.
        raw = read_regular_bytes(path, option).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputValidationError(f"cannot read {option} {path}: {exc}") from exc
    pairs: dict[str, str] = {}
    # Numbered over every line, comments and blanks included, and reported
    # without the line's text: a file handed over by mistake may be anything.
    for number, line in enumerate(raw.splitlines(), start=1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        key, separator, value = text.partition("=")
        where = f"{option} {path}:{number}:"
        if not separator:
            raise InputValidationError(f"{where} expects KEY=VALUE")
        if not key.strip():
            raise InputValidationError(f"{where} expects a non-empty key")
        if not value.strip():
            raise InputValidationError(f"{where} expects a non-empty value")
        pairs[key.strip()] = value.strip()
    return pairs
