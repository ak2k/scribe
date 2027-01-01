"""Rewrite spoken English numbers as digits, so the number check can see them.

xAI's word-level text spells numbers out ("forty two") where its top-level text
has digits, and turns are built from the words. Both sides of the check pass
through `digitize`, so "forty two" in and "42" out compare equal.

Hand-written rather than `text2num`: that library ships no macOS x86_64 wheel,
one of the four systems the flake builds.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

_UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
# After "point", "oh" is the digit 0 ("two point oh five" is 2.05).
_DECIMAL_DIGITS = _UNITS | {"oh": 0}
_TEENS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_HUNDRED = 100
_SCALES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000, "trillion": 10**12}
# After one of these "point" is a noun ("at this point five percent left").
_POINT_DETERMINERS = frozenset(
    {"a", "an", "the", "this", "that", "some", "which", "what"}
    | {"any", "each", "every", "no", "another"}
)
# These make a noun of it too, and the dollar amount after it a whole one.
_POINT_NOUNS = frozenset({"price", "basis"})
# The words whose "'s" is a form of "be". The "'s" of any other word may be a
# possessive.
_BE_CONTRACTED = ("it", "that", "there", "he", "she", "who", "what", "here", "where")


def _contracted_s(start: str) -> str:
    """A pattern for the "s" of a `_BE_CONTRACTED` word that `start` opens."""
    # One lookbehind a word: Python needs each to have a fixed width.
    behind = "|".join(rf"(?<={start}{word}['\u2019])" for word in _BE_CONTRACTED)
    return rf"(?:{behind})s"


# After one of these "point" is no noun, so the dollar amount it opens is a decimal.
# Any other word may make a noun of it ("charge point", "pick-up point"), so a word
# goes on this list only when it comes before "point" in no such noun.
_DECIMAL_LEAD = re.compile(
    rf"(?i:{_contracted_s(r'\b')}"
    r"|is|are|was|were|be|been|of|at|by|to|from|for|with|than|about|under|and|or"
    r"|just|like|maybe|roughly|nearly|almost|costs|pays|paid|charges|charged|spent|says)"
)
# The start of a word that is no tail of a longer one. A letter, digit or accent before
# it joins the two, and so does one apostrophe or period between them ("Shi'is",
# "main.go"); a prime or a backtick may stand for the apostrophe.
_LETTER = r"[^\s!-/:-@\[-^`{-~\u2010-\u2027\u2030-\u205e]"
_WORD_START = rf"(?<!{_LETTER})(?<!{_LETTER}['`.\u2018\u2019\u2032])"
# "up" and "down" make a noun of "point" too ("pick up point"), except right after one
# of these, a form of "be" or "go" ("is up point five dollars"), or after "I am".
_UP_DOWN_VERB = re.compile(
    rf"(?i:{_contracted_s(_WORD_START)}|(?<={_WORD_START}i['\u2019])m|(?<=['\u2019])re"
    rf"|{_WORD_START}(?:is|are|was|were|be|been|being|go|goes|going|gone|went))"
)
_WHOLE_I = re.compile(rf"{_WORD_START}[iI]")
# The words that make a "point five" with no whole part an amount, beside
# those that make a lone "one" one.
_BARE_DECIMAL_UNITS = frozenset({"percent", "million", "billion", "trillion"})
# The words that make a lone "one" an amount; "per cent" is two words and is
# read apart from these.
_ONE_UNITS = frozenset({"percent", "dollar", "dollars", "bucks"})
_ORDINALS = frozenset(
    {
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
        "ninth",
        "tenth",
        "eleventh",
        "twelfth",
        "thirteenth",
        "fourteenth",
        "fifteenth",
        "sixteenth",
        "seventeenth",
        "eighteenth",
        "nineteenth",
        "twentieth",
        "thirtieth",
        "fortieth",
        "fiftieth",
        "sixtieth",
        "seventieth",
        "eightieth",
        "ninetieth",
        "hundredth",
        "thousandth",
        "millionth",
        "billionth",
        "trillionth",
    }
)
_SCALE_ORDINALS = frozenset({"hundredth", "thousandth", "millionth", "billionth", "trillionth"})
# Two words that open a compound far more often than their ordinal ends a count
# ("two billion third-party requests"). "first time" or "first year" is left out:
# "the two hundred first time" is a position.
_ORDINAL_COMPOUNDS = frozenset(
    {
        ("third", "party"),
        ("third", "parties"),
        ("first", "party"),
        ("second", "hand"),
        ("first", "class"),
    }
)
_ARTICLES = frozenset({"a", "an"})
# A bare "hundred" after one of these is an approximate size ("a couple
# hundred"), not a separate 100.
_QUANTIFIERS = frozenset({"couple", "few", "several"})
# After a quantifier these are no count before a bill's worth.
_SIZES = frozenset({"hundred", "one"})
_SIGNS = frozenset({"minus", "negative"})
# Two numbers directly before one of these are a range. "second" is also an
# ordinal, and a year can precede "day", "week", "month" or "year".
_UNIT_WORDS = frozenset(
    {
        "seconds",
        "minute",
        "minutes",
        "hour",
        "hours",
        "days",
        "weeks",
        "months",
        "years",
        "percent",
    }
)
# A hyphen to one of these ties a number to its measure. A year can come before the
# bare word ("the twenty twenty year end"), so only the hyphen ends a pair there.
MEASURES = frozenset({"day", "week", "month", "year", "page", "mile", "foot", "dollar"})
# The worths a bill or a coin has; "twenty one-dollar bills" is no $21 bill.
_WORTHS = frozenset({"one", "two", "five", "ten", "twenty", "fifty", "hundred"})
_LAST_HOUR = 12
_FIRST_MINUTE = 10
_LAST_MINUTE = 59
# A century is spoken as one word; a first half that could be an hour is left
# to the clock ("twelve fifteen" is far more often 12:15 than the year 1215),
# and one past twenty is a range ("fifty fifty", "forty five fifty"), not a year.
_CENTURIES = {word: value for word, value in _TEENS.items() if value > _LAST_HOUR} | {"twenty": 20}
_MONTHS = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)
# Title case tells a month from the verbs "may" and "march".
MONTH_NAME = rf"\b(?:{'|'.join(month.title() for month in sorted(_MONTHS))})"
# A space is a tab or any Unicode space separator, no-break ones included.
_BLANK = r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
# For a character class: what can end a phrase or stand between two words of one.
PUNCTUATION = r".,;:!?()\[\]'\"*_\u2013\u2014\u2018\u2019\u201c\u201d\u2026"
# What a dash after a day joins to it in a range ("May 10\u2013June 5").
RANGE_END = rf"(?:{MONTH_NAME}|(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day)\b"
# After a number: a sign that makes it a rate, across blanks and commas.
RATE_SIGN = rf"(?:{_BLANK}|,)*+[%\u2030\u2031\u066a\ufe6a\uff05]"
# A day in digits after its month name. An amount, a time, a decimal, a grouped number or the
# size in a measure is no day: only a blank or the punctuation of a phrase ends one. A unit after
# a blank is not looked for here: the number check compares the word there with the other text.
# A blank that is no plain space can group digits ("10\u202f500"), and an en dash before any other
# word than the end of a range is the hyphen of a size ("10\u2013year loans"). Of two numbers with
# an en dash between, only a suffix tells a range of days from one of amounts ("10\u201312th").
WRITTEN_DAY = re.compile(
    rf"{MONTH_NAME}{_BLANK}+(?P<day>\d{{1,2}})"
    rf"(?=\s|\Z|[{PUNCTUATION}](?!\d)|\u2014|\u2013\d{{1,2}}(?i:st|nd|rd|th)\b)"
    rf"(?![^\S \t\n]\d{{3}}(?!\d))(?!{RATE_SIGN})"
    rf"(?!\u2013(?!{RANGE_END})[^\W\d_])"
)
# A number after a month name is a day only before a year of the 1900s or 2000s,
# so a run of small numbers after the verb "may" or "march" stays a clock time.
_DATE_CENTURIES = frozenset({"nineteen", "twenty"})

# fmt: off
# `digitize` leaves ordinals as written, so "1st" and "first" would differ. The table runs through
# "99th", where "21st" reads as the two words "twenty first".
_ORDINAL_TO_19 = (
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
    "eighteenth", "nineteenth",
)
_TENS_ORDINAL = (
    "twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth", "seventieth", "eightieth",
    "ninetieth",
)
_TENS_CARDINAL = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_ORDINAL_SUFFIX = {1: "st", 2: "nd", 3: "rd"}
_FIRST_TENS = 2  # "20th" is the first ordinal written as tens and ones


def _ordinal_row(number: int) -> tuple[str, str]:
    tens, ones = divmod(number, 10)
    suffix = "th" if tens == 1 else _ORDINAL_SUFFIX.get(ones, "th")
    if tens < _FIRST_TENS:
        words = _ORDINAL_TO_19[number - 1]
    elif ones == 0:
        words = _TENS_ORDINAL[tens - _FIRST_TENS]
    else:
        words = f"{_TENS_CARDINAL[tens - _FIRST_TENS]} {_ORDINAL_TO_19[ones - 1]}"
    return f"{number}{suffix}", words


ORDINAL_WORDS = dict(map(_ordinal_row, range(1, 100)))
# fmt: on
ORDINAL_DIGITS = {words: digits for digits, words in ORDINAL_WORDS.items()}
WORD_ORDINAL = re.compile(
    rf"(?i)\b(?:({'|'.join(_TENS_CARDINAL)})[\s\u2010\u2011-]+({'|'.join(_ORDINAL_TO_19[:9])})"
    rf"|({'|'.join((*_ORDINAL_TO_19, *_TENS_ORDINAL))}))\b"
)

_WORD = re.compile(r"[A-Za-z]+")
# Words join into one number across spaces or one hyphen ("forty-two"), never
# across punctuation: "five, six" is two numbers. A Unicode or no-break hyphen
# is a hyphen; a dash is punctuation.
_HYPHEN = re.compile(r"[-\u2010\u2011]")
_BLANKS_ONLY = re.compile(rf"{_BLANK}+")
_JOIN = re.compile(rf"{_BLANK}+|{_BLANK}*{_HYPHEN.pattern}{_BLANK}*")
# A hyphen with a blank beside it is a dash where a number meets its unit or its
# quantifier ("he is the one - dollars don't scare him"), as in cleanup's amounts.
_DASHLESS_JOIN = re.compile(rf"{_BLANK}+|{_HYPHEN.pattern}")
# What makes the ordinal after it the end of a longer one that `digitize` leaves in words:
# "one hundred and tenth", "one sixty-fifth", "one oh first". The "one" of "one third-party
# loan" and an "oh" after no number do not, nor does a "hundred" after a quantifier, which the
# caller has to look for: the blanks between the two have no fixed width.
LONGER_ORDINAL = re.compile(
    rf"\b(?:(?:{'|'.join(_TENS)}|hundred|{'|'.join(_SCALES)})(?:{_JOIN.pattern})"
    rf"(?:and(?:{_JOIN.pattern}))?"
    rf"|(?:one|\d+)(?:{_JOIN.pattern})oh(?:{_JOIN.pattern})"
    rf"|one(?:{_JOIN.pattern})(?!(?:{'|'.join(_ORDINAL_TO_19[:9])})\b))",
    re.ASCII | re.IGNORECASE,
)
# The worth of a bill or a coin, after its count.
_BILL = re.compile(
    rf"{_BLANK}+(?:{'|'.join(sorted(_WORTHS))}){_HYPHEN.pattern}dollar"
    rf"(?:{_JOIN.pattern})(?:bills|coins)(?![A-Za-z])",
    re.ASCII | re.IGNORECASE,
)
_MONTH_DAY = (
    rf"(?<![A-Za-z])(?:{'|'.join(sorted(_MONTHS))})(?:{_JOIN.pattern})"
    rf"(?P<day>\d{{1,2}}|(?:(?:{'|'.join(_TENS)})(?:{_JOIN.pattern}))?(?:{'|'.join(_UNITS)})"
    rf"|{'|'.join(_TENS | _TEENS)})"
)
# A day after its month name, with the gap across which cleanup takes a repeat of it
# for a stutter.
_DAY = re.compile(
    rf"{_MONTH_DAY}(?:{_BLANK}|{_HYPHEN.pattern}|[,/])+",
    re.ASCII | re.IGNORECASE,
)
# What stands for "a" before "half": "one and one half" is "one and a half".
_HALF_ARTICLES = ("a", "one")
_HALF_ARTICLE = rf"(?i:{'|'.join(_HALF_ARTICLES)})"
# A written number leaves a bare "hundred" after it what its spoken form leaves
# it, so "1.5 hundred" and "one point five hundred" compare equal; cleanup's
# amount fold then reads "2 hundred" as 200, as "two hundred" digitizes. "and a half"
# may stand between, after a number `_AND_A_HALF` takes.
_WRITTEN_BEFORE_HUNDRED = re.compile(
    rf"(?:(?<![\d.,])\d+|\d\.\d+){_BLANK}+(?=(?i:hundred)(?![A-Za-z]))"
    rf"|(?<![^\W_])(?<![.,:])\d{{1,3}}(?:{_JOIN.pattern})"
    rf"(?=(?i:and)(?:{_JOIN.pattern}){_HALF_ARTICLE}(?:{_JOIN.pattern})(?i:half)"
    rf"(?:{_DASHLESS_JOIN.pattern})(?i:hundred)(?![A-Za-z]))"
)
# One to three digits, so a number under 1,000, then "and a half". Matched on the
# rewritten text, so the spoken and the written number read the same.
_AND_A_HALF = re.compile(
    rf"(?<![^\W_])(?<![.,:])(?P<count>\d{{1,3}})(?:{_JOIN.pattern})(?i:and)"
    rf"(?:{_JOIN.pattern}){_HALF_ARTICLE}(?:{_JOIN.pattern})(?i:half)(?![^\W\d_])"
)
_AND = rf"(?i:and)(?:{_JOIN.pattern})"
_BARE_HALF_PERCENT = rf"(?i:half)(?:{_JOIN.pattern})(?i:per|of)"
_AND_HALF_REST = rf"(?:(?i:a)(?:{_JOIN.pattern}))?{_BARE_HALF_PERCENT}"
_AND_HALF_PERCENT = rf"{_AND}{_AND_HALF_REST}"
# What may stand between a count and the "and" of its half. Cleanup adds and drops a comma
# there, and parts a long turn with a line break. A half after a period or a pause is an
# amount of its own, and so is "a half percent" after a line break with no comma. After a line
# break "And" opens a sentence of the next turn, where "and" can go on with a cut one.
# "one half percent" goes only with a count that `_AND_A_HALF` folds it into.
_TO_HALF = re.compile(
    rf"(?:{_JOIN.pattern}|,{_BLANK}*+)(?={_AND_HALF_PERCENT})"
    rf"|(?:{_JOIN.pattern})(?={_AND}(?i:one)(?:{_JOIN.pattern}){_BARE_HALF_PERCENT})"
    rf"|,\s*+(?!And)(?={_AND_HALF_PERCENT})"
    rf"|\s*+(?:{_HYPHEN.pattern}\s*+)?(?!And)(?={_AND}{_BARE_HALF_PERCENT})"
)
# After a dozen or a quantifier "and a half percent" is not read, so it is not read after a
# line break there either.
_UNREAD_TO_HALF = re.compile(
    rf"{_TO_HALF.pattern}|\s*+(?:{_HYPHEN.pattern}\s*+)?(?!And)(?={_AND_HALF_PERCENT})"
)
# The "and" of a half percent in words that opens a line.
_OPENING_HALF = re.compile(rf"^{_BLANK}*+(?i:and)(?=(?:{_JOIN.pattern}){_AND_HALF_REST})")
# The line breaks, halves, numbers and words of a text in lower case, to pair up the halves of
# two texts. A half is any word that begins with "half" ("halftime" can become "half-time"), and
# goes with its "and", its article and its percent, which cleanup can move, add or drop.
_HALF_OR_WORD = re.compile(
    r"\n|(?P<half>(?:\band\W+)?(?:\b(?:an?|one)\W+)?"
    r"(?:(?P<amount>(?<![\d.,])0?\.50*(?=\W*(?:%|per\W?cent)))|\bhalf|\u00bd)"
    r"(?P<percent>\W*(?:%|per\W?cent))?)"
    r"|\d+(?:\.\d+)?|[^\W\d_]+"
)
# A written count that the "half" of "2 and half percent" belongs to, or the start of a text
# that opens with "and", since the count may be cut off there. The end of a price or of a longer
# number is no count: a mark ties it to the digits before it ("12/24"), as a second hyphen does
# in a date, or a blank that is no plain space groups it with them ("1\u202f250").
_WRITTEN_BEFORE_HALF = re.compile(
    rf"\A[\W_]*(?={_AND_HALF_PERCENT})"
    rf"|(?P<price>[$€£]\s*+\d{{1,3}}(?:{_BLANK}\d{{3}})*+)(?:{_TO_HALF.pattern})"
    rf"|(?<![^\W_])(?<![.,:])(?<!\d[^\w\s\-\u2010-\u2014])(?<!\d[^\S \t\n])"
    rf"(?<!\d{_HYPHEN.pattern}\d{_HYPHEN.pattern})(?<!\d{_HYPHEN.pattern}\d\d{_HYPHEN.pattern})"
    rf"\d{{1,3}}(?:{_TO_HALF.pattern})"
)
# Only "on" or a weekday before the month tells its day from a count: "by May two and half
# percent of loans" and "prices march two and half percent" hold a count.
_DATE = (
    rf"(?i:(?<![a-z])(?:on|(?:mon|tues|wednes|thurs|fri|satur|sun)day,?)(?:{_JOIN.pattern})"
    rf"{_MONTH_DAY})"
)
# That day takes no "one half", whatever word comes after it.
_TO_ONE_HALF = rf"(?:{_JOIN.pattern})(?={_AND}(?i:one)(?:{_JOIN.pattern})(?i:half))"
_DATE_BEFORE_HALF = re.compile(rf"{_DATE}(?:{_TO_HALF.pattern}|{_TO_ONE_HALF})")
# A date matches first and as a whole, so its day is not the number of a half.
_DATE_OR_AND_A_HALF = re.compile(rf"{_DATE}{_TO_ONE_HALF}|{_AND_A_HALF.pattern}")


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int


def _chains(text: str) -> list[list[_Word]]:
    chains: list[list[_Word]] = []
    for match in _WORD.finditer(text):
        word = _Word(match.group().lower(), match.start(), match.end())
        if chains and _JOIN.fullmatch(text, chains[-1][-1].end, word.start):
            chains[-1].append(word)
        else:
            chains.append([word])
    return chains


def _at(words: list[_Word], index: int) -> str:
    return words[index].text if index < len(words) else ""


def _tens_part(words: list[_Word], index: int) -> tuple[int, int] | None:
    """Parse 0..99 at `index`; return the value and the index after it."""
    word = _at(words, index)
    if word in _TENS:
        unit = _UNITS.get(_at(words, index + 1), 0)
        return (_TENS[word] + unit, index + 2) if unit else (_TENS[word], index + 1)
    if word in _TEENS:
        return _TEENS[word], index + 1
    if word in _UNITS:
        return _UNITS[word], index + 1
    return None


def _below_thousand(words: list[_Word], index: int) -> tuple[int, int] | None:
    """Parse 1..9,999 in the "fifteen hundred and five" shape; zero is not a group."""
    if _at(words, index) in _ARTICLES:
        # "a hundred", "a thousand"; alone it is a lone one, which never counts.
        value, index = 1, index + 1
    elif _at(words, index) == "hundred":
        # Speech recognition drops the article, so "a hundred plus" arrives bare.
        value = 1
    else:
        parsed = _tens_part(words, index)
        if parsed is None or parsed[0] == 0:
            return None
        value, index = parsed
    if _at(words, index) != "hundred":
        return value, index
    value, index = value * _HUNDRED, index + 1
    rest = _after_and(words, index)
    # A tail followed by "hundred" opens the next number ("four hundred and five hundred").
    if rest is not None and rest[0] > 0 and _at(words, rest[1]) != "hundred":
        return value + rest[0], rest[1]
    return value, index


def _after_and(words: list[_Word], index: int) -> tuple[int, int] | None:
    """Parse the 0..99 that follows "hundred", "and" allowed first."""
    if _at(words, index) == "and":
        index += 1
    return _tens_part(words, index)


def _cardinal(words: list[_Word], index: int) -> tuple[int, int] | None:
    """Parse a whole cardinal, scales descending ("two million three hundred thousand")."""
    if _at(words, index) == "zero":
        return 0, index + 1
    first = _below_thousand(words, index)
    if first is None:
        return None
    total, group, index = 0, first[0], first[1]
    while (scale := _SCALES.get(_at(words, index))) is not None:
        total, index = total + group * scale, index + 1
        group = 0
        start = index + 1 if _at(words, index) == "and" else index
        following = _below_thousand(words, start)
        # A group followed by a scale no smaller than this one starts a new number.
        if following is None or _SCALES.get(_at(words, following[1]), 0) >= scale:
            break
        lone_article = following[1] == start + 1 and _at(words, start) in _ARTICLES
        # "five thousand a month": the article is prose unless a scale word follows it.
        if lone_article and _at(words, following[1]) not in _SCALES:
            break
        group, index = following
    return total + group, index


def _decimal(words: list[_Word], index: int) -> tuple[str, int]:
    """Read "point" and its digit words at `index`; empty when there are none."""
    if _at(words, index) != "point":
        return "", index
    digits = ""
    cursor = index + 1
    while _at(words, cursor) in _DECIMAL_DIGITS:
        digits += str(_DECIMAL_DIGITS[_at(words, cursor)])
        cursor += 1
    return (f".{digits}", cursor) if digits else ("", index)


def _second_half(words: list[_Word], index: int) -> tuple[int, int] | None:
    """Read the "thirty" of "six thirty" or the "oh five" of "twenty oh five"."""
    if _at(words, index) == "oh":
        value = _UNITS.get(_at(words, index + 1), 0)
        end = index + 2
    else:
        parsed = _tens_part(words, index)
        if parsed is None or parsed[0] < _FIRST_MINUTE:
            return None
        value, end = parsed
    if value == 0:
        return None
    # "six twenty thousand" is a count that happens to open like a time or year.
    if _at(words, end) == "hundred" or _at(words, end) in _SCALES:
        return None
    return value, end


def _clock(words: list[_Word], index: int) -> tuple[str, int] | None:
    """Read "six thirty" or "six oh five" at `index` as one "H:MM" token."""
    hour = _UNITS.get(_at(words, index)) or _TEENS.get(_at(words, index))
    if hour is None or hour > _LAST_HOUR:
        return None
    minute = _second_half(words, index + 1)
    if minute is None or minute[0] > _LAST_MINUTE:
        return None
    return f"{hour}:{minute[0]:02d}", minute[1]


def _year(words: list[_Word], index: int) -> tuple[str, int] | None:
    """Read "twenty twenty-six" or "nineteen oh five" at `index` as one year."""
    century = _CENTURIES.get(_at(words, index))
    if century is None:
        return None
    second = _second_half(words, index + 1)
    return None if second is None else (f"{century}{second[0]:02d}", second[1])


def _before_basis_points(words: list[_Word], index: int) -> bool:
    return _at(words, index) == "basis" and _at(words, index + 1) in ("point", "points")


def _basis_points(words: list[_Word], index: int) -> tuple[str, int] | None:
    """Read the "one fifty" before "basis points" at `index` as one number of hundreds."""
    hundreds = _UNITS.get(_at(words, index))
    if not hundreds:
        return None
    rest = _second_half(words, index + 1)
    if rest is None or not _before_basis_points(words, rest[1]):
        return None
    return str(hundreds * _HUNDRED + rest[0]), rest[1]


def _half_of_scale(words: list[_Word], index: int) -> tuple[str, int] | None:
    """Read "half a million" at `index` as one number, half of the scale."""
    if _at(words, index) != "half" or _at(words, index + 1) not in _ARTICLES:
        return None
    scale = _SCALES.get(_at(words, index + 2))
    return None if scale is None else (str(scale // 2), index + 3)


def _is_price(text: str, start: int) -> bool:
    """Whether a currency sign stands before the number at `start`, across any blanks."""
    while start > 0 and text[start - 1].isspace():
        start -= 1
    return start > 0 and text[start - 1] in "$€£"


def _ends_in_count(
    text: str, words: list[_Word], end: int, found: list[tuple[int, int, str]]
) -> bool:
    """Whether the word before `end` ends a count below 1,000 or a quantifier, and no price."""
    last = words[end - 1]
    if found and found[-1][1] == last.end:
        start, _, digits = found[-1]
        counts = digits.isdecimal() and int(digits) < _SCALES["thousand"]
        return counts and not _is_price(text, start)
    # `found` leaves out a lone "one" and a "hundred" after a quantifier.
    counts = last.text in _QUANTIFIERS | _SIZES | {"dozen"}
    return counts and not _is_price(text, last.start)


def _is_half_of_count(
    text: str,
    words: list[_Word],
    index: int,
    last_end: int,
    found: list[tuple[int, int, str]],
    dates: set[int],
) -> bool:
    """Whether "and", "and a" or "and one" ties the "half" at `index` to a count below 1,000.

    `last_end` is 0 where a count comes before the chain. The day of a date is no count.
    "and one" ties the "half" only to a number it folds into: with a quantifier before it,
    or in "two hundred and one half percent", the half is an amount of its own.
    """
    lead = [word.text for word in words[max(index - 2, 0) : index]]
    if lead[-1:] != ["and"] and not (lead[:1] == ["and"] and lead[-1] in _HALF_ARTICLES):
        return False
    if lead[-1] == "one" and not _folds_half(
        text, words, index + 1, last_end, found, dates, after_number=True
    ):
        return False
    end = index - 1 if lead[-1] == "and" else index - 2
    if words[end].start in dates:
        return False
    return last_end == 0 if end == 0 else _ends_in_count(text, words, end, found)


def _next_half(text: str, words: list[_Word], found: list[tuple[int, int, str]]) -> int | None:
    """Where the "and" stands that ties a "half percent" after `words` to their last count."""
    if not _ends_in_count(text, words, len(words), found):
        return None
    last = words[-1]
    # "one and a half percent" is read, as 1.5, though a lone "one" is not in `found`.
    read = last.text == "one" or (bool(found) and found[-1][1] == last.end)
    gap = (_TO_HALF if read else _UNREAD_TO_HALF).match(text, last.end)
    return None if gap is None else gap.end()


def _half_percent(
    text: str,
    words: list[_Word],
    index: int,
    last_end: int,
    found: list[tuple[int, int, str]],
    dates: set[int],
) -> tuple[str, int] | None:
    """Read the "half a" of "half a percent" at `index` as "0.5"; the percent word stays.

    An article before "half" goes with it: left in the text, it would part a "minus" from
    the number.
    """
    half = index + 1 if _at(words, index) in _ARTICLES else index
    if _at(words, half) != "half":
        return None
    end = half + 1
    if _at(words, end) == "of" and _at(words, end + 1) in _ARTICLES:
        end += 1
    bare = _at(words, end) not in _ARTICLES
    if not bare:
        end += 1
    if (bare or half > index) and _is_half_of_count(text, words, half, last_end, found, dates):
        return None
    last = end if _at(words, end) == "percent" else end + 1
    if last > end and (_at(words, end), _at(words, last)) != ("per", "cent"):
        return None
    # A dash parts them: "the first half - percent changes come next".
    if not all(_is_dashless(text, words, joined) for joined in range(half + 1, last + 1)):
        return None
    return "0.5", end


def _bare_decimal(text: str, words: list[_Word], index: int) -> tuple[str, int] | None:
    """Read "point five" before a unit or a scale word from "million" up as "0.5"."""
    fraction, end = _decimal(words, index)
    if not fraction or _point_lead(text, words, index) in _POINT_DETERMINERS:
        return None
    if not all(_is_dashless(text, words, digit) for digit in range(index + 1, end)):
        return None
    if _at(words, end) not in _BARE_DECIMAL_UNITS:
        unit = end + 1 if _at(words, end) == "thousand" else end
        if not (_is_one_unit(text, words, unit) and _is_dashless(text, words, end)):
            return None
        # Right before "per cent" it reads as it does before "percent".
        if _at(words, end) != "per" and not _opens_decimal(text, words, index):
            return None
        if unit > end and _point_lead(text, words, index) in ("up", "down"):
            # After "up" or "down" only a dollar word makes the thousands a decimal.
            if _at(words, unit) in ("percent", "per"):
                return None
            # Cleanup folds a scale word after a blank only, so a hyphen before it goes.
            fraction, end = f"{fraction} thousand", unit
    return f"0{fraction}", end


def _point_lead(text: str, words: list[_Word], index: int) -> str:
    """The word before the "point" or "am" at `index`, empty after a dash or other break."""
    return words[index - 1].text if index > 0 and _is_dashless(text, words, index) else ""


def _opens_decimal(text: str, words: list[_Word], index: int) -> bool:
    """Whether the "point" at `index` stands where it can be no noun."""
    if not _point_lead(text, words, index):
        return True
    lead = words[index - 1]
    if lead.text in ("up", "down"):
        if index == 1 or not _is_dashless(text, words, index - 1):
            return False
        verb = words[index - 2]
        if verb.text == "am":
            # Elsewhere it may be a time of day ("at 9 am up point five dollars").
            if _point_lead(text, words, index - 2) != "i":
                return False
            return _WHOLE_I.match(text, words[index - 3].start) is not None
        return _UP_DOWN_VERB.fullmatch(text, verb.start, verb.end) is not None
    return _DECIMAL_LEAD.fullmatch(text, lead.start, lead.end) is not None


def _after_unclear_point(text: str, words: list[_Word], index: int) -> bool:
    """Whether the digit word at `index` follows a "point" that may be a noun or a decimal's."""
    while index > 0 and _is_dashless(text, words, index):
        index -= 1
        if words[index].text == "point":
            return _point_lead(text, words, index) not in _POINT_DETERMINERS | _POINT_NOUNS
        if words[index].text not in _DECIMAL_DIGITS:
            break
    return False


def _is_measured(text: str, words: list[_Word], index: int, end: int) -> bool:
    """Whether the pair read from `index` to `end` is a count and a hyphenated measure.

    It stays whole where its "one" can be no count, with a hyphen inside
    ("one-fifty-dollar") or an article before it ("a one fifty-dollar fee"): split, the
    "one" would not be counted, and a cut to $50 would pass.
    """
    no_count = _at(words, index) == "one" and index > 0 and words[index - 1].text in _ARTICLES
    return (
        not no_count
        and _at(words, end) in MEASURES
        and _hyphen_after(text, words, end - 1, unspaced=True)
        and _BLANKS_ONLY.fullmatch(text, words[index].end, words[index + 1].start) is not None
    )


def _days(text: str) -> dict[int, int]:
    """Each day said or written after a month name, by where the text after it goes on."""
    values = _UNITS | _TEENS | _TENS
    return {
        match.end(): int(match["day"])
        if match["day"].isdecimal()
        else sum(values[word.group().lower()] for word in _WORD.finditer(match["day"]))
        for match in _DAY.finditer(text)
    }


def _is_range(text: str, words: list[_Word], index: int, end: int, day: int | None = None) -> bool:
    """Whether the pair read from `index` to `end` is two numbers; an "oh" keeps it one.

    So does a count that repeats the `day` right before it: cleanup's check would take the
    count alone for a stutter of the day, and its loss would pass.
    """
    before_unit = _at(words, end) in _UNIT_WORDS or _before_basis_points(words, end)
    repeats = day is not None and _tens_part(words[index : index + 1], 0) == (day, 1)
    return (before_unit or (not repeats and _is_measured(text, words, index, end))) and all(
        word.text != "oh" for word in words[index:end]
    )


def _date(text: str, words: list[_Word], index: int) -> tuple[int, int, str, int] | None:
    """Read the day and spoken year after a month name, as "six twenty twenty six".

    Returns the day, the index where the year starts, the year and the index after it.
    Before a count and a hyphenated measure the day stands alone, with an empty year:
    left to the clock and the year, it would join the count ("May 6:20 10-year loans").
    """
    if index == 0 or words[index - 1].text not in _MONTHS:
        return None
    day = _tens_part(words, index)
    if day is None or _at(words, day[1]) not in _DATE_CENTURIES:
        return None
    year = _year(words, day[1])
    if year is None:
        return None
    if _is_range(text, words, day[1], year[1]):
        last, count = words[day[1] - 1], words[day[1]]
        alone = (
            _is_measured(text, words, day[1], year[1])
            and _BLANKS_ONLY.fullmatch(text, last.end, count.start) is not None
            # The check would take the count in "20 20" for a stutter; "2020" keeps it.
            and last.text != count.text
        )
        return (*day, "", day[1]) if alone else None
    return (day[0], day[1], *year)


def _is_ordinal_after(words: list[_Word], index: int, value: int) -> bool:
    """Whether an ordinal word after the number that ends before `index` is the tail of `value`.

    A scale ordinal takes any number ("two hundredth", "five thousandth"). Any
    other ordinal word follows only a tens word, "hundred" or a scale word
    ("twenty-first", "one hundred and first"); after a unit or teen word ("a
    five second delay") it is a unit noun and the number is a count. So is a
    number from a trillion up: no list is that long, and the ordinal word opens
    the next phrase ("two trillion third-party requests"). After "hundred" or a
    scale word, an ordinal word that opens one of `_ORDINAL_COMPOUNDS` does too
    ("two billion third-party requests").
    """
    if _at(words, index) in _SCALE_ORDINALS:
        return True
    if value >= _SCALES["trillion"]:
        return False
    last = words[index - 1].text
    if last not in _TENS and last != "hundred" and last not in _SCALES:
        return False
    if last not in _TENS and (_at(words, index), _at(words, index + 1)) in _ORDINAL_COMPOUNDS:
        return False
    if _at(words, index) == "and":
        index += 1
    return _at(words, index) in _ORDINALS


def _hyphen_after(text: str, words: list[_Word], index: int, *, unspaced: bool = False) -> bool:
    """Whether a hyphen joins the word at `index` to the next word of its chain."""
    if not 0 <= index < len(words) - 1:
        return False
    find = _HYPHEN.fullmatch if unspaced else _HYPHEN.search
    return find(text, words[index].end, words[index + 1].start) is not None


def _is_bare_hundred(
    text: str, words: list[_Word], index: int, end: int, last_end: int, *, halved: bool
) -> bool:
    """Whether the number read from `index` to `end` is a "hundred" sizing what precedes it.

    A bare "hundred" right after a quantifier, a number, a decimal or "zero"
    modifies what came before; it is not a new 100, and neither is a repeat
    of it ("a couple hundred hundred"). One that opens a longer number ("a
    few hundred thousand") is read whole. A hyphen from a number makes it a
    range end ("zero-hundred") and an unspaced hyphen to the next word a
    compound ("a few hundred-dollar bills"), both a 100, unless a hyphen
    ties it to its quantifier ("a several-hundred-page report").

    `halved` says the "and a half" before it folds into a number. That "hundred"
    follows the quantifier's rule, with "half" in the quantifier's place, but no
    dash may stand before it.
    """
    if end != index + 1 or _at(words, index) != "hundred":
        return False
    tied = _hyphen_after(text, words, index - 1)
    compound = _hyphen_after(text, words, index, unspaced=True)
    if index > 0 and words[index - 1].text in _QUANTIFIERS:
        return tied or not compound
    if halved:
        tied = _hyphen_after(text, words, index - 1, unspaced=True)
        return _is_dashless(text, words, index) and (tied or not compound)
    return last_end == index and not (tied or compound)


def _before_and_a_half(words: list[_Word], index: int) -> bool:
    return (
        _at(words, index) == "and"
        and _at(words, index + 1) in _HALF_ARTICLES
        and _at(words, index + 2) == "half"
    )


def _folds_half(
    text: str,
    words: list[_Word],
    index: int,
    last_end: int,
    found: list[tuple[int, int, str]],
    dates: set[int],
    *,
    after_number: bool,
) -> bool:
    """Whether "and a half" right before `index` folds into the number before it.

    That number ends at `last_end`: a written one before the chain, or the last
    one in `found`, which `_AND_A_HALF` must take as `digitize` rewrites it.
    "and one half" never folds into the day of a date.
    """
    if last_end < 0 or last_end != index - 3 or not _before_and_a_half(words, last_end):
        return False
    if words[last_end + 1].text == "one" and words[last_end].start in dates:
        return False
    if last_end == 0:
        return after_number
    if not found or found[-1][1] != words[last_end - 1].end:
        return False
    start, end, digits = found[-1]
    # With the one character `_AND_A_HALF` looks at on either side.
    before = text[max(start - 1, 0) : start]
    rewritten = before + digits + text[end : words[index - 1].end + 1]
    return _AND_A_HALF.match(rewritten, len(before)) is not None


def _takes_and_half(
    text: str, words: list[_Word], end: int, read: tuple[int, int, str], dates: set[int]
) -> bool:
    """Whether "and a half" or "and one half" follows `read`, the number that ends at `end`.

    "and one half" does only where the half folds into that number: the "half" of "one half
    a million" is part of another amount.
    """
    if not _before_and_a_half(words, end) or words[end + 1].text != "one":
        return _before_and_a_half(words, end)
    half = end + 2
    return (
        _folds_half(text, words, half + 1, end, [read], dates, after_number=False)
        and _half_of_scale(words, half) is None
        and _half_percent(text, words, half, end, [read], dates) is None
    )


def _is_dashless(text: str, words: list[_Word], index: int) -> bool:
    """Whether blanks or one unspaced hyphen join the word at `index` to the one before it."""
    return _DASHLESS_JOIN.fullmatch(text, words[index - 1].end, words[index].start) is not None


def _is_one_unit(text: str, words: list[_Word], index: int) -> bool:
    """Whether a percent or dollar word at `index` makes a "one" or decimal before it an amount."""
    if (_at(words, index), _at(words, index + 1)) == ("per", "cent"):
        return _is_dashless(text, words, index) and _is_dashless(text, words, index + 1)
    return _at(words, index) in _ONE_UNITS and _is_dashless(text, words, index)


def _count_before_worth(
    text: str, words: list[_Word], index: int, end: int, day: int | None
) -> tuple[int, int] | None:
    """Read the count alone when a bill's worth follows it; None leaves the number whole.

    The number read from `index` to `end` can hold the worth ("twenty one-dollar bills").
    It can also stop at its "hundred", since a tail of up to three words before the worth's
    own "hundred" opens a new number ("one hundred and twenty five hundred-dollar bills").
    A "hundred" that sizes a quantifier is never counted alone, nor is a "one" there, so a
    changed or lost one shows only where the number it opens or stands before is whole. A
    count that repeats the `day` right before it stays with its worth, as in `_is_range`.
    """
    sized = index - 1 if index > 0 and words[index - 1].text == "hundred" else index
    if sized > 0 and words[sized - 1].text in _QUANTIFIERS and _at(words, sized) in _SIZES:
        return None
    for worth in range(max(index + 1, end - 1), min(end + 3, len(words)) + 1):
        if _BILL.match(text, words[worth - 1].end) is None:
            continue
        # An article is no count.
        count = _cardinal(words[index:worth], 0)
        if count is None or count[0] == day or words[worth - 1].text in _ARTICLES:
            return None
        return count[0], index + count[1]
    return None


def ends_in_quantifier(text: str) -> bool:
    """Whether a word joined to the end of `text` would come right after a quantifier."""
    chains = _chains(text)
    if not chains:
        return False
    last = chains[-1][-1]
    joined = last.end == len(text) or _DASHLESS_JOIN.fullmatch(text, last.end) is not None
    return joined and last.text in _QUANTIFIERS


def _replacements(
    text: str, words: list[_Word], days: dict[int, int], dates: set[int], *, after_number: bool
) -> list[tuple[int, int, str]]:
    found: list[tuple[int, int, str]] = []
    index = 0
    last_end = 0 if after_number else -1
    while index < len(words):
        dated = _date(text, words, index)
        if dated is not None:
            day, year_index, year, end = dated
            found.append((words[index].start, words[year_index - 1].end, str(day)))
            if year:
                found.append((words[year_index].start, words[end - 1].end, year))
            index = last_end = end
            continue
        amount = (
            _basis_points(words, index)
            or _half_of_scale(words, index)
            or _half_percent(text, words, index, last_end, found, dates)
            or _bare_decimal(text, words, index)
        )
        if amount is not None:
            found.append((words[index].start, words[amount[1] - 1].end, amount[0]))
            index = last_end = amount[1]
            continue
        day_before = days.get(words[index].start)
        paired = _clock(words, index) or _year(words, index)
        # A range ("ten fifteen minutes") is left to the cardinal path.
        if paired is not None and not _is_range(text, words, index, paired[1], day_before):
            found.append((words[index].start, words[paired[1] - 1].end, paired[0]))
            index = last_end = paired[1]
            continue
        parsed = _cardinal(words, index)
        if parsed is None:
            index += 1
            continue
        split = _count_before_worth(text, words, index, parsed[1], day_before)
        value, value_end = split or parsed
        # The "one" of "and one half" is the article of its half.
        half_one = index > 0 and words[index].text == "one" and _before_and_a_half(words, index - 1)
        if (words[index].text in _ARTICLES or half_one) and value_end == index + 1:
            # A lone article ("a point one") is prose, not a 1 for a decimal. Passed over,
            # it leaves a half sight of the count before it.
            index += 1
            continue
        fraction, end = _decimal(words, value_end)
        # A lone "one" is far more often a pronoun or "one of them" than a
        # count, and a count spelled that way is rarely what a number check is
        # for; "one hundred", "one point five", "one and a half" or "minus one"
        # still count. Before a percent or dollar word it is an amount, unless it
        # may be a tenth ("the breaking point one dollar").
        signed = index > 0 and words[index - 1].text in _SIGNS
        read = (words[index].start, words[value_end - 1].end, str(value))
        halved = _takes_and_half(text, words, value_end, read, dates)
        counted = fraction or signed or halved
        lone_one = value == 1 and value_end == index + 1 and not counted
        if lone_one and _is_one_unit(text, words, value_end):
            lone_one = _after_unclear_point(text, words, index)
        half = _folds_half(text, words, index, last_end, found, dates, after_number=after_number)
        bare_hundred = _is_bare_hundred(text, words, index, end, last_end, halved=half)
        # The tail of an ordinal ("twenty-first") is a position, not a count.
        if not (lone_one or bare_hundred) and not _is_ordinal_after(words, end, value):
            found.append((words[index].start, words[end - 1].end, f"{value}{fraction}"))
        index = last_end = end
    return found


def digitize(text: str) -> str:
    """Rewrite every counted spoken number in `text` as digits.

    Counted: "zero", "two" through "nine" on their own ("six PM"), any larger
    cardinal or decimal, a clock time ("six thirty" becomes "6:30", one
    token), and a year spoken in halves ("twenty twenty-six" becomes "2026").
    "half a" or "half an" before a scale word is half of that scale ("half a
    million" becomes "500000").
    "half a percent", "half of a percent" and "half percent", with "percent" or
    "per cent", are 0.5 ("half a percent" becomes "0.5 percent"), but with no
    article after it a "half" that follows "and" or "and a" is left to its count.
    Its count is a quantifier, a dozen or a number below 1,000, no price and no part
    of a date, right before that "and" or a comma before it, or was cut off where the
    "and" opens the text. A number after a month is its day only where "on" or a weekday
    comes before the month. A line break may also part the count from an "and" with no
    article after it, or a quantifier or a dozen from any "and", but an "And" after a
    line break opens a sentence of its own. With no count it is 0.5 ("one percent and
    half percent" becomes "1 percent and 0.5 percent"). An article before a "half" that
    is 0.5 goes with it, unless such a count comes first ("minus a half percent" becomes
    "minus 0.5 percent"). A dash between "half" and the percent word leaves both as
    they are.
    A number of one to three digits, spoken or written, directly before "and a
    half" is that number and a half ("two and a half" becomes "2.5"). "one half" reads
    there as "a half" does ("two and one half" becomes "2.5").
    A number in words that ends in "hundred" or a larger scale word takes that "one"
    itself ("two hundred and one half percent" becomes "201 0.5 percent").
    "and one half percent" with no number directly before it is 0.5 too ("a couple and
    one half percent" becomes "a couple and one 0.5 percent").
    The day of a date takes no "one half" ("on May two and one half of it" becomes
    "on May 2 and one half of it").
    "point" and its digit words right before "percent", "million", "billion" or
    "trillion" are a decimal below one ("point five percent" becomes "0.5
    percent"), unless a determiner such as "a", "the" or "this" comes right
    before "point". They are one before "per cent" too. Before "dollar",
    "dollars" or "bucks", and before "thousand" with a percent or dollar word
    after it, they are one only where "point" can be no noun: after a break, or a
    word such as "of", "is" or "costs", or "up" or "down" right after a form of
    "be" or "go" ("is up point five dollars"; "am" only after "I"; not before
    "thousand" with a percent word). After any other word ("price point",
    "breaking point") the amount is whole, and a lone "one" counted only if that
    word is "price", "basis" or a determiner.
    Between a month name and a year of the 1900s or 2000s a number is the day,
    "one" included: "May six twenty twenty six" becomes "May 6 2026".
    It is also the day before a pair of nineteen or twenty and a hyphenated
    measure ("May six twenty ten-year loans" becomes "May 6 20 10-year loans").
    A number that a hyphen joins to that pair, or that the pair repeats, is no
    day ("May twenty twenty ten-year loans" becomes "May 2020 10-year loans").
    Only a number below 100 right before a year spoken in halves is read so,
    with no punctuation from the month to the year: "May one two thousand six"
    becomes "May one 2006".
    Two numbers directly before a unit of time or "percent" are a range
    ("ten fifteen minutes" becomes "10 15 minutes"), not a clock time or a
    year, unless the pair holds an "oh" ("six oh five minutes" stays "6:05
    minutes").
    So is a pair that an unspaced hyphen joins to "day", "week", "month",
    "year", "page", "mile", "foot" or "dollar" ("two ten-year loans" becomes
    "2 10-year loans"). A hyphen between the two numbers of that pair keeps it
    one ("one-fifty-dollar fee" becomes "1:50-dollar fee"). So does "a" or "an"
    before a pair that opens with "one".
    Before "bills" or "coins", a worth of one, two, five, ten, twenty, fifty or
    hundred that a blank parts from the number before it and an unspaced hyphen
    joins to "dollar" is a number of its own ("twenty one-dollar bills" becomes
    "20 1-dollar bills"). Nothing is split off a "hundred" or a "one" right
    after a quantifier, or off the number after that "hundred" ("several hundred
    ten-dollar bills" becomes "several 110-dollar bills").
    A count that repeats the day right before it is not split from its measure
    or worth ("May two two ten-year loans" becomes "May 2 2:10-year loans").
    Directly before "basis point" or "basis points" a pair is never a clock
    time or a year: after a first word of one to nine it is one number of
    hundreds ("one fifty basis points" becomes "150 basis points"), and after
    ten or more it is a range ("ten fifteen basis points" becomes "10 15 basis
    points") unless it holds an "oh".
    A "minus" or "negative" stays a word ("minus five" is "minus 5"); the
    number check decides whether it is a sign.
    As an exception to the next sentence, a lone "one" directly before "percent",
    "per cent", "dollar", "dollars" or "bucks" is counted ("one percent" becomes
    "1 percent").
    Not counted: a lone "one", "a" or "an" ("the one who", "a lot"), a lone
    "oh", ordinals ("first", "twenty-first", "two hundredth"; a count ending on a
    unit or teen word before any other ordinal word, "a five second delay", is
    counted, so is one from a trillion up, and so is one ending on "hundred" or
    a scale word directly before "third party", "third parties", "first party",
    "second hand" or "first class"), and a bare "hundred" right
    after a quantifier or a number ("a couple hundred", "zero hundred",
    "1.5 hundred") that opens no longer number ("a few hundred thousand"),
    ends no range ("zero-hundred") and, unless hyphened to its quantifier
    ("a several-hundred-page report"), heads no compound ("a few
    hundred-dollar bills"). A bare "hundred" after "and a half" is not counted
    either, when that half folds into the number before it ("two and a half
    hundred" becomes "2.5 hundred"): blanks or one unspaced hyphen stand before
    it, and it heads no compound unless a hyphen ties it to "half". The rule
    only has to be the same on both sides
    of the check; it is deliberately narrow where a word is more often prose
    than a count.

    Args:
        text: Any text.

    Returns:
        The text with each counted number's words replaced by its digit form
        and each such "and a half" folded into its number, everything else
        untouched.

    """
    pieces: list[str] = []
    cursor = 0
    written = {match.end() for match in _WRITTEN_BEFORE_HUNDRED.finditer(text)}
    for match in _WRITTEN_BEFORE_HALF.finditer(text):
        if match["price"] is None:
            written.add(match.end())
    days = _days(text)
    dates = {match.end() for match in _DATE_BEFORE_HALF.finditer(text)}
    for chain in _chains(text):
        after_number = chain[0].start in written
        found = _replacements(text, chain, days, dates, after_number=after_number)
        for start, end, digits in found:
            pieces.extend([text[cursor:start], digits])
            cursor = end
        half = _next_half(text, chain, found)
        if half is not None:
            written.add(half)
    pieces.append(text[cursor:])
    return _DATE_OR_AND_A_HALF.sub(
        lambda match: match[0] if match["count"] is None else f"{match['count']}.5",
        "".join(pieces),
    )


@dataclass(frozen=True)
class _Half:
    """A half in a text, `place` words into it, and the line it opens as "and half percent"."""

    place: int
    percent: bool
    amount: bool
    opens: int | None

    @property
    def is_counted(self) -> bool:
        return self.opens is not None and not self.amount

    @property
    def is_parted(self) -> bool:
        return self.opens is not None and self.amount


def _words_and_halves(text: str) -> tuple[list[str], list[_Half]]:
    """The words of `digitize(text)`, with "half" for each half, and those halves.

    Each word but "half" is there twice, the second time with a "+". So where the words of two
    texts are paired up, one word outweighs a half that moved past it.
    """
    openings = [_OPENING_HALF.match(line) is not None for line in text.split("\n")]
    words: list[str] = []
    halves: list[_Half] = []
    line, first = 0, True
    # `digitize` keeps every line break, so a line has the same index in both texts.
    for match in _HALF_OR_WORD.finditer(digitize(text).lower()):
        if match["half"] is not None:
            opens = line if first and openings[line] else None
            percent, amount = match["percent"] is not None, match["amount"] is not None
            halves.append(_Half(len(words), percent, amount, opens))
        line += match[0].count("\n")
        first = match[0] == "\n"
        if match["half"] is not None:
            words.append("half")
        elif not first:
            words += [match[0], f"{match[0]}+"]
    return words, halves


def part_counted_halves(before: str, after: str) -> str:
    """`before`, with the counts parted from their halves where `after` parted them.

    A period or a capital that cleanup adds makes a line's opening "and half percent" 0.5,
    though no word changed. Where `after` has such an opening right after the same count, in
    the same place among the words of the two texts, write "And" for the "and" in `before`.

    A half that `after` has beyond those of `before` in the same place was not said. The check
    compares values, so a 0.5 lost elsewhere can hide it. Then part only as many counts as
    leave one added 0.5 for each half that was not said.

    Args:
        before: Text as spoken.
        after: Text as cleaned.

    Returns:
        The text to compare in place of `before`.

    """
    said, spoken = _words_and_halves(before)
    kept, cleaned = _words_and_halves(after)
    if not (any(h.is_counted for h in spoken) and any(h.is_parted for h in cleaned)):
        return before
    shared = [
        (block.a + offset, block.b + offset)
        for block in SequenceMatcher(None, said, kept, autojunk=False).get_matching_blocks()
        for offset in range(block.size)
        if said[block.a + offset] != "half"
    ]
    # A place is the gap between two words that the texts share, by how many come before it.
    places: defaultdict[int, tuple[list[_Half], list[_Half]]] = defaultdict(lambda: ([], []))
    ends = [[pair[side] + 1 for pair in shared] for side in (0, 1)]
    for side, halves in enumerate((spoken, cleaned)):
        for half in halves:
            places[bisect_right(ends[side], half.place)][side].append(half)
    parted: list[int] = []
    amounts = unsaid = 0
    for place, (ours, theirs) in places.items():
        line = None
        # Only the first half of a place can come right after the word before that place.
        half = theirs[0] if place and theirs else None
        if half is not None and half.is_parted and half.place == ends[1][place - 1]:
            count = kept[half.place - 1]
            same = [h.opens for h in ours if h.is_counted and said[h.place - 1] == count]
            line = same[0] if same else None
        more = sum(half.amount for half in theirs) - sum(half.amount for half in ours)
        percents = sum(half.percent for half in theirs) - sum(half.percent for half in ours)
        amounts += more
        if line is not None:
            parted.append(line)
            more -= 1
        unsaid += max(0, len(theirs) - len(ours), percents, more)
    if unsaid:
        parted = parted[: max(0, amounts - unsaid)]
    lines = before.split("\n")
    for at in parted:
        lines[at] = _OPENING_HALF.sub("And", lines[at])
    return "\n".join(lines)
