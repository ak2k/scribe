"""Render a `Transcript` as markdown, SRT or WebVTT.

Subtitle formats need short cues, so turns are re-split on word boundaries;
markdown keeps whole turns.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from scribe.schema import Turn

if TYPE_CHECKING:
    from collections.abc import Sequence

    from scribe.schema import Transcript, Word

_SECONDS_PER_HOUR = 3600
_SECONDS_PER_MINUTE = 60
_MS_PER_HOUR = 3_600_000
_MS_PER_MINUTE = 60_000
_MS_PER_SECOND = 1000
# How long a cue is shown when its words end at or before its start, as a recognizer times
# some short replies: a player never shows a cue that ends by its start.
_UNTIMED_CUE_SECONDS = 1.0
# The line `merge_stamp` writes, with LF, CRLF or the end of the file after it. No turn's text
# can hold one: `escape_markdown` escapes its `<`.
MERGE_STAMP_LINE = re.compile(rb"(?m)^<!-- scribe merge sha256:([0-9a-f]{64}) -->\r?(?:\n|\Z)")


def hms(seconds: float) -> str:
    """Format `seconds` as HH:MM:SS, the fraction dropped; hours are never cut to two digits.

    A time below 0 is written as 0.
    """
    whole = max(0, int(seconds))
    hours, rest = divmod(whole, _SECONDS_PER_HOUR)
    minutes, secs = divmod(rest, _SECONDS_PER_MINUTE)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _stamp(seconds: float, separator: str) -> str:
    total_ms = max(0, round(seconds * _MS_PER_SECOND))
    hours, rest = divmod(total_ms, _MS_PER_HOUR)
    minutes, rest = divmod(rest, _MS_PER_MINUTE)
    secs, millis = divmod(rest, _MS_PER_SECOND)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


_MARKUP = re.compile(r"([\\`*_<&\[])")


def escape_markdown(text: str) -> str:
    """Backslash-escape what Markdown would render as markup, so `text` shows as written."""
    return _MARKUP.sub(r"\\\1", text)


# A turn's text opens the line under its speaker heading, so a leading list number
# ("1." or "1)"), "#", ">", "-" or "+" would render as a list, heading or quote, and a
# leading "=" or "~" as a setext underline (an H1 on the speaker line) or a code fence.
# CommonMark allows up to three spaces before the marker, and a turn's text opens with
# a space when its first word is empty; the spaces stay and the backslash follows them.
# Four spaces would be indented code, which cannot interrupt the speaker's paragraph.
_BLOCK_START = re.compile(r"^( {0,3})(?:(\d+)(?=[.)])|(?=[#>+=~-]))")


def _escape_turn(text: str) -> str:
    """Escape inline markup in `text`, then a block marker it opens with."""
    return _BLOCK_START.sub(r"\1\2\\", escape_markdown(text))


def merge_stamp(digest: str) -> str:
    """Return the line that names `digest`, the sha256 of the merge a markdown renders."""
    return f"<!-- scribe merge sha256:{digest} -->\n"


def to_markdown(transcript: Transcript) -> str:
    """Render turns as a speaker-labeled markdown document.

    Args:
        transcript: A transcript whose `turns` are already built.

    Returns:
        Markdown text; empty when the transcript has no turns.

    """
    return "".join(
        f"**{turn.speaker}** [{hms(turn.start)}]\n{_escape_turn(turn.text)}\n\n"
        for turn in transcript.turns
    )


def _cue(speaker: str, words: Sequence[Word]) -> Turn:
    return Turn(
        speaker=speaker,
        start=words[0].start,
        # Overlapping speech leaves words in start order, not end order.
        end=max(word.end for word in words),
        text=" ".join(word.text for word in words),
    )


def _split(speaker: str, words: Sequence[Word], max_seconds: float, max_chars: int) -> list[Turn]:
    groups: list[list[Word]] = [[words[0]]]
    for word in words[1:]:
        current = groups[-1]
        width = len(" ".join(w.text for w in current)) + 1 + len(word.text)
        if width > max_chars or (word.end - current[0].start) > max_seconds:
            groups.append([word])
        else:
            current.append(word)
    return [_cue(speaker, group) for group in groups]


def _shown(cue: Turn) -> Turn:
    """`cue` from 0 at the earliest, its end past its start by a millisecond at the least."""
    start = max(cue.start, 0.0)
    end = cue.end
    if round(end * _MS_PER_SECOND) <= round(start * _MS_PER_SECOND):
        end = start + _UNTIMED_CUE_SECONDS
    return cue.model_copy(update={"start": start, "end": end})


def _own_words(transcript: Transcript) -> list[list[Word]] | None:
    """Each turn's own words, where the turns are the words cut into runs in order.

    None where they are not: a turns-only transcript, or turns not built from
    these words. A word with no text shows nothing and is left out.
    """
    words = [word for word in transcript.words if word.text.split()]
    owned: list[list[Word]] = []
    index = 0
    for turn in transcript.turns:
        expected = turn.text.split()
        held: list[Word] = []
        tokens: list[str] = []
        while len(tokens) < len(expected) and index < len(words):
            held.append(words[index])
            tokens.extend(words[index].text.split())
            index += 1
        if tokens != expected:
            return None
        owned.append(held)
    return owned if index == len(words) else None


def build_cues(
    transcript: Transcript, *, max_seconds: float = 7.0, max_chars: int = 84
) -> list[Turn]:
    """Split turns into subtitle-sized cues on word boundaries.

    A cue closes when the next word would push it past either limit; a single
    word longer than `max_chars` still forms its own cue.

    Args:
        transcript: A transcript whose `turns` are already built.
        max_seconds: Longest cue duration before a split.
        max_chars: Longest cue text before a split.

    Returns:
        Cues in transcript order, each carrying its turn's speaker label and
        only that turn's own words, so every word is in one cue under the
        speaker markdown shows it under. Where the turns are not the words cut
        in order (a turns-only transcript has no word timings), each turn is
        one unsplit cue. A cue's start below 0 is moved to 0 first. Every cue
        then ends after it starts: one whose end is at or before its start, to
        the millisecond, ends one second after its start, even where that
        overlaps the next cue.

    """
    owned = _own_words(transcript)
    if owned is None:
        return [_shown(turn) for turn in transcript.turns]
    # Ownership is membership, not time: overlapping speech puts one speaker's
    # word inside another's span, and a span test would hand it to the wrong one.
    cues: list[Turn] = []
    for turn, words in zip(transcript.turns, owned, strict=True):
        cues.extend(_split(turn.speaker, words, max_seconds, max_chars) if words else [turn])
    return [_shown(cue) for cue in cues]


def to_srt(transcript: Transcript) -> str:
    """Render cues as SubRip (`.srt`) text."""
    return "".join(
        f"{index}\n{_stamp(cue.start, ',')} --> {_stamp(cue.end, ',')}\n"
        f"{cue.speaker}: {cue.text}\n\n"
        for index, cue in enumerate(build_cues(transcript), start=1)
    )


def escape_vtt(text: str) -> str:
    """Escape `&`, `<` and `>` as WebVTT cue text requires, `&` first."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_vtt(transcript: Transcript) -> str:
    """Render cues as WebVTT (`.vtt`) text, with markup characters escaped."""
    body = "".join(
        f"{_stamp(cue.start, '.')} --> {_stamp(cue.end, '.')}\n"
        f"{escape_vtt(cue.speaker)}: {escape_vtt(cue.text)}\n\n"
        for cue in build_cues(transcript)
    )
    return "WEBVTT\n\n" + body
