"""`alike` compares two readings once for each distinct form they are written in."""

from __future__ import annotations

from typing import TYPE_CHECKING

import scribe.pick

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pytest

Sides = tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]

# Each row: the four sides `alike` is given, then the distinct forms it compares, in order.
ROWS: list[tuple[Sides, list[Sides]]] = [
    # No rule rewrites either reading.
    (
        (("cat",), ("hat",), ("the",), ("sat",)),
        [(("cat",), ("hat",), ("the",), ("sat",))],
    ),
    # An ordinal in words is also compared in digits.
    (
        (("first",), ("fast",), ("the",), ("sat",)),
        [
            (("first",), ("fast",), ("the",), ("sat",)),
            (("1st",), ("fast",), ("the",), ("sat",)),
        ],
    ),
    # An "&" inside a word is also compared as " and ".
    (
        (("AT&T",), ("ADT",), ("the",), ("sat",)),
        [
            (("AT&T",), ("ADT",), ("the",), ("sat",)),
            (("AT and T",), ("ADT",), ("the",), ("sat",)),
        ],
    ),
    # A short form in a reading is also compared written out.
    (
        (("Dr.",), ("Drew",), ("the",), ("sat",)),
        [
            (("Dr.",), ("Drew",), ("the",), ("sat",)),
            (("doctor.",), ("Drew",), ("the",), ("sat",)),
        ],
    ),
    # A short form beside the readings only is also compared written out.
    (
        (("cat",), ("hat",), ("Dr.",), ("sat",)),
        [
            (("cat",), ("hat",), ("Dr.",), ("sat",)),
            (("cat",), ("hat",), ("doctor.",), ("sat",)),
        ],
    ),
    # A short form on both is also compared written out on the readings only.
    (
        (("Dr.",), ("Drew",), ("Mr.",), ("sat",)),
        [
            (("Dr.",), ("Drew",), ("Mr.",), ("sat",)),
            (("doctor.",), ("Drew",), ("mister.",), ("sat",)),
            (("doctor.",), ("Drew",), ("Mr.",), ("sat",)),
        ],
    ),
    # Digits come first, then "&", then the short forms, each rewriting the sides as written.
    (
        (("first", "AT&T", "Dr."), ("hat",), ("Mr.",), ("sat",)),
        [
            (("first", "AT&T", "Dr."), ("hat",), ("Mr.",), ("sat",)),
            (("1st", "AT&T", "Dr."), ("hat",), ("Mr.",), ("sat",)),
            (("first", "AT and T", "Dr."), ("hat",), ("Mr.",), ("sat",)),
            (("first", "AT&T", "doctor."), ("hat",), ("mister.",), ("sat",)),
            (("first", "AT&T", "doctor."), ("hat",), ("Mr.",), ("sat",)),
        ],
    ),
]


def test_readings_no_rule_rewrites_are_compared_once(monkeypatch: pytest.MonkeyPatch) -> None:
    compared: list[Sides] = []
    digits: list[Sequence[str]] = []
    answer = False
    in_digits = scribe.pick._in_digits  # pyright: ignore[reportPrivateUsage]  # to count its calls

    def record(
        first: Sequence[str], second: Sequence[str], before: Sequence[str], after: Sequence[str]
    ) -> bool:
        compared.append((tuple(first), tuple(second), tuple(before), tuple(after)))
        return answer

    def counted(said: Sequence[str]) -> list[str]:
        digits.append(said)
        return in_digits(said)

    monkeypatch.setattr(scribe.pick, "_alike", record)
    monkeypatch.setattr(scribe.pick, "_in_digits", counted)

    seen: list[list[Sides]] = []
    for sides, _ in ROWS:
        compared.clear()
        assert not scribe.pick.alike(*sides)
        seen.append(list(compared))

    assert seen == [forms for _, forms in ROWS]

    # The first form that holds ends the comparing: no later form is built.
    answer = True
    compared.clear()
    digits.clear()
    assert scribe.pick.alike(*ROWS[1][0])
    assert compared == ROWS[1][1][:1]
    assert digits == []
