from __future__ import annotations

from scribe.errors import InputValidationError
from scribe.voices import person_name


def test_person_name_refuses_label_variants_with_markup_or_colon() -> None:
    # The variants `scribe merge --me` and --attendees already refuse: cleanup
    # would read each as a speaker label.
    unrefused: list[str] = []
    for text in ("Speaker 1:", "**Speaker 2**", "speaker ?:", "*Speaker 3*"):
        try:
            person_name(text)
        except InputValidationError as exc:
            if "reads like a speaker label" not in str(exc):
                unrefused.append(text)
        else:
            unrefused.append(text)

    assert unrefused == []
