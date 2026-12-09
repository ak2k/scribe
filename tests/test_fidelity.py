from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scribe.cleanup import DEFAULT_CHUNK_WORDS, CleanupRequest
from scribe.fidelity import ContentSpan, MovedSpan, check_fidelity
from scribe.schema import Turn

Spec = tuple[str, str]


def _request(
    specs: list[Spec],
    *,
    speaker_key: dict[str, str] | None = None,
    glossary: dict[str, str] | None = None,
) -> CleanupRequest:
    return CleanupRequest(
        turns=[
            Turn(speaker=speaker, start=float(index), end=index + 0.9, text=text)
            for index, (speaker, text) in enumerate(specs)
        ],
        speaker_key=speaker_key or {},
        glossary=glossary or {},
    )


SHIP: list[Spec] = [
    ("Speaker 1", "we ship on monday"),
    ("Speaker 2", "the deploy is on thursday"),
]


def test_a_faithful_copy_edit_finds_nothing() -> None:
    result = check_fidelity(
        _request(SHIP), "Speaker 1: We ship on Monday.\n\nSpeaker 2: The deploy is on Thursday.\n"
    )

    assert result.words_checked == 9
    assert result.moved_words == 0
    assert result.content_edit_words == 0
    assert result.content_edits_per_1000 == 0.0


def test_a_sentence_given_to_the_other_speaker_is_a_move() -> None:
    result = check_fidelity(
        _request(SHIP), "Speaker 1: We ship on Monday. The deploy is on Thursday.\n"
    )

    assert result.moved_words == 5
    assert result.moved_spans == [
        MovedSpan(
            turn=2,
            from_speaker="Speaker 2",
            to_speaker="Speaker 1",
            words="the deploy is on thursday",
        )
    ]
    assert result.content_edit_words == 0


def test_a_backchannel_moved_into_the_next_speakers_paragraph_is_a_move() -> None:
    request = _request([("Speaker 1", "we ship on monday yep"), ("Speaker 2", "okay cool")])

    result = check_fidelity(request, "Speaker 1: We ship on Monday.\n\nSpeaker 2: Yep. Okay, cool.")

    assert result.moved_words == 1
    assert result.moved_spans[0].words == "yep"


def test_fillers_stutters_and_case_are_not_content_edits() -> None:
    request = _request(
        [
            ("Speaker 1", "okay um so we we need the bu- budget you know by friday"),
            ("Speaker 2", "uh right I mean sort of the the whole plan plan"),
        ]
    )

    result = check_fidelity(
        request,
        "Speaker 1: OKAY, so we need the budget by Friday.\n\nSpeaker 2: Right, the whole plan.",
    )

    assert result.content_edit_words == 0
    assert result.moved_words == 0


def test_a_paraphrase_with_no_number_in_it_is_a_content_edit() -> None:
    request = _request([("Speaker 1", "we should probably wait for the review")])

    result = check_fidelity(request, "Speaker 1: We must wait for the review.\n")

    assert result.moved_words == 0
    assert result.content_edit_words == 2
    assert result.content_edits_per_1000 == 285.7
    assert result.content_spans == [ContentSpan(turn=1, before="should probably", after="must")]


def test_a_glossary_substitution_is_not_counted_made_or_not() -> None:
    request = _request(
        [("Speaker 1", "we asked cloud code about ackme")],
        glossary={"cloud code": "Claude Code", "ackme": "Acme"},
    )

    made = check_fidelity(request, "Speaker 1: We asked Claude Code about Acme.\n")
    missed = check_fidelity(request, "Speaker 1: We asked cloud code about ackme.\n")

    assert made.content_edit_words == 0
    assert missed.content_edit_words == 0


def test_a_chained_glossary_substitution_is_not_counted_made_or_not() -> None:
    request = _request(
        [("Speaker 1", "we used cloud coat today")],
        glossary={"cloud": "Claude", "Claude coat": "Claude Code"},
    )

    for output in ("Claude Code", "Claude coat", "cloud coat"):
        result = check_fidelity(request, f"Speaker 1: We used {output} today.\n")

        assert (output, result.content_edit_words) == (output, 0)


def test_a_split_turn_echoed_unchanged_counts_no_glossary_edit() -> None:
    request = _request(
        [("Speaker 1", "we toured Walter Hobing Home yesterday")],
        glossary={"Walter Hobing": "Walter Hoving", "Hobing Home": "Hoving Home"},
    )

    result = check_fidelity(
        request, "Speaker 1: We toured Walter\n\nSpeaker 1: Hobing Home yesterday.\n", max_words=3
    )

    assert result.content_edit_words == 0


def test_a_glossary_pair_made_beside_a_missed_one_it_overlaps_is_not_counted() -> None:
    request = _request(
        [("Speaker 1", "we asked Doctor Hobing yesterday")],
        glossary={"Doctor Hobing": "Doctor Hoving", "Hobing": "Hoving", "Doctor": "Dr"},
    )

    result = check_fidelity(request, "Speaker 1: We asked Dr. Hobing yesterday.\n")

    assert result.content_edit_words == 0


@pytest.mark.parametrize(
    ("name", "glossary", "written"),
    [
        pytest.param(
            "Doctor Hobing",
            {"Doctor Hobing": "Doctor Hoving", "Doctor": "Dr", "Dr Hobing": "Dr Hoving"},
            "Dr. Hobing",
            id="one-made",
        ),
        pytest.param(
            "Doctor Walter Hobing",
            {
                "Walter Hobing": "Walter Hoving",
                "Doctor": "Dr",
                "Walter": "W",
                "Dr W Hobing": "Dr W Hoving",
            },
            "Dr. W. Hobing",
            id="two-made",
        ),
    ],
)
def test_a_glossary_pair_missed_where_only_pairs_made_out_of_order_reach_it_is_not_counted(
    name: str, glossary: dict[str, str], written: str
) -> None:
    request = _request([("Speaker 1", f"we asked {name} yesterday")], glossary=glossary)

    result = check_fidelity(request, f"Speaker 1: We asked {written} yesterday.\n")

    assert result.content_edit_words == 0


def test_a_glossary_pair_written_backward_is_counted() -> None:
    request = _request(
        [("Speaker 1", "we toured the walter hoving home")],
        glossary={"Walter Hobing Home": "Walter Hoving Home"},
    )

    result = check_fidelity(request, "Speaker 1: We toured the Walter Hobing Home.\n")

    assert result.content_edit_words == 1
    assert result.content_spans == [ContentSpan(turn=1, before="hoving", after="hobing")]


def test_the_same_substitution_without_a_glossary_entry_is_counted() -> None:
    result = check_fidelity(
        _request([("Speaker 1", "we asked cloud about it")]), "Speaker 1: We asked Claude about it."
    )

    assert result.content_edit_words == 1


def test_a_value_rewritten_as_the_number_check_accepts_is_not_counted() -> None:
    request = _request([("Speaker 1", "about ten percent of two million dollars")])

    result = check_fidelity(request, "Speaker 1: About 10% of $2M.\n")

    assert result.content_edit_words == 0


def test_a_compound_joined_with_a_hyphen_is_not_counted() -> None:
    result = check_fidelity(
        _request([("Speaker 1", "book a follow up call")]), "Speaker 1: Book a follow-up call."
    )

    assert result.content_edit_words == 0


def test_a_word_said_on_both_sides_of_a_turn_boundary_pairs_with_its_own_speaker() -> None:
    # Matched on words alone, the kept "right" pairs with the first copy, which
    # is Speaker 1's, and reads as moved to Speaker 2.
    request = _request([("Speaker 1", "right"), ("Speaker 2", "right")])

    result = check_fidelity(request, "Speaker 2: Right.\n")

    assert result.moved_words == 0
    assert result.content_edit_words == 1
    assert result.content_spans == [ContentSpan(turn=1, before="right", after="")]


def test_relabeled_and_upper_cased_labels_are_read_as_the_key_names_them() -> None:
    request = _request(SHIP, speaker_key={"Speaker 1": "Ann Lee", "Speaker 2": "Bo"})

    result = check_fidelity(
        request, "**ANN LEE:** We ship on Monday.\n\nBO: The deploy is on Thursday."
    )

    assert result.moved_words == 0
    assert result.content_edit_words == 0


def test_a_paragraph_without_a_label_continues_the_speaker_above_it() -> None:
    kept = check_fidelity(
        _request(SHIP), "Speaker 1: We ship\n\non Monday.\n\nSpeaker 2: The deploy is on Thursday."
    )
    moved = check_fidelity(
        _request(SHIP), "Speaker 1: We ship on Monday.\n\nThe deploy is on Thursday.\n"
    )

    assert kept.moved_words == 0
    # Read under Speaker 1, whose paragraph it follows, Speaker 2's words moved.
    assert moved.moved_words == 5


def test_speech_before_any_label_is_never_a_move() -> None:
    result = check_fidelity(
        _request(SHIP), "We ship on Monday.\n\nSpeaker 2: The deploy is on Thursday."
    )

    assert result.moved_words == 0


def test_spans_are_capped_and_short() -> None:
    specs: list[Spec] = [
        (
            f"Speaker {1 + index % 2}",
            f"kept{index} alpha beta gamma delta epsilon zeta eta theta iota",
        )
        for index in range(30)
    ]
    text = "\n\n".join(
        f"{speaker}: kept{index} rewritten." for index, (speaker, _) in enumerate(specs)
    )

    result = check_fidelity(_request(specs), text)

    assert result.content_edit_words == 270
    assert len(result.content_spans) == 20
    assert result.content_spans[3] == ContentSpan(
        turn=4, before="alpha beta gamma delta epsilon zeta eta theta", after="rewritten"
    )


def test_every_dropped_phrase_is_listed_past_the_cap() -> None:
    swaps: list[Spec] = [
        (f"Speaker {1 + index % 2}", f"kept{index} alpha beta gamma") for index in range(25)
    ]
    drops: list[Spec] = [
        (f"Speaker {1 + index % 2}", f"kept{index} we will not ship it") for index in range(25, 30)
    ]
    text = "\n\n".join(
        [f"{speaker}: kept{index} rewritten." for index, (speaker, _) in enumerate(swaps)]
        + [f"{speaker}: kept{25 + index}." for index, (speaker, _) in enumerate(drops)]
    )

    result = check_fidelity(_request(swaps + drops), text)

    dropped = [span for span in result.content_spans if not span.after]
    assert [span.turn for span in dropped] == [26, 27, 28, 29, 30]
    assert {span.before for span in dropped} == {"we will not ship it"}
    assert len(result.content_spans) == 25


def test_an_empty_input_checks_nothing() -> None:
    result = check_fidelity(_request([]), "")

    assert result.words_checked == 0
    assert result.content_edits_per_1000 == 0.0


# No word here begins another, so a stutter fragment is the only prefix.
_VOCABULARY = ["budget", "vendor", "plan", "launch", "review", "hiring", "agenda", "ackme"]
_SPOKEN_FILLERS = ["um", "uh", "er", "you know", "like", "I mean", "sort of", "kind of"]
_HEDGES = {"sort of", "kind of"}
_KEY = {"Speaker 1": "Ann Lee", "Speaker 2": "Bo"}
_GLOSSARY = {"ackme": "Acme"}


@st.composite
def _allowed_edits(draw: st.DrawFn) -> tuple[CleanupRequest, str]:
    """Turns, and a cleaned text made of them by allowed edits only."""
    keyed = draw(st.booleans())
    specs: list[Spec] = []
    paragraphs: list[str] = []
    last = None
    for _ in range(draw(st.integers(min_value=1, max_value=5))):
        speaker = draw(st.sampled_from(["Speaker 1", "Speaker 2", "Speaker 3"]))
        words = draw(st.lists(st.sampled_from(_VOCABULARY), min_size=1, max_size=5, unique=True))
        if last is not None and draw(st.booleans()):
            words = [last, *(word for word in words if word != last)]
        spoken: list[str] = []
        written: list[str] = []
        for word in words:
            if filler := draw(st.sampled_from([None, *_SPOKEN_FILLERS])):
                spoken.append(filler)
                # Before a bare word a hedge qualifies it; before an article it is filler.
                if filler in _HEDGES:
                    spoken.append("the")
                    written.append("the")
            stutter = draw(st.sampled_from(["", word, f"{word[:2]}-"]))
            spoken.extend([stutter, word] if stutter else [word])
            shown = _GLOSSARY.get(word, word)
            shown = draw(st.sampled_from([shown, shown.upper(), shown.capitalize()]))
            written.append(shown + draw(st.sampled_from(["", ",", ".", "?"])))
        if draw(st.booleans()):
            spoken.append("ten percent")
            written.append("10%.")
        specs.append((speaker, " ".join(spoken)))
        last = words[-1]
        label = _KEY.get(speaker, speaker) if keyed else speaker
        prefix = draw(
            st.sampled_from([f"{label}:", f"{label.upper()}:", f"**{label}:**", f"**{label}**:"])
        )
        cut = draw(st.integers(min_value=1, max_value=len(written)))
        paragraph = f"{prefix} {' '.join(written[:cut])}"
        if written[cut:]:
            paragraph += f"\n\n{' '.join(written[cut:])}"
        paragraphs.append(paragraph)
    request = _request(specs, speaker_key=_KEY if keyed else None, glossary=_GLOSSARY)
    return request, "\n\n".join(paragraphs) + "\n"


@given(_allowed_edits())
def test_allowed_edits_alone_move_and_change_nothing(case: tuple[CleanupRequest, str]) -> None:
    request, text = case

    result = check_fidelity(request, text)

    assert result.moved_words == 0
    assert result.content_edit_words == 0


def test_an_insertion_is_reported_at_the_turn_it_follows() -> None:
    request = _request([("Speaker 1", "we ship"), ("Speaker 2", "on friday")])

    result = check_fidelity(request, "Speaker 1: We ship today.\n\nSpeaker 2: On Friday.")

    assert result.content_spans == [ContentSpan(turn=1, before="", after="today")]


def test_an_insertion_with_no_input_word_to_follow_is_reported_at_the_first_id() -> None:
    result = check_fidelity(_request([("Speaker 1", "um uh")]), "Speaker 1: Hello.")

    assert result.content_spans == [ContentSpan(turn=1, before="", after="hello")]


def test_moved_spans_are_capped_but_every_move_is_counted() -> None:
    specs: list[Spec] = [(f"Speaker {1 + index % 2}", f"said{index} here") for index in range(50)]
    text = "Speaker 1: " + " ".join(f"said{index} here" for index in range(50))

    result = check_fidelity(_request(specs), text)

    assert result.moved_words == 50
    assert len(result.moved_spans) == 20


def test_a_glossary_entry_with_no_letters_to_match_is_skipped() -> None:
    request = _request([("Speaker 1", "we ship on monday")], glossary={"...": "etc"})

    result = check_fidelity(request, "Speaker 1: We ship on Monday...")

    assert result.content_edit_words == 0


def test_a_sentence_moved_and_reordered_past_kept_speech_is_a_move() -> None:
    request = _request(
        [
            ("Speaker 1", "we ship on monday"),
            ("Speaker 2", "the budget is approved"),
            ("Speaker 1", "and we test on tuesday"),
        ]
    )

    result = check_fidelity(
        request, "Speaker 1: We ship on Monday and we test on Tuesday. The budget is approved.\n"
    )

    assert result.moved_words == 4
    assert result.moved_spans == [
        MovedSpan(
            turn=2, from_speaker="Speaker 2", to_speaker="Speaker 1", words="the budget is approved"
        )
    ]
    assert result.content_edit_words == 0


_MONOLOGUE = [f"part{n} alpha beta gamma delta." for n in range(5)]


@pytest.mark.parametrize(
    ("pieces", "max_words"),
    [pytest.param(1, 6000, id="whole"), *[pytest.param(n, 5, id=f"{n}-pieces") for n in (3, 4, 5)]],
)
def test_opening_words_moved_to_the_next_speaker_are_a_move_however_the_turn_was_split(
    pieces: int, max_words: int
) -> None:
    # Reach counts diarized turns: a monologue sent in pieces is still one turn
    # away from the speaker after it.
    monologue = " ".join(_MONOLOGUE[:pieces] if pieces > 1 else _MONOLOGUE)
    request = _request([("Speaker 1", monologue), ("Speaker 2", "that sounds good to me")])
    kept = monologue.split(" ", 3)[3]

    result = check_fidelity(
        request,
        f"Speaker 1: {kept}\n\nSpeaker 2: Part0 alpha beta. That sounds good to me.\n",
        max_words=max_words,
    )

    assert result.moved_words == 3
    # Named by the id of the piece the words were said in.
    assert result.moved_spans == [
        MovedSpan(
            turn=1, from_speaker="Speaker 1", to_speaker="Speaker 2", words="part0 alpha beta"
        )
    ]


def test_a_short_run_reordered_to_another_speaker_stays_a_content_edit() -> None:
    # Two common words recur by chance across a meeting; pairing them far from
    # where they were said would report moves nobody made.
    request = _request(
        [("Speaker 1", "we ship on monday"), ("Speaker 2", "yeah sure"), ("Speaker 1", "then test")]
    )

    result = check_fidelity(request, "Speaker 1: We ship on Monday, then test. Yeah, sure.\n")

    assert result.moved_words == 0
    assert result.content_edit_words == 4


def test_a_whole_turn_moved_to_a_turn_far_away_is_a_move() -> None:
    specs: list[Spec] = [
        ("Speaker 1", "we ship on monday"),
        ("Speaker 2", "the budget is approved"),
        *[(f"Speaker {1 + index % 2}", f"filler{index} words here") for index in range(5)],
    ]
    # The last turn is Speaker 1's, 5 turns from Speaker 2's: far, and another speaker.
    text = "\n\n".join(f"{speaker}: {spoken}" for speaker, spoken in [specs[0], *specs[2:]])

    result = check_fidelity(_request(specs), f"{text} The budget is approved.\n")

    assert result.moved_words == 4
    assert result.content_edit_words == 0
    assert [(span.turn, span.from_speaker, span.words) for span in result.moved_spans] == [
        (2, "Speaker 2", "the budget is approved")
    ]


def test_part_of_a_turn_reordered_to_a_turn_far_away_stays_a_content_edit() -> None:
    specs: list[Spec] = [
        ("Speaker 1", "we ship on monday"),
        ("Speaker 2", "so the budget is approved now"),
        *[(f"Speaker {1 + index % 2}", f"filler{index} words here") for index in range(5)],
    ]
    kept = [specs[0], ("Speaker 2", "so now"), *specs[2:]]
    text = "\n\n".join(f"{speaker}: {spoken}" for speaker, spoken in kept)

    result = check_fidelity(_request(specs), f"{text} The budget is approved.\n")

    assert result.moved_words == 0
    assert result.content_edit_words == 8


def test_words_of_two_turns_returned_to_a_turn_far_away_stay_a_content_edit() -> None:
    # The run is as long as the turn it starts in, but it ends in the next turn.
    specs: list[Spec] = [
        ("Speaker 1", "aa bb cc dd"),
        ("Speaker 2", "ee ff gg hh"),
        *[(f"Speaker {1 + index % 2}", f"filler{index} words here") for index in range(5)],
        ("Speaker 3", "closing remarks"),
    ]
    kept = [("Speaker 1", "aa bb"), ("Speaker 2", "gg hh"), *specs[2:]]
    text = "\n\n".join(f"{speaker}: {spoken}" for speaker, spoken in kept)

    result = check_fidelity(_request(specs), f"{text} cc dd ee ff.\n")

    assert result.moved_words == 0
    assert result.content_edit_words == 8


# xAI writes some stutters as one word, the cut-off start glued to the word begun again.
def test_a_stutter_glued_to_the_word_cleanup_kept_is_not_a_content_edit() -> None:
    request = _request(
        [("Speaker 1", "it was tototally the benefibenefit and obobviously effeffectively free")]
    )

    result = check_fidelity(
        request, "Speaker 1: It was totally the benefit and obviously effectively free.\n"
    )

    assert result.content_spans == []
    assert result.content_edit_words == 0


def test_a_number_cut_to_its_last_digits_is_a_content_edit() -> None:
    request = _request([("Speaker 1", "we ship in twenty two days"), ("Speaker 2", "code 1111")])

    result = check_fidelity(request, "Speaker 1: We ship in two days.\n\nSpeaker 2: Code 11.\n")

    assert result.content_spans == [
        ContentSpan(turn=1, before="22", after="2"),
        ContentSpan(turn=2, before="1111", after="11"),
    ]
    assert result.content_edit_words == 2


def test_a_stutter_of_letters_glued_to_a_word_with_a_digit_is_a_move_not_an_edit() -> None:
    request = _request([("Speaker 1", "we deploy to ss3"), ("Speaker 2", "today")])

    result = check_fidelity(request, "Speaker 1: We deploy to\n\nSpeaker 2: S3 today.\n")

    assert result.moved_spans == [
        MovedSpan(turn=1, from_speaker="Speaker 1", to_speaker="Speaker 2", words="s3")
    ]
    assert result.content_edit_words == 0


def test_a_glued_stutter_pairs_with_the_kept_word_under_its_own_speaker() -> None:
    cleaned = "Speaker 1: We ship today.\n\nSpeaker 2: Today works.\n"
    said_once = check_fidelity(
        _request([("Speaker 1", "we ship tomorrow"), ("Speaker 2", "today works")]), cleaned
    )

    result = check_fidelity(
        _request([("Speaker 1", "we ship tomorrow"), ("Speaker 2", "totoday works")]), cleaned
    )

    assert result.moved_spans == []
    assert result.content_spans == [ContentSpan(turn=1, before="tomorrow", after="today")]
    assert result == said_once


def test_a_glued_stutter_undoes_no_match_outside_its_region() -> None:
    request = _request([("Speaker 1", "tests"), ("Speaker 2", "run locally run tetests")])

    result = check_fidelity(
        request, "Speaker 1: Tests run locally.\n\nSpeaker 2: Run tests locally, then run tests.\n"
    )

    assert result.moved_spans == []
    assert result.content_edit_words == 4


def test_a_glued_stutter_is_spared_only_where_check_fidelity_documents() -> None:
    request = _request([("Speaker 1", "i tototally agree")])

    result = check_fidelity(request, "Speaker 1: I totally completely agree.\n")

    assert result.content_spans == [
        ContentSpan(turn=1, before="tototally", after="totally completely")
    ]
    doc = " ".join((check_fidelity.__doc__ or "").split())
    assert "glued" not in doc.split("before aligning:")[1].split(". ")[0]
    assert "only in a region left unmatched with as many words on each side" in doc


def test_a_whole_word_the_next_word_begins_with_is_a_deleted_word() -> None:
    request = _request(
        [("Speaker 1", "i did not notice it"), ("Speaker 2", "there are no notes yet")]
    )

    result = check_fidelity(
        request, "Speaker 1: I did notice it.\n\nSpeaker 2: There are notes yet."
    )

    assert result.content_edit_words == 2
    assert result.content_spans == [
        ContentSpan(turn=1, before="not", after=""),
        ContentSpan(turn=2, before="no", after=""),
    ]


def test_a_run_reordered_under_its_own_speaker_is_not_a_move() -> None:
    request = _request([("Speaker 1", "alpha beta gamma delta"), ("Speaker 2", "that sounds good")])

    result = check_fidelity(
        request, "Speaker 2: That sounds good.\n\nSpeaker 1: Alpha beta gamma delta."
    )

    assert result.moved_words == 0
    assert result.content_edit_words == 6


def test_a_replaced_run_sharing_no_words_is_a_content_edit() -> None:
    request = _request(
        [("Speaker 1", "we ship on monday"), ("Speaker 2", "red green blue"), ("Speaker 1", "then")]
    )

    result = check_fidelity(
        request,
        "Speaker 1: We ship on Monday.\n\nSpeaker 2: Cyan magenta yellow.\n\nSpeaker 1: Then.",
    )

    assert result.moved_words == 0
    assert result.content_spans == [
        ContentSpan(turn=2, before="red green blue", after="cyan magenta yellow")
    ]


def test_an_er_removed_is_not_a_content_edit() -> None:
    result = check_fidelity(
        _request([("Speaker 1", "we er ship on monday")]), "Speaker 1: We ship on Monday."
    )

    assert result.content_edit_words == 0


@pytest.mark.parametrize(
    ("spoken", "cleaned", "dropped"),
    [
        ("i kind of agree with the plan", "I agree with the plan.", "kind of"),
        ("the vendor is sort of expensive", "The vendor is expensive.", "sort of"),
        ("that kind of budget needs review", "That budget needs review.", "kind of"),
        ("we like the plan", "We the plan.", "like"),
        ("i'd like a review", "I'd a review.", "like"),
    ],
)
def test_a_hedge_or_a_verb_removed_is_a_content_edit(
    spoken: str, cleaned: str, dropped: str
) -> None:
    result = check_fidelity(_request([("Speaker 1", spoken)]), f"Speaker 1: {cleaned}")

    assert result.content_spans == [ContentSpan(turn=1, before=dropped, after="")]


@pytest.mark.parametrize(
    ("spoken", "cleaned"),
    [
        ("it is kind of a mess", "It is a mess."),
        ("sort of the whole plan", "The whole plan."),
        ("it was sort of like a review", "It was a review."),
        ("we shipped it kind of", "We shipped it."),
        ("the budget like is late", "The budget is late."),
        ("we could do like a review", "We could do a review."),
        ("i kind of agree", "I kind of agree."),
        ("we like the plan", "We like the plan."),
    ],
)
def test_a_filler_removed_or_a_hedge_kept_is_not_a_content_edit(spoken: str, cleaned: str) -> None:
    result = check_fidelity(_request([("Speaker 1", spoken)]), f"Speaker 1: {cleaned}")

    assert result.content_edit_words == 0


def test_a_restart_cleanup_removed_is_not_a_content_edit() -> None:
    # The alignment drops the first "we can" in one case and the second in the other.
    for spoken, cleaned in [
        ("we can just we can ship it", "We can ship it."),
        ("so we can just we can ship", "So we can ship."),
    ]:
        result = check_fidelity(_request([("Speaker 1", spoken)]), f"Speaker 1: {cleaned}")

        assert result.content_edit_words == 0, spoken
        assert result.content_spans == [], spoken


@pytest.mark.parametrize(
    ("specs", "cleaned", "dropped"),
    [
        # Five words deleted is a clause dropped, not a restart.
        (
            [("Speaker 1", "we can just wait now we can ship")],
            "Speaker 1: We can ship.",
            "we can just wait now",
        ),
        # The deleted word is said again further away than right beside the run.
        (
            [("Speaker 1", "we ship it then we ship it")],
            "Speaker 1: We it then we ship it.",
            "ship",
        ),
        # The word beside the run belongs to another turn.
        (
            [("Speaker 1", "ship it we can"), ("Speaker 2", "we can ship it")],
            "Speaker 1: Ship it.\n\nSpeaker 2: We can ship it.",
            "we can",
        ),
        # The word beside the run is deleted too, so nothing was resumed.
        (
            [("Speaker 1", "we can just we can ship it")],
            "Speaker 1: Just ship it.",
            "we can",
        ),
        # The run is more than its words: the input words after "we can" were replaced.
        (
            [("Speaker 1", "we can just we can ship")],
            "Speaker 1: We can quickly ship.",
            "just we can",
        ),
        # The run runs over a turn boundary, though the word before it is its last word.
        (
            [("Speaker 1", "can it we"), ("Speaker 2", "can ship")],
            "Speaker 1: Can.\n\nSpeaker 2: Ship.",
            "it we can",
        ),
    ],
)
def test_a_deletion_that_is_no_restart_stays_a_content_edit(
    specs: list[Spec], cleaned: str, dropped: str
) -> None:
    result = check_fidelity(_request(specs), cleaned)

    assert {span.before for span in result.content_spans} == {dropped}


def test_a_restart_judged_after_moves_leaves_a_moved_run_a_move() -> None:
    # Only the move search across regions pairs the deleted run with its copy
    # under Speaker 2; in the second case the tail it leaves, "it ship", is a
    # restart at its own place in the input.
    for specs, cleaned in [
        (
            [("Speaker 1", "ok ship we can ship"), ("Speaker 2", "hmm yes")],
            "Speaker 1: Ok ship.\n\nSpeaker 2: Hmm. We can ship. Yes.",
        ),
        (
            [("Speaker 1", "ok we can ship it ship done"), ("Speaker 2", "hmm yes")],
            "Speaker 1: Ok done.\n\nSpeaker 2: Hmm. We can ship. Yes.",
        ),
    ]:
        result = check_fidelity(_request(specs), cleaned)

        assert result.moved_words == 3, specs
        assert result.content_edit_words == 0, specs


def test_a_pair_written_backward_beside_the_same_pair_made_elsewhere_is_counted() -> None:
    # A pair folds an output word only where the input words it replaced can hold the
    # pair's left side, not wherever any input piece can: each case writes "code" as "coat".
    glossary = {"cloud": "Claude", "Claude coat": "Claude Code"}
    cases = [
        (
            [("Speaker 1", "we used cloud coat today"), ("Speaker 2", "we installed Claude Code")],
            "Speaker 1: We used cloud coat today.\n\nSpeaker 2: We installed Claude coat.\n",
        ),
        (
            [("Speaker 1", "we mentioned cloud coat then installed Claude Code")],
            "Speaker 1: We mentioned Claude Code then installed Claude coat.\n",
        ),
        (
            [("Speaker 1", "we used cloud coat today"), ("Speaker 2", "claude code is ready")],
            "Speaker 1: We used cloud coat today.\n\nSpeaker 2: Claude coat is ready.\n",
        ),
    ]

    edits = [
        check_fidelity(_request(turns, glossary=glossary), text).content_edit_words
        for turns, text in cases
    ]

    assert edits == [1, 1, 1]


@pytest.mark.parametrize(
    ("specs", "max_words"),
    [
        pytest.param(
            [("Speaker 1", "we used cloud"), ("Speaker 1", "coat today")],
            DEFAULT_CHUNK_WORDS,
            id="two-turns",
        ),
        pytest.param([("Speaker 1", "we used cloud coat today")], 3, id="split-turn"),
    ],
)
def test_a_left_side_across_two_sent_pieces_echoed_on_one_line_counts_no_edit(
    specs: list[Spec], max_words: int
) -> None:
    # Each sent piece is folded alone, so words of two pieces never hold a pair's left side.
    request = _request(specs, glossary={"cloud": "Claude", "Claude coat": "Claude Code"})

    for output in ("cloud coat", "Claude coat"):
        text = f"Speaker 1: We used {output} today.\n"
        result = check_fidelity(request, text, max_words=max_words)

        assert (output, result.content_edit_words) == (output, 0)


def test_a_pair_written_backward_beside_the_same_word_of_the_turn_before_is_counted() -> None:
    # The output "cloud" of Speaker 2 is read against Speaker 2's "Claude", not against the
    # "cloud" Speaker 1 said one word earlier.
    request = _request(
        [("Speaker 1", "I said cloud"), ("Speaker 2", "Claude handles that")],
        glossary={"cloud": "Claude"},
    )

    result = check_fidelity(
        request, "Speaker 1: I said Claude.\n\nSpeaker 2: Cloud handles that.\n"
    )

    assert result.content_edit_words == 1
    assert result.content_spans == [ContentSpan(turn=2, before="claude", after="cloud")]


def test_a_pair_made_once_in_a_changed_run_holds_no_second_copy_of_its_right_side() -> None:
    request = _request(
        [("Speaker 1", "we compared post gress verses PostgreSQL today")],
        glossary={"post gress": "Postgres", "Postgres": "PostgreSQL", "verses": "versus"},
    )

    result = check_fidelity(request, "Speaker 1: We compared Postgres versus Postgres today.\n")

    assert result.content_edit_words == 1
    assert result.content_spans == [ContentSpan(turn=1, before="postgresql", after="postgres")]


def test_a_chain_made_only_at_its_first_pair_is_not_counted() -> None:
    request = _request(
        [("Speaker 1", "we visited Acme Incorporated yesterday")],
        glossary={"Acme Incorporated": "Acme Corp", "Corp": "Corporation"},
    )

    result = check_fidelity(request, "Speaker 1: We visited Acme Corp yesterday.\n")

    assert result.content_edit_words == 0


def test_a_pair_with_no_right_side_is_not_counted_made_or_not() -> None:
    request = _request([("Speaker 1", "we did it you see")], glossary={"you see": ""})

    for output in ("We did it, you see.", "We did it."):
        result = check_fidelity(request, f"Speaker 1: {output}\n")

        assert (output, result.content_edit_words) == (output, 0)


def test_a_left_side_two_sent_pieces_hold_only_together_counts_no_edit() -> None:
    # Each piece holds a part of the left side and the pair across the join, but neither
    # holds the whole: the input side, folded one piece at a time, never makes the pair.
    request = _request(
        [("Speaker 1", "we compared New York and New"), ("Speaker 1", "York State today")],
        glossary={"New York and New York State": "New York City and New York State"},
    )

    result = check_fidelity(request, "Speaker 1: We compared New York and New York State today.\n")

    assert result.content_edit_words == 0


@pytest.mark.parametrize(
    ("first", "second", "output", "spans"),
    [
        pytest.param(
            "I said cloud cloud",
            "Claude handles that",
            "Cloud handles that.",
            [ContentSpan(turn=2, before="claude", after="cloud")],
            id="backward",
        ),
        pytest.param(
            "I said Claude Claude", "cloud handles that", "cloud handles that.", [], id="kept"
        ),
    ],
)
def test_a_stutter_removed_in_one_turn_lends_no_pair_to_the_next_speaker(
    first: str, second: str, output: str, spans: list[ContentSpan]
) -> None:
    # Speaker 2's word is read against Speaker 2's copy, not the stutter Speaker 1 said.
    request = _request([("Speaker 1", first), ("Speaker 2", second)], glossary={"cloud": "Claude"})

    result = check_fidelity(request, f"Speaker 1: I said Claude.\n\nSpeaker 2: {output}\n")

    assert result.content_spans == spans


def test_a_phrase_two_speakers_said_is_read_against_its_own_speakers_copy() -> None:
    def edits(first: str, second: str, written: str) -> int:
        request = _request(
            [("Speaker 1", first), ("Speaker 2", f"zzz {second}")],
            glossary={"cloud": "Claude", "Claude coat": "Claude Code"},
        )
        text = f"Speaker 1: Qqq.\n\nSpeaker 2: {written}.\n"
        return check_fidelity(request, text).content_edit_words

    # Speaker 2 said "claude code": written "Claude coat" it is one edit more.
    said = ("cloud coat", "claude code")
    assert edits(*said, "Claude coat") == edits(*said, "Claude code") + 1
    # Speaker 2 said "cloud coat": "Claude coat" is that pair made.
    said = ("claude code", "cloud coat")
    assert edits(*said, "Claude coat") == edits(*said, "Claude code")


def test_a_word_replaced_beside_another_speakers_pair_is_shown_as_written() -> None:
    # The output "Cloud" stands for Speaker 1's "Clyde" alone, not for the run around
    # Speaker 2's "cloud", so it is reported as written.
    request = _request(
        [("Speaker 1", "Clyde"), ("Speaker 2", "cloud"), ("Speaker 1", "nice")],
        glossary={"cloud": "Claude"},
    )

    result = check_fidelity(request, "Speaker 1: Cloud.\n\nSpeaker 2: Claude.\n")

    assert result.content_spans == [
        ContentSpan(turn=1, before="clyde", after="cloud"),
        ContentSpan(turn=3, before="nice", after=""),
    ]


def test_a_chain_made_across_a_word_a_pair_deletes_is_not_counted() -> None:
    request = _request(
        [("Speaker 1", "we visited Acme uh Incorporated yesterday")],
        glossary={"uh": "", "Acme Incorporated": "Acme Corp", "Corp": "Corporation"},
    )

    result = check_fidelity(request, "Speaker 1: We visited Acme Corp yesterday.\n")

    assert result.content_edit_words == 0


def test_a_turn_of_only_words_a_pair_removes_is_not_counted_kept() -> None:
    request = _request(
        [("Speaker 1", "we did it"), ("Speaker 2", "you see")], glossary={"you see": ""}
    )

    result = check_fidelity(request, "Speaker 1: We did it.\n\nSpeaker 2: You see.\n")

    assert result.content_edit_words == 0


@pytest.mark.parametrize(
    ("phrase", "said", "written"),
    [
        pytest.param("Johnson and Jonson", "Johnson and Jonson", "Jonson and Johnson", id="first"),
        pytest.param("Jonson and Johnson", "Jonson and Johnson", "Johnson and Jonson", id="last"),
    ],
)
def test_a_word_a_phrase_pair_keeps_holds_no_pair_written_backward_at_it(
    phrase: str, said: str, written: str
) -> None:
    # The "Johnson" the phrase pair keeps, written "Jonson", is an edit, though the phrase
    # holds "Jonson" at its other end.
    request = _request(
        [("Speaker 1", f"we called {said} yesterday")],
        glossary={phrase: "Johnson and Johnson", "Jonson": "Johnson"},
    )

    result = check_fidelity(request, f"Speaker 1: We called {written} yesterday.\n")

    assert result.content_spans == [ContentSpan(turn=1, before="johnson", after="jonson")]


def test_a_glossary_pair_written_backward_as_a_respaced_compound_is_counted() -> None:
    # Both sides join to "superbowl", so only the pair tells a reversal from a respacing.
    request = _request(
        [("Speaker 1", "we watched the Super Bowl yesterday")],
        glossary={"superb owl": "Super Bowl"},
    )

    result = check_fidelity(request, "Speaker 1: We watched the superb owl yesterday.\n")

    assert result.content_edit_words > 0


def test_a_respaced_compound_no_glossary_pair_reverses_is_not_counted() -> None:
    request = _request(
        [("Speaker 1", "we watched the Super Bowl yesterday")],
        glossary={"kubernetes": "Kubernetes"},
    )

    result = check_fidelity(request, "Speaker 1: We watched the Superbowl yesterday.\n")

    assert result.content_edit_words == 0


def test_a_glossary_pair_with_an_empty_side_does_not_count_a_respaced_compound() -> None:
    request = _request(
        [("Speaker 1", "we watched the Super Bowl yesterday")],
        glossary={"superb owl": "", "": "Super Bowl"},
    )

    result = check_fidelity(request, "Speaker 1: We watched the superb owl yesterday.\n")

    assert result.content_edit_words == 0
