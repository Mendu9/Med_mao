"""The fail-closed residual check, the matcher gaps it backs, and clinical words.

Owner ruling, 2026-12-19: after scrubbing, any identifier-shaped fragment left
is either redacted whole (a clean shape: a date, a digit run, a postcode) or,
when it cannot be redacted whole because it is glued to a placeholder, the
document is refused on the upload path and the whole run is redacted on the chat
path. A matcher miss must become a refusal, never a leak; an ordinary clinical
report must not be refused; a non-identifier word is never altered.
"""
from __future__ import annotations

import pytest

from mao.core.deident.ambiguity import AmbiguousDocument, unresolved_from
from mao.core.deident.residual import residual_spans
from mao.core.pii_scrubber import scrub_with_report
from mao.trust.inputs.boundary import protect_channel
from mao.trust.classes import InputChannel


def _clean(text: str) -> str:
    """The scrubbed text, asserting nothing was guessed (no refusal)."""
    result = scrub_with_report(text)
    assert not unresolved_from(result.events), (text, result.text)
    return result.text


# --- the pre-existing matcher gaps, each in prose with no label ---------------

GAPS = [
    "12 03 1948",
    "19480312",
    "12Mar1948",
    "12.03.1948",
    "12-Mar-1948",
    "1948/03/12",
    "ls9 7tf",
    "ab654321d",
    "ab 65 43 21 d",
    "0044 7700 900123",
    "001 212 555 0147",
]


@pytest.mark.parametrize("value", GAPS)
def test_a_matcher_gap_is_closed_by_a_clean_redaction(value: str) -> None:
    out = _clean(f"Reviewed today; reference {value} noted in the letter.")
    assert value not in out
    assert out.startswith("Reviewed today; reference [")
    assert out.endswith("] noted in the letter.")


# --- clinical text is never altered -------------------------------------------

def test_a_street_shaped_word_does_not_take_the_instructions_before_it() -> None:
    assert _clean("Take 2 Tablets Daily Courtyard").startswith("Take 2 Tablets Daily")


@pytest.mark.parametrize(
    "line",
    [
        "take 5ml twice daily",
        "start 3mg at night",
        "BP 128/76, HR 72, SpO2 97% on air.",
        "eGFR 58 mL/min/1.73m2, Hb 132 g/L, Na 139 mmol/L.",
        "Seen by the stroke team. Plan: aspirin 300 mg for 14 days.",
        "MoCA 24/30; Rockwood Clinical Frailty Scale 5.",
    ],
)
def test_ordinary_clinical_lines_are_unchanged(line: str) -> None:
    assert _clean(line) == line


# --- the residual check itself ------------------------------------------------

def _guessed(text: str, kind: str = "NAME") -> list[tuple[int, int]]:
    start = text.index(f"[{kind}]")
    spans = residual_spans(text, [(start, start + len(kind) + 2, kind)])
    return [(span.start, span.end) for span in spans if span.guessed]


@pytest.mark.parametrize(
    ("text", "run"),
    [
        ("Seen: [NAME]/44219/B: MRN", "[NAME]/44219/B"),
        ("Seen: [NHS]D today", "[NHS]D"),
        ("Contact [DOB]nhs.uk later", "[DOB]nhs.uk"),
        ("Ref 44219[MRN] filed", "44219[MRN]"),
    ],
)
def test_a_fragment_glued_to_a_placeholder_is_a_whole_run_guess(text: str, run: str) -> None:
    kind = run[run.index("[") + 1 : run.index("]")]
    start = text.index(run)
    assert _guessed(text, kind) == [(start, start + len(run))]


@pytest.mark.parametrize(
    "text",
    [
        "Born [DOB].",
        "Letter for [NAME], seen today.",
        "[NAME]'s daughter attended.",
        "([NAME]) attended.",
        "Patient Name: [NAME]; MRN: [MRN]",
        "[NAME][MRN] adjacent placeholders",
    ],
)
def test_punctuation_beside_a_placeholder_is_not_a_fragment(text: str) -> None:
    kind = text[text.index("[") + 1 : text.index("]")]
    assert _guessed(text, kind) == []


def test_a_clean_shape_far_from_any_placeholder_is_a_settled_redaction() -> None:
    spans = residual_spans("code 12345678 on file", [])
    assert [(span.start, span.end, span.guessed) for span in spans] == [(5, 13, False)]


def test_the_upload_path_refuses_a_glued_fragment_and_the_chat_path_redacts_the_run() -> None:
    text = "Patient Name: Harold Nkemdirim/RGT44219B\nHistory of falls."
    with pytest.raises(AmbiguousDocument):
        protect_channel(text, InputChannel.REPORT, refuse_ambiguity=True)
    chat = protect_channel(text, InputChannel.REPORT, refuse_ambiguity=False).text
    assert "44219" not in chat and "Nkemdirim" not in chat and "RGT" not in chat
    assert chat.endswith("History of falls.")


# --- a label inside an email or a URL is not a label --------------------------

@pytest.mark.parametrize(
    "line",
    [
        "Date of Birth 12/03/1948 h.nkemdirim@example-nhs.example.org",
        "Email: h.nkemdirim@example-nhs.example.org",
        "Email: dob.mrn@example.org",
        "See https://example.org/nhs-number/guide for detail",
    ],
)
def test_a_label_word_inside_an_address_does_not_split_it(line: str) -> None:
    out = scrub_with_report(line).text
    assert "nhs.example" not in out and "@" not in out and ".org" not in out.replace("[URL]", "")
