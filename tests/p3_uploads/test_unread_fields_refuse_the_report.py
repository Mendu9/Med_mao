"""An uploaded report with a field whose value was not found is refused (OPEN_ISSUES A27, rulings of 2026-12-24)."""
from __future__ import annotations

import pytest

from mao.core.deident.ambiguity import AmbiguousDocument
from mao.core.deident.unread_fields import MESSAGE, UnreadFields, unread_fields
from mao.core.pii_scrubber import scrub_with_report
from mao.trust.classes import InputChannel
from mao.trust.inputs.boundary import protect_channel


def _report(text: str):
    return unread_fields(text, scrub_with_report(text).text)


@pytest.mark.parametrize("text", [
    "Patient Name:\nMMSE 22/30\nHarold Nkemdirim",
    "Next of kin:\nPatient Name: Harold Nkemdirim\nMMSE 20",
    "Patient NameHarold Nkemdirim\nMMSE 20",
    "Date of Birth:\nDonepezil started in March",
    "Address:\n\nAmyloid PET positive",
])
def test_a_field_without_its_value_refuses_the_report(text: str) -> None:
    assert _report(text)
    with pytest.raises(UnreadFields):
        protect_channel(text, InputChannel.REPORT)


@pytest.mark.parametrize("text", [
    "Patient Name: Harold Nkemdirim\nMRN: RGT/44219/B\nDOB: 12/03/1948\nMMSE 22/30",
    "Patient Name:\nHarold Nkemdirim\nMRN:\nRGT/44219/B",
    "The patient was seen by the consultant with a daughter. Her name was not known.\nHe was born abroad.",
    "Consultant opinion: vascular dementia\nPatient takes aspirin.",
    "Carer Strain Index\nRockwood Frailty Scale 6",
])
def test_a_page_whose_fields_are_read_and_a_letter_in_sentences_are_not_refused(text: str) -> None:
    assert not _report(text)
    assert "Harold" not in protect_channel(text, InputChannel.REPORT).text


def test_the_refusal_says_what_to_do_and_quotes_nothing() -> None:
    with pytest.raises(AmbiguousDocument) as caught:
        protect_channel("Patient Name:\nMMSE 22/30\nHarold Nkemdirim", InputChannel.REPORT)
    assert caught.value.message == MESSAGE
    assert "Harold" not in str(caught.value) and "MMSE" not in str(caught.value)
    assert caught.value.report.covered_lines() == {0}


def test_a_refused_report_records_nothing_and_a_typed_text_is_not_refused() -> None:
    from mao.trust.egress.gateway import current_protection, protected_request
    from mao.trust.egress.gateway import RequestProtection

    text = "Patient Name:\nMMSE 22/30\nHarold Nkemdirim\nNHS Number: 943 476 5919"
    protection = RequestProtection(trace_id="t")
    with protected_request(protection), pytest.raises(UnreadFields):
        assert current_protection() is protection
        protect_channel(text, InputChannel.REPORT)
    assert not protection.identifiers
    protect_channel(text, InputChannel.REPORT, refuse_ambiguity=False)
    protect_channel(text, InputChannel.QUERY)


def test_a_value_the_caller_named_is_not_missing() -> None:
    text = "Patient NameHarold Nkemdirim\nMMSE 20"
    protect_channel("Patient Name: Harold Nkemdirim\nMMSE 20", InputChannel.REPORT, structured={"patient_name": "Harold Nkemdirim"})
    with pytest.raises(UnreadFields):
        protect_channel(text, InputChannel.REPORT)
