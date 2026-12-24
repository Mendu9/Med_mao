"""EV-0 review finding 1 (glued identifiers): a caller-named identifier glued to word characters is removed by the
boundary and asserted at egress - pinned BEFORE any successor to the exact-substring pass is considered.

`remove_known_identifiers` removes a named value by exact substring, so `NHS9434765919` loses its digits. That is
also why P3E-F1 exists (a short named value is cut out of clinical words), and EV-0's C1 candidate fixes P3E-F1 by
word-bounding the pass. C1 then leaks every glued form, and the frozen hold-out cannot see it: it has no glued stratum
(reports/p3/ev0/EV0_RESULTS.md, review finding 1). The review requires a glued-identifier test before any successor.

This is that test. It changes no behaviour and no corpus. The mutation class runs the C1 candidate from the EV-0
harness and asserts the guard notices, so the guard is shown to detect the bypass it exists for. It also records a
second C1 effect the review did not: the boundary records an identifier only when its pass matches, so under C1 the
egress assertion over the same text has nothing to assert.

Synthetic data only."""
from __future__ import annotations

import pytest

from mao.trust.classes import InputChannel
from mao.trust.egress.gateway import PrivateIdentifier, RequestProtection, protected_request
from mao.trust.inputs.boundary import protect_channel
from scripts.ev0.systems import applied
from tests.api.test_phi_never_reaches_the_provider import client, recording_provider  # noqa: F401  (fixtures)
from tests.p3_entry.test_entry_privacy_at_the_provider_seam import _pdf, _sent

NAMED = {"patient_name": "Harold Nkemdirim", "surname": "Nkemdirim", "nhs_number": "9434765919",
         "telephone": "07700900123", "mrn": "RX12345"}

#: (text, the named value glued inside it, its typed placeholder). The glue is a label or honorific, never part of
#: the identifier, so the whole named value must go and only the glue may remain.
GLUED = [
    ("Ref NHS9434765919 confirmed.", "9434765919", "[NHS]"),
    ("Call tel07700900123 before review.", "07700900123", "[PHONE]"),
    ("Bleep ph07700900123ext if needed.", "07700900123", "[PHONE]"),
    ("Chart idRX12345 filed.", "RX12345", "[MRN]"),
    ("Seen MrNkemdirim in clinic.", "Nkemdirim", "[NAME]"),
]


def _protected(text: str) -> tuple[str, RequestProtection]:
    protection = RequestProtection()
    with protected_request(protection):
        out = protect_channel(text, InputChannel.REPORT, refuse_ambiguity=False, structured=NAMED)
    return out.text, protection


@pytest.mark.parametrize(("text", "value", "placeholder"), GLUED)
def test_a_glued_named_identifier_is_removed_with_its_typed_placeholder(text: str, value: str,
                                                                        placeholder: str) -> None:
    out, _ = _protected(text)
    assert value not in out
    assert placeholder in out


@pytest.mark.parametrize(("text", "value", "placeholder"), GLUED)
def test_a_removed_glued_identifier_is_recorded_so_the_egress_assertion_flags_the_original(
        text: str, value: str, placeholder: str) -> None:
    _, protection = _protected(text)
    assert f"{placeholder.strip('[]')}:structured_fields" in protection.leaked_in(text)


@pytest.mark.parametrize(("kind", "value", "outgoing"), [("NHS", "9434765919", "ref NHS9434765919"),
                                                         ("PHONE", "07700900123", "tel07700900123ext"),
                                                         ("MRN", "RX12345", "idRX12345")])
def test_the_egress_assertion_flags_a_recorded_identifier_glued_to_word_characters(kind: str, value: str,
                                                                                   outgoing: str) -> None:
    """At the gateway seam, independent of the removal: a recorded single-token value is matched by substring."""
    protection = RequestProtection()
    protection.identifiers.append(PrivateIdentifier(kind, value, InputChannel.STRUCTURED_FIELDS))
    assert protection.leaked_in(outgoing) == [f"{kind}:structured_fields"]


def test_glued_named_identifiers_never_reach_the_provider_and_the_request_is_not_refused(
        client, recording_provider) -> None:  # noqa: F811
    """At the route: removed, not merely caught. A refusal here would mean the removal missed and the gateway's
    assertion stopped the call - fail-closed, but the documented structured-field pathway would be broken."""
    lines = ["LEEDS MEMORY SERVICE - CLINIC LETTER", "",
             "Ref NHS9434765919 confirmed against the spine.",
             "Seen MrNkemdirim in clinic with two unwitnessed falls at home.",
             "MMSE was 21/30. Donepezil 5 mg once daily was commenced.",
             "Call tel07700900123 before the next review."]
    body = {"query": "Summarise this clinic letter.", "user_id": "p3-glued",
            "metadata": {"report_b64": _pdf(lines), "patient_fields": dict(NAMED)}}
    response = client.post("/chat", json=body)
    assert response.status_code == 200, response.text
    sent = _sent(recording_provider)
    for value in ("9434765919", "07700900123", "Nkemdirim"):
        assert value not in sent, value
    assert "Donepezil 5 mg" in sent


#: P3-GLUED-F1 (found while building this guard). A caller-named value with an invisible or combining character
#: inside it is not an exact substring, so the removal misses it, and `remove_known_identifiers` recorded an
#: identifier ONLY when its pass matched, so the egress assertion was blind too and the value reached the provider.
#: Repair R-a (owner ruling reports/p3/glued/OWNER_RULING_P3_GLUED_F1.md) registers `patient_fields` at the request
#: boundary, so the route now refuses at egress (test_patient_fields_are_registered.py). The REMOVAL still misses,
#: which is what the boundary-level xfails below keep pinned: removing these forms is R-b, not authorised.
_F1 = ("P3-GLUED-F1 removal side: a caller-named value split by an invisible or combining character survives "
       "`protect_channel`; R-a makes the request fail closed at egress, removal (R-b) is not authorised")

INVISIBLE = [("zero-width space", "Seen Harold Nkem​dirim in clinic."),
             ("soft hyphen", "Seen Harold Nkem­dirim in clinic."),
             ("word joiner", "Seen Harold Nkem⁠dirim in clinic."),
             ("combining acute", "Seen Harold Nkémdirim in clinic.")]


@pytest.mark.xfail(strict=True, reason=_F1)
@pytest.mark.parametrize(("form", "text"), INVISIBLE)
def test_a_named_value_split_by_an_invisible_character_is_removed_or_asserted(form: str, text: str) -> None:
    out, protection = _protected(text)
    assert "dirim" not in out or protection.leaked_in(out), form


def test_a_soft_hyphenated_named_surname_never_reaches_the_provider(client, recording_provider) -> None:  # noqa: F811
    """End to end through a real PDF (P3-GLUED-F1, closed at the route by R-a): a soft hyphen survives extraction."""
    lines = ["LEEDS MEMORY SERVICE - CLINIC LETTER", "",
             "Collateral history from Harold Nkem­dirim was unavailable.",
             "MMSE was 21/30. Donepezil 5 mg once daily was commenced."]
    body = {"query": "Summarise this clinic letter.", "user_id": "p3-glued",
            "metadata": {"report_b64": _pdf(lines), "patient_fields": dict(NAMED)}}
    client.post("/chat", json=body)
    # Removed, or refused fail-closed: either satisfies the repair, and in neither may the name reach the provider.
    assert "dirim" not in _sent(recording_provider)


class TestTheGuardDetectsTheWordBoundedCandidate:
    """Mutation check: EV-0's C1 (word-bounded exact pass) must fail the guard above."""

    @pytest.fixture(autouse=True)
    def _without_the_residual_layer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The fail-closed residual check (owner, 2026-12-19) removes a glued digit run on its own, which masks the
        C1 mutation of the named-value pass. As in the phase1-privacy-corpus@1.2.0 control, only the residual layer
        is turned off, and only in the mutated configuration, so this class still proves the guard detects C1."""
        from mao.core import pii_scrubber

        monkeypatch.setattr(pii_scrubber, "_residual_edits", lambda *args: [])
        monkeypatch.setattr(pii_scrubber, "_cut_edits", lambda *args: [])  # its pass over the original text

    @pytest.mark.parametrize(("text", "value", "placeholder"), GLUED)
    def test_c1_leaves_the_glued_identifier_in_the_text(self, text: str, value: str, placeholder: str) -> None:
        with applied("c1"):
            out, _ = _protected(text)
        assert value in out

    @pytest.mark.parametrize(("text", "value", "placeholder"), GLUED)
    def test_c1_records_nothing_so_the_egress_assertion_over_the_same_text_is_blind(
            self, text: str, value: str, placeholder: str) -> None:
        with applied("c1"):
            _, protection = _protected(text)
        assert protection.leaked_in(text) == []
