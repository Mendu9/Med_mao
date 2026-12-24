"""P3-GLUED-F1 repair R-a (owner ruling reports/p3/glued/OWNER_RULING_P3_GLUED_F1.md): every identifying value the
caller supplies in `patient_fields` is registered against the request's protection at the request boundary, whether or
not a removal pass later matches it, so a removal miss is refused at egress instead of leaking.

Registration only. The document is not normalised or rewritten, no clinical key is reclassified, and the matching is
the existing `leaked_in` (whose `_visible` already strips the four obfuscations). Removal is unchanged: the four
boundary-level xfails in test_glued_named_identifiers.py stay open, because R-b is not authorised.

Synthetic data only."""
# ruff: noqa: F811  (pytest fixtures imported from the shared provider-seam harness)
from __future__ import annotations

import pytest

from mao.api.protected_input import protect_chat_request
from mao.trust.classes import InputChannel
from mao.trust.egress import sinks
from mao.trust.egress.gateway import EgressRefused, protected_request
from tests.api.test_phi_never_reaches_the_provider import client, recording_provider  # noqa: F401  (fixtures)
from tests.p3_entry.test_entry_privacy_at_the_provider_seam import _pdf, _sent

NAME = "Harold Nkemdirim"
FIELDS = {"patient_name": NAME, "nhs_number": "943 476 5919", "mrn": "RX12345", "date_of_birth": "12/03/1948",
          "conditions": "atrial fibrillation", "medications": "donepezil 5 mg"}

OBFUSCATED = {"soft hyphen": "Harold Nkem­dirim", "zero-width space": "Harold Nkem​dirim",
              "word joiner": "Harold Nkem⁠dirim", "combining acute": "Harold Nkémdirim"}


def _registered(metadata: dict) -> list[tuple[str, str, InputChannel]]:
    protected = protect_chat_request(query="Summarise.", chat_history=[], metadata=metadata, trace_id="t")
    return [(i.kind, i.value, i.channel) for i in protected.protection.identifiers]


# --- registration ---------------------------------------------------------------------------------------------


def test_identifying_patient_fields_are_registered_without_any_document() -> None:
    registered = _registered({"patient_fields": FIELDS})
    assert {value for _, value, _ in registered} == {NAME, "943 476 5919", "RX12345", "12/03/1948"}
    assert {channel for _, _, channel in registered} == {InputChannel.STRUCTURED_FIELDS}


def test_clinical_patient_fields_are_never_registered() -> None:
    values = {value for _, value, _ in _registered({"patient_fields": FIELDS})}
    assert "atrial fibrillation" not in values and "donepezil 5 mg" not in values


def _protection(fields: dict):
    return protect_chat_request(query="Summarise.", chat_history=[], metadata={"patient_fields": fields},
                                trace_id="t").protection


#: Independent review F1: under a key spelled `dob` / `phone` / `mrn` the kind `key.upper()` was a token-wise kind, so
#: every token of a never-seen value armed a substring refusal (`March`, `1950`, `1000`). Whatever the key spelling, a
#: registered value is asserted whole.
@pytest.mark.parametrize(("fields", "clinical"), [
    ({"dob": "12 March 1950"}, "Seen last March; review in March. Cohort from 1950 onward."),
    ({"date_of_birth": "12 March 1950"}, "Seen last March; review in March. Cohort from 1950 onward."),
    ({"dob": "5 June 1948"}, "Admitted in June after a fall."),
    ({"phone": "020 7946 1000"}, "Started metformin 1000 mg bd."),
    ({"telephone": "020 7946 0000"}, "Vitamin D 20000 IU weekly."),
    ({"mrn": "MRN 2019"}, "Seen in 2019 with MMSE 24."),
    ({"postcode": "LS16 5PH"}, "Plan: LS16 clinic is closed."),
])
def test_a_registered_value_is_asserted_whole_so_its_tokens_never_refuse_clinical_text(fields: dict,
                                                                                      clinical: str) -> None:
    assert _protection(fields).leaked_in(clinical) == []


@pytest.mark.parametrize(("fields", "outgoing"), [
    ({"dob": "12 March 1950"}, "born 12 March 1950"),
    ({"dob": "12 March 1950"}, "born 12 Ma­rch 1950"),
    ({"phone": "020 7946 1000"}, "call 020 7946​ 1000"),
    ({"mrn": "RX12345"}, "chart RX12⁠345"),
    ({"nhs_number": "943 476 5919"}, "NHS 943 476 59­19"),
])
def test_a_registered_value_is_still_refused_whole_and_obfuscated(fields: dict, outgoing: str) -> None:
    assert _protection(fields).leaked_in(outgoing) != []


#: Independent review F2/F3: a one-token value with no digit and no `@` is a word, not an identifier (`unknown`,
#: `None`, `n/a`), and a bool is not a value the removal can match - none is registered.
#:
#: SR-08 (senior review 2026-12-07), P05: a LIST or DICT value is no longer in this list. The F2/F3 reason was that
#: the removal cannot match such a value - which is true, and is exactly why it leaked: `_structured_fields`
#: stringifies the container, so the removal was handed `"{'first': 'Harold'}"` while the document carried
#: `Harold Nkemdirim`, and nothing was registered either. The leaves are now registered under the same per-key
#: rules as a scalar (test below). The words and the bool are unchanged.
@pytest.mark.parametrize("fields", [{"dob": "unknown"}, {"nhs_number": "None"}, {"mrn": "n/a"}, {"dob": True},
                                    {"postcode": "pending"}, {"patient_name": [None, "", "   "]}])
def test_a_word_or_non_scalar_value_is_not_registered(fields: dict) -> None:
    assert _registered({"patient_fields": fields}) == []


@pytest.mark.parametrize(("fields", "expected"), [
    # Each leaf, AND the whole value the structure spells: a leaf of a name is one word, and a one-word name is
    # asserted only where it appears obfuscated (P3-GLUED-F1-R2), so without the join a plainly-spelled name stayed
    # admissible under a nested shape while the flat spelling of it refused.
    ({"patient_name": ["Harold", "Nkemdirim"]}, {"Harold", "Nkemdirim", "Harold Nkemdirim"}),
    ({"patient_name": {"first": "Harold", "last": "Nkemdirim"}},
     {"Harold", "Nkemdirim", "Harold Nkemdirim"}),
    ({"mrn": ["RX12345", "RGT44219B"]}, {"RX12345", "RGT44219B", "RX12345 RGT44219B"}),
    ({"patient_name": {"full": "Harold Nkemdirim"}}, {"Harold Nkemdirim"}),
])
def test_the_leaves_of_a_nested_identifying_value_are_registered(fields: dict, expected: set) -> None:
    """SR-08: the shape, not the characters, was the gap (P3-GLUED-F1 again through a container)."""
    assert {value for _, value, _ in _registered({"patient_fields": fields})} == expected


@pytest.mark.parametrize("fields", [{"mrn": "RX12345"}, {"email": "h.n@example.org"}, {"nhs_number": 9434765919},
                                    {"postcode": "LS165PH"}])
def test_a_one_token_identifier_with_a_digit_or_at_sign_is_registered(fields: dict) -> None:
    assert len(_registered({"patient_fields": fields})) == 1


@pytest.mark.parametrize("metadata", [{}, {"patient_fields": None}, {"patient_fields": "Harold Nkemdirim"},
                                      {"patient_fields": ["Harold Nkemdirim"]}, {"patient_fields": {}},
                                      {"patient_fields": {"patient_name": ""}},
                                      {"patient_fields": {"patient_name": "   "}},
                                      {"patient_fields": {"patient_name": None}}])
def test_absent_empty_or_malformed_patient_fields_register_nothing(metadata: dict) -> None:
    assert _registered(metadata) == []


def test_the_registered_key_is_the_one_the_clinical_agent_reads() -> None:
    from mao.agents.clinical_agent import _STRUCTURED_KEY
    from mao.api.protected_input import PATIENT_FIELDS_KEY

    assert PATIENT_FIELDS_KEY == _STRUCTURED_KEY


def test_a_non_string_identifier_value_is_registered_as_the_string_the_removal_uses() -> None:
    assert ("FIELD_NHS_NUMBER", "9434765919", InputChannel.STRUCTURED_FIELDS) in _registered(
        {"patient_fields": {"nhs_number": 9434765919}})


@pytest.mark.parametrize("key", ["surname", "patient_name", "first_name", "last_name", "next_of_kin"])
@pytest.mark.parametrize("word", ["Parkinson", "Down", "White", "Young", "Care", "Will", "Lewy", "Bell"])
def test_a_one_word_name_is_not_registered_because_a_name_is_often_a_clinical_word(key: str, word: str) -> None:
    """Measured: registering `surname: Parkinson` refused every query about Parkinson disease (8 of 10 common-word
    surnames). The E1 rule (P3E-R-1) applies: a one-word NAME is never registered for ordinary matching. Since the
    P3-GLUED-F1-R2 candidate it is registered for OBFUSCATED-ONLY matching, which a plain occurrence cannot trigger."""
    from mao.api.protected_input import OBFUSCATED_ONLY

    assert [k for k, _, _ in _registered({"patient_fields": {key: word}})] == [f"{OBFUSCATED_ONLY}{key.upper()}"]


def test_a_multi_word_name_and_a_one_token_non_name_identifier_are_registered() -> None:
    from mao.api.protected_input import OBFUSCATED_ONLY

    registered = _registered({"patient_fields": {"surname": "Nkemdirim", "patient_name": NAME,
                                                 "mrn": "RX12345", "postcode": "LS165PH"}})
    assert {v for k, v, _ in registered if not k.startswith(OBFUSCATED_ONLY)} == {NAME, "RX12345", "LS165PH"}
    assert {v for k, v, _ in registered if k.startswith(OBFUSCATED_ONLY)} == {"Nkemdirim"}


# --- every egress destination refuses the obfuscated value -----------------------------------------------------

SINKS = {"web_search": lambda text: sinks.authorise_web_search(text),
         "scholarly_api": lambda text: sinks.authorise_scholarly(text),
         "vector_store": lambda text: sinks.authorise_vector_query([text]),
         "memory_write": lambda text: sinks.authorise_memory_write([text]),
         "memory_read": lambda text: sinks.authorise_memory_read([text])}


def _bound(metadata: dict):
    return protect_chat_request(query="Summarise.", chat_history=[], metadata=metadata, trace_id="t").protection


@pytest.mark.parametrize("sink", sorted(SINKS))
@pytest.mark.parametrize("form", sorted(OBFUSCATED))
def test_every_sink_refuses_an_obfuscated_registered_name(sink: str, form: str) -> None:
    with protected_request(_bound({"patient_fields": FIELDS})), pytest.raises(EgressRefused):
        SINKS[sink](f"donepezil bradycardia in {OBFUSCATED[form]}")


@pytest.mark.parametrize("sink", sorted(SINKS))
def test_every_sink_still_admits_a_clean_clinical_query(sink: str) -> None:
    with protected_request(_bound({"patient_fields": FIELDS})):
        SINKS[sink]("donepezil bradycardia older adults atrial fibrillation")


# --- the /chat and /chat/stream provider and memory seams -------------------------------------------------------

ROUTES = ["/chat", "/chat/stream"]


def _letter(line: str) -> dict:
    lines = ["LEEDS MEMORY SERVICE - CLINIC LETTER", "", line,
             "MMSE was 21/30. Donepezil 5 mg once daily was commenced."]
    return {"query": "Summarise this clinic letter.", "user_id": "p3-glued-ra",
            "metadata": {"report_b64": _pdf(lines), "patient_fields": dict(FIELDS)}}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("form", sorted(OBFUSCATED))
def test_an_obfuscated_name_in_the_extracted_report_never_reaches_a_sink(
        client, recording_provider, monkeypatch: pytest.MonkeyPatch, route: str, form: str) -> None:
    """The report channel from extraction onward, carrying the exact character. Through the synthetic PDF only the
    soft hyphen survives extraction (test_glued_named_identifiers.py has it end to end); the font has no glyph for
    the other three and draws U+25A0 instead (P3-GLUED-F1-R1, refused at egress; see the real-PDF test below)."""
    from mao.agents import clinical_agent

    lines = ["LEEDS MEMORY SERVICE - CLINIC LETTER", "",
             f"Collateral history from {OBFUSCATED[form]} was unavailable.",
             "MMSE was 21/30. Donepezil 5 mg once daily was commenced."]
    monkeypatch.setattr(clinical_agent, "_extract_pdf_text", lambda metadata: "\n".join(lines))
    client.post(route, json=_letter("placeholder"))
    assert "dirim" not in _sent(recording_provider)


@pytest.mark.parametrize("route", ROUTES)
def test_a_name_split_by_a_substituted_glyph_in_a_real_pdf_never_reaches_a_sink(
        client, recording_provider, route: str) -> None:
    """P3-GLUED-F1-R1, closed detection-side: the font draws U+25A0 for the zero-width space; refused at egress."""
    client.post(route, json=_letter(f"Collateral history from {OBFUSCATED['zero-width space']} was unavailable."))
    assert "dirim" not in _sent(recording_provider)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("form", sorted(OBFUSCATED))
def test_an_obfuscated_name_in_the_query_never_reaches_a_sink(client, recording_provider, route: str,
                                                                form: str) -> None:
    body = {"query": f"Is {OBFUSCATED[form]} safe on donepezil with bradycardia?", "user_id": "p3-glued-ra",
            "metadata": {"patient_fields": dict(FIELDS)}}
    client.post(route, json=body)
    assert "dirim" not in _sent(recording_provider)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("clinical", ["No features of Parkinson disease.", "Down syndrome excluded.",
                                      "Lewy body features absent.", "White matter changes on MRI."])
def test_a_query_using_the_patients_surname_as_a_clinical_word_is_still_answered(
        client, recording_provider, route: str, clinical: str) -> None:
    surname = clinical.split()[0] if clinical.split()[0] != "No" else "Parkinson"
    body = _letter("Collateral history from her daughter.")
    body["query"] = f"Summarise this letter. {clinical}"
    body["metadata"]["patient_fields"] = {"patient_name": f"Anne {surname}", "surname": surname}
    response = client.post(route, json=body)
    assert response.status_code == 200, response.text
    assert "MMSE was 21/30" in _sent(recording_provider)


@pytest.mark.parametrize("route", ROUTES)
def test_an_obfuscated_surname_alone_never_reaches_a_sink(client, recording_provider, route: str) -> None:
    """No honorific, so the detector misses it (G-12); P3-GLUED-F1-R2 refuses it at egress as obfuscated."""
    body = {"query": "Is Nkem­dirim safe on donepezil?", "user_id": "p3-glued-ra",
            "metadata": {"patient_fields": {"patient_name": NAME, "surname": "Nkemdirim"}}}
    client.post(route, json=body)
    assert "dirim" not in _sent(recording_provider)


IDENTIFIERS_ONLY = {k: v for k, v in FIELDS.items() if k not in ("conditions", "medications")}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(("fields", "facts"), [(IDENTIFIERS_ONLY, ("Donepezil 5 mg", "MMSE was 21/30")),
                                               (FIELDS, ("donepezil 5 mg", "atrial fibrillation"))],
                         ids=["letter-facts", "structured-facts"])
def test_a_safe_letter_with_patient_fields_is_still_answered_with_its_clinical_facts(
        client, recording_provider, route: str, fields: dict, facts: tuple[str, ...]) -> None:
    """With clinical fields supplied, the projection carries THEM rather than the letter's prose (ADV20-5 design)."""
    body = _letter(f"Collateral history from {NAME} was unavailable.")
    body["metadata"]["patient_fields"] = dict(fields)
    response = client.post(route, json=body)
    assert response.status_code == 200, response.text
    sent = _sent(recording_provider)
    assert "dirim" not in sent
    assert all(fact in sent for fact in facts), facts
