"""Contract tests for the shared Phase-3/4 research bridge (mao.bridge.research, schema mao.bridge.research/0.1.0).

The bridge is the only interface a cloud research component may produce into or consume from. It carries PUBLIC
scholarly identity and provenance only. These tests are exported with the bridge (they import nothing protected)."""
from __future__ import annotations

import copy

import pytest

from mao.bridge import research as B

DOI = "10.1016/j.neurobiolaging.2020.01.001"
GOOD_PROVENANCE = {
    "source": "ncbi-efetch-pmc",
    "source_revision": "2026-10-20",
    "sha256": "a" * 64,
    "license_id": "CC-BY-4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "redistributable": True,
    "attribution": {"authors": ["Doe J", "Roe R"], "title": "A synthetic title", "journal": "J Synth", "year": "2020"},
}


def _record(**identity: str) -> dict:
    return {"schema": B.BRIDGE_SCHEMA, "trust_class": "PUBLIC_EVIDENCE",
            "identity": identity or {"pmcid": "PMC1234567", "doi": DOI, "pmid": "31234567"},
            "provenance": copy.deepcopy(GOOD_PROVENANCE)}


# --- identity ---------------------------------------------------------------------------------------------------


def test_a_valid_record_round_trips_exactly() -> None:
    record = B.PublicResearchRecord.from_dict(_record())
    assert record.to_dict() == _record()
    assert B.PublicResearchRecord.from_dict(record.to_dict()) == record


def test_the_canonical_key_prefers_pmcid_then_doi_then_pmid() -> None:
    assert B.PaperIdentity(pmcid="PMC1", doi=DOI, pmid="2").canonical_key == "pmcid:PMC1"
    assert B.PaperIdentity(doi=DOI, pmid="2").canonical_key == f"doi:{DOI}"
    assert B.PaperIdentity(pmid="2").canonical_key == "pmid:2"


def test_c1_doc_id_is_the_pmcid_join_key_or_empty() -> None:
    assert B.PaperIdentity(pmcid="PMC1234567").c1_doc_id == "PMC1234567"
    assert B.PaperIdentity(doi=DOI).c1_doc_id == ""


@pytest.mark.parametrize("identity", [
    {},                                            # no identifier at all
    {"doi": "https://doi.org/" + DOI},             # not canonical (URL form): normalization is the producer's job
    {"doi": DOI.upper()},                          # not canonical (case)
    {"doi": "11.1000/x"},                          # not a DOI
    {"pmid": "0123"},                              # leading zero
    {"pmid": "12a"},
    {"pmcid": "pmc123"},                           # lower-case prefix
    {"pmcid": "PMC"},
    {"pmcid": "PMC12 "},
])
def test_a_non_canonical_or_missing_identity_is_refused(identity: dict) -> None:
    with pytest.raises(B.BridgeError):
        B.PaperIdentity(**identity)


# --- provenance and licence -------------------------------------------------------------------------------------


@pytest.mark.parametrize(("field", "value"), [
    ("sha256", "A" * 64), ("sha256", "a" * 63), ("source", ""), ("source_revision", " "),
    ("license_id", "open-access"),                 # the legacy non-licence string
    ("license_id", "cc-by-4.0"),                   # not normalized
])
def test_malformed_provenance_is_refused(field: str, value: str) -> None:
    raw = _record()
    raw["provenance"][field] = value
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord.from_dict(raw)


@pytest.mark.parametrize(("license_id", "claimed"), [("CC-BY-NC-ND-4.0", True), ("UNKNOWN", True), ("CC-BY-4.0", False)])
def test_redistributable_must_agree_with_the_corpus_licence_policy(license_id: str, claimed: bool) -> None:
    raw = _record()
    raw["provenance"]["license_id"] = license_id
    raw["provenance"]["redistributable"] = claimed
    with pytest.raises(B.BridgeError, match="licence policy"):
        B.PublicResearchRecord.from_dict(raw)


def test_unknown_licence_stays_unknown_and_not_redistributable() -> None:
    raw = _record()
    raw["provenance"].update(license_id="UNKNOWN", license_url="", redistributable=False)
    assert B.PublicResearchRecord.from_dict(raw).provenance.redistributable is False


# --- trust envelope ---------------------------------------------------------------------------------------------


def test_only_the_public_evidence_trust_class_is_accepted() -> None:
    raw = _record()
    raw["trust_class"] = "PROTECTED_CASE_CONTEXT"
    with pytest.raises(B.BridgeError, match="PUBLIC_EVIDENCE"):
        B.PublicResearchRecord.from_dict(raw)


@pytest.mark.parametrize("key", ["patient_fields", "structured_fields", "case_id_internal", "demographics",
                                 "chat_history", "report_text"])
def test_a_payload_carrying_protected_patient_state_is_refused_at_any_depth(key: str) -> None:
    with pytest.raises(B.BridgeError, match="protected"):
        B.assert_public({"query": {"terms": ["donepezil"], "nested": [{key: "x"}]}})


def test_an_object_of_a_protected_trust_type_is_refused() -> None:
    class ProtectedCaseContext:  # name-matched: the bridge imports nothing protected
        pass

    with pytest.raises(B.BridgeError, match="protected"):
        B.assert_public({"x": [ProtectedCaseContext()]})


# --- versioning and strictness ----------------------------------------------------------------------------------


def test_unknown_fields_are_refused_not_ignored() -> None:
    raw = _record()
    raw["provenance"]["extra"] = "x"
    with pytest.raises(B.BridgeError, match="unknown"):
        B.PublicResearchRecord.from_dict(raw)


@pytest.mark.parametrize(("schema", "ok"), [("mao.bridge.research/0.1.0", True), ("mao.bridge.research/0.1.7", True),
                                            ("mao.bridge.research/0.2.0", False), ("mao.bridge.research/1.0.0", False),
                                            ("mao.other/0.1.0", False), ("mao.bridge.research", False)])
def test_compatibility_is_same_name_and_same_major_minor_while_major_is_zero(schema: str, ok: bool) -> None:
    assert B.is_compatible(schema) is ok
    raw = _record()
    raw["schema"] = schema
    if ok:
        B.PublicResearchRecord.from_dict(raw)
    else:
        with pytest.raises(B.BridgeError, match="schema"):
            B.PublicResearchRecord.from_dict(raw)


# --- BX-1: no coercion; exact types only -------------------------------------------------------------------------


class _Opaque:
    def __str__(self) -> str:
        return "looks like a harmless title"


@pytest.mark.parametrize(("where", "key", "value"), [
    ("attribution", "title", _Opaque()),            # an object stringified into a public field
    ("attribution", "title", None),
    ("attribution", "authors", "DoeJ"),            # a string is not a list of authors
    ("attribution", "authors", ["Doe J", 7]),
    ("attribution", "year", 2020),
    ("identity", "pmid", 31234567),                # an int is not a canonical identifier string
    ("provenance", "redistributable", "true"),
    ("provenance", "sha256", None),
])
def test_values_are_never_coerced(where: str, key: str, value: object) -> None:
    raw = _record()
    target = raw["provenance"]["attribution"] if where == "attribution" else raw[where]
    target[key] = value
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord.from_dict(raw)


@pytest.mark.parametrize("section", ["identity", "provenance"])
def test_a_non_mapping_section_is_a_bridge_error(section: str) -> None:
    raw = _record()
    raw[section] = ["not", "a", "mapping"]
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord.from_dict(raw)


def test_direct_construction_validates_types_and_envelope() -> None:
    with pytest.raises(B.BridgeError):
        B.PaperIdentity(pmid=123)  # type: ignore[arg-type]
    with pytest.raises(B.BridgeError):
        B.Attribution(authors=["Doe J"], title="t")  # type: ignore[arg-type]
    good = B.PublicResearchRecord.from_dict(_record())
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord(identity=good.identity, provenance=good.provenance, trust_class="PROTECTED_CASE_CONTEXT")
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord(identity=good.identity, provenance=good.provenance, schema="garbage")


def test_the_emitted_form_is_canonical_and_round_trips_exactly() -> None:
    d = B.PublicResearchRecord.from_dict(_record()).to_dict()
    assert B.PublicResearchRecord.from_dict(d).to_dict() == d


# --- BX-3: assert_public accepts plain values only ---------------------------------------------------------------


class _Carrier:
    def __init__(self) -> None:
        self.case_id_internal = "x"


@pytest.mark.parametrize("payload", [
    {"x": _Carrier()},                               # any non-plain object
    {"x": {("tuple", "key"): 1}},                    # non-str keys
    {"x": {b"bytes": 1}},
    {"caseIdInternal": "x"}, {"case-id-internal": "x"}, {" Demographics ": "x"},  # key spelling variants
    {"transcript_text": "x"}, {"attachment_metadata": {}}, {"private_identifiers": []},
    {"medications": []}, {"labs": {}}, {"vitals": {}}, {"age_group": "x"},
    {"nested": {"trust_class": "protected_case_context"}},
    {"x": iter([1])},
])
def test_a_non_plain_or_protected_payload_is_refused(payload: object) -> None:
    with pytest.raises(B.BridgeError):
        B.assert_public(payload)


def test_excessive_nesting_is_a_bridge_error_not_a_crash() -> None:
    deep: dict = {}
    node = deep
    for _ in range(B.MAX_DEPTH + 5):
        node["n"] = {}
        node = node["n"]
    with pytest.raises(B.BridgeError):
        B.assert_public(deep)


def test_plain_public_payloads_are_accepted() -> None:
    B.assert_public({"terms": ["donepezil", "agitation"], "limit": 10, "ratio": 0.5, "flag": True, "none": None,
                     "pair": ("a", "b"), "trust_class": "PUBLIC_EVIDENCE"})


# --- BX-4: ASCII-only canonical forms, no control characters, bounded lengths ------------------------------------


@pytest.mark.parametrize("identity", [
    {"pmid": "١٢٣"},                                  # Arabic-Indic digits
    {"pmcid": "PMC١٢٣"},
    {"doi": "10.١٠٠٠/x"},
    {"doi": "10.1000/a\x00b"}, {"doi": "10.1000/a\u200bb"}, {"doi": "10.1000/a\u202eb"},
    {"pmcid": "PMC" + "1" * 13},
    {"doi": "10.1000/" + "x" * 400},
])
def test_non_ascii_digits_control_characters_and_oversize_identifiers_are_refused(identity: dict) -> None:
    with pytest.raises(B.BridgeError):
        B.PaperIdentity(**identity)


def test_a_non_ascii_schema_patch_is_not_compatible() -> None:
    assert B.is_compatible("mao.bridge.research/0.1.\u0660") is False
