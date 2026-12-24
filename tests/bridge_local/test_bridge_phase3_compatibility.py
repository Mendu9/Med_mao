"""Phase-3/4 bridge compatibility (owner directive "Verified Phase-3/4 foundation before cloud execution", E).

Local-only: it imports Phase-3 types the exportable bridge suite must not. It pins what is IMPLEMENTED today:

* a bridge paper identity becomes a C4 ``Evidence`` source and, through the only door, an ``EvidenceRef``;
* the bridge carries no second claim/relation vocabulary (C4 ``VerificationStatus`` is the one);
* Phase-3 case objects, including ``SafeEvidenceQuery``, never cross the bridge as objects;
* the N-1 hardening the ratification ruling requires (strict xfails until the N-1 candidate closed it).

Paper Registry, StudyEvidence and Research Manifest objects are documented in 03_RESEARCH_SPEC only; nothing here
pretends they exist. Synthetic data only."""
from __future__ import annotations

import ast
import copy
import inspect
from enum import Enum

import pytest

from mao.bridge import research as B
from mao.control.evidence import EvidenceRef
from mao.schemas.evidence import Evidence, VerificationStatus
from mao.trust.classes import ProtectedCaseContext, SafeEvidenceQuery

DOI = "10.1016/j.neurobiolaging.2020.01.001"
PROVENANCE = {
    "source": "ncbi-efetch-pmc", "source_revision": "2026-10-20", "sha256": "a" * 64, "license_id": "CC-BY-4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/", "redistributable": True,
    "attribution": {"authors": ["Doe J"], "title": "A synthetic title", "journal": "J Synth", "year": "2020"},
}


def _record(**provenance: object) -> dict:
    prov = copy.deepcopy(PROVENANCE)
    for key, value in provenance.items():
        (prov["attribution"] if key in ("title", "journal", "authors") else prov)[key] = value
    return {"schema": B.BRIDGE_SCHEMA, "trust_class": B.PUBLIC_TRUST_CLASS,
            "identity": {"pmcid": "PMC1234567", "doi": DOI, "pmid": "31234567"}, "provenance": prov}


# --- identity interoperability -----------------------------------------------------------------------------------


def test_a_bridge_identity_becomes_c4_evidence_and_an_evidence_ref() -> None:
    record = B.PublicResearchRecord.from_dict(_record())
    identity = record.identity
    evidence = Evidence(evidence_id=f"ev:{identity.canonical_key}", text="synthetic abstract",
                        source_id=identity.canonical_key, doi=identity.doi, pmid=identity.pmid)
    ref = EvidenceRef.from_evidence(evidence)
    assert ref.source_id == "pmcid:PMC1234567"
    assert ref.evidence_id == "ev:pmcid:PMC1234567"
    assert identity.c1_doc_id == "PMC1234567"


def test_the_canonical_key_is_stable_across_round_trips() -> None:
    record = B.PublicResearchRecord.from_dict(_record())
    again = B.PublicResearchRecord.from_dict(record.to_dict())
    assert again.identity.canonical_key == record.identity.canonical_key


# --- one claim vocabulary ------------------------------------------------------------------------------------------


def test_the_bridge_defines_no_enum_and_no_relation_vocabulary() -> None:
    tree = ast.parse(inspect.getsource(B))
    bases = {getattr(b, "id", getattr(b, "attr", "")) for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
             for b in n.bases}
    assert not bases & {"Enum", "StrEnum", "IntEnum"}
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    spelled = {n.value.upper() for n in ast.walk(tree)
               if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings}
    spelled |= {n.id.upper() for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not spelled & {"SUPPORTED", "CONTRADICTED", "INSUFFICIENT", "UNVERIFIED"}


def test_c4_verification_status_is_the_one_claim_vocabulary() -> None:
    assert issubclass(VerificationStatus, Enum)
    assert {s.name for s in VerificationStatus} == {"UNVERIFIED", "SUPPORTED", "CONTRADICTED", "INSUFFICIENT"}


# --- Phase-3 case objects never cross -----------------------------------------------------------------------------


@pytest.mark.parametrize("obj", [
    SafeEvidenceQuery(query_id="q1", search_intent="donepezil bradycardia", condition=("dementia",)),
    ProtectedCaseContext.__new__(ProtectedCaseContext),
], ids=["SafeEvidenceQuery", "ProtectedCaseContext"])
def test_a_phase3_case_object_is_refused_by_the_bridge(obj: object) -> None:
    with pytest.raises(B.BridgeError):
        B.assert_public({"query": obj})


def test_a_safe_evidence_query_population_band_is_on_the_protected_key_list() -> None:
    """A future public research-query schema (contract: next freeze candidate) cannot simply reuse
    SafeEvidenceQuery.population: its ``age_group`` key is a protected bridge key today."""
    with pytest.raises(B.BridgeError):
        B.assert_public({"population": {"age_group": "65-74"}})


# --- N-1: required hardening (closed by the N-1 candidate; was a strict xfail) ---------------------------------------------------------------------------



@pytest.mark.parametrize("field,value", [("title", "A title\x07with a bell"), ("title", "A title‮with RLO"),
                                         ("journal", "J\x00Synth"), ("title", "x" * 20_000)])
def test_n1_free_text_is_bounded_and_has_no_control_or_format_characters(field: str, value: str) -> None:
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord.from_dict(_record(**{field: value}))


@pytest.mark.parametrize("url", ["http://creativecommons.org/licenses/by/4.0/", "javascript:alert(1)",
                                 "file:///etc/passwd"])
def test_n1_licence_url_must_be_https(url: str) -> None:
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord.from_dict(_record(license_url=url))
