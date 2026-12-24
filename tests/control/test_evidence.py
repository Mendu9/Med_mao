"""The execution <-> evidence doors: provenance required, no content, safe queries only."""
from __future__ import annotations

import dataclasses
import hashlib

import pytest

from mao.control.errors import ControlContractError
from mao.control.evidence import EvidenceRef, EvidenceRequest
from mao.rag.contracts import ChunkRef, ContractError
from mao.schemas.evidence import Evidence
from mao.trust.classes import RawSensitiveInput, SafeEvidenceQuery


def _chunk() -> ChunkRef:
    return ChunkRef.create(
        doc_id="PMC0000001",
        doc_sha256=hashlib.sha256(b"canonical text").hexdigest(),
        span=(0, 9),
        chunker_id="fixed@1.0.0/size=9",
        doc_char_count=14,
    )


def test_a_ref_is_a_pointer_with_no_content_fields() -> None:
    fields = {f.name: f for f in dataclasses.fields(EvidenceRef)}
    names = {name for name in fields if not name.startswith("_")}
    assert names == {"evidence_id", "source_id", "chunk_id", "doc_id", "index_manifest_checksum"}
    assert not names & {"text", "score", "verification_status", "support_score"}
    # L3-9r's construction marker is the only private field, and it is not data.
    assert set(fields) - names == {"_door"}
    assert not fields["_door"].compare and not fields["_door"].repr


def test_a_ref_from_c2_keeps_the_c2_identity() -> None:
    chunk = _chunk()
    ref = EvidenceRef.from_chunk_ref(chunk, index_manifest_checksum="sha256:abc")
    assert (ref.chunk_id, ref.doc_id, ref.source_id) == (chunk.chunk_id, "PMC0000001", "PMC0000001")
    assert ref.index_manifest_checksum == "sha256:abc"


def test_a_ref_from_c4_keeps_its_provenance() -> None:
    chunk = _chunk()
    evidence = Evidence(
        evidence_id="PMC0000001#x",
        text="the passage",
        source_id="PMC0000001",
        metadata={"chunk_id": chunk.chunk_id, "doc_id": "PMC0000001"},
    )
    ref = EvidenceRef.from_evidence(evidence)
    assert (ref.evidence_id, ref.source_id, ref.chunk_id) == ("PMC0000001#x", "PMC0000001", chunk.chunk_id)


def test_c4_evidence_without_a_source_cannot_cross() -> None:
    orphan = Evidence(evidence_id="model-said-so", text="aspirin cures everything", source_id="")
    with pytest.raises(ControlContractError, match="without provenance"):
        EvidenceRef.from_evidence(orphan)


def test_c4_evidence_without_an_id_is_not_given_its_sources_id() -> None:
    """L3-9: a fallback to source_id would collapse every chunk of a document into one ref."""
    anonymous = Evidence(evidence_id="", text="t", source_id="PMC1")
    with pytest.raises(ControlContractError, match="no evidence_id"):
        EvidenceRef.from_evidence(anonymous)


def test_only_c4_evidence_becomes_a_ref() -> None:
    with pytest.raises(ControlContractError, match="only C4 Evidence"):
        EvidenceRef.from_evidence({"source_id": "PMC1", "text": "dict-shaped"})  # type: ignore[arg-type]


def test_a_legacy_positional_chunk_id_is_refused() -> None:
    import dataclasses

    ref = EvidenceRef.from_evidence(Evidence(evidence_id="e", text="t", source_id="PMC1"))
    with pytest.raises(ContractError):
        dataclasses.replace(ref, chunk_id="0123456789ab", doc_id="PMC1")


def test_a_legacy_chunk_id_in_c4_metadata_is_dropped_not_propagated() -> None:
    evidence = Evidence(evidence_id="e", text="t", source_id="PMC1", metadata={"chunk_id": "0123456789ab"})
    assert EvidenceRef.from_evidence(evidence).chunk_id == ""


def test_a_request_carries_a_safe_query_and_nothing_else() -> None:
    query = SafeEvidenceQuery(query_id="q1", search_intent="treatment", condition=("hypertension",))
    assert EvidenceRequest("M6", query, top_k=10).query is query
    with pytest.raises(ControlContractError, match="SafeEvidenceQuery only"):
        EvidenceRequest("M6", RawSensitiveInput(query="John Smith, 54, BP 160/100"), top_k=10)  # type: ignore[arg-type]
    with pytest.raises(ControlContractError, match="SafeEvidenceQuery only"):
        EvidenceRequest("M6", "a free-text note", top_k=10)  # type: ignore[arg-type]


def test_a_request_is_bounded() -> None:
    query = SafeEvidenceQuery(query_id="q1", search_intent="x")
    with pytest.raises(ControlContractError, match="top_k"):
        EvidenceRequest("M6", query, top_k=0)
