"""P2-11: the versioned edge-provenance schema and the audit of the shipped graph.

The audit is only evidence if it is (a) deterministic, (b) computed from the
real attribute names the graph carries, and (c) the committed report is the
audit of the file the graph manifest observed. Each is pinned here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import networkx as nx
import pytest

from mao.rag import graph_provenance as gp

REPO = Path(__file__).resolve().parents[2]
REPORT = REPO / "reports" / "w4" / "graph" / "graph_provenance_audit.json"
GRAPH_FILE = REPO / "mao" / "data" / "entity_graph.json"


def _small_graph() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    G.add_node("HP:0002511", name="Alzheimer disease", node_type="phenotype", ontology_id="HP:0002511",
               source="hpo")
    G.add_node("HP:0000726", name="Dementia", node_type="phenotype", ontology_id="HP:0000726", source="hpo")
    G.add_node("Donepezil", name="Donepezil", node_type="CHEMICAL", source="document", doc_id="d1")
    G.add_node("Aspirin", name="Aspirin", node_type="drug", source="primekg", primekg_id="DB00945")
    # ontology edge: both endpoints canonical, source tag present in memory
    G.add_edge("HP:0002511", "HP:0000726", relation="is_a", source="hpo", edge_type="ontology")
    # co-occurrence edge as built in memory: source=doc_id (evidence), no canonical endpoints
    G.add_edge("Donepezil", "HP:0000726", relation="co-occurs_with", weight=1, source="d1",
               edge_type="co-occurrence")
    # a fully populated edge in the P2-11 shape
    G.add_edge("Aspirin", "HP:0002511", relation="treats", source="primekg", edge_type="kg",
               evidence_id="PMID:1", source_version="2.0", confidence=0.9, extractor="kg_loader",
               extractor_revision="abc", ontology_provenance="MONDO@unpinned",
               created_at="2026-09-23T00:00:00Z")
    return G


def test_the_schema_is_versioned_and_carries_every_p2_11_field() -> None:
    assert gp.EDGE_PROVENANCE_SCHEMA == "mao.graph.edge_provenance/1.0.0"
    assert set(gp.PROVENANCE_FIELDS) == {
        "subject_id", "predicate", "object_id", "source_id", "evidence_id", "source_version",
        "confidence", "extractor", "extractor_revision", "ontology_provenance", "created_at",
    }
    assert set(gp.ATTRIBUTE_MAPPING) == set(gp.PROVENANCE_FIELDS)
    for resolvers in gp.ATTRIBUTE_MAPPING.values():
        assert resolvers, "every field declares at least one resolver"


def test_the_declared_mapping_covers_the_attribute_names_the_graph_uses() -> None:
    """Every edge attribute the shipped graph carries is mapped or explicitly unmapped."""
    data = json.loads(GRAPH_FILE.read_text(encoding="utf-8"))
    used = {key for edge in data["edges"] for key in edge} - {"source", "target", "key"}
    declared = gp.mapped_edge_attributes() | set(gp.UNMAPPED_EDGE_ATTRIBUTES)
    assert used <= declared, sorted(used - declared)


def test_resolve_edge_on_a_complete_edge() -> None:
    G = _small_graph()
    record, resolvers = gp.resolve_edge(G, "Aspirin", "HP:0002511", G.edges["Aspirin", "HP:0002511", 0])
    assert record.missing() == ()
    assert record.subject_id == "DB00945"
    assert record.object_id == "HP:0002511"
    assert record.source_id == "primekg"
    assert record.confidence == 0.9
    assert resolvers["subject_id"] == "subject_node:primekg_id"


def test_resolve_edge_does_not_invent_what_is_absent() -> None:
    G = _small_graph()
    record, _ = gp.resolve_edge(G, "Donepezil", "HP:0000726", G.edges["Donepezil", "HP:0000726", 0])
    assert record.subject_id is None  # a surface string is not a canonical id
    assert record.object_id == "HP:0000726"
    assert record.evidence_id == "d1"  # in memory, source=doc_id is the evidence
    assert record.source_id == "ner_cooccurrence"  # derived, uniquely, from edge_type
    assert record.confidence is None  # weight is a count, not a confidence
    assert "created_at" in record.missing()


def test_an_ambiguous_edge_type_derives_nothing() -> None:
    G = nx.MultiDiGraph()
    G.add_edge("a", "b", relation="r", edge_type="kg")  # primekg or alzkb: ambiguous
    record, _ = gp.resolve_edge(G, "a", "b", G.edges["a", "b", 0])
    assert record.source_id is None and record.extractor is None


def test_require_complete_refuses_a_partial_record() -> None:
    record = gp.EdgeProvenance(subject_id="HP:1", predicate="is_a", object_id="HP:2")
    with pytest.raises(gp.ProvenanceError, match="evidence_id"):
        record.require_complete()


def test_audit_reports_per_field_coverage_counts_and_canonical_ids() -> None:
    audit = gp.audit_graph(_small_graph())
    assert audit["edge_count"] == 3
    assert audit["node_count"] == 4
    cov = audit["edge_field_coverage"]
    assert cov["predicate"]["covered"] == 3
    assert cov["created_at"]["covered"] == 1
    assert cov["subject_id"]["covered"] == 2
    assert cov["evidence_id"]["covered"] == 2  # d1 in memory + explicit evidence_id
    assert cov["confidence"]["fraction"] == pytest.approx(1 / 3, abs=1e-6)
    assert audit["edges_by_edge_type"] == {"co-occurrence": 1, "kg": 1, "ontology": 1}
    assert audit["edges_by_relation"]["is_a"] == 1
    assert audit["nodes_by_node_type"]["phenotype"] == 2
    assert audit["node_canonical_id"]["with_any"] == 3
    assert audit["node_canonical_id"]["by_attribute"]["ontology_id"] == 2
    ends = audit["edge_endpoints_without_canonical_id"]
    assert ends == {"subject": 1, "object": 0, "either": 1, "both": 0}
    assert audit["complete_edges"] == 1


def test_the_audit_is_deterministic_and_order_independent() -> None:
    G = _small_graph()
    H = nx.MultiDiGraph()
    H.add_nodes_from(reversed(list(G.nodes(data=True))))
    H.add_edges_from(reversed(list(G.edges(keys=True, data=True))))
    first = json.dumps(gp.audit_graph(G), sort_keys=True)
    assert first == json.dumps(gp.audit_graph(G), sort_keys=True)
    assert first == json.dumps(gp.audit_graph(H), sort_keys=True)


def test_an_empty_graph_audits_to_zeros_not_a_crash() -> None:
    audit = gp.audit_graph(nx.MultiDiGraph())
    assert audit["edge_count"] == 0
    assert all(entry["fraction"] == 0.0 for entry in audit["edge_field_coverage"].values())


# --------------------------------------------------------------------------- script


def test_the_script_refuses_a_graph_the_manifest_did_not_observe(tmp_path: Path) -> None:
    from scripts.audit_graph import AuditRefused, build_report

    tampered = tmp_path / "entity_graph.json"
    tampered.write_text('{"directed": true, "multigraph": true, "graph": {}, "nodes": [], "edges": []}',
                        encoding="utf-8")
    with pytest.raises(AuditRefused, match="sha256"):
        build_report(tampered, generated_utc="2026-01-01T00:00:00+00:00")


def test_the_committed_report_is_the_audit_of_the_shipped_graph() -> None:
    from scripts.audit_graph import build_report

    committed = json.loads(REPORT.read_text(encoding="utf-8"))
    fresh = build_report(GRAPH_FILE, generated_utc=committed["generated_utc"])
    assert committed == json.loads(json.dumps(fresh)), (
        "reports/w4/graph/graph_provenance_audit.json is stale; rerun "
        "`python -m scripts.audit_graph`"
    )
    assert committed["input"]["sha256"] == hashlib.sha256(GRAPH_FILE.read_bytes()).hexdigest()
    assert committed["edge_provenance_schema"] == gp.EDGE_PROVENANCE_SCHEMA
