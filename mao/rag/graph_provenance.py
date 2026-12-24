"""P2-11: a versioned edge-provenance schema and a deterministic graph audit.

:class:`EdgeProvenance` (``mao.graph.edge_provenance/1.0.0``) is the shape every
entity-graph edge SHOULD be able to answer: which canonical subject, which
predicate, which canonical object, from which registered source, on what
evidence, at which source version, with what confidence, by which extractor at
which revision, under which ontology/schema, and when.

Nothing in the graph writes this shape today. So the schema comes with a
DECLARED mapping (:data:`ATTRIBUTE_MAPPING`) from the attribute names the
current graph actually uses to the schema fields, and :func:`audit_graph`
reports, over every edge, how much of the schema those attributes can answer.
The audit states what is there; it does not repair, rebuild or reinterpret the
graph (the graph is accreted, not derived — see ``manifests/graph.manifest.json``).

Two kinds of resolver are declared and kept apart in the report:

* ``edge:<attr>`` / ``subject_node:<attr>`` / ``object_node:<attr>`` — the value
  is recorded on the graph;
* ``derived:...`` — the value is implied by a declared rule (an ``edge_type``
  that exactly one registered source writes). A derived value is weaker than a
  recorded one, which is why the coverage report counts each resolver separately.

A surface-string node key is never treated as a canonical ID. ``weight`` is a
co-occurrence count, not a confidence, and is deliberately left unmapped.

This module does not import networkx: it reads any graph that offers
``nodes(data=True)`` and ``edges(keys=True, data=True)``.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from mao.rag.ontology_registry import REGISTRY, OntologyRegistry

EDGE_PROVENANCE_SCHEMA = "mao.graph.edge_provenance/1.0.0"
AUDIT_SCHEMA = "mao.graph.provenance_audit/1.0.0"

PROVENANCE_FIELDS: tuple[str, ...] = (
    "subject_id",
    "predicate",
    "object_id",
    "source_id",
    "evidence_id",
    "source_version",
    "confidence",
    "extractor",
    "extractor_revision",
    "ontology_provenance",
    "created_at",
)

#: Node attributes that hold a canonical (ontology/KG) identifier, in the order
#: they are consulted. Written by ontology_loader (ontology_id) and kg_loader
#: (primekg_id, alzkb_id). The node KEY is never one of these.
CANONICAL_ID_NODE_ATTRIBUTES: tuple[str, ...] = ("ontology_id", "primekg_id", "alzkb_id")

_DERIVED_SOURCE = "derived:edge_type->registry_source(unique)"
_DERIVED_EXTRACTOR = "derived:edge_type->registry_loader(unique)"
_SOURCE_AS_TAG = "edge:source[registered tag]"
_SOURCE_AS_EVIDENCE = "edge:source[not a registered tag]"

#: Schema field -> ordered resolvers. The first that yields a value wins.
ATTRIBUTE_MAPPING: Mapping[str, tuple[str, ...]] = {
    "subject_id": tuple(f"subject_node:{a}" for a in CANONICAL_ID_NODE_ATTRIBUTES),
    "predicate": ("edge:relation",),
    "object_id": tuple(f"object_node:{a}" for a in CANONICAL_ID_NODE_ATTRIBUTES),
    "source_id": ("edge:source_id", _SOURCE_AS_TAG, _DERIVED_SOURCE),
    "evidence_id": ("edge:evidence_id", _SOURCE_AS_EVIDENCE),
    "source_version": ("edge:source_version",),
    "confidence": ("edge:confidence",),
    "extractor": ("edge:extractor", _DERIVED_EXTRACTOR),
    "extractor_revision": ("edge:extractor_revision",),
    "ontology_provenance": ("edge:ontology_provenance",),
    "created_at": ("edge:created_at",),
}

#: Edge attributes the graph uses that are deliberately NOT mapped, with why.
UNMAPPED_EDGE_ATTRIBUTES: Mapping[str, str] = {
    "weight": "a co-occurrence count (always 1 per sentence pair), not a confidence",
}

SERIALIZATION_NOTE = (
    "networkx.node_link_data(edges='edges') writes each edge's endpoints under the keys "
    "'source' and 'target', overwriting an edge ATTRIBUTE named 'source'. The builders write "
    "source=<doc_id> (co-occurrence) or source=<source tag> (ontology/KG) on edges, so that "
    "attribute does not survive a save/load round trip: a graph loaded from disk carries no "
    "edge 'source' attribute at all."
)


class ProvenanceError(ValueError):
    """An edge-provenance record is incomplete or malformed."""


@dataclass(frozen=True)
class EdgeProvenance:
    """One edge's provenance under ``mao.graph.edge_provenance/1.0.0``. None = unknown."""

    subject_id: str | None = None
    predicate: str | None = None
    object_id: str | None = None
    source_id: str | None = None
    evidence_id: str | None = None
    source_version: str | None = None
    confidence: float | None = None
    extractor: str | None = None
    extractor_revision: str | None = None
    ontology_provenance: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        if self.confidence is not None and not 0.0 <= float(self.confidence) <= 1.0:
            raise ProvenanceError(f"confidence must lie in [0, 1], got {self.confidence!r}")

    def missing(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if getattr(self, f.name) is None)

    def require_complete(self) -> EdgeProvenance:
        """For a future writer: refuse an edge that cannot state its provenance."""
        missing = self.missing()
        if missing:
            raise ProvenanceError(f"edge provenance incomplete; missing {', '.join(missing)}")
        return self

    def as_dict(self) -> dict[str, Any]:
        return {"schema": EDGE_PROVENANCE_SCHEMA, **{f.name: getattr(self, f.name) for f in fields(self)}}


def mapped_edge_attributes() -> frozenset[str]:
    """Edge attribute names the mapping reads (``edge_type`` via the derived rules)."""
    names = {"edge_type"}
    for resolvers in ATTRIBUTE_MAPPING.values():
        for resolver in resolvers:
            if resolver.startswith("edge:"):
                names.add(resolver.split(":", 1)[1].split("[", 1)[0])
    return frozenset(names)


def _present(value: Any) -> bool:
    return value is not None and not (isinstance(value, str) and not value.strip())


def _unique_source_for_edge_type(edge_type: Any, registry: OntologyRegistry) -> Any:
    if not _present(edge_type):
        return None
    owners = [s for s in registry.sources if str(edge_type) in s.graph_edge_types]
    return owners[0] if len(owners) == 1 else None


def _resolve(resolver: str, node_attrs: Mapping[str, Mapping[str, Any]], data: Mapping[str, Any],
             registry: OntologyRegistry) -> Any:
    kind, _, name = resolver.partition(":")
    if kind in ("subject_node", "object_node"):
        value = node_attrs[kind].get(name)
        return value if _present(value) else None
    tags = registry.graph_tags()["source"]
    if resolver == _SOURCE_AS_TAG:
        value = data.get("source")
        return value if _present(value) and value in tags else None
    if resolver == _SOURCE_AS_EVIDENCE:
        value = data.get("source")
        return value if _present(value) and value not in tags else None
    if resolver in (_DERIVED_SOURCE, _DERIVED_EXTRACTOR):
        owner = _unique_source_for_edge_type(data.get("edge_type"), registry)
        if owner is None:
            return None
        return owner.source_id if resolver == _DERIVED_SOURCE else owner.loaders[0]
    value = data.get(name)
    return value if _present(value) else None


def resolve_edge(
    G: Any, u: Any, v: Any, data: Mapping[str, Any], *, registry: OntologyRegistry = REGISTRY
) -> tuple[EdgeProvenance, dict[str, str]]:
    """The edge's :class:`EdgeProvenance` plus, per resolved field, the resolver that answered."""
    node_attrs = {"subject_node": G.nodes[u], "object_node": G.nodes[v]}
    values: dict[str, Any] = {}
    used: dict[str, str] = {}
    for field_name in PROVENANCE_FIELDS:
        for resolver in ATTRIBUTE_MAPPING[field_name]:
            value = _resolve(resolver, node_attrs, data, registry)
            if value is not None:
                values[field_name] = float(value) if field_name == "confidence" else str(value)
                used[field_name] = resolver
                break
    return EdgeProvenance(**values), used


def _fraction(part: int, whole: int) -> float:
    return round(part / whole, 6) if whole else 0.0


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    return {key: counter[key] for key in sorted(counter)}


def _node_has_canonical(attrs: Mapping[str, Any]) -> bool:
    return any(_present(attrs.get(a)) for a in CANONICAL_ID_NODE_ATTRIBUTES)


def _audit_nodes(G: Any) -> dict[str, Any]:
    by_type: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    keys: Counter[str] = Counter()
    by_attr: Counter[str] = Counter()
    with_any = 0
    for _node, attrs in G.nodes(data=True):
        by_type[str(attrs.get("node_type", "<absent>"))] += 1
        by_source[str(attrs.get("source", "<absent>"))] += 1
        keys.update(str(k) for k in attrs)
        present = [a for a in CANONICAL_ID_NODE_ATTRIBUTES if _present(attrs.get(a))]
        by_attr.update(present)
        with_any += bool(present)
    n = G.number_of_nodes()
    return {
        "node_count": n,
        "nodes_by_node_type": _sorted_counts(by_type),
        "nodes_by_source": _sorted_counts(by_source),
        "node_attribute_keys": _sorted_counts(keys),
        "node_canonical_id": {
            "attributes_consulted": list(CANONICAL_ID_NODE_ATTRIBUTES),
            "with_any": with_any,
            "fraction": _fraction(with_any, n),
            "by_attribute": {a: by_attr[a] for a in CANONICAL_ID_NODE_ATTRIBUTES},
        },
    }


def audit_graph(G: Any, *, registry: OntologyRegistry = REGISTRY) -> dict[str, Any]:
    """Per-field provenance coverage over ALL edges, plus counts. Deterministic."""
    covered: Counter[str] = Counter()
    by_resolver: dict[str, Counter[str]] = {name: Counter() for name in PROVENANCE_FIELDS}
    by_edge_type: Counter[str] = Counter()
    by_relation: Counter[str] = Counter()
    by_source_attr: Counter[str] = Counter()
    edge_keys: Counter[str] = Counter()
    ends = Counter({"subject": 0, "object": 0, "either": 0, "both": 0})
    complete = 0
    for u, v, _k, data in G.edges(keys=True, data=True):
        record, used = resolve_edge(G, u, v, data, registry=registry)
        covered.update(used.keys())
        for field_name, resolver in used.items():
            by_resolver[field_name][resolver] += 1
        complete += not record.missing()
        by_edge_type[str(data.get("edge_type", "<absent>"))] += 1
        by_relation[str(data.get("relation", "<absent>"))] += 1
        by_source_attr[str(data.get("source", "<absent>"))] += 1
        edge_keys.update(str(key) for key in data)
        subject_missing = not _node_has_canonical(G.nodes[u])
        object_missing = not _node_has_canonical(G.nodes[v])
        ends["subject"] += subject_missing
        ends["object"] += object_missing
        ends["either"] += subject_missing or object_missing
        ends["both"] += subject_missing and object_missing
    n_edges = G.number_of_edges()
    coverage = {
        name: {
            "covered": covered[name],
            "fraction": _fraction(covered[name], n_edges),
            "by_resolver": _sorted_counts(by_resolver[name]),
            "resolvers": list(ATTRIBUTE_MAPPING[name]),
        }
        for name in PROVENANCE_FIELDS
    }
    return {
        "edge_provenance_schema": EDGE_PROVENANCE_SCHEMA,
        "registry_fingerprint": registry.fingerprint(),
        "edge_count": n_edges,
        "edge_field_coverage": coverage,
        "complete_edges": complete,
        "edges_by_edge_type": _sorted_counts(by_edge_type),
        "edges_by_relation": _sorted_counts(by_relation),
        "edges_by_source_attribute": _sorted_counts(by_source_attr),
        "edge_attribute_keys": _sorted_counts(edge_keys),
        "edge_endpoints_without_canonical_id": dict(ends),
        "unmapped_edge_attributes": dict(UNMAPPED_EDGE_ATTRIBUTES),
        **_audit_nodes(G),
    }


__all__ = [
    "ATTRIBUTE_MAPPING",
    "AUDIT_SCHEMA",
    "CANONICAL_ID_NODE_ATTRIBUTES",
    "EDGE_PROVENANCE_SCHEMA",
    "PROVENANCE_FIELDS",
    "SERIALIZATION_NOTE",
    "UNMAPPED_EDGE_ATTRIBUTES",
    "EdgeProvenance",
    "ProvenanceError",
    "audit_graph",
    "mapped_edge_attributes",
    "resolve_edge",
]
