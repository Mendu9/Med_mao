"""Audit the shipped entity graph's edge provenance (P2-11) and write the report.

Reads ``mao/data/entity_graph.json`` exactly as stored, after checking that its
SHA-256 is the one ``manifests/graph.manifest.json`` observed — an audit of a
different graph than the manifest describes would be a report about nothing
anyone shipped. The graph is accreted, not derived (see that manifest's
``not_reproducible_because``), so this script never rebuilds, repairs or
re-saves it; it only reads.

The audit covers the graph AS STORED. ``load_graph()`` additionally runs
``clean_graph`` at every load; the node/edge counts of that load-time view are
reported alongside, so the difference between what is stored and what the
retrieval path traverses is visible.

Usage::

    python -m scripts.audit_graph                      # writes reports/w4/graph/graph_provenance_audit.json
    python -m scripts.audit_graph --out other.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_GRAPH = _REPO_ROOT / "mao" / "data" / "entity_graph.json"
DEFAULT_MANIFEST = _REPO_ROOT / "manifests" / "graph.manifest.json"
DEFAULT_OUT = _REPO_ROOT / "reports" / "w4" / "graph" / "graph_provenance_audit.json"


class AuditRefused(RuntimeError):
    """The file is not the graph the manifest observed; nothing is audited."""


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def build_report(
    graph_path: Path = DEFAULT_GRAPH,
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    generated_utc: str,
) -> dict[str, Any]:
    """Verify the file against the graph manifest, then audit it. Pure apart from reads."""
    import networkx as nx

    from mao.rag.graph_builder import clean_graph
    from mao.rag.graph_provenance import AUDIT_SCHEMA, EDGE_PROVENANCE_SCHEMA, SERIALIZATION_NOTE, audit_graph

    raw = graph_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    observed = manifest["output"]["sha256"]
    if digest != observed:
        raise AuditRefused(
            f"{_display_path(graph_path)} has sha256 {digest}, but {manifest['manifest_id']} observed "
            f"{observed}. Refusing to audit a graph the manifest does not describe."
        )
    data = json.loads(raw.decode("utf-8"))
    graph = nx.node_link_graph(data, edges="edges", directed=True, multigraph=True)
    audit = audit_graph(graph)
    cleaned = clean_graph(graph.copy())
    return {
        "schema": AUDIT_SCHEMA,
        "edge_provenance_schema": EDGE_PROVENANCE_SCHEMA,
        "generated_utc": generated_utc,
        "input": {
            "path": _display_path(graph_path),
            "sha256": digest,
            "bytes": len(raw),
            "manifest_id": manifest["manifest_id"],
            "manifest_integrity": manifest["output"]["integrity"],
            "manifest_sha256_matches": True,
            "declared_edge_types": list(manifest["build_parameters"]["edge_types"]),
        },
        "audit": audit,
        "load_time_view": {
            "what": "the same graph after graph_builder.clean_graph, which load_graph() runs at every load",
            "node_count": cleaned.number_of_nodes(),
            "edge_count": cleaned.number_of_edges(),
            "nodes_removed": graph.number_of_nodes() - cleaned.number_of_nodes(),
            "edges_removed": graph.number_of_edges() - cleaned.number_of_edges(),
        },
        "notes": [
            SERIALIZATION_NOTE,
            "Coverage counts a field as covered when any declared resolver answers it; "
            "'derived:' resolvers infer a value from edge_type through the ontology registry and "
            "are weaker than a recorded attribute. by_resolver separates the two.",
            "A node key that is a surface string is never counted as a canonical ID.",
            "Entity-linking precision/recall is NOT measured here: there is no independent gold "
            "set (deferred to P2-14 Evaluation Lab / control-plane decision).",
        ],
    }


def write_report(report: dict[str, Any], out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", default=str(DEFAULT_GRAPH))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    generated = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        report = build_report(Path(args.graph), manifest_path=Path(args.manifest), generated_utc=generated)
    except AuditRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    destination = write_report(report, Path(args.out))
    audit = report["audit"]
    print(f"audited {audit['edge_count']} edges / {audit['node_count']} nodes -> {destination}")
    for name, entry in audit["edge_field_coverage"].items():
        print(f"  {name:20s} {entry['covered']:6d}  {entry['fraction']:.4f}  {entry['by_resolver']}")
    print(f"  node canonical-id coverage: {audit['node_canonical_id']['fraction']:.4f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
