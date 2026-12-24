# Wave 4 / A3 — graph and ontology (P2-10, P2-11)

These are candidates and measurement tools. The retrieval pipeline, the graph
build and ontology loading all behave exactly as before.

| Artifact | What it is |
|---|---|
| `mao/rag/ontology_registry.py`, `manifests/ontology.manifest.json` | P2-10 registry: one entry per ontology/terminology/KG source the code uses. Not a C6 manifest kind. |
| `mao/rag/graph_provenance.py` | P2-11 edge-provenance schema `mao.graph.edge_provenance/1.0.0`, the declared attribute mapping, and `audit_graph` |
| `graph_provenance_audit.json` | the audit of the shipped `mao/data/entity_graph.json`, taken only after its sha256 matched `graph.manifest.json` (`python -m scripts.audit_graph`) |
| `scripts/run_fusion_ablation.py` | the GraphRAG fusion-stage ablation harness. It was built and tested offline here and **has not been run**. It runs at J1, serially, from the primary checkout, and writes `ablation/` |

## Deferred, and where it goes

- **Entity-linking precision/recall.** Not measured, because no independent gold set exists. Writing one here would mean the implementation grades itself (the AR17-7a failure mode). Destination: P2-14 Evaluation Lab, or a control-plane decision.
- **An "entity normalization only" arm.** Not built, because the pipeline has no separate normalization stage to isolate. `_normalize_entity` runs inside graph build and `clean_graph` runs inside `load_graph`, and neither is a query-time step.
- **A GraphRAG + reranker arm.** Moved to Wave 6, which owns reranking. Every arm here stops at the fusion observation, so the reranker is never loaded.
- **A deterministic graph build entry point and a persistent graph backend.** Deferred to a later wave. The graph is accreted, not derived: four ingesters each run `load_graph()` and then `save_graph()`. Changing that is an ingestion-architecture change (see `manifests/graph.manifest.json` `notes`).
- **Ontology pinning.** Moved to P2-12. HPO and MONDO load from floating purls, and PrimeKG and AlzKB have no checksum. The registry records these as unpinned rather than pinning them, and nothing is downloaded.
