# P2-7 vector topology — decision record (Wave 5 B2, candidate)

Contract: `MAO-P2-W5B@1.0.0`, task B2. Nothing here changes a production default or the served
collection; promotion is P2-12.

## Decisions

| # | Topic | Decision | Basis |
|---|-------|----------|-------|
| D1 | Backend | **Qdrant stays the incumbent.** No other backend is evaluated unless a measured requirement fails. | `02_IMPLEMENTATION_PLAN.md` P2-7 (no shootout); the one requirement tested is D7. |
| D2 | Collection layout | One collection per dense-index artifact, named `<workspace-qualified base>__dx_<identity[:12]>`. | Two artifacts can never share a collection; the served name can never be written by a replay (R-52 preserved: the base already carries the per-worktree suffix). |
| D3 | Vectors | One unnamed dense vector: size from the artifact, `Cosine`, `float32`. No sparse or multi-vector field. | Matches the served collection; named/multi-vector layouts serve native hybrid, which is Wave 6 (S4). |
| D4 | Index | HNSW `m=16`, `ef_construct=100`, `full_scan_threshold=10000`; no quantization; payload on disk; 1 shard, 1 replica. | The live cluster's values, recorded, not re-tuned. |
| D5 | Payload | `chunk_id` (C2), `doc_id`, `source`, `text` (the `vector_store` read/write join keys, so the production dense leg can read a candidate unchanged) + `chunker_id`, `doc_sha256`, `span_start`, `span_end`, `section`, `index_identity`. Keyword indexes on `doc_id`, `index_identity`. | Every point carries the C2 identity and the artifact identity; `index_identity` is what refuses a collection of another model revision at equal dimension. |
| D6 | Point ids | `vector_store.point_id_for(chunk_id + "\|" + doc_id)`, collision-checked. | A C2 id is shared by byte-identical documents; the doc id disambiguates. |
| D7 | Measured requirement | HNSW recall@10/@50 against exact cosine on a replayed ≥10k-point artifact at D4. Qdrant is retained if recall@10 ≥ 0.99 at the default `ef`; otherwise first raise `hnsw_ef`, and only if that fails open a backend challenge. | Measured serially at J2 (appended below). |
| D8 | Rebuild / replay | A collection is rebuilt only by replaying its artifact: create-or-verify, idempotent upserts, then verify config, count, identity on every point, and exact vectors/payloads on a seeded sample. A second replay is a verified no-op. | `mao.rag.vector_topology.replay` / `verify_collection`. |
| D9 | Promotion mechanism | Alias swap (`mao_knowledge` → a verified candidate) — **not implemented**. | P2-12. Requires the embed_query / pipeline cache-key coupling (R-21/R-22) to be resolved for any non-incumbent model. |
| D10 | Chroma | Role unchanged (declared offline fallback in `vector_store`). Retiring it is a production change. | P2-12. |
| D11 | Native sparse | Measured as a leg in local mode (`native_sparse_benchmark.json`); native hybrid deferred to Wave 6. | Wave-4 deferral R8. |

## Known incompatibility carried to promotion

The served collection's payload carries `entities` and `domain` (legacy ingestion); the graph leg's
entity scroll (`mao/rag/retrieval/graph.py`) filters on `entities`. A Corpus-V1 replay carries no
`entities` field, so promoting it would silently disable entity-filtered search. Destination: P2-12
(with the Wave-4 graph residuals W4-A3-1/-2, which remain open).

## Measured at J2

From the primary checkout, serially (`reports/w5/j2/replay_ann_section_aware.json`): the incumbent
model over `section-aware` (18,581 points) replayed into `mao_knowledge__dx_9b2c6e5ac067`, measured
only once the collection was green with its optimizer idle and 18,581/18,581 vectors indexed;
577 queries.

| `hnsw_ef` | recall@10 mean (min) | recall@50 mean (min) |
|-----------|----------------------|----------------------|
| default   | 0.9991 (0.90)        | 0.9943 (0.90)        |
| 128       | 0.9995 (0.90)        | 0.9963 (0.92)        |
| 256       | 0.9997 (0.90)        | 0.9992 (0.96)        |

**D7 holds: recall@10 ≥ 0.99 at the default `ef`. Qdrant is retained; no other backend is evaluated.**
If deep lists matter (fusion reads top-50), `hnsw_ef=256` recovers recall@50 to 0.999 — a
search-time parameter for Wave 6 / P2-12 to decide, not a topology change.

The accepted J2 collection `mao_knowledge__dx_e9e0f4cda01f` (584 points) is below the
full-scan threshold, so its search is exact. The served collection's point count and config were
identical before and after every replay (154,584).
