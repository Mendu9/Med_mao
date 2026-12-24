# Wave 7 (D1 / P2-12) — retrieval package promotion decisions

Contract `MAO-P2-W7D1@1.0.0` (sha256 `5d1be855…`), baseline `7ff76b6`. Every selection rule below
was fixed in `W7_RESOLVED_EXECUTION.yaml` before any Wave-7 number existed and was applied
mechanically (`scripts/run_package_evaluation.py`; selections read the tuning split only).
Benchmark `benchmark_v1` (title-derived queries, positive qrels only): **every number is
bias-exposed**, and no independent gold set exists before P2-14.

## Promoted package — `mao-retrieval@1.0.0`

| Component | Decision | Identity |
|---|---|---|
| Corpus | KEEP | Corpus V1, `ArunMendu/mao-corpus-source@5a74767a`, 584 documents (0 of the 316 R7 exclusions) |
| Chunking | KEEP | `whole-document@1.0.0` (chunk-id digest `95b9e619…`); section-aware DEFERRED (RULE-CHUNK) |
| Embedding | KEEP | `NeuML/pubmedbert-base-embeddings@b79526d6`, artifact `dx_e9e0f4cd…` (vectors `90138fd2…`) |
| Sparse leg | PROMOTE | Qdrant-native sparse (`Modifier.IDF`) over client-side BM25 tf, `lowercase-whitespace@1.0.0`, k1 1.5, b 0.75, derived from `mao-sparse-v1`; `rank_bm25` leg RETIRED from the request path |
| Vector store / topology | KEEP Qdrant; PROMOTE hybrid contract | one named dense + one named sparse vector per point, 584 points (exhaustive search), served through alias `mao_retrieval` |
| Fusion | PROMOTE | Qdrant-native DBSF, each leg read to depth 100 (the frozen W6 candidate, config `5bf836d1…`) — proven on the cluster (P7) |
| Reranker | RETIRE (none) | deterministic no-reranker fallback = fusion order cut to `top_k`; `bge-reranker-v2-m3` leaves the request path |
| Ontology / entity normalisation | KEEP expansion; RETIRE NER from the path | fast-path synonym query expansion (`_expand_query`) exactly as measured; NER only fed the graph |
| Graph / GraphRAG | RETIRE from the request path; DEFER rebuild | no measured value (W4 J1), edge provenance lost (W4-A3-1), no entity payload on any C2 replay (W5-B2-1) |
| Registries / manifests | PROMOTE | `RetrievalStrategyRegistry` + `manifests/retrieval_package.manifest.json`; C6 manifests unchanged (combined checksum `bc697902…`) |

## Held-out evidence (full set n=157 / 44+16@1 n=16): nDCG@10 / Recall@50, fusion stage

| Package | full held-out | 44+16 held-out |
|---|---|---|
| P-INC incumbent (RRF k60 1:1, depth 20; artifact, no graph) | 0.685 / 0.490 | 0.706 / 0.509 |
| **P-WD promoted: native DBSF, depth 100** | **0.720 / 0.595** | **0.741 / 0.645** |
| S_wd simplest client-side (RRF k30 1:1, depth 100) | 0.690 / 0.598 | 0.705 / 0.622 |
| S_ch section-aware (z-score 0.5:0.5, 400 chunks/leg) | 0.693 / 0.594 | 0.687 / 0.610 |

P-INC → P-WD: nDCG@10 +0.034 [0.017, 0.054], Recall@50 +0.105 [0.085, 0.124] — **BETTER**.

**RULE-FUSION (W6-C1-1, W6-C1-2).** The W6 R12 rule over the client-side arms selects RRF k30
depth 100 (116 candidates, 75 eligible). Against the frozen native DBSF it is **WORSE** on
held-out nDCG@10 (−0.030 [−0.049, −0.012]); Recall@50 inconclusive. The simpler equivalent is
therefore not equivalent, the native arm stays, and its server equivalence becomes a P7 proof
obligation (below). The W6 grid re-ran at the W70 head byte-identically (122/122 arm digests).

**RULE-CHUNK.** The chunked package is **WORSE** than P-WD on held-out nDCG@10 (−0.026 [−0.048,
−0.006]), Recall@50 inconclusive (tuning Recall@50 +0.014 better). The whole-document identity
is kept. The section-aware dense leg alone is the best single leg (0.680 / 0.601), but fused it
does not beat whole-document DBSF on this title-query set. DEFERRED to P2-14 (see residuals).

**RULE-RERANK (W6-C2-1).** At the promoted identity, on the promoted fusion lists (`a03356c6…`,
the same lists W6 froze — W6 scores reused, ettin scored new): every reranker is **WORSE** than
the fusion order it reranks, at top_n 20.

| reranker (held-out nDCG@10 vs no reranker) | full, n=157 | 44+16, n=16 |
|---|---|---|
| bge-reranker-v2-m3 (served incumbent) | not run (W6 A1 bound) | −0.105 [−0.192, −0.028] |
| MedCPT cross-encoder | −0.052 [−0.077, −0.027] | −0.076 [−0.132, −0.026] |
| MiniLM-L6 | −0.102 [−0.134, −0.073] | −0.194 [−0.294, −0.094] |
| ettin-reranker-32m (W7 freshness challenger) | −0.120 [−0.154, −0.086] | −0.262 [−0.427, −0.124] |

Only the no-reranker fallback is within 0.01 of the best tuning nDCG@10, so it is selected at zero
rerank latency. **Uncertainty, stated honestly:** the queries are document titles, titles do not
occur in document text, and cross-encoders read the first 512 tokens (~6%) of each whole document;
a cross-encoder may well help on clinician questions over passages. That is not measurable before
P2-14's independent gold set. Removing the reranker is justified here by measured harm on this
set *and* by cost (bge p50 51.5 s/query at top_n 20, 4 threads, 2.98 GB RSS) — not by a claim
that rerankers cannot help.

**RULE-GRAPH.** Graph expansion, its NER step and the entity search leave the request path; the
code, the graph build and its manifest are kept for the incumbent definition and a future
provenance-complete rebuild. Ontology fast-path synonym expansion is kept as measured (271/577
queries changed). The legacy soft domain boost and both-legs boost were never part of a measured
package and are not on the promoted path (C2 replays carry no `domain` payload).

## Freshness challenge (bounded, 2026-09-25)

* Reranker: **one** challenger added — `cross-encoder/ettin-reranker-32m-v1` @ `b33e5ceb…`
  (Apache-2.0, 2026-05-19, 8k context). Result: worst of four on this set; not promoted. Its 8k
  context costs ~8 s/pair on this CPU (planning probe), so it was scored at 512 tokens.
* Embedding: none added (instruction-formatted 2025–26 encoders need an `embed_query` change,
  a new index and hours of CPU rebuild, and cannot show a win on a title set aligned with the
  incumbent). Recorded in `EmbeddingRegistry.DECLINED`; re-bake-off on the P2-14 gold set.

## Pareto

| Package (44+16@1 unless noted) | served nDCG@10 (top_k 5) | fusion nDCG@10 / R@50 (full held-out) | S1 cost per query | components |
|---|---|---|---|---|
| P-INC incumbent, re-measured on the verified replay (production path, graph, bge) | 0.550 | 0.685 / 0.525 | p50 141 s, p95 169 s end to end (fusion alone p50 9.5 s, 2.8 GB RSS; bge 3.0 GB) | 9 (dense, BM25, RRF, NER, graph, entity search, boosts, cross-encoder, MMR) |
| **P-WD promoted (native DBSF, no reranker)** | **0.708** | **0.720 / 0.595** | **p50 0.54 s, p95 0.72 s** end to end on the served path, full set (`promotion/request_path_reproduction.json`) | 2 |
| P-WD + best reranker (MedCPT, licence unverified) | worse (−0.076 nDCG@10) | — | +8.7 s | 3 |
| P-CH section-aware | not promoted (RULE-CHUNK) | 0.693 / 0.594 | 18,581 points, `hnsw_ef` 512 | 2 |

P-INC → P-WD, served top-5 (44+16@1): nDCG@10 +0.158 [0.028, 0.300] **BETTER**; fusion stage
full held-out: nDCG@10 +0.034 [0.016, 0.054], Recall@50 +0.070 [0.049, 0.090] **BETTER**. The
promoted package dominates the incumbent on quality, latency, memory and component count; no
measured package dominates it. (`eval/pareto.json`)

## P2-12-REQ-W5-1

Both identity-addressed replays verified read-only against their artifacts and censused against
Corpus V1 (`reports/w7/replay/`): whole-document 584 points / section-aware 18,581 points, every
point C2 and carrying its artifact identity, exactly the 584 admitted documents, 0 out of corpus,
0 absent, sampled vectors within 1e-6 and payloads (incl. text) equal. 

The incumbent configuration was re-measured with its dense leg reading the verified whole-document
replay (`incumbent/`): fusion stage through the production `retrieve()` on the full set (reranker
never loaded; the graph adds tail recall: 0.525 vs 0.490 without it), and end to end with
`bge-reranker-v2-m3` @953dc6f6 on 44+16@1. Its fusion lists match the legacy `reports/baseline.json`
on 0/60 queries (mean Jaccard 0.36): `baseline.json` described the legacy collection and is
superseded as the incumbent record (W6-W60-2), kept as history. The NER step over whole documents is
what makes the incumbent's fusion stage cost ~10 s per query at this identity.

## P7 — promotion (primary checkout, cluster `mao_knowledge__hx_73380376ef0e`)

| Step | Result | Evidence |
|---|---|---|
| Hybrid replay | created, 584 points, all 584 rows verified: dense exact (max diff 0.0), sparse within 2.4e-7, 0 payload mismatches, every point carries hybrid identity `73380376…` | `promotion/hybrid_replay.json` |
| Server equivalence (W6-C1-1) | cluster DBSF lists == local-mode lists on **577/577** queries (digest `a03356c6…` both sides; max score diff 2.5e-6) | `promotion/server_equivalence.json` |
| Package manifest | `mao-retrieval@1.0.0`, digest `b00a8ef7…`, fusion `5bf836d1…` (the frozen W6 candidate), verified against the shipped C6 manifests | `manifests/retrieval_package.manifest.json` |
| Alias | `mao_retrieval` → `mao_knowledge__hx_73380376ef0e` after a full re-verification; no previous target | `promotion/alias.json` |
| Request path reproduces | production `retrieve()` over the alias: identical document rankings on **577/577** queries; served p50 0.54 s / p95 0.72 s | `promotion/request_path_reproduction.json` |
| Rollback drill | alias moved to another verified replay → the request path refuses (`PackageServingError`); alias restored → it serves | `promotion/rollback_drill.json` |
| Legacy | `mao_knowledge` point count and config identical before and after every step (154,584 points); never written | each record's `legacy` block |

Rollback. (a) Alias — **fail closed, not roll back** (G7-3): the request path pins the package's
collection, so moving `mao_retrieval` elsewhere makes a fresh process refuse retrieval
(`PackageServingError`); a running process caches its serving check and must be restarted (W7-R10). It is a
kill switch, not a return to the previous package. `point_alias` refuses the legacy collection,
names that are not identity-addressed and names that would shadow a collection; it does not verify
the target itself — the promotion script verifies before it switches. (b) Full rollback — the
operative path: revert the promotion merge on `phase/2-integration`; `retrieve()` then runs the
incumbent against `mao_knowledge` (untouched). The live HF Space (canonical `hf-spaces`) is not moved
by Wave 7 and keeps reading `mao_knowledge`.

## Release note (W6-W60-1 and Wave 7)

* `retrieve()` now executes `mao-retrieval@1.0.0`: one Qdrant hybrid query (dense + native sparse,
  DBSF, depth 100) → no reranker → MMR → `top_k`. It reads the alias named in the package, not
  `QDRANT_COLLECTION` (still the ingestion/legacy target, unchanged).
* Removed from the request path: the rank_bm25 leg, RRF, NER, graph expansion, entity search, the
  both-legs and domain boosts, and the bge cross-encoder (no 2.2 GB model load). `domain` stays in
  the cache key but no longer re-weights results.
* The retrieved unit is the whole document (as the shipped manifests always declared); synthesis
  callers already truncate context (`graphrag_agent` 600 chars).
* Cache: the key gained the package digest — a one-time miss at promotion. The R-15 fallback now
  orders by the fused score of one retriever (single scale), which is the fusion order.
* **Literature fallback on every GraphRAG query (G7-2, escalated to the control plane).** Every
  promoted result is `UNCALIBRATED` (no cross-encoder), so `rag_is_sufficient()` is False and the
  live PubMed search and the web search now run on every GraphRAG query; before, they ran only when
  the cross-encoder's top score fell below `RAG_CONFIDENCE_THRESHOLD`. Destinations, authorisation
  and identifier refusal are unchanged (the scrubbed query, through the authorised sinks); what
  changes is the egress frequency, per-answer latency and the evidence mix. Not measured in E7.
  Pinned by `tests/rag/test_promoted_retrieval.py`; a calibrated sufficiency signal is P2-14 work.
* Transport failure of the hybrid query degrades to no KB evidence and is NOT cached (G7-4).
* A deployment without the verified sparse corpus, or whose alias does not resolve to the package
  collection, now refuses retrieval (typed `RetrievalPackageError`) instead of degrading silently.

## Residuals

| id | severity | what | destination |
|---|---|---|---|
| W7-R1 | MEDIUM | the promoted retrieved unit is a whole document; passage-level evidence (a chunked identity) was measured and not promoted on this title-query set (RULE-CHUNK), but clinician questions may need passages | P2-14 (gold set) → chunking re-decision; Phase 3 evidence selection |
| W7-R2 | MEDIUM | reranker removal rests on bias-exposed evidence (title queries, 512-token whole-document reads); re-measure MedCPT/ettin/bge on passages and an independent gold set | P2-14 |
| W7-R3 | LOW | legacy domain soft-boost is gone from the request path (never measured; C2 replays carry no `domain` payload) | P2-14 (measure domain scoping) / backlog |
| W7-R4 | LOW | `mao_knowledge` (legacy, out-of-corpus documents) and 8 candidate/worktree collections remain on the cluster; nothing deleted | control plane (W5-R5, R7) |
| W7-R6 | HIGH | G7-2: literature fallback (PubMed + web) now runs on every GraphRAG query — an egress-frequency change the contract routes to escalation | **control plane decision** (accept + disclose, or require a calibrated sufficiency signal first, P2-14) |
| W7-R7 | LOW | G7-1: the E7 incumbent re-measurement left payload indexes `entities`/`domain` on the W5 replay `mao_knowledge__dx_e9e0f4cda01f` through the legacy dense client (no point/vector/payload value changed; not the served collection). This breached E7's `must_not_touch: any shared collection (writes)`; it is recorded here as that breach (amendment A3 covers only RULE-GRAPH's request-path intent, not this). The client now refuses to index identity-addressed replays | control plane (drop the two indexes = a cluster write; ratify the breach record) |
| W7-R8 | MEDIUM | G7-6: no deployment path provisions the verified sparse corpus or checks the alias; agents swallow the typed refusal into "no KB evidence" | control plane / Phase-2 deployment work, before any deployment tracks this code |
| W7-R9 | LOW | G7-9 / G7D-4: the ingestion write path does not refuse an alias or identity-addressed target (convention only; `QDRANT_COLLECTION` stays `mao_knowledge`), and the legacy client's replay guard matches on the collection name, so `QDRANT_COLLECTION=mao_retrieval` would let it index the served replay through the alias | backlog / P2-15 hardening (refuse writes that resolve through an alias) |
| W7-R10 | LOW | G7D-1: a running process caches its serving check; after the alias moves it keeps querying whatever the alias resolves to with the old package's vocabulary until restarted (a dense-only target makes the query fail and return no KB evidence) | P2-15 (re-check the alias on failure or on a TTL); operationally: restart after any alias move |
| W7-R5 | LOW | served rankings reproduce the evaluated package exactly at the measured 4 threads (577/577); at 12 threads one query swaps ranks 100/101 (DBSF score gap 3e-8) from thread-dependent float rounding in the query embedding; no metric effect | P2-15 (run records carry the thread count) / backlog |
| W6-C2-2 | LOW | MedCPT licence still unverified; not promotable (moot for W7) | P2-14 if it becomes a candidate |
| W4-A2-1 | LOW | tuned biomedical-stop BM25 not promoted (grid boundary, no multiplicity correction) | P2-14 |
| W4-A3-1, W4-A3-2 | MEDIUM/LOW | graph edge provenance and ontology-expansion defects; GraphRAG is off the request path | GraphRAG rebuild (P2-11 follow-up) / P2-14 multi-hop evaluation |
| R7 | — | published-history exposure of 316 source files; the promoted index holds none of them | control plane (history rewrite needs explicit approval) |

## Inherited P2-12 residual dispositions (G7-5)

| id | disposition |
|---|---|
| W5-R2 / P2-12-REQ-W5-1 | CLOSED — the served index is a verified replay of the accepted artifact, switched by alias; 0 non-C2 points, 0 out-of-corpus documents; incumbent re-measured on it |
| W5-R3 | CLOSED by the **package manifest**, not the index manifest: `dense.identity` (covers model, revision, weights, pooling, formatting, chunk set) and `dense.vectors_sha256` pin the content; `index.manifest.json` stays model-level and unchanged (combined checksum `bc697902…`). The package's C6 cross-check covers model id/revision/chunker; the identity is re-derived from the artifact by the promotion step, not at request time |
| W5-J2-1 | CLOSED by record — build environment is not part of the identity; it is recorded in the package (`dense.build_environment`); serving equality verified at 1e-6 |
| W5-B2-1 | CLOSED — entity search is off the request path (RULE-GRAPH) |
| W5-B1-2 | CLOSED (moot) — no non-incumbent encoder promoted; `embed_query` unchanged |
| W6-C1-1 | CLOSED — cluster DBSF == local-mode lists 577/577 (`promotion/server_equivalence.json`) |
| W6-C1-2 | CLOSED — the simpler RRF k30 is WORSE (RULE-FUSION) |
| W6-C2-1 | DECIDED with stated uncertainty — no reranker; re-measure → W7-R2 (P2-14) |
| W6-C2-2 | DEFERRED — MedCPT licence unverified, not a candidate (P2-14 if it becomes one) |
| W6-C2-3, W5-B1-1 | DEFERRED → P2-14 (incumbent reranker on the full set; hard negatives) |
| W6-W60-1 | CLOSED — release note above |
| W6-W60-2 | CLOSED — `reports/baseline.json` superseded by the W7 re-measurement (`incumbent/`) |
| W6-W60-3 | CLOSED (moot) — the promoted identity is whole-document (584 points, exhaustive); a chunked promotion would need `hnsw_ef` 512 |
| W4-A2-1 | DEFERRED → P2-14 |
| W4-A2-2, G4-4, G4-8, R-47 | CLOSED in W70 (tests) |
| W4-A3-1, W4-A3-2 | DEFERRED → GraphRAG rebuild / P2-14 (graph off the request path) |
| R7 | promoted index/corpus hold 0 of the 316 exclusions; history exposure stays with the control plane |
