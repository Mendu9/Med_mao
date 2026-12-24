# Wave 6 (Group C) — fusion and reranking decisions

Candidates only. Nothing here changes a production default: the served pipeline still runs RRF
k=60 1:1 at `RERANKER_TOP_N` with `bge-reranker-v2-m3`, and `mao_knowledge` is untouched
(LEGACY_INCUMBENT / READ_ONLY / NON_PROMOTABLE). Promotion of anything below is P2-12, behind
P2-12-REQ-W5-1. Benchmark: `benchmark_v1` (title-derived queries; `known_bias` carried in every
report — every number here is bias-exposed).

## W60 — deterministic foundation (production-path changes, each named by an obligation)

| Obligation | Change | Evidence |
|---|---|---|
| W4-J1-1 / G4-5 | `expand_via_graph` walks its frontier in seed then discovery order (was a hash-salted set) | fusion lists 60/60 identical across PYTHONHASHSEED 0/1/12345 (W4: 2/60) — `w60/repeatability/` |
| R-15 | legs declare `score_scale`/`retriever_id`; the no-reranker fallback sorts only a provably single-scale list, else keeps the fusion order | `tests/rag/test_reranker_fallback_comparability.py` |
| W5-R49b | reranker loaded from its snapshot at `953dc6f6…` (weights sha256 pinned); unpinned models refused into the fallback; revision in cache key and run record | `tests/rag/test_reranker_revision_pin.py` |
| W5-J2-2 | ANN-vs-exact recall at depths 20–200 | `w60/ann_depth.json` |

W5-J2-2: at the whole-document identity (584 points, 0 indexed) search is exhaustive — recall 1.0
at every depth and `hnsw_ef`. At the >=10k-point section-aware replay, with the Wave-6 query form,
recall@50 is 0.99705 (default ef), 0.99847 (ef 256), 0.99972 (ef 512): **a chunked promotion must
search at `hnsw_ef` 512 for depth <= 100, exactly at depth 200**. ef 256 is not enough.

## C1 — fusion (P2-8)

Both legs as shipped over `whole-document@1.0.0` (J2 dense artifact, exact cosine; shipped BM25),
production query expansion. 122 arms; selection on the full set's tuning split (n=420) only,
rule declared in advance (W6 resolution R12). Byte-identical across two hash seeds (122/122 arms).

**Frozen candidate** (`manifests/candidates/fusion.candidate.json`, digest `5bf836d1…`, candidate
lists `a03356c6…`, committed in `4d94adf` before any reranker ran): **Qdrant-native DBSF, dense +
native sparse prefetch, depth 100**.

| held-out (full, n=157) | Recall@50 | nDCG@10 |
|---|---|---|
| incumbent RRF k60 1:1 depth 20 | 0.490 | 0.685 |
| selected native DBSF depth 100 | 0.595 | 0.720 |
| Δ (paired bootstrap 95% CI) | +0.105 [0.085, 0.124] BETTER | +0.034 [0.017, 0.054] BETTER |

Attribution: reading deeper (20 → 100) accounts for the recall (+0.103 with incumbent k/weights);
the method accounts for the ranking (+0.031 nDCG@10 over RRF k60 1:1 at depth 100; recall +0.001,
inconclusive). The choice among the top methods is a near tie (RRF k30 depth 100 is 0.001 higher on
tuning Recall@50; DBSF won the declared nDCG tie-break). Tuning/held-out Spearman over the grid:
0.97 (nDCG), 0.92 (Recall@50).

Caveats carried to P2-12: native DBSF replaces rank_bm25 with Qdrant's native sparse leg, was
measured in Qdrant local mode (in-process reimplementation), and ignores weights. No arm used the
graph leg; no graph claim is made.

## C2 — reranking (P2-9), against the frozen candidate only

Rerankers (exact revisions, weight sha256 verified): incumbent `bge-reranker-v2-m3`, biomedical
`MedCPT-Cross-Encoder`, low-cost `ms-marco-MiniLM-L-6-v2`. Declined: LLM reranking, LLM-based
cross-encoders, late interaction.

**Every reranker makes the frozen fusion order worse**, at every depth (10/20/30/50), on the
declared subset, and for both challengers on the full set:

| nDCG@10 held-out, reranked vs fusion order at the same top_n | Δ [95% CI] |
|---|---|
| bge-reranker-v2-m3 @20 (n=16) | −0.105 [−0.192, −0.028] |
| MedCPT @20 (full, n=157) | −0.052 [−0.077, −0.027] |
| MiniLM @20 (full, n=157) | −0.102 [−0.134, −0.073] |

Cost (S1, 4 threads, p50 per query): bge 28.8 s @10 / 51.5 s @20 / 97.0 s @50; MedCPT 4.4 / 8.7 /
20.3 s; MiniLM 0.8 / 1.7 / 4.0 s. Peak RSS 2,979 / 1,721 / 1,205 MiB. API cost 0 (local).

**Selected candidate reranker configuration (R12 rule): none — the deterministic no-reranker
fallback, i.e. the frozen fusion order cut to top_k.** The protocol's literal verdict against the
incumbent configuration (`bge@20`) reads WORSE only because a 10-item list is compared with a
20-item one on Recall@50 (R-54's truncation effect); at equal length it is nDCG@10 +0.105 BETTER.

Why this is not licence to remove the reranker: the chunk identity is whole-document, documents do
not contain their titles, the queries are titles, and a cross-encoder reads only the first 512
tokens (~6% of a document) while both legs index the full text. Re-measure at a chunked identity
and on an independent gold set (P2-14) before any reranker decision is promoted (P2-12).
