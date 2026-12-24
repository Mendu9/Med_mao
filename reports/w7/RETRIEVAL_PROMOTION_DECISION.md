# Wave 7 successor (MAO-P2-W7D1-S1) — retrieval promotion decision

Contract `W7_S1_CONTRACT.yaml` sha256 `907fcbc30b90985dd20936149473091a27935bdd88bfdd5888681677033ecaff`,
resolution `W7_S1_RESOLVED_EXECUTION.yaml` sha256 `ce2cd37c3d89d97fdad91eb8451495d08e1879d02d9f6fcba30ad6ab06034414`
(amendments A1–A3, all declared before the measurement they affect). Baseline and frozen control:
`401afbc` — `mao-retrieval@1.0.0` (digest `b00a8ef7…`, alias `mao_retrieval → mao_knowledge__hx_73380376ef0e`).
The original Wave-7 contract, candidate, measurements and reviews are unchanged; everything below is new
evidence under `reports/w7s1/**`, summarised per component in
[`promotion/retrieval_decision_matrix.json`](promotion/retrieval_decision_matrix.json)
(built by `scripts/w7s1_decision.py` from the committed reports; no number is typed in).

## Verdict

**Wave 7 / D1 / P2-12 — PASS WITH DEFERRED NON-BLOCKERS**, after the owner ruled on the two
escalations the S1 gate raised.

**Final promoted retrieval package: `mao-retrieval@1.0.0` (digest `b00a8ef7…`), unchanged** — Corpus V1;
whole-document@1.0.0; PubMedBERT at its pinned revision; Qdrant native dense + sparse; native DBSF
depth 100; ontology query expansion retained; no reranker; no GraphRAG or entity-linking augmentation
on the request path; sufficiency `PROMOTED_POLICY = None`.

**Owner decisions.**

1. **S1-E1 / G7-2 — the calibrated sufficiency threshold is NOT promoted.** The declared calibration
   selected `s_rel ≥ 1.9076`; on held-out it still falls back on 97% of queries, recognises 0 of 12
   truly sufficient lists and lets 1 of 22 insufficient lists through, with uncertainty (CI up to 0.22)
   too large to establish the declared 5% bound. `PROMOTED_POLICY = None`: the fail-safe literature
   fallback runs on every package query while confidence is uncalibrated. The selected policy is kept in
   code as `W7S1_CALIBRATED_POLICY` (evidence, not served). Calibrated sufficiency → P2-14 with a
   larger independent set. No sink is added and no trust or identifier protection is weakened.
2. **S1-E2 / arm C — HOLD, not promoted.** It mechanically passed the declared held-out rule, did not
   reproduce on the tuning half and is inconclusive pooled; the split/linking bias and the
   gold-derived question-entity caveat stand. It is a strong P2-14 candidate. The graph artifact's
   provenance and determinism are accepted; extraction, linking and relation quality are the limiting
   factors; D and E stay rejected on edge quality. GraphRAG extraction rebuild → P2-14.
3. **Reranker result preserved.** Passage-aware MedCPT MaxP materially improves the passage/multi-hop
   evaluation on held-out and tuning, and is not promoted (licence unverified, latency unacceptable).
   This supersedes the broad reading of W7 RULE-RERANK ("rerankers are worse"): that negative result was
   specific to title-derived queries and whole-document scoring truncated to 512 tokens. P2-14
   evaluates a licensed passage-aware reranker at acceptable cost.

**As raised at the S1 gate (preserved verbatim from `e150f2e`):**

> **ESCALATED.** The retrieval package itself holds: nothing measured here beats the frozen DBSF control
> reproducibly at an acceptable cost and licence, so `mao-retrieval@1.0.0` is the proposed final W7
> retrieval package, unchanged. Two decisions are the owner's, because the declared rules and the
> contract's intent point different ways on the evidence:
>
> 1. **G7-2 (Option B) did not deliver its intent.** The declared calibration selected a policy
>    (`s_rel ≥ 1.9076`); on held-out it still falls back on 97% of queries, recognises 0 of 12 truly
>    sufficient lists and lets 1 of 22 insufficient lists through. Ship it (per the rule), or keep G7-2
>    open with the fallback on every query until a larger calibration set exists (P2-14)?
> 2. **Arm C (entity linking) passed the declared held-out rule but did not reproduce on the tuning
>    half.** Recommended: do not put it on the request path now; re-test in P2-14.

The gate raised these with 0 BLOCKING findings; the sections below are the evidence the owner ruled on.

## Evaluation set (S1E)

68 questions, frozen before any arm ran (`evalset.json` sha256 `435b668f…`, commit `0fef0f1`); 34 tuning /
34 held-out by sha256(question_id) parity; 26 answerable in each split. Categories: drug→pathway→disease 8,
gene→phenotype→therapy 7, biomarker→disease→intervention 7, mechanism→drug→contraindication 7, synonym→
canonical 7, two-document multi-hop 8, answer-bearing passage 8, out-of-corpus 16. Written by four
independent AI authors from the passage export only, each question verified by a different agent;
82 drafted, 14 rejected with reasons; one declared replacement round. Gold states only what verbatim
quotes say — it is evidence-retrieval gold, not clinical truth. Record: `reports/w7s1/evalset/CONSTRUCTION.md`.

Relevance beyond gold: blind pooled judgment of every arm's top 10 (770 pairs, 7 + 2 judges, 20%
double-judged). Round 1: full agreement on 131 pairs, but only 3 were relevant (κ 1.0 rests on those
3); round 2: no relevant pair, κ undefined. Judges applied "states the hop's claim" strictly, so
relevance is close to gold-only.

## GraphRAG (S1G, S1A)

**Architecture.** scispaCy `en_ner_bc5cdr_md` + a longest-match lexicon over PrimeKG v2.1 nodes (CC0)
and MONDO 2026-09-01 labels/exact synonyms (CC-BY-4.0); ambiguity is refused (amendment A1: disease
beats phenotype for exact MONDO/HPO label collisions). Typed nodes (disease, drug, gene, phenotype,
pathway, biological process). Edges are sentence-level co-mentions that carry their evidence location
(document, passage, sentence span); lexical trigger words are recorded and never trusted as relations;
no knowledge-base edge enters. Bounded deterministic expansion (≤ 20 neighbours per hop, ≤ 40 at hop 2),
fused with the control by weighted RRF (w chosen on tuning, gold only). Off the request path (tested).

| provenance and determinism | result |
|---|---|
| graph identity | `a2525dcdc3f1…` — two fresh builds (PYTHONHASHSEED 0, 4242): byte-identical |
| edges / evidence locations | 24,375 / 66,648 |
| provenance completeness (all edges) | 1.0 |
| unsupported-edge rate (all edges) | 0 |

| extraction quality (60 gold passages) | result |
|---|---|
| NER exact P/R/F1 | 0.51 / 0.57 / **0.54** (CI 0.48–0.60); overlap F1 0.67 |
| per type (overlap F1) | disease 0.64, drug 0.62, pathway/process 0.35, gene 0.14 (recall 0.08), phenotype 0.13 |
| linking accuracy | 0.47 on matched mentions, **0.34 end to end** (CI 0.30–0.39) |
| refusal / ambiguity / ontology coverage | 0.45 / 0.09 / 0.96 |
| annotator agreement (20 passages) | token κ 0.93, span F1 0.91 |
| judged edge precision (170 edges, blind) | **0.15** (CI 0.11–0.21): 46% entity errors, 39% unrelated co-mentions; 0.136 when weighted by edge-type share (the per-type floor of 3 raised the declared 150 to 170) |
| path coverage (37 relation questions) | **0.24** (bridge linked 0.65 → in both hop passages and joined by an edge 0.24) |

**Graph vs DBSF (held-out, n = 26, paired bootstrap).**

| arm | nDCG@10 | hop-recall@10 | multi-hop@10 | added p50 | rule |
|---|---|---|---|---|---|
| A control | 0.503 | 0.692 | 0.500 | — | — |
| B +ontology normalisation | +0.046 (inconcl.) | +0.077 (inconcl.) | +0.077 (inconcl.) | 6 ms | fail |
| C +NER/linking | +0.091 [0.017, 0.172] | +0.096 [0.019, 0.192] | +0.154 [0.038, 0.308] | 20 ms | **pass** |
| D +1-hop | identical to C | | | 22 ms | fail (edges) |
| E +2-hop | +0.082 [0.011, 0.160] | +0.115 [0.038, 0.231] | +0.192 [0.038, 0.346] | 36 ms | fail (edges) |

Post hoc, on the tuning half, C is −0.010 nDCG@10, −0.039 hop-recall@5, 0.000 hop-recall@10, −0.038
multi-hop@10 — no replication; pooled over all 52 no metric is significant. This comparison is not
part of the declared rule; it is the evidence behind the *recommendation* to hold C, which is a
disclosed departure from the mechanical rule outcome, left to the owner. The tuning half is not fully
independent of C (it chose C's weight, which if anything favours tuning), and it differs: every
held-out relation question links to at least one graph entity versus 78% on tuning (19/19 vs 14/18,
`reports/w7s1/graph/path_coverage.json`), which plausibly explains
why the gain appears only on held-out.

**Why graph augmentation fails here.** (1) Extraction: genes and phenotypes are barely recognised and a
third of mentions link correctly, so seeds are often missing or wrong. (2) Edges: co-mention in a
sentence is mostly enumeration or mis-linking (precision 0.15), so traversal adds noise. (3) Structure:
a 1-hop edge's evidence sentence always contains the seed, so 1-hop reaches no document the entity arm
does not — only 2-hop can add documents, through the least precise edges. (4) Coverage: only 24% of
gold bridges exist as graph paths. The held-out gain of C comes from boosting documents that name the
question's entities; that it vanishes on the other half suggests it is small or specific to those
questions. Evidence provenance, by contrast, is complete: every edge and every graph-added document
traces to a passage sentence.

## G7-2 sufficiency and fallback (S1S)

Signals over the served top-5 (amendment A3); every single threshold and two-signal conjunction;
selection on tuning with false-sufficient ≤ 0.05, then minimum fallback. Truth: the served top-5 covers
every hop; out-of-corpus questions are insufficient. 5,921 policies considered, 493 met the tuning
bound; the selected one has the lowest tuning fallback rate among them.

| held-out (n = 34; 22 truly insufficient) | false-sufficient | false-insufficient | fallback (egress) | coverage gained* |
|---|---|---|---|---|
| local only | 22/22 (1.00) | 0 | 0% | 0 |
| always fallback | 0 | 12/12 (1.00) | 100% | 14/22 (0.64) |
| calibrated `s_rel ≥ 1.9076` | 1/22 (0.045, CI 0.008–0.22) | 12/12 (1.00) | 97% | 14/22 (0.64) |

\* truly insufficient questions for which the live web sink returned ≥ 1 blind-judged relevant result
(snapshot 2026-09-26T21:09Z; 25/41 over both splits, including 10/16 out-of-corpus). The web fallback
adds p50 1.75 s / p95 3.48 s; PubMed is authorised but inert in this deployment (A2), so its invocation
returns nothing. Every call went through the existing authorised sinks (`web_search`, `scholarly_api`)
inside a protected request; no sink, destination or authorisation path was added and identifier refusal
is untouched.

**Calibration and trade-off.** The signals carry information (`reports/w7s1/sufficiency/signal_auc.json`,
all questions: s_cov 0.78, s_top1 0.76, s_rel 0.70; s_corr inverted) but not enough: with 19 insufficient tuning cases one false-sufficient is already 5.3%,
so the bound forces a threshold above every insufficient case, which also excludes nearly every
sufficient one. The result avoids false sufficiency almost as well as always-fallback and saves almost
no egress. **Failure behaviour:** no results, a list shorter than the calibrated five, a list merged from
several sub-queries, a serving configuration whose list size is not the calibrated 5
(`RERANKER_TOP_K`; the code default is 10, this deployment's `.env` sets 5), a retrieval package other
than the one it is bound to (digest `b00a8ef7…`), or no promoted policy → insufficient → fallback
(tested). The S1 candidate set the selected policy as the rule required; the owner declined it (S1-E1),
so the accepted result serves `PROMOTED_POLICY = None` — every package list is insufficient and the
fallback runs — and keeps the policy as `W7S1_CALIBRATED_POLICY` for P2-14. The binding and refusal
rules above stay in the hook for any future promoted policy.

## Reranker (S1R)

MedCPT cross-encoder (the strongest earlier biomedical candidate) scoring **every** section-aware passage
of the control's top-20 documents, document = max passage (MaxP), versus the control's order. BGE not
re-run (W6: 51.5 s/query at 512 tokens; its numbers are history).

| held-out (n = 26) | control | MedCPT MaxP | Δ [95% CI] |
|---|---|---|---|
| nDCG@10 | 0.503 | 0.721 | **+0.218 [0.101, 0.345]** |
| MRR@10 | 0.566 | 0.800 | +0.233 [0.091, 0.385] |
| hop-recall@5 | 0.577 | 0.789 | +0.212 [0.058, 0.365] |
| hop-recall@10 | 0.692 | 0.846 | +0.154 [0.058, 0.269] |
| multi-hop success@10 | 0.500 | 0.769 | +0.269 [0.115, 0.462] |

Tuning half: all deltas positive (nDCG@10 +0.113 [0.031, 0.205]). Answer-bearing passage located: the top
passage of a relevant document in the reranked top 10 is a gold or judge-marked supporting passage 54% of
the time (51/95). Cost, measured on the first 10 answerable questions: p50 205 s, max 311 s per query
(≈ 624 passages, 6 threads, serial, alone).

**Decision:** passage-aware reranking helps. This **supersedes the broad interpretation of W7 RULE-RERANK
("rerankers are worse")**: that negative result was specific to title-derived queries and whole-document
scoring truncated to the first 512 tokens; on natural questions with answer-bearing passages the
direction reverses. It is **not promoted**: MedCPT's licence is unverified (W6-C2-2) and its cost is
~270× the current request. Per rule RERANK and the owner, P2-14 evaluates a licensed passage-aware
reranker at acceptable cost; the no-reranker package stays.

## Decision matrix (summary)

| component | decision | re-test |
|---|---|---|
| A frozen control `mao-retrieval@1.0.0` | retained | P2-14 |
| B ontology normalisation | rejected (inconclusive) | P2-14 |
| C NER/entity linking | held, not promoted (owner S1-E2); rule pass on held-out, not reproduced on tuning | P2-14 after an extraction rebuild |
| D 1-hop | rejected (edge precision; ≡ C) | same |
| E 2-hop | rejected (edge precision) | same |
| graph build | off the request path; provenance and determinism accepted, extraction fails | same |
| sufficiency `s_rel ≥ 1.9076` | not promoted (owner S1-E1); `PROMOTED_POLICY = None` | P2-14 (larger independent set) |
| local-only / always-fallback | rejected / served fail-safe while uncalibrated | P2-14 |
| MedCPT MaxP reranker | helps; not promoted (licence, cost); supersedes "rerankers are worse" | P2-14 (licensed, acceptable cost) |
| bge-reranker-v2-m3 | not re-run | P2-14 |

## Limitations

AI authors, verifiers, annotators and judges, not clinicians. Held-out n = 26 answerable: only large
effects are separable, and per-category results are descriptive. Question entities were chosen by
authors from gold passages, which favours entity matching and query–passage similarity. Web coverage
rests on a live snapshot that cannot be reproduced later. Judge agreement is high but measured at low
prevalence. Answer-level quality is out of scope (Wave 8).

## Verification

Local control records in `docs/ai-control/reports/W7_S1/` (not committed). At the owner-directed change
`3cc61e3`: targeted sufficiency/GraphRAG/trust suites 14,606 passed; L2 56,354 passed, 0 failed; L4 vs
the W7 reference COMPATIBLE (57,161 passed, 0 removed, 0 regressed, skipped/xfailed identical, 52 new
all passing); mypy 0 new. The accepted head differs from `3cc61e3` only in docstrings (AST-identical
code) and this record. Independent reviews: S1 gate review 0 BLOCKING / 12 NON-BLOCKING (substantive
ones fixed in `e150f2e`); delta review of the owner change 0 BLOCKING / 2 NON-BLOCKING (both fixed).
