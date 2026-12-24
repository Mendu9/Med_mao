# Phase 2 Review — Evidence Retrieval and Evaluation Foundation

**Final status: PENDING.** This document is the Phase-2 Output named by `02_IMPLEMENTATION_PLAN.md` (Phase 2,
"Output"). It records the evidence for the Exit Gate and the Validation list. It does not decide acceptance. The decision
belongs to the FA-6 delta assessment and the standalone acceptance record under `MAO-P2-FA@1.0.0`. This status is
superseded only by an append-only addendum after that decision; this line is not edited.

**`P2-PREREQ-W8-REPRO` (original, `MAO-P2-GD-S1@1.0.0`): NOT MET.** That statement is final. It is not claimed met
in letter, in substance or retrospectively, and no later record may restate it. Phase 2 can be accepted only under
`MAO-P2-FA@1.0.0`, which is a **declared successor acceptance route** (a declared rule change), and only once every
criterion below is met and independently verified.

| item | value |
|---|---|
| branch | `p2/final-gate` (not merged, not pushed) |
| candidate | the commit that adds this file (pinned by SHA in the U-2 reviews and the FA-6 delta). The full guarded L4 runs at that commit. Later commits add or change files under `reports/` only, which `git diff --stat <candidate> <later> -- . ':!reports'` (empty) shows |
| governing authority | `MAO-P2-FA@1.0.0`, sha256 `ffc3995d2ad02c8772373b33225c922de74105143258a807b9aed3b1e8237995` (local-only control file; `reports/groupd/phase2/MAO_P2_FA_AUTHORIZATION.md`, EFFECTIVE) |
| owner ruling for this pass | "Phase-2 Owner Ruling: Final Exit Gate Completion" (U-1..U-4; no automatic deferral, no push, no Phase-2 pass yet) |
| standing decision | `reports/groupd/phase2/PHASE2_FINAL_ACCEPTANCE_DECISION.md`: **NOT PASSED** (FA-6 on `7f66162`). It is preserved unchanged. |
| local-only control records | cited as `<control> path` with a sha256. They are excluded from Git by `.git/info/exclude` |

## 1. Exit Gate (plan, Phase 2, items 1–10)

Status classes follow FA-6: **MET** (verified completion), **MET-ADL** (met with an accepted, disclosed limitation),
**UNMET**, **OPEN-OWNER** (an owner decision is requested and recorded, and the item stays unmet until the owner rules).

| # | Exit Gate item | status | authority | evidence |
|---|---|---|---|---|
| 1 | bootstrap resolved without losing the immutable Phase-1 audit trail | MET | plan P2-0; FA §1.6 | `<control> docs/ai-control/reports/P2_0_CORPUS_AUDIT.md` (sha256 `f20d5684…aad6`, Parts I–V): corpus regenerated from auditable sources, external pinned HF Dataset artifact, A5/A6 done. Audit refs: `refs/audit/phase-1-original` = `a153f0c`, tag `phase-1-pass` → `a153f0c`, `refs/audit/phase-2-original` = `575c631`. The oversized `mao/data/bm25_corpus.json` is not reachable from `publish/phase-2` (section 9). |
| 2 | every carried-forward Phase-1 item fixed or explicitly re-deferred with evidence | **OPEN-OWNER** | plan P2-1; owner ruling U-3 | P2-1 classified every item (`<control> P2_1_CARRY_FORWARD_RECONCILIATION.md`, sha256 `87788e4e…78f2`). U-3 B and C are **fixed** (section 7). U-3 A (AR18-2 + ADV20-5) is **stopped**: fixing it requires editing the registered corpus `phase1-privacy-corpus@1.0.0`, which the ruling forbids. Decision request: `reports/groupd/phase2/U3A_OWNER_DECISION_REQUEST.md` (Option 1: fix with a versioned corpus revision; Option 2: explicit re-deferral). No re-deferral is assumed. Every other P2-1 deferral has a post-Phase-2 destination (section 11). |
| 3 | existing retrieval stack audited component by component | MET | plan P2-2 | `<control> docs/ai-control/reports/P2_2_RETRIEVAL_STACK_AUDIT.md` (sha256 `5f349d2f…329c`): executable audit of 146 modules, KEEP/CHALLENGE/RETIRE/DEFER per component |
| 4 | corpus and chunking versioned and benchmarked | MET | P2-3/P2-4 | Corpus V1 (584 documents, pinned artifact); W4 chunkers (`reports/w4/chunking`); W7 whole-document decision (`reports/w7/promotion/retrieval_decision_matrix.json`); W9 R_CHUNK decisions (`reports/w9/DECISIONS.md`); C6 manifests combined checksum unchanged (Join `gd_contracts_no_drift`) |
| 5 | dense, sparse/BM25, hybrid/fusion, reranking, ontology/linking, GraphRAG measured or ruled out | MET | P2-5..P2-11 | W5 dense (`reports/w5/dense`); W4 sparse, graph and ontology; W6 fusion and rerank (`reports/w6/DECISIONS.md`); W7 + S1 (GraphRAG, linking arm C, passage reranker, sufficiency); W9 re-tests R_SUFF, R_ARMC, R_GRAPH d/e, R_RERANK, R_CHUNK passage: REJECT; hard negatives RETAIN_INCUMBENT; domain scoping NOT_MEASURABLE; BM25 fused REJECT at the Join (`reports/groupd/bm25_fused/`) |
| 6 | Qdrant/vector topology reproducible; redundant backends retired or justified | MET-ADL | P2-6 | W5 CollectionContract and `reports/w5/vector/TOPOLOGY_DECISION.md`; W7 verified hybrid replay served through alias `mao_retrieval` (`reports/w7/promotion/hybrid_replay.json`, `alias.json`, `server_equivalence.json`); legacy collections LEGACY_INCUMBENT/READ_ONLY. Limitation: the Chroma offline fallback is justified as a declared role (W5 D10), but its retirement decision is carried to Phase-3 entry (W5-D10, section 11) |
| 7 | Evaluation Lab v1 and Run Explorer PASS | MET | P2-14, P2-15 | W9: `reports/w9/acceptance_manifest.json` (sha256 `b4be6848…a945`), 16 arenas, independent review `reports/w9/independent_review.md` (0 BLOCKING / 6 NON-BLOCKING). W10: `<control> docs/ai-control/reports/W10/W10_ACCEPTANCE_MANIFEST.json` (sha256 `3fe096d4…429f`), all criteria MET, with one MET_EXCEPT_ESCALATED_PART (E-W10-1/2 → GD-R7); `reports/w10/DECISIONS.md`. Join `gd_evallab_links_runs` MET_WITH_GD-R2_RECORDS. Lab link to the W8 HOLD (section 5.3) |
| 8 | one promoted static intelligence stack with compatible manifests, Pareto evidence, fallback/rollback path, resource profile | **MET-ADL** | FA §1.6 (item 8 assessed under the HOLD dispositions) | Section 4 is the consolidated stack record. Retrieval: `mao-retrieval@1.0.0` promoted. Model layer: legacy, unpromoted bindings, with **ROUTE = HOLD** and **EVIDENCE = HOLD (unbound)**, REWRITE retention marginal, EXTRACT and VERIFY RULE choices unbound |
| 9 | retained Phase-1 trust/safety regression gates PASS | MET | Phase-1 gates; FA §1.3 | Full guarded L4 at the candidate, record `reports/groupd/L4_compare_<candidate>.json` (added by the records-only commit after the candidate), compared with `reports/groupd/L4_compare_ef5cf74.json` (58,117 passed). The first full L4 of the U-3 code (`213f668`) found 3 regressions, all caused by Phase-2 changes: two declared-change guards not yet told of the U-3 changes, and the Lab index boundary (§5.3). They are fixed in `3a3e8de`. Registered corpora `tests/trust`, `tests/safety`, `tests/guardrails` and `tests/core/pdf_layout_generator.py` are byte-identical to `e653825` (section 10). W9 regression arena RETAIN (`reports/w9/lab/regression/`) |
| 10 | independent architecture and adversarial/evaluation reviews PASS or PASS WITH DEFERRED NON-BLOCKERS | **PENDING (U-2)** | owner ruling U-2 | Both reviews are commissioned on the pinned candidate after this document is committed. Verdicts are recorded in `reports/groupd/reviews/P2_FINAL_ARCH_REVIEW_<sha>.md` and `P2_FINAL_ADVERSARIAL_REVIEW_<sha>.md` (section 13) |

## 2. Validation list

| Validation bullet | status | evidence |
|---|---|---|
| P2-0 bootstrap validated and GitHub-publishable lineage ready or published with approval | bootstrap MET; lineage **PENDING independent readiness review (U-4)** | section 9; `reports/groupd/phase2/u4/publication_readiness.md` |
| all Phase-1 deferred items reconciled | **OPEN-OWNER** (U-3 A) | Exit Gate item 2 |
| existing-stack audit complete | MET | item 3 |
| corpus/KB and chunking manifests reproducible | MET | item 4 |
| dense/sparse/hybrid/reranker/ontology/graph experiments reproducible | MET | wave records; GraphRAG byte-identical rebuild (S1-E2); W9 decisions recomputed by the W9 reviewer; Join `gd_end_to_end_trace` reproduced from a clean checkout |
| no hidden embedding/index mismatch | MET | W5 package identity (`dense.identity`, `dense.vectors_sha256`); W7 verified replay; Join identity table `reports/groupd/identity_table.json` (0 conflicts, 0 floating) |
| no corpus artifact or production index committed as ordinary Git source | MET for the candidate tree; **historical exposure disclosed** | The candidate tree tracks no corpus text and no BM25 blob. The 900 PMC full texts remain in already-public history and at public branch tips, and `bm25_corpus.json` is at the tip of `origin/main` (U-4, register X-1/X-2) |
| Evaluation Lab v1 and Run Explorer operational | MET | item 7 |
| promoted static retrieval/model baseline recorded | MET-ADL | item 8, section 4 |
| full regression including Phase-1 trust/safety obligations green | MET | item 9 |
| architecture review | PENDING (U-2) | item 10 |
| adversarial/evaluation review (benchmark integrity, retrieval correctness, provenance, promotion claims) | PENDING (U-2) | item 10 |
| Output `reports/PHASE_2_REVIEW.md` | this document; independent check pending | section 13 |

## 3. Waves and the Join

| wave | scope | outcome | record |
|---|---|---|---|
| W3.5–W6 | P2-0..P2-11 foundation: corpus V1, chunking, dense, sparse, fusion, rerank, topology | PASS WITH DEFERRED NON-BLOCKERS each | `<control> PROJECT_STATE_P2_WAVE_3_FINAL.md` (sha256 `37ce73fe…dee0`); `reports/w4`–`reports/w6` |
| W7 + S1 (D1, P2-12) | retrieval promotion `mao-retrieval@1.0.0`; S1 fail-safe literature fallback | PASS WITH DEFERRED NON-BLOCKERS; merged at `e653825` | `reports/w7/promotion/*`, `reports/w7/eval/pareto.json`, `reports/w7s1/` |
| W8 (D2, P2-13) | static SLM/LLM/router benchmark | decisions recorded in `reports/w8/static_baseline.json` (selection rule declared at `292b0da`); reproduction prerequisite NOT MET (section 5) | `reports/w8/**` (unchanged since `28ee70f`) |
| W9 (D3, P2-14) | Evaluation Lab v1, pessimism workstream, W7 residual re-tests | PASS (0 BLOCKING / 6 NON-BLOCKING) | `reports/w9/acceptance_manifest.json`, `reports/w9/DECISIONS.md` |
| W10 (D4, P2-15) | Run Explorer and observability | all criteria MET, one escalated part (GD-R7) | `reports/w10/DECISIONS.md`; `<control> W10_ACCEPTANCE_MANIFEST.json` |
| Group-D Join (`MAO-P2-GD-S1@1.0.0`) | W8+W9+W10 integration | every Join criterion MET as recorded, except `p2_prereq_w8_fresh_reexecution` (NOT MET, not claimed) | `reports/groupd/GROUPD_JOIN_ACCEPTANCE_MANIFEST.json` (sha256 `622fa3c6…1f7e`, frozen at `92ee54d`); `GROUPD_JOIN_REPORT.md`; L3 `reports/groupd/reviews/L3_delta_bd4de2b.md` (0 BLOCKING) |

Join criteria as recorded: L0_mypy_zero_new MET (60 = baseline, GD-R3); gd_L2 MET; gd_L4 MET (57,893 passed, 0 failed,
0 regressed, 1 declared removal); gd_contracts_no_drift MET; gd_end_to_end_trace MET; gd_evallab_links_runs
MET_WITH_GD-R2_RECORDS; gd_identities_agree MET (GD-R4 accepted limitation); gd_request_path_clean MET; gd_review MET;
gd_s1_w8_reproducible_at_join MET; gd_w8_inspectable MET_UNDER_E-GD-1; gd_w8_registered_reproducible SUPERSEDED (not
claimed); **p2_prereq_w8_fresh_reexecution NOT MET, NOT CLAIMED**.

## 4. The promoted static intelligence stack (Exit Gate item 8, consolidated)

**Retrieval (promoted).** `mao-retrieval@1.0.0`, promoted in W7 and unchanged through W9 and the Join (no 1.1.0):

* package manifest digest `b00a8ef7…`;
* Pareto evidence `reports/w7/eval/pareto.json` (sha256 `b68e8543…9832`), covering quality, latency, memory and component count;
* rollback drill `reports/w7/promotion/rollback_drill.json` (sha256 `9b8a256d…1541`);
* served through alias `mao_retrieval` with fail-closed alias checks;
* resource profile in the W7 decision matrix and Pareto record.

**Model and router layer (static, not promoted).** The W8 selection rule was declared before measurement. Outcomes, from
`reports/w8/static_baseline.json` (sha256 `dcf9c416…2587`) as qualified by FA-3:

| role | W8 decision | Phase-2 disposition |
|---|---|---|
| ROUTE | RETAIN_INCUMBENT (SLM_HOSTED_QWEN), historical | **HOLD** under the literal frozen rule (R-ROUTE; FA3 Q-12). The historical RETAINED is preserved as historical; the convention-A result is not a substitute. Never converted to RETAINED |
| EVIDENCE | HOLD; static choice SLM_HOSTED_QWEN by latency tie-break (JC-2) | **HOLD, unbound** |
| EXTRACT | RULE selected (EXP-1 PROMOTE) | RULE choice **not bound**; the "best" arm hinges on one invalid fresh LLM item (FA-2) |
| VERIFY | RULE selected | RULE choice **not bound** |
| REWRITE | RETAIN_INCUMBENT (RULE) | retained, **MARGINAL** (FA3 Q-11): the SLM_HOSTED_OSS20B vs RULE CI lower bound is exactly 0.000 in both draws; not cited as robust |

**Legacy production bindings (unchanged, not promoted, not newly validated).** These are the pre-existing incumbents,
recorded in `reports/groupd/phase2/W8_IMPACT_MATRIX.md` §1 and `FA4_PROMOTION_FENCE.json` `legacy_bindings_unchanged`.
Registry `_DEFAULT_BINDINGS` is identical to `e653825`.

* ROUTER_FAST and EXTRACTION_FAST: `qwen/qwen3.8-27b`.
* VISION: `qwen/qwen3.8-27b`.
* GENERAL / CLINICAL / RESEARCH_SYNTHESIS (including the memory handler, the `core/llm` default and multimodal synthesis): `openai/gpt-oss-120b`.
* SAFETY_JUDGE: `openai/gpt-oss-safeguard-20b`.

`openai/gpt-oss-20b` is benchmark-only and not bound.

**Fallback and rollback.** Retrieval has the alias rollback drill and the S1 fail-safe literature fallback. The model layer
keeps the legacy bindings, so no transition happened that would need a rollback.

## 5. W8 reproduction: the failed prerequisite

### 5.1 Campaign and verdict

The campaign was authorized at runner `48f8d0db8f3852480aa88147d102cb3fa522db4f` under protocol v1.2.8 (blob
`d77697ec…ce45`) and contract `MAO-P2-W8R@1.0.1` (sha256 `294d8e8c…4981`). It closed at ledger head 1870 (sha256
`6117853e…7037`) with 107 anchors (`reports/groupd/w8_reproduction/ledger_anchors.jsonl`).

The independent assessment `reports/groupd/reviews/P2_W8_IA_1_independent_assessment.md` (sha256 `c0815a7c…54a3`)
confirms all 35 final classifications. Totals: **23 REPRODUCED** (3 of them within margin), **7 NOT_REPRODUCED**,
**3 NOT_MEASURABLE**, **2 VERIFIED** (Join 244/244, not re-executed). Prerequisite: **NOT MET**. Records:

* `ASSESSMENT_v1_at_entry_1870.json` (literal v1: NOT_MEASURABLE 32, NOT_REPRODUCED 1, VERIFIED 2);
* `REASSESSMENT_v2_E2_at_entry_1870.json` (v2: REPRODUCED 23, NOT_REPRODUCED 7, NOT_MEASURABLE 3, VERIFIED 2);
* `W8_DISCREPANCY_REPORT.md`.

All of them are unchanged.

### 5.2 All 35 classifications (from P2-W8-IA-1 §4)

| cell | v1 (1870) | v2 (1870) | confirmed |
|---|---|---|---|
| ROUTE:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| ROUTE:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| ROUTE:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| ROUTE:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| ROUTE:SLM_HOSTED_OSS20B:held_out | NM | NM | **NOT_MEASURABLE** |
| ROUTE:LLM:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** |
| REWRITE:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| REWRITE:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| REWRITE:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| REWRITE:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| REWRITE:SLM_HOSTED_QWEN:held_out | NM (check i) | REPRODUCED | **REPRODUCED** (within margin) |
| REWRITE:SLM_HOSTED_OSS20B:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** |
| REWRITE:LLM:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** |
| EXTRACT:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| EXTRACT:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| EXTRACT:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| EXTRACT:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| EXTRACT:SLM_HOSTED_QWEN:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** |
| EXTRACT:SLM_HOSTED_OSS20B:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** |
| EXTRACT:LLM:held_out | NOT_REPRODUCED | NOT_REPRODUCED | **NOT_REPRODUCED** |
| EVIDENCE:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| EVIDENCE:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| EVIDENCE:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| EVIDENCE:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| EVIDENCE:SLM_HOSTED_OSS20B:held_out | NM (not run) | NM (not run) | **NOT_MEASURABLE** |
| EVIDENCE:LLM:held_out | NM (not run) | NM (not run) | **NOT_MEASURABLE** |
| VERIFY:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| VERIFY:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| VERIFY:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** |
| VERIFY:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** |
| VERIFY:SLM_HOSTED_QWEN:held_out | NM (check i) | REPRODUCED | **REPRODUCED** (within margin) |
| VERIFY:SLM_HOSTED_OSS20B:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** |
| VERIFY:LLM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** (within margin) |
| ROUTE:SLM_HOSTED_QWEN:held_out | VERIFIED | VERIFIED | **VERIFIED** (Join 244/244, not re-executed) |
| EVIDENCE:SLM_HOSTED_QWEN:held_out | VERIFIED | VERIFIED | **VERIFIED** (Join 244/244, not re-executed) |

### 5.3 Evaluation Lab link (prepared; import pending an owner decision)

The Lab imports the historical W8 decisions verbatim. ROUTE still reads `RETAIN_INCUMBENT` in
`reports/w9/lab/imported/groupd/groupd_feed.experiments.json`, and that record is unchanged.

The ruling authorized two append-only qualification records, and both are prepared:

* `phase2/P2-FA.W8-ROUTE-HOLD` qualifies `exp:static_router/w8-route@1`. Historical `RETAIN_INCUMBENT (SLM_HOSTED_QWEN)`, current disposition `HOLD`, binding effect none.
* `phase2/P2-FA.W8-REWRITE-MARGINAL` qualifies `exp:static_router/w8-rewrite@1`. It records the retention as marginal.

Each is pointer-bound to its FA-3 entry (Q-12, Q-11) in `FA3_QUALIFICATIONS.json` at blob sha256 `27b51ef1…2274`, and
the Lab verifier re-derives that text.

The records are **not imported**. Importing them requires regenerating the shared derived index `reports/w9/lab/arenas.json`, which is accepted evidence frozen at `92ee54d`. The W8 protocol's read-only boundary says such an import "is not done and is escalated".

* Commit `213f668` imported them and regenerated the index.
* The first full L4 on that commit failed the boundary check `test_boundary_is_clean_in_this_repository`.
* Commit `3a3e8de` reverted the index and moved the records to `reports/groupd/phase2/lab_link_pending/`.

The owner decision requested there is one of:

1. authorize the additive regeneration (2 ids, 1 heading rule, no existing entry changed);
2. accept the link outside the Lab store.

Until then, FA-6 finding F6-6 stays **open**.

## 6. The successor route (declared rule change) and FA-1..FA-5

`MAO-P2-FA@1.0.0` §0 is **a declared rule change**: "a new, prospective basis on which Phase 2 could be accepted despite
that failure — by fencing, qualifying and disclosing the non-reproducible evidence rather than relying on it". It amends
none of the following: protocol v1.2.8, W8R@1.0.1, GD-S1@1.0.0, any W8 rule or decision, any historical record, any
privacy, safety or egress control, and any production behaviour. Owner rulings bound into it:

* **R-ROUTE**: ROUTE = HOLD.
* **R-NOCLAIM**: no synthesis or safety-judge stability or quality claims.
* **R-NOWORK**: no further W8 inference, provider study, substitution, retuning, push, merge, deployment, Phase 3 or
  evidence modification.

| criterion | status | evidence |
|---|---|---|
| FA-1 negative finding recorded | MET | P2-W8-IA-1; `W8_DISCREPANCY_REPORT.md` |
| FA-2 disclosed post-hoc sensitivity analysis, not proof of robustness | MET | Convention A: `reports/groupd/phase2/w8_decision_robustness.json`. Convention B and the re-composed escalation arms: `reports/groupd/reviews/P2_FA_REV_1.md` §2. ROUTE → HOLD under B; REWRITE marginal; EXTRACT depends on one item; escalation shifts EXTRACT ESCALATE_LOCAL 0.318 → 0.373 and REWRITE ESCALATE_LOCAL 0.712 → 0.692. No W8 decision is cited as robust |
| FA-3 qualified claims (append-only) | MET | `reports/groupd/phase2/FA3_QUALIFICATIONS.json`, 20 entries, commit `fe77700`, sha256 `27b51ef1…2274`: not_reproduced Q-03..08 and Q-10; NOT_MEASURABLE Q-01, Q-02, Q-09; REWRITE marginal Q-11; ROUTE HOLD Q-12; escalation compositions Q-13..17; EXTRACT "metric-stable, not output-stable" Q-18; no-claims Q-19, Q-20 |
| FA-4 fail-closed fence | MET (gap disclosed) | `FA4_PROMOTION_FENCE.json` (sha256 `a7caf1ce…404b`) fences gpt-oss-120b and gpt-oss-20b in every W8 role, ESCALATE_* in all roles, and qwen for EXTRACT. Enforced by `tests/w8_reassess/test_fa4_fence.py`. Environment-variable overrides and wording are not covered (P2-FA-REV-2 V-10; residual FA-4-V10) |
| FA-5 operational disclosure | MET (stated here) | see below |
| FA-6 independent final acceptance assessment | first pass NOT PASSED (`P2_FA_6_final_acceptance_assessment.md`); delta pass pending | section 13 |

**FA-5 disclosure (R-NOCLAIM).**

* The production synthesis model `openai/gpt-oss-120b` produced different outputs for identical inputs on long-output tasks (EXTRACT agreement 0.323, REWRITE 0.077). Its call sites are GENERAL, CLINICAL and RESEARCH_SYNTHESIS, plus the memory handler, the `core/llm` default and multimodal synthesis.
* The production safety-judge model `openai/gpt-oss-safeguard-20b` (same family) has unmeasured run-to-run stability.
* W8 measured neither synthesis nor safety judging.
* **Phase 2 makes no claim** that:
  * `gpt-oss-120b` synthesis is output-stable;
  * clinical synthesis quality was validated by W8;
  * `gpt-oss-safeguard-20b` judge reliability or stability is established;
  * W8 demonstrates end-to-end clinical safety.
* All privacy, safety, verification and applicability requirements remain binding.
* Nothing is authorized here: no clinical deployment, readiness designation, expanded autonomy, new role binding or relaxed oversight.

## 7. U-3: carried-forward Phase-1 items

| item | disposition | code identity | contract | tests (offline, guarded) |
|---|---|---|---|---|
| **C** P2-1 F7 `EGRESS_POLICY_VERSION` registry | **FIXED** | `70f5d8b` | `mao/trust/egress/policy.py` `table_for(version)` dereferences every recorded version (2026.09-1..4, reconstructed from `ea8609c`, `a0bdb30`, `f60a887`, `190ff20`). Absent, malformed and unknown versions fail closed (`ValueError` / `KeyError`). An import-time check refuses a live table that differs from its recorded version, and a version bump that was never recorded. Default-deny is unchanged | `tests/egress_registry/test_egress_policy_versions.py` (live table, documented deltas, unknown, malformed, tamper, version bump, NEVER_EXTERNAL, default-deny, gateway citation) |
| **B** AR20-2 / ADV20-4 / AR20-3 `FieldSource` and helpers | **FIXED** | `a653828` | Usage was determined, including indirect callers. `FieldSource` and `EffectiveField.source` are kept, because the protected test `test_a_naive_merge_is_not_what_closes_this` constructs `EffectiveField(..., source=...)`. The measure side (`of_case`) no longer infers provenance: it reports `UNDETERMINED` or `ABSENT`. The build side (`resolve`) keeps real provenance. `source_for()` and `displaced()` had no reader and were retired | `tests/trust_handoff_contract/test_effective_projection_contract.py` (helpers retired; measure side never guesses; build side never UNDETERMINED; build and measure agree on values and displacement; a displacing override is recorded and its span unresolved; `represents` fails closed) |
| **A** AR18-2 + ADV20-5 structured-field schema | **STOPPED → OWNER DECISION** | none (no code written) | Design ready: a `mao/trust/handoff/schema.py` contract; vitals and labs honoured; unknown keys refused; values de-identified; malformed values reported. Blocked because the strict-xfail pins in `tests/trust/test_resupply_advice_is_honoured.py` belong to the registered `phase1-privacy-corpus@1.0.0` | `reports/groupd/phase2/U3A_OWNER_DECISION_REQUEST.md` (sha256 `ec27a837…a4aa`): Option 1, fix plus corpus revision `@1.1.0`; Option 2, explicit re-deferral (risk MEDIUM leak / LOW inert; milestone Phase-3 entry) |

Independent verification of U-3: pending, in the U-2 reviews (section 13).

## 8. Retrieval evidence (summary)

* W7 promoted the verified hybrid replay as `mao-retrieval@1.0.0` (`reports/w7/promotion/*`). It is served through an alias and reproduced on the request path (`request_path_reproduction.json`).
* W9 re-tested every W7 retrieval residual. All re-tests rejected or retained the incumbent (Exit Gate item 5), so the package is unchanged.
* The hosted W8 failure does not touch retrieval decisions. Judgments came from recorded shard judges, and retrieval and package decisions involve no hosted generation (`W8_IMPACT_MATRIX.md` D-11).

## 9. U-4: public corpus and publication

* **Licence inventory.** `reports/groupd/phase2/u4/PMC_LICENCE_INVENTORY.json` (sha256 `13cf1eaf…b93f`) covers all 900 articles, using official NCBI efetch JATS permissions:
  * PERMITTED_WITH_ATTRIBUTION 469;
  * RESTRICTED_NC 108;
  * RESTRICTED_NC_SHAREALIKE 8;
  * RESTRICTED_NC_NO_DERIVATIVES 120;
  * RESTRICTED_NO_DERIVATIVES 1;
  * **UNKNOWN 194** (kept UNKNOWN);
  * one retracted article, PMC11407880 (CC BY).

  Third-party content inside articles is not assessed and is recorded as UNKNOWN.
* **Exposure register.** `reports/groupd/phase2/u4/PUBLIC_EXPOSURE_REMEDIATION_REGISTER.md` has four entries, all **OPEN**:
  * X-1: PMC full text public at five refs, including the HF Space remote;
  * X-2: `bm25_corpus.json` at `origin/main`;
  * X-3: the owner's e-mail in historical blobs;
  * X-4: external copies.

  No destructive action is proposed for execution.
* **Publication lineage.** The readiness record is `reports/groupd/phase2/u4/publication_readiness.md`, and the verdict comes from its independent review. The push stays stopped.

## 10. Regression and protected corpora

* Full guarded L4 at the candidate, record `reports/groupd/L4_compare_<candidate>.json` (added by the records-only commit after the candidate), compared with `reports/groupd/L4_compare_ef5cf74.json` (58,117 passed). The first full L4 of the U-3 code (`213f668`) found 3 regressions, all caused by Phase-2 changes: two declared-change guards not yet told of the U-3 changes, and the Lab index boundary (§5.3). They are fixed in `3a3e8de`.
* The protected corpora `tests/trust/*.py`, `tests/safety/*.py`, `tests/guardrails/*.py` and `tests/core/pdf_layout_generator.py` are byte-identical to `e653825`: `git diff --stat e653825 <candidate>` over them is empty.
* Phase-2 tests live outside them: `tests/egress_registry`, `tests/trust_handoff_contract`.

## 11. Residuals

Every residual open at Phase-2 closure is listed in `reports/groupd/phase2/RESIDUAL_RECONCILIATION.json`. That record is
append-only, and the frozen Join register `RESIDUAL_REGISTER.json` is unchanged. Each entry has a closing status, a
risk, an owner and a destination outside Phase 2. Open items:

| id | risk | owner | destination |
|---|---|---|---|
| U3-A structured-field schema | MEDIUM leak / LOW inert | owner decision | Option 1 or 2; if re-deferred, Phase-3 entry |
| U4 X-1..X-4 public exposure | licensing | owner decision | remediation register |
| GD-R7 unguarded write paths (E-W10-1/2) | MEDIUM | control plane to assign | Phase-3 entry |
| W9 real-record evaluation set (ADV20-2, ADV20-3, AR20-1, …) | MEDIUM | control plane | Phase-3 entry |
| FA-5 synthesis / safety-judge stability | MEDIUM operational | control plane | Phase-3 entry, before any such claim |
| GD-R5 RAGAS removal | low | control plane | Phase-3 entry |
| W5-D10 Chroma fallback | low | retrieval lane | Phase-3 entry |
| W9-D-3 contract wording | low | control plane | Phase-3 entry |
| GD-R8, GD-R9, GD-R10, GD-R13 | low | observability/retrieval | Phase 3 |
| W7-R8 deployment provisioning | low | control plane | Phase-3 entry (before any deployment) |
| FA-4-V10 fence gap | low | model/router lane | Phase-3 entry, if binding work starts |
| PUB-1 B-3..B-8 | low | owner | at push approval |
| F6-6 Lab link to the W8 HOLD | low (the Lab surface shows the historical decision unqualified) | owner decision | `reports/groupd/phase2/lab_link_pending/README.md` |
| F6-7 control documents stale | low | owner | proposals prepared, not finalized |
| F6-9 "F34" | none | owner | identify the referent |

Closed in this pass:

* F6-8: the EXECUTION_NOTES digest; the later blob differs only by an appended paragraph, with 0 removed lines between `869787a` and `01cf8c1`;
* U3-B, U3-C.

F34 was traced, not defined. It appears only as a W8R non-goal and in owner instructions that list it with later work
("begin F34/Phase 3/4"). No Phase-2 criterion requires it.

## 12. Control documents (proposed, not finalized)

Proposed updates to `PROJECT_STATE.md` and `02_IMPLEMENTATION_PLAN.md` are prepared as local control drafts in
`<control> docs/ai-control/proposals/`. They are not applied. Finalization belongs to the owner or control plane.

## 13. Reviews and decision references

| step | record | status |
|---|---|---|
| FA-6 first pass | `reports/groupd/reviews/P2_FA_6_final_acceptance_assessment.md` (sha256 `638d87ab…c3d2`) | NOT PASSED (U-1..U-4) |
| standing decision | `reports/groupd/phase2/PHASE2_FINAL_ACCEPTANCE_DECISION.md` (sha256 `a054b1a5…b214`) | NOT PASSED, preserved |
| independent check of this document | recorded with the U-2 reviews | pending |
| U-2 architecture review | `reports/groupd/reviews/P2_FINAL_ARCH_REVIEW_<sha>.md` | pending |
| U-2 adversarial/evaluation review | `reports/groupd/reviews/P2_FINAL_ADVERSARIAL_REVIEW_<sha>.md` | pending |
| U-4 readiness review | `reports/groupd/reviews/P2_U4_READINESS_REVIEW_<sha>.md` | pending |
| FA-6 delta | `reports/groupd/reviews/P2_FA_6_DELTA_<sha>.md` | pending |

Earlier review chain: per-wave reviews (W3.5–W10 L3), Join L3 (`reports/groupd/reviews/L3_*`), Gate-1
(`P2_G1_L3_*`), protocol reviews (`W8_PROTOCOL_1.2.*`), P2-W8-E2-REV-1, P2-W8-IA-1, P2-FA-REV-1/2,
P2-G1-PUB-1.

**Final status: PENDING.**

---

## Addendum A1 (append-only): corrections from the U-2 and U-4 reviews of `1f371ba`, and the U-3 A leak fix

Nothing above this line is edited. This addendum corrects and updates it, and where the two differ, this addendum
governs.

**Reviews of `1f371ba`.**

* Architecture: `reports/groupd/reviews/P2_FINAL_ARCH_REVIEW_1f371ba.md`, **BLOCKED** on one records error, AR-P2-1.
* Adversarial/evaluation: `reports/groupd/reviews/P2_FINAL_ADVERSARIAL_REVIEW_1f371ba.md`, **PASS WITH DEFERRED NON-BLOCKERS**. Its check of this document: ACCURATE WITH CORRECTIONS NEEDED.
* U-4 readiness of `publish/phase-2` at `8329ef1`: `reports/groupd/reviews/P2_U4_READINESS_REVIEW_8329ef1.md`, **READY WITH OWNER DECISIONS**.

**New candidate.** The commit that adds this addendum. Code changed after `1f371ba` in:

* `9721cb6`: the U-3 A leak fix below;
* the following commit: declared, blob-pinned allowances for the fix in the two declared-change guards, and test-only checks.

The full L4, the publication rebuild and delta re-reviews follow on that candidate.

### A1.1 Corrections

* **AR-P2-1: Validation bullet "no corpus artifact or production index committed as ordinary Git source" (§2).** The sentence "The candidate tree tracks no corpus text" is **false and is withdrawn**. Restated status: **MET-ADL**.
  * The candidate tracks no corpus artifact, no BM25 or chunk blob, and no production index.
  * It **does** track verbatim PMC passages in 96 evaluation-record files under `reports/`, about 56.2 MB: relevance-judgment pools, evaluation-set quotes, gold passages, sampled graph sentences, and records copying them.
  * They are evaluation evidence, not a corpus artifact. They are withheld from `publish/phase-2` by its manifest (86 excerpt files plus 10 copies), and their rights status is part of U-4 (§9).
* **AR-P2-4: "rollback drill" (§4).** `reports/w7/promotion/rollback_drill.json` is a **fail-closed check**: moving the alias makes a fresh process refuse. Its own scope says it "is not a rollback to a previous package".
  * The full rollback path is to revert the promotion merge, so that `retrieve()` runs the incumbent against `mao_knowledge`. The legacy collection is kept READ_ONLY.
  * That path exists but **was not exercised as a drill**. Exercising it joins W7-R8 at Phase-3 entry.
* **ADV-P2-4: Pareto evidence (§4, §8).** It is qualified by the record's own `known_bias`: every query is the verbatim title of its judged document, so the set systematically favours lexical over dense retrieval.
* **ADV-P2-2: Exit Gate item 7 evidence.** The phrase "Lab link to the W8 HOLD" means **link prepared, not imported** (F6-6 OPEN, §5.3). The re-derivation of the parked records' text from `FA3_QUALIFICATIONS.json` is now pinned by `tests/phase2_review`.
* **ADV-P2-3: the three regressions at `213f668` (§1 item 9, §10).** The comparison is now recorded at `reports/groupd/L4_compare_213f668.json` (INCOMPATIBLE: three named failures, 0 removed).
* **ADV-P2-7: the §11 table.** It lists only PHASE_3_ENTRY and OWNER_DECISION items. CONDITIONAL and LATER_PHASE entries (GD-R6, W7-R3, W7-R4/W5-R5, W7-R7, P2-1-LATER) are in `RESIDUAL_RECONCILIATION.json`.
* **ADV-P2-1: FA-4-V10 is re-rated MEDIUM.** The per-role environment override (`MAO_MODEL_<ROLE>`) can bind a fenced model to any role, including SAFETY_JUDGE. The comment at `mao/providers/registry.py` "no env override can reach them" holds for the benchmark record object only. Destination unchanged: Phase-3 entry, where the override path refuses fenced ids.

### A1.2 U-3 A: the leak direction (AR18-2) is fixed; the inert direction (ADV20-5) stays with the owner

Both reviews showed that AR18-2 does not need the protected corpus (AR-P2-3). No protected test pins it. Under "no
automatic re-deferral" it is therefore fixed rather than offered as an option.

**Code (`9721cb6`).** `mao/trust/handoff/schema.py` and `mao/trust/handoff/compiler.py` (`compile_handoff` calls `schema.admit`). This is the explicit schema contract. Every caller key falls into exactly one class:

* **Identifier keys** (the boundary's own `_IDENTIFYING_FIELDS`): accepted and used for exact-match removal, but never forwarded. This keeps the identifier pathway the 422 advice names, per AR-P2-2.
* **Honoured keys** (`HONOURED_KEYS`, exactly the keys the compiler reads): de-identified by the same `protect_channel` boundary that protects the document, and every identifier found is recorded for the egress assertion. This answers AR18-2's open question: non-identifier structured values are now in scope for the backstop.
* **Every other key**: not forwarded, as before.

**Tests.** `tests/trust_structured_schema/test_structured_field_schema.py`, 22 tests:

* the recorded Phase-1 AR18-2 measurement no longer reaches the payload;
* identifiers are recorded for the egress assertion;
* exact-match removal across values;
* identifier and unknown keys are not forwarded;
* clean values are honoured verbatim;
* malformed input establishes nothing;
* ADV20-5 names are still not honoured (control).

Reverting the wiring fails the privacy tests. With the change, `tests/trust tests/api tests/agents tests/trust_handoff_contract tests/safety tests/guardrails` gives 15,106 passed, 1 skipped and 3 xfailed. The three are the unchanged strict pins.

**Limit (disclosed).** An unlabelled bare name inside a clinical value is not found by the scrubber (the known G-12 limit). The remedy is to supply the name under `patient_name`, which removes it by exact match.

**ADV20-5 (inert direction).** It is still **stopped** at the protected-corpus constraint. The owner decision request is amended accordingly (`U3A_OWNER_DECISION_REQUEST.md`, Addendum 1). **Exit Gate item 2 stays OPEN-OWNER**, now for ADV20-5 only.

### A1.3 Status after this addendum

* Item 2 is OPEN-OWNER (ADV20-5).
* Item 10 is PENDING the delta re-reviews.
* F6-6 is OPEN-OWNER.
* U-4: the lineage is ready with owner decisions OD-1 (approve the squashed reconstruction and, separately, a fast-forward-only push) and OD-2 (accept the contract fragments or order redaction), to be re-checked after the rebuild.
* The other findings are dispositioned in `RESIDUAL_RECONCILIATION_ADDENDUM_1.json`.

**`P2-PREREQ-W8-REPRO` remains NOT MET.**

**Final status (Addendum A1): PENDING.**

---

## Addendum A2 (append-only): the delta re-reviews of `67d495e` and the AR-P2-10 fix

Nothing above this line is edited.

**Delta re-reviews of `67d495e`.**

* Architecture: `reports/groupd/reviews/P2_FINAL_ARCH_REVIEW_DELTA_67d495e.md`, **PASS WITH DEFERRED NON-BLOCKERS**. AR-P2-1 resolved.
* Adversarial/evaluation: `reports/groupd/reviews/P2_FINAL_ADVERSARIAL_REVIEW_DELTA_67d495e.md`, **PASS WITH DEFERRED NON-BLOCKERS**. Its check of this document: ACCURATE WITH CORRECTIONS NEEDED, with one correction, made in A2.2.
* U-4 readiness of `publish/phase-2` at `cb0cef4`: `reports/groupd/reviews/P2_U4_READINESS_REVIEW_cb0cef4.md`, **READY WITH OWNER DECISIONS** (OD-1, OD-2).

### A2.1 AR-P2-10 fixed

The `9721cb6` annotation of `schema.admit` raised `mypy mao` from the Join baseline of 60 to 61 errors, breaking the zero-new invariant. Commit `df588e9` annotates the input as `Mapping[str, object] | None`.

* `mypy mao` is back to **60** (= baseline).
* The two U-3 modules are mypy-clean.
* There is no runtime change.
* The declared-change guard pins `schema.py` to `df588e9`.

**New candidate.** The commit that adds this addendum. It differs from `67d495e` only by:

* the annotation, in `mao/trust/handoff/schema.py`;
* the guard pin, in `tests/integration/test_groupd_provenance.py`;
* records under `reports/`.

### A2.2 Limits of the AR18-2 fix (correcting the "Limit (disclosed)" paragraph of A1.2)

The fix removes or records every identifier the boundary scrubber finds in an honoured value. It does **not** close the
following, which are pre-existing properties of the Phase-1 boundary now visible on this channel too:

* **G-12.** An unlabelled bare name in a value is not found.
* **ADV-P2-11.** The `patient_name` remedy removes the name by **exact match, including case and spacing**. `HAROLD NKEMDIRIM`, or a doubled space, is neither removed nor flagged by the egress assertion. The REPORT channel behaves the same.
* **ADV-P2-12.** The identifier-key vocabulary is the boundary's `_IDENTIFYING_FIELDS`. Common keys such as `full_name`, `first_name` and `last_name` are not in it. They are classed "not honoured" (not forwarded), but they are also not used for removal or recorded, so the name can reach the payload from a clinical value without a flag.
* **ADV-P2-13** (behaviour change, safe direction). Honoured clinical values are now scrubbed and can be over-redacted: a date becomes `[DOB]`, `Dr X's` becomes `[NAME]`, and a disease sharing a supplied surname is masked.
* **AR-P2-11** (availability). A date in an honoured value is recorded as DOB, a kind matched token by token, so an outgoing text containing that month or year can be refused (fail-closed). The document channel already behaves this way.

All five go to **PHASE_3_ENTRY**, before clinical-facing use of the structured pathway, with the G-12 and real-record
evaluation work (`RESIDUAL_RECONCILIATION_ADDENDUM_2.json`).

### A2.3 Status

* Exit Gate item 10: both U-2 reviews are PASS WITH DEFERRED NON-BLOCKERS on `67d495e`. The `df588e9` delta (annotation and pin only) is checked before the FA-6 delta.
* Item 2 is OPEN-OWNER (ADV20-5).
* F6-6 is OPEN-OWNER.
* U-4 is ready with owner decisions OD-1 and OD-2.

**`P2-PREREQ-W8-REPRO` remains NOT MET.**

**Final status (Addendum A2): PENDING.**

---

## Addendum A3 (append-only): FA-6 delta outcome

Nothing above this line is edited.

* **Final pinned candidate:** `dd0a38e95364179a3b326164a4bb94b021b42aab`.
* **U-2 reviews of that candidate:**
  * Architecture: `reports/groupd/reviews/P2_FINAL_ARCH_REVIEW_DELTA_dd0a38e.md`, **PASS WITH DEFERRED NON-BLOCKERS**.
  * Adversarial/evaluation: `reports/groupd/reviews/P2_FINAL_ADVERSARIAL_REVIEW_DELTA_dd0a38e.md`, **PASS WITH DEFERRED NON-BLOCKERS**. Its check of this document: **ACCURATE**.
* **U-4 readiness:** `publish/phase-2` = `dc93ba7`, `reports/groupd/reviews/P2_U4_READINESS_REVIEW_dc93ba7.md`, **READY WITH OWNER DECISIONS**.
* **L4:** `reports/groupd/L4_compare_dd0a38e.json`, 58,203 passed, 0 regressed, COMPATIBLE.

**FA-6 delta** (`reports/groupd/reviews/P2_FA_6_DELTA_dd0a38e.md`): **PHASE 2 = NOT PASSED.**

* U-1 and U-2 are MET.
* U-3 (Exit Gate item 2, ADV20-5 without an owner ruling) and U-4 (Validation P2-0, OD-1 squash approval and OD-2) are UNMET. Both now depend only on owner decisions.
* No item verified in the first FA-6 has regressed.
* The decision is recorded append-only in `reports/groupd/phase2/PHASE2_FINAL_ACCEPTANCE_DECISION_DELTA_1.md`. The first decision record is preserved.

**`P2-PREREQ-W8-REPRO` remains NOT MET.**

**Final status (Addendum A3): NOT PASSED. Pending the owner decisions on ADV20-5, OD-1 (squash approval) and OD-2.**

---

## Addendum A4 (append-only): final acceptance result

Nothing above this line is edited. The NOT PASSED outcomes recorded in A3 and in the earlier decision records stand as
historical records.

* **Owner ruling** "Final Phase-2 Exit Decisions" (`reports/groupd/phase2/OWNER_RULING_FINAL_PHASE2_EXIT_DECISIONS.md`):
  * ADV20-5 is explicitly re-deferred to PHASE_3_ENTRY (`DISPOSITION_ADV20_5_REDEFERRAL.md`). It is not fixed.
  * The exact squashed publication lineage `dc93ba7` is approved as the P2-0 publishable lineage, and the reviewed contract overlap is accepted (`u4/DISPOSITION_PUBLICATION_dc93ba7.md`). **No push is authorized.**
  * The public-exposure remediation stays open: X-1..X-4, plus X-5 (`u4/X5_ADDENDUM.md`).
* **Independent final re-check:** `reports/groupd/reviews/P2_FA_6_FINAL_RECHECK_dd0a38e.md`. All 8 checks PASS against the pinned candidate `dd0a38e`.
* **Acceptance record:** `reports/groupd/phase2/PHASE2_FINAL_ACCEPTANCE_RECORD.md`.

**PHASE 2: ACCEPTED UNDER MAO-P2-FA@1.0.0, A DECLARED SUCCESSOR ACCEPTANCE ROUTE.**

**ORIGINAL P2-PREREQ-W8-REPRO: NOT MET.**

**ROUTE: HOLD.**

**PHASE-2 ACCEPTANCE DOES NOT AUTHORIZE CLINICAL DEPLOYMENT OR CLAIM VALIDATED SYNTHESIS/SAFETY-JUDGE RELIABILITY.**

Every open item is listed, with owner and destination, in `RESIDUAL_RECONCILIATION.json` and addenda 1–5.

**Final status (Addendum A4): ACCEPTED under MAO-P2-FA@1.0.0 (declared successor acceptance route); original W8 prerequisite NOT MET.**
