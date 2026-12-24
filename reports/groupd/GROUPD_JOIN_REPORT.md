# Group-D Join — report

Governing: **MAO-P2-GD-S1@1.0.0** (sha256 `4b1ede3b…db77`, `SUCCESSOR_CONTRACT_MAO-P2-GD-S1.md`) over
**MAO-P2-GD@1.0.0** (sha256 `17ef8079…a7a5`, unchanged). Baseline `e653825`. Join branch `p2/groupd-join`. Verdict and
gate status: `GROUPD_JOIN_ACCEPTANCE_MANIFEST.json` (computed from the records). Residuals: `RESIDUAL_REGISTER.json`.
Nothing merged into `phase/2-integration`, nothing pushed, frozen wave branches untouched, Phase-2 final gate not run.

## J1 — merges and provenance

Merges `95684bc` (W10 `49972ec`), `cd29863` (W9 `6fcca8d`), `beb0884` (W8 `1fcae88`): `--no-ff`, no conflicts,
disjoint file sets (`merge_provenance.json`). Every production-surface change since the baseline has an authority
(`authorized_changes.json`: 80 paths, 0 unaccounted); trust, safety, guardrails, agents, gateway, retrieval package and
pipeline, manifests and `requirements.txt` are byte-identical to the baseline; registry default bindings identical.
W8 JC-3 attested (`jc3_delta_attestation.json`).

## W8 (D2)

JC-1: REWRITE HOLD → **RETAINED** (identity rewrite = production). JC-2: EVIDENCE static choice **SLM_HOSTED_QWEN**
(paired composition, 0/132 escalated, 0.001 ms; practically equivalent). The two latency runs are qualified evidence
(dirty tree, code identity established — GD-R14) and the 4–5 s hosted p50 includes 429 backoff (GD-R11).
P2-14 review: EXTRACT/VERIFY RULE **not promoted**; **no production binding change**. All five W8 experiments are in
the Lab (pinned import; PROMOTE proposals imported as HOLD with the verbatim decision).

**Reproduction (successor A, Join exit):** 36 deterministic results exact (identities included); 35/35 model-arm
results recompute exactly from frozen raw outputs (identities and raw-output fingerprints unchanged, after GD-R3 too);
2 fresh hosted results exact (244/244); escalations, downstream, selection exact. Coverage: **2 VERIFIED, 33
FRESH_REEXECUTION_PENDING** (`w8_recompute.json`) — pending is not a pass.

## W9 (D3)

BM25 biomedical-stop (k1 2.0, b 0.75) inside the fused hybrid: **REJECT** (held-out nDCG@10 +0.009 [−0.012, +0.030],
no deciding metric BETTER, not replicated). **63** candidate top-10 documents are unjudged (42 W9 + 21 W7-S1; earlier
Join text said 62 — corrected), which constrains the interpretation. **No `mao-retrieval@1.1.0`.**
`PROMOTED_POLICY = None`. GraphRAG, entity linking, reranking, passage chunking and sufficiency stay off the request
path. RAGAS retirement deferred. GD-R2: four W9 runs now resolve through Join provenance-repair records derived from
pinned W9 evidence (`w9_link_successors.json`); W9 files unchanged; `exp:retrieval/w9.control-lists@1` is a
control/diagnostic identity with no metric, comparison or decision.

## W10 (D4) and RE-1 compatibility

RE-1 request runs beside the unchanged TraceSchema; runs API and operator pages operator-only and off without a key.
RE-1 compatibility 1.0.0 (`RE1_COMPAT_1.0.0.md`): W10's validator unchanged; 84 W8 + 18 W9 + 3 Join runs validated
(`re1_compat_validation.json`); 18 legacy W9 ids mapped (`run_id_map.json`); totals not observed are NOT_MEASURED
(84 W8: 80 without a total, 4 ended run.failed; 18 W9), never 0; the Join's scoring run is strict and clean.

## J4 records

`identity_table.json` (0 double spellings, 0 floating; package = promoted digest; W8 reused version label — accepted
limitation GD-R4), `lab_run_links.json` (111/111 references resolve; 19/19 runs resolve back, 4 through GD-R2
records), `end_to_end_trace.json` (two decisions traced from a clean checkout and reproduced), `mypy_record.json`
(60 = baseline, 0 new, after GD-R3).

## Verification

L0 ruff clean; mypy 0 new. L1/L2 Join suites; L4 and the independent reviews: see the manifest (`gd_L4`, `gd_review`)
and `reviews/`. The renamed deploy guard keeps its assertion (proof tests).

## Phase-2 final-gate handoff

Mandatory prerequisite **P2-PREREQ-W8-REPRO** (`p2_prereq_w8_fresh_reexecution`, MAO-P2-GD-S1): freshly reproduce the
33 pending W8 model results under a **ratified** protocol — `W8_REPRODUCTION_PROTOCOL.md` 1.2.1 is PROPOSED (1.1.0 was
not ratifiable as written) and needs an independent review and owner ratification before any inference; then a
complete coverage report and an independent assessment. Estimate: ~7.7 local CPU hours, ~3 hosted days, USD 0.17
(`E_GD_2_exception.json`). Failure, an unavailable model revision or an exhausted budget escalates; nothing is
substituted or waived. Deferred residuals with destinations: `RESIDUAL_REGISTER.json`.

Note: the raw L4 compare files carry `verdict: INCOMPATIBLE` only because of the one declared removal (the renamed
deploy guard); `gd_L4` is MET on 0 failed, 0 regressed and exactly that declared removal.
