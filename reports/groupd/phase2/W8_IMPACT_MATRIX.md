# W8 hosted non-reproduction — dependency and risk matrix (read-only impact assessment)

Owner ruling "Phase-2 Owner Ruling: Scientific Recovery and Successor Acceptance", item 3. No inference was run. Basis:
`p2/final-gate` at `01cf8c1` and the evidence cited per row. Verdict preserved: `P2-PREREQ-W8-REPRO = NOT MET`,
`PHASE 2 = NOT PASSED` (`reports/groupd/w8_reproduction/W8_DISCREPANCY_REPORT.md`, `P2-W8-IA-1`).

## 1. What production actually binds (live code)

`mao/providers/registry.py` `_DEFAULT_BINDINGS`:

| production role | model | W8 arm with the same model | W8 outcome for that arm |
|---|---|---|---|
| ROUTER_FAST (`agents/router.py`, health probe) | `qwen/qwen3.8-27b` | SLM_HOSTED_QWEN | ROUTE: VERIFIED at the Join (244/244 outputs over ROUTE+EVIDENCE QWEN combined) |
| EXTRACTION_FAST (`domain_classifier`, `domain_supervisor`, `senior_supervisor`, `query_decomposer`, `rag/triple_extractor`, `eval/retrieval_metrics`) | `qwen/qwen3.8-27b` | SLM_HOSTED_QWEN | EXTRACT: NOT_REPRODUCED (agreement 0.903; TOST equivalent, +0.002 [0.000, 0.005]); VERIFY, REWRITE: REPRODUCED text-identical |
| VISION (`multimodal_agent`) | `qwen/qwen3.8-27b` | — | not a W8 role |
| GENERAL / CLINICAL / RESEARCH_SYNTHESIS (`clinical_agent`, `graphrag_agent`, `summarizer`, `critic`, `tool_agent`, `api/main`, multimodal synthesis; also the `core/llm` default and the memory handler) | `openai/gpt-oss-120b` | LLM | ROUTE 0.982 / EXTRACT 0.323 / REWRITE 0.077: NOT_REPRODUCED; VERIFY: REPRODUCED text-identical; synthesis itself is not a W8 role |
| SAFETY_JUDGE (`safety/verification.py`, `llm_council`, supervisors, `eval/llm_judge`) | `openai/gpt-oss-safeguard-20b` | — | not a W8 arm |
| benchmark-only, non-bound | `openai/gpt-oss-20b` | SLM_HOSTED_OSS20B | ROUTE NOT_MEASURABLE (403); VERIFY/EXTRACT/REWRITE NOT_REPRODUCED; EVIDENCE not run |

The Join recorded for W8: "ROUTE retained; REWRITE retained (JC-1); EVIDENCE static choice SLM_HOSTED_QWEN (JC-2, not
bound); EXTRACT/VERIFY RULE not promoted; **no production binding change**" (`GROUPD_JOIN_ACCEPTANCE_MANIFEST.json`
`decisions.W8`). Every production binding above predates W8 and was not selected by W8 (binding lines last changed 2026-08-28; the W8
spec arrived 2026-10-01). Bindings can be overridden per deployment by environment variables, and fallbacks apply to
retired models only (`registry.py`); neither was changed.

## 2. W8 decisions and whether the seven failures touch them

`reports/w8/static_baseline.json` (selection rule declared before measurement) and the read-only robustness check
`reports/groupd/phase2/w8_decision_robustness.json` (W8's own loader, comparator, seeds and eligibility re-applied with
each re-executed hosted arm's fresh outputs; computed after the fresh results were seen, i.e. not prospective):

| role | W8 decision | role of the failed hosted arms in it | decision with fresh outputs |
|---|---|---|---|
| ROUTE | incumbent SLM_HOSTED_QWEN retained (no eligible arm BETTER on macro_f1) | LLM is a comparator (historical 0.921, fresh 0.904) | unchanged under convention A (LLM vs QWEN moves from inconclusive to WORSE); **HOLD under the literal rule** (convention B, ROUTE:OSS20B NOT_MEASURABLE; owner ruling R-ROUTE) |
| EXTRACT | RULE selected (cheapest arm not WORSE than best SLM_HOSTED_QWEN on mention_f1_exact); EXP-1 PROMOTE, not bound | QWEN is the "best" reference; LLM/OSS20B comparators | unchanged: QWEN fresh 0.596 vs 0.594, RULE vs QWEN inconclusive; fresh LLM (validity 0.968) and OSS20B (0.484) fall below the 0.98 eligibility floor |
| VERIFY | RULE selected (cheapest not WORSE than best QWEN on macro_f1); not bound | OSS20B comparator | unchanged (all comparisons inconclusive as before) |
| REWRITE | incumbent RULE retained (no eligible arm BETTER on hop_recall_at_10) | OSS20B was "best" (0.788); LLM comparator | unchanged: OSS20B fresh 0.827 vs RULE 0.692 still inconclusive |
| EVIDENCE | HOLD; static choice SLM_HOSTED_QWEN by latency tie-break (JC-2), not bound | OSS20B/LLM ineligible historically (validity < 0.98) | not re-measurable (not run, ceiling); QWEN EVIDENCE VERIFIED at the Join |

No W8 selection or promotion decision selected a failed arm; the failed arms were comparators or the "best"
reference. This is a **post-hoc sensitivity analysis, not a robustness proof** (independent re-derivation:
P2-FA-REV-1). Under convention A (fresh outputs where the fresh cell completed cleanly, historical outputs otherwise,
escalation arms re-composed) all four decisions are unchanged. Under convention B (the literal frozen rule, where the
fresh NOT_MEASURABLE ROUTE:OSS20B cell counts as NOT_MEASURABLE) **ROUTE changes from RETAINED to HOLD**. REWRITE is
marginal (OSS20B vs RULE CI lower bound exactly 0.000 in both draws); EXTRACT's "best" hinges on one invalid fresh LLM
item; the escalation compositions shift (EXTRACT ESCALATE_LOCAL 0.318 -> 0.373, becomes eligible; REWRITE ESCALATE_LOCAL
0.712 -> 0.692).

## 3. Dependency-and-risk matrix

| # | item | depends on a failed arm? | risk | classification | needs current-model validation? |
|---|---|---|---|---|---|
| D-1 | Production ROUTER_FAST (qwen) | no (ROUTE QWEN VERIFIED 244/244 at the Join) | low | valid | no |
| D-2 | Production EXTRACTION_FAST (qwen) | partly: EXTRACT QWEN text agreement 0.903 (3/31 items differ), metric equivalent (TOST) | low-moderate: same-input outputs are not guaranteed identical | valid with qualification ("metric-stable, not output-stable") | no for W8 claims; yes only if a Phase-2 claim asserts output reproducibility of extraction (none identified in the W8 or Join records) |
| D-3 | Production synthesis roles (gpt-oss-120b) | indirectly: the same model failed reproduction on long-output roles (EXTRACT 0.323, REWRITE 0.077) and varies in reasoning tokens even where answers match | moderate, operational: answers to identical inputs can differ run to run; clinical synthesis is not a W8 role, so W8 provides no quality claim either way; safety controls (verification chain, safeguard judge) are separate and unchanged | not a W8 dependency; operational stability **unestablished** | yes, before any Phase-2 or later claim of synthesis stability or quality based on these models; not required by any current W8 decision |
| D-4 | (merged into D-14) | | | | |
| D-5 | W8 ROUTE retention | comparators LLM and OSS20B (403, NOT_MEASURABLE) | decision becomes HOLD under the literal frozen rule (convention B); no production effect | valid only under convention A; **owner ruling needed** | no new inference; owner ruling |
| D-6 | W8 EXTRACT / VERIFY RULE selections (deterministic, not bound) | reference arm QWEN; EXTRACT best hinges on one fresh LLM item | low (selection stays RULE either way) | valid, sensitivity disclosed | no |
| D-7 | W8 REWRITE retention (RULE) | comparators OSS20B/LLM | marginal: one more improved OSS20B question would make it BETTER | valid, labelled **marginal** | no (qualification); a reliance on it would trigger the variability study |
| D-8 | W8 EVIDENCE static choice QWEN (not bound) | no | none while unbound | valid as a static choice, not a promotion | yes before any binding (P2-14 promotion) |
| D-9 | Historical point estimates of the 7 failed hosted arm/role results (EXP-1 records, `static_baseline.json`) | yes | they are single-run observations that a fresh run did not reproduce | must be **qualified**: "single historical run; not reproduced on 2026-10-20; fresh values differ" | no (qualification, not re-measurement) |
| D-10 | Historical claims for local SLM arms (20 cells), deterministic arms (36 results), REWRITE preflight path | no | none | substantiated (text-exact / exact re-run / comparable 26/26) | no |
| D-11 | W7 / W7-S1 / W9 / W10 and Group-D retrieval, judgments, Evaluation Lab | no: relevance judgments were made by recorded shard judges, not by the hosted arms; retrieval/package decisions involve no hosted generation (live search of the evidence for the three model ids: none in W7-S1/W9/W10 evidence beyond an import record) | none from this finding | valid | no |
| D-13 | Escalation compositions ESCALATE_HOSTED / ESCALATE_LOCAL (all roles), which embed LLM outputs | yes | their values shift with fresh LLM outputs | qualify (FA-3) and fence (FA-4) | no |
| D-14 | Production SAFETY_JUDGE `gpt-oss-safeguard-20b` (gpt-oss family) | not a W8 arm | run-to-run stability unmeasured; clinically relevant | disclosed (FA-5) | owner decision 3 |
| D-15 | The 3 NOT_MEASURABLE cells (ROUTE:OSS20B 403; EVIDENCE OSS20B/LLM not run) | n/a | ROUTE:OSS20B's historical result is unverifiable and drives the convention-B ROUTE HOLD | qualify (FA-3 d) | no |
| D-12 | Group-D Join exit criteria (all MET as recorded, two under owner rulings) | no (`gd_s1_w8_reproducible_at_join` concerned recompute and the 2 verified cells) | none | valid | no |

## 4. Answers to the ruling's questions

* **Candidates, winners, fallbacks, dependencies.** Winners/retained: ROUTE SLM_HOSTED_QWEN (production), RULE for
  EXTRACT/VERIFY/REWRITE (deterministic), EVIDENCE static choice QWEN (unbound). Fallbacks: production records chain
  `gpt-oss-120b` <-> `qwen3.8-27b` (`registry.py`; fallbacks apply to retired models only); gpt-oss-20b is benchmark-only. The failed arms were candidates or
  comparators only.
* **Did a failed arm influence a selection?** Only as a comparator or "best" reference. Re-applying the frozen rule
  with the fresh outputs leaves every decision unchanged under convention A, but ROUTE becomes HOLD under the literal
  rule (convention B), REWRITE is marginal, and the escalation compositions shift (D-5..D-7, D-13, D-15).
* **Measurable operational risks.** Routing: none from W8 (QWEN verified). Extraction (qwen): small output variation,
  metric-equivalent. Synthesis/evidence traceability (gpt-oss-120b): output variability is now evidenced for this model
  on long-output roles; its effect on clinical synthesis quality and safety is unmeasured (D-3).
* **Results that remain valid.** D-1, D-8, D-10..D-12; D-6 and D-7 with disclosed sensitivity; D-5 subject to an owner
  ruling.
* **Claims to qualify.** D-9, D-13, D-15, REWRITE as marginal (D-7), and "metric-stable, not output-stable" for D-2.
* **Is current-model validation necessary?** Not for any W8 decision or Phase-2 Join criterion. It is necessary before
  (a) binding/promoting any affected hosted arm, including the EVIDENCE static choice, and (b) any claim of
  output stability or synthesis quality for gpt-oss-120b, or of safety-judge reliability (D-14).
