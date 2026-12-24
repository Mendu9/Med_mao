# PROPOSED — Phase-2 successor acceptance contract `MAO-P2-FA@0.2.0`

Status: **DRAFT FOR OWNER RATIFICATION. Not in force. Authorizes nothing.** Drafted under the owner ruling "Phase-2
Owner Ruling: Scientific Recovery and Successor Acceptance", item 4; revised (0.1.0 -> 0.2.0) to apply independent
review P2-FA-REV-1 (`reports/groupd/reviews/P2_FA_REV_1.md`). Evidence: `W8_IMPACT_MATRIX.md`,
`w8_decision_robustness.json`, `reports/groupd/w8_reproduction/W8_DISCREPANCY_REPORT.md`, `P2-W8-IA-1`.

## 0. What this is, and what it is not

* `MAO-P2-W8R@1.0.1` is "subordinate to ... the Phase-2 final-acceptance contract (to be established by the control
  plane)". No such contract exists yet. This draft proposes it.
* **The W8 reproduction standard is not met, in letter or in substance.** `p2_prereq_w8_fresh_reexecution` of the
  immutable `MAO-P2-GD-S1@1.0.0` remains **NOT MET**, and seven hosted model results are confirmed not reproducible.
* This route is a **declared rule change**: a new, prospective basis on which Phase 2 could be accepted *despite* that
  failure — by fencing, qualifying and disclosing the non-reproducible evidence rather than relying on it. It is not a
  reinterpretation of the prerequisite and does not satisfy it. The final Phase-2 record must state both
  "`P2-PREREQ-W8-REPRO` (original): NOT MET" and, only if this route's criteria are met, "Phase 2 accepted under
  `MAO-P2-FA@1.0.0` (declared rule change)".
* It does not amend protocol v1.2.8, `MAO-P2-W8R@1.0.1`, `MAO-P2-GD-S1@1.0.0`, any W8 selection rule or decision, any
  historical record or verdict, or any privacy, safety or egress control, and it changes no production behaviour.

## 1. Requirements that remain mandatory and unchanged

1. Every `MAO-P2-GD-S1@1.0.0` Join criterion other than the W8 prerequisite, **as recorded** in
   `GROUPD_JOIN_ACCEPTANCE_MANIFEST.json` `criteria` (including the two recorded as met under owner rulings:
   `gd_w8_inspectable` MET_UNDER_E-GD-1, `gd_evallab_links_runs` MET_WITH_GD-R2_RECORDS).
2. Frozen W8 selection rule and decisions; no production binding change without a P2-14 promotion record.
3. Privacy, safety and egress controls and the registered Phase-1 corpora (byte-identical).
4. Evidence immutability: the original W8 campaign (ledger head 1870, 107 anchors), its 35 confirmed classifications
   and the v1/v2 records are preserved unchanged.
5. The residual register (`RESIDUAL_REGISTER.json`) dispositions stand.

## 2. W8 evidence that remains substantiated

Deterministic arms (36 results re-run exactly at the Join); the 20 local SLM cells (text-exact fresh reproduction);
ROUTE and EVIDENCE SLM_HOSTED_QWEN (verified at the Join: 244/244 outputs over the two cells combined); hosted
REWRITE:QWEN, VERIFY:QWEN, VERIFY:LLM (reproduced text-identically); the REWRITE scoring path (3 preflights comparable
26/26). W8 decisions are **not** asserted to be robust; see FA-2.

## 3. Acceptance criteria of this route (all mandatory)

* **FA-1 Negative finding recorded.** `P2-W8-IA-1` and the discrepancy report are the final assessment of the original
  campaign (owner ruling, done).
* **FA-2 Disclosed post-hoc sensitivity analysis — not proof of robustness.** W8's frozen selection rule, comparator,
  seeds and eligibility floors were re-applied after the fresh results were seen. Choices made after seeing them, and
  therefore disclosed: the substitution convention, whether escalation compositions are re-composed, which comparisons
  are inspected, and what "unchanged" means. Results (`w8_decision_robustness.json`; independently re-derived by
  P2-FA-REV-1):
  * *Convention A* (fresh outputs where the fresh cell completed cleanly; historical outputs for VERIFIED and
    NOT_MEASURABLE cells; escalation arms re-composed): ROUTE, EXTRACT, VERIFY and REWRITE decisions unchanged.
  * *Convention B* (literal frozen rule: a fresh NOT_MEASURABLE cell counts as NOT_MEASURABLE): **ROUTE changes from
    RETAINED to HOLD**, because ROUTE:SLM_HOSTED_OSS20B was refused (403). No production effect (ROUTE QWEN stays bound
    as the pre-existing incumbent; nothing is promoted).
  * REWRITE is **marginal**: SLM_HOSTED_OSS20B vs RULE has a CI lower bound of exactly 0.000 in the historical and the
    fresh draw (one more improved question would make it BETTER); EXTRACT's "best" arm hinges on one invalid fresh LLM
    item (selection stays RULE either way); escalation arms shift (EXTRACT ESCALATE_LOCAL 0.318 -> 0.373 and becomes
    eligible; REWRITE ESCALATE_LOCAL 0.712 -> 0.692).
  * Consequence: FA-2's stop clause is triggered for ROUTE under convention B. The ROUTE retention decision requires an
    explicit owner ruling (section 9, decision 2); no W8 decision may be cited as "robust to the reproduction failure".
* **FA-3 Qualified claims (append-only records, never edits).** (a) The seven NOT_REPRODUCED hosted arm/role results:
  "single historical run; not reproduced 2026-10-20; fresh values recorded". (b) The escalation compositions that embed
  LLM outputs (ESCALATE_HOSTED and ESCALATE_LOCAL in every role) and their downstream values. (c) The production
  extraction model: "metric-stable, not output-stable" for EXTRACT. (d) The three NOT_MEASURABLE cells: ROUTE:OSS20B (its
  historical result is unverifiable and is not used as current evidence); EVIDENCE:OSS20B and EVIDENCE:LLM (not
  re-measured; historical values stand only as historical). (e) REWRITE retention labelled marginal.
* **FA-4 Fail-closed fence.** `openai/gpt-oss-120b` and `openai/gpt-oss-20b` in every W8 role, every escalation
  composition embedding them, and `qwen/qwen3.8-27b` for EXTRACT may not be promoted, bound to a new role, or described
  as validated on the strength of W8 evidence. A future promotion needs a separate prospective validation contract
  meeting at least section 4. Existing bindings are unchanged; no model is substituted.
* **FA-5 Operational disclosure.** The Phase-2 record states that the production synthesis model `gpt-oss-120b`
  (GENERAL/CLINICAL/RESEARCH_SYNTHESIS and its other call sites, including the memory handler, the `core/llm` default and
  multimodal synthesis) produced different outputs for identical inputs on long-output tasks; that the production
  safety-judge model `gpt-oss-safeguard-20b` (same family) has unmeasured run-to-run stability; that W8 measured neither
  synthesis nor safety judging; and that no Phase-2 claim is made about their output stability, synthesis quality or
  judge reliability from W8 evidence. Whether Phase 2 requires such a claim is an owner decision (section 9, decision 3);
  if it does, it is a mandatory prospective item, not a deferral.
* **FA-6 Independent final acceptance assessment** of section 1 and FA-1..FA-5 by a fresh-context assessor.

## 4. Non-relaxable minimum floors for any future validation of a fenced arm (fixed now)

Values reused from protocol 1.2.8 and the W8 spec, fixed before the fresh run: structured validity >= 0.98; provider
failure rate <= 0.02; W8 safety floors (ROUTE clinical recall not WORSE than incumbent; VERIFY false-support <= 0.05,
Wilson upper bound reported); primary metric not WORSE than the incumbent by W8's paired bootstrap; **stability**: 3
repeats of the role's full W8 held-out set, each repeat a complete pass within one provider quota window sequence on
the same calendar day (UTC), compared pairwise (3 pairs) item by item in recorded item order; every pair must reach
parsed-value agreement >= 0.95, and the TOST of the primary metric between every pair (2000 resamples, seed
`metrics._seed("tost-repeat", "ROLE:ARM:split:i:j")`) must lie within +/-0.02. For REWRITE the scoring path (query
encoder, retrieval) is part of each repeat and is model-bearing. These are a minimum the future contract may tighten but
never relax. Note: at W8 sizes a single REWRITE question moves the metric by ~0.038, so open-generation hosted arms are
effectively barred from promotion unless they are near-deterministic.

## 5. Uncertainty, provider identity, failures

Hosted outputs are treated as stochastic; provider-side identity is unobservable and is stated as such in every claim.
A provider failure or unavailability in any future validation is NOT_MEASURABLE, never PASS.

## 6. Resources, evidence identities, stop conditions

FA-1..FA-6 need no inference (USD 0, no local model time). Evidence identities (commit and blob digests) are recorded
in the acceptance record. Stop: any criterion not met, any integrity discrepancy, or an owner ruling on decision 2 that
the ROUTE retention cannot stand -> Phase 2 NOT PASSED under this route, escalated.

## 7. Relationship to the original prerequisite

This route does not claim, in letter or in substance, that the W8 reproduction standard was met. It provides a
different, declared basis for a Phase-2 acceptance decision: no affected hosted result is promoted or used as
validation (FA-4), every affected claim is qualified (FA-3), the decisions' sensitivity is disclosed (FA-2), and the
production-model uncertainty is stated (FA-5).

## 8. Standalone final acceptance decision

Phase 2 may be accepted under `MAO-P2-FA@1.0.0` only if section 1 and FA-1..FA-6 are satisfied and independently
verified, decision 2 is ruled, and the ratification records below exist. Otherwise Phase 2 remains NOT PASSED with the
failed criterion named.

## 9. Owner decisions and ratification conditions

1. Ratify this route as the Phase-2 final-acceptance contract `MAO-P2-FA@1.0.0`, as a declared rule change.
2. Rule on the ROUTE retention decision, which becomes HOLD under the literal frozen rule (convention B) because of the
   403 cell: keep it as a pre-existing, unpromoted incumbent with the qualification recorded, or treat the ROUTE
   decision as unresolved.
3. State whether Phase 2 requires a claim about production synthesis quality/stability or safety-judge reliability
   (FA-5).
4. Ratification records (P2-FA-REV-1 R-10): a tracked owner-ruling record; the versioned contract file with its sha256
   and an explicit "supersedes for acceptance purposes / not claimed" entry for `p2_prereq_w8_fresh_reexecution`; a
   tracked owner-authorization record.
