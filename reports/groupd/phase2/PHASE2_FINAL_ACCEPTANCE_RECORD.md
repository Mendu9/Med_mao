# Phase-2 final acceptance record

Date 2026-10-21.

**PHASE 2: ACCEPTED UNDER MAO-P2-FA@1.0.0, A DECLARED SUCCESSOR ACCEPTANCE ROUTE.**

**ORIGINAL P2-PREREQ-W8-REPRO: NOT MET.**

**ROUTE: HOLD.**

**PHASE-2 ACCEPTANCE DOES NOT AUTHORIZE CLINICAL DEPLOYMENT OR CLAIM VALIDATED SYNTHESIS/SAFETY-JUDGE RELIABILITY.**

## Attribution

| item | identity |
|---|---|
| governing authority | `MAO-P2-FA@1.0.0`, contract sha256 `ffc3995d2ad02c8772373b33225c922de74105143258a807b9aed3b1e8237995` (`MAO_P2_FA_AUTHORIZATION.md`, `OWNER_RULING_P2_FA.md`) |
| owner rulings | "Final Exit Gate Completion" (`OWNER_RULING_FINAL_EXIT_GATE_COMPLETION.md`); "Final Phase-2 Exit Decisions" (`OWNER_RULING_FINAL_PHASE2_EXIT_DECISIONS.md`) |
| basis | independent final re-check `reports/groupd/reviews/P2_FA_6_FINAL_RECHECK_dd0a38e.md`, all 8 checks PASS, at records-only head `4adf184` |
| pinned technical candidate | `dd0a38e95364179a3b326164a4bb94b021b42aab` (tree `7f7efc96cde7a0b212dd6504dbb6d798395f426b`), branch `p2/final-gate`; not merged, not pushed |
| approved publication lineage | `publish/phase-2` = `dc93ba7767e61f6e7852c6aa5593dee936abad41` on parent `f60a887`, READY. Not pushed; **no push authorized** |
| independent reviews of the candidate | architecture `P2_FINAL_ARCH_REVIEW_DELTA_dd0a38e.md` and adversarial/evaluation `P2_FINAL_ADVERSARIAL_REVIEW_DELTA_dd0a38e.md`, both PASS WITH DEFERRED NON-BLOCKERS; U-4 readiness `P2_U4_READINESS_REVIEW_dc93ba7.md` |
| full regression | `reports/groupd/L4_compare_dd0a38e.json`: 58,203 passed, 0 failed, 0 regressed, COMPATIBLE |
| Output | `reports/PHASE_2_REVIEW.md` (Addenda A1–A4) |

## Preserved, unchanged

* The NOT PASSED records: `PHASE2_FINAL_ACCEPTANCE_DECISION.md`, `P2_FA_6_final_acceptance_assessment.md`, `PHASE2_FINAL_ACCEPTANCE_DECISION_DELTA_1.md` and `P2_FA_6_DELTA_dd0a38e.md`.
* The W8 campaign evidence: ledger head 1870 and the 35 classifications.
* The FA-3 qualifications, the FA-4 fence and the R-NOCLAIM boundary.

## Not resolved by this acceptance

These stay open, each with an owner and destination in the residual register (`RESIDUAL_RECONCILIATION.json` and addenda
1–5):

* ADV20-5, re-deferred to PHASE_3_ENTRY;
* the AR18-2 limits (G-12, ADV-P2-11..13, AR-P2-11);
* the historical public exposure X-1..X-5;
* FA-4-V10 and FA-5;
* GD-R7;
* the real-record evaluation set;
* F34 and F6-7.

**Not authorized:** push, merge, deployment, clinical use, Phase-3 execution, model promotion, history rewrite.
