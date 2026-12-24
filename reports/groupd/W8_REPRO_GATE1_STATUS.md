# W8 reproduction — Gate 1 status (targeted repairs; no model execution)

Owner ruling: Phase-2 Gate 1, "AUTHORIZE TARGETED REPAIRS AND PUBLICATION PREPARATION. NO MODEL EXECUTION
AUTHORIZED". Protocol v1.2.8 and contract `MAO-P2-W8R@1.0.1` are unchanged. No REWRITE preflight, model call, hosted
call or query-encoder run took place. `P2-PREREQ-W8-REPRO` remains **NOT MET**; Phase 2 is **NOT PASSED**.

## Runner

Reviewed runner pin: **`58fec5c`** (the last commit touching `scripts/w8_repro`). It is not cleared for execution
until the owner issues a separate execution authorization naming it.

| round | commit | resolves | independent review | verdict |
|---|---|---|---|---|
| repairs + L-11 | `6f755a5` | N-1 to N-6, N-8, L-6, L-9; L-11 evaluation, verdict and 35-cell coverage (`scripts/w8_repro/assess.py`) | P2-G1-L3-4 | fit, non-blocking notes P-1 to P-12 |
| fix round | `58fec5c` | P-1 to P-12; the heartbeat is stopped and joined before every END | P2-G1-L3-5 | **fit for execution readiness**; no blocking, high or medium finding |

Verification at `47ffa75` (runner `58fec5c`):
* L0: ruff clean; mypy shows no error in `scripts/w8_repro` (23 pre-existing errors in pinned modules, unchanged).
* L1: `tests/w8_reproduction` 207 passed under the guard, 0 trips.
* L4: 58,100 passed, 0 failed, 39 skipped, 3 xfailed, 48 deselected, 0 guard trips; skipped and xfailed sets equal
  the Join reference (`reports/groupd/L4_compare_47ffa75.json`).

Residual findings of P2-G1-L3-5 (all LOW, non-blocking). None is fixed: a fix would create a new runner pin needing a
further review and L0/L1/L4. Until the owner decides, the executor follows the interim rules below.

| id | finding | interim rule |
|---|---|---|
| Q-1 | an egress refusal or wrapped ceiling refusal escaping a started unit is classified RUNTIME_DEFECT (level 1, not run-stopping) | any such END is escalated as a run stop |
| Q-2 | a third process could take the lock while a recovery has it moved aside; release deletes any lock file | no concurrent recoveries; no runner invocation while a recovery runs |
| Q-3 | scoring reads the model pass's result file without checking its END digest | the assessment's result-digest check (P-2) is run before scoring is relied on |
| Q-4 | guard residuals: `getnameinfo`, Windows proactor datagrams | none needed for the default selection (0 trips) |
| Q-5 | a guard unit's exception END records 0 hours | negligible; reported |

## M-4 and the Qdrant investigation

* `reports/groupd/W8_REPRO_GATE1_M4_VERIFICATION.md`: the Join comparator kept, the 159-trip inventory, the change
  (conftest-only, 20 modules), coverage differences, the new hermetic baseline. M-4 satisfied (P2-G1-L3-4).
* `reports/groupd/W8_REPRO_QDRANT_READONLY_INVESTIGATION.md`: read-only; in-place overwrites of 334 deterministic
  points in `mao_knowledge` by historical runs can be neither confirmed nor excluded; nothing repaired.

## Reviews

`reports/groupd/reviews/P2_G1_L3_1_review_cfa0a73.md`, `P2_G1_L3_2_delta_review_d85f70c.md`,
`P2_G1_L3_3_delta_review_e065046.md`, `P2_G1_L3_4_delta_review_6f755a5.md`, `P2_G1_L3_5_delta_review_58fec5c.md`.

## Remaining blockers

1. Owner execution authorization naming `48f8d0d` (final pin, see below), then the first REWRITE
   preflight. Nothing model-bearing has started.
2. The 33 fresh cells, the coverage report and its independent assessment, then the final-acceptance gate.

## Final bounded correction (owner direction after Gate 1)

**Final reviewed runner SHA: `48f8d0db8f3852480aa88147d102cb3fa522db4f`** (supersedes `58fec5c` as the pin to be named in the
execution authorization).

| commit | change | review |
|---|---|---|
| `db0c41b` | Q-1 escaped egress/ceiling refusals keep their run-stopping class; Q-3 result digest verified where scoring reads it; Q-2 ownership-checked lock release and single-executor scan at recovery; Q-5 guard exception time charged | P2-G1-L3-6: Q-1, Q-3, Q-5 resolved; R-1 (MEDIUM, blocking) in the Q-2 scan |
| `48f8d0d` | R-1 the scan excludes the runner's own launcher lineage and matches `-m scripts.w8_repro.runner`; R-2 tests stub the host scan | P2-G1-L3-6 re-check: **fit to be named in the execution authorization**, non-blocking notes |

Verification at `48f8d0d`: L0 ruff clean, no mypy error in `scripts/w8_repro`; L1 215 passed, 0 trips; L4 58,108 passed,
0 failed, 39 skipped, 3 xfailed, 0 guard trips, skipped/xfailed sets identical to the Join reference
(`reports/groupd/L4_compare_48f8d0d.json`). Review: `reports/groupd/reviews/P2_G1_L3_6_focused_review_db0c41b_48f8d0d.md`.

Dispositions: Q-1 resolved; Q-2 resolved (single executor enforced at recovery; operating rule: one executor, no
concurrent recovery or runner start); Q-3 resolved; Q-4 recorded (residual guard limits: `getnameinfo`, Windows proactor
datagrams; no egress occurred in L4); Q-5 resolved (conservative guard-time charge). Residual R-3 (LOW): the scan does not
see a runner started by file path, `-c` or another user; the single-executor rule covers it.
