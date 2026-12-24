# Disposition: ADV20-5 re-deferral (append-only)

Authority: `OWNER_RULING_FINAL_PHASE2_EXIT_DECISIONS.md` §1 (Option 2 approved). Request:
`U3A_OWNER_DECISION_REQUEST.md` with Addendum 1. This record does not modify the request, and does not declare ADV20-5
fixed.

| field | value |
|---|---|
| item | ADV20-5: inert direction of the structured-field schema. Advertised refusal-remedy names `vitals`, `labs` and `medications (with dose)` are not honoured. |
| status | **OPEN: OWNER-APPROVED RE-DEFERRAL** |
| risk | LOW (fail-closed usability; consistent with the independent assessment) |
| responsible lane | trust/privacy engineering, with control-plane oversight |
| destination | **PHASE_3_ENTRY**, before any clinical-facing enablement or deployment that depends on the affected structured-field behaviour |
| required future work | versioned `phase1-privacy-corpus@1.1.0` change, or a separately authorized equivalent remedy; regression tests; independent privacy review |
| existing mitigation | unrecognized fields fail closed (not forwarded); the strict xfail pins in `tests/trust/test_resupply_advice_is_honoured.py` stay active and visible |
| protected corpus | unchanged (`git diff --stat e653825 HEAD -- tests/trust` empty at recording); test expectations not changed |
| Exit Gate basis | item 2, "fixed or explicitly re-deferred with evidence"; evidence: the request, its independent review (`P2_FINAL_ARCH_REVIEW_1f371ba.md` row A, `..._DELTA_67d495e.md`) and this owner ruling |

Remain **FIXED**:

* AR18-2 (`9721cb6`, `df588e9`);
* FieldSource repair (`a653828`);
* `EGRESS_POLICY_VERSION` registry (`70f5d8b`).

Remain **OPEN** with their recorded PHASE_3_ENTRY obligations: G-12, ADV-P2-11 (case and spacing variants), ADV-P2-12
(identifier-key vocabulary) and ADV-P2-13 / AR-P2-11. No clinical deployment that depends on them being resolved is
authorized.
