# W9 independent review (L3) — candidate `f39e261`

Fresh-context, read-only reviewer (no part in building the wave), against MAO-P2-W9D3@1.0.0 and its resolution.

**VERDICT: 0 BLOCKING, 6 NON-BLOCKING.**

Independently confirmed by the reviewer:
- Request-path invariants: no change to the request path, promoted package bytes, digest, alias, combined checksum or
  `PROMOTED_POLICY`; Phase-1 suites untouched; no cluster writes.
- Git order: freeze `3c911ac` → rules `6eff252` → first W9 lists `817b935`; selection `e15a8ad` before first pool `b3ace69`.
- Decisions recomputed: seeded paired bootstrap for rerank, BM25, arm D and arm C@0.25 matches the records exactly.
- Judgments: 3,178 W9 rows unique; every top-10 document of every selected arm, and the served top-5, is gold or
  judged on both sets.
- Repairs `f31d20e` (rationale text only, decision parity tested) and `b78effe` (guard narrowed to the offline
  `graph_w9` directory, request-path check extended to `graph_w9`) are sound and minimal.

## Non-blocking findings and dispositions

| # | Finding | Disposition |
|---|---|---|
| 1 | Import guards check `ImportFrom.module` only; `from mao.rag import graph_w9` would evade them (pre-existing for graph_w7s1) | Carried forward: harden both guards to also check `ImportFrom` alias names (backlog; no request-path module does this today) |
| 2 | The BM25 W4-A2-1 "candidate" is sparse-only, with one held-out BETTER metric | Join item amended: before any mao-retrieval@1.1.0 candidate manifest, re-measure the change inside the FUSED hybrid on held-out, as well as its serving cost |
| 3 | R_RERANK held-out is underpowered (n=74, INCONCLUSIVE) and disagrees with the strong W7-S1 result; only the tuning-quality curve is recorded | Recorded: the mechanical REJECT stands; the reranker re-test needs a larger held-out set plus the Join cost window (W7-R2 destination unchanged) |
| 4 | `_edge_component` drops traversed edge types that are absent from the judged sample | Recorded: outcome unaffected (0.432 against 0.90); a future graph re-test must sample every traversed type |
| 5 | R_SUFF: policies met the TUNING bound, but none meets the HELD-OUT safety bound; the S1 policy's held-out FS Wilson upper is 0.1485 > 0.10 | Escalated to the control plane via this record: no sufficiency policy meets the declared held-out safety bound; PROMOTED_POLICY stays None (owner-decision class, S1-E1) |
| 6 | Evidence is thin: 29 held-out relation questions; one blind edge judge; RAGAS proposal rests on a reference scan; independence by instruction and sandbox | Already disclosed in CONSTRUCTION.md and DECISIONS.md limitations; carried forward |
