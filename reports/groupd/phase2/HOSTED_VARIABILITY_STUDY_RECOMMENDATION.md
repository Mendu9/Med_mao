# Hosted variability study — recommendation (design only; no inference, no spending)

Owner ruling "Scientific Recovery and Successor Acceptance", item 5. Revised to apply P2-FA-REV-1 (R-11).

## Recommendation: NOT NOW for acceptance; scientifically justified later

The discrepancy report (section 5) states that a same-day repeatability study is scientifically justified to separate
provider non-determinism from provider drift. That remains true. But under the proposed route `MAO-P2-FA@0.2.0` no
acceptance decision depends on it: FA-3/FA-4 qualify and fence the affected results instead of relying on them, and the
study cannot establish what was served historically or change the W8 verdicts. So it is not required for Phase-2
acceptance at this checkpoint.

## Triggers (any one makes it required before the dependent decision)

1. A proposal to promote or bind a fenced arm or escalation composition (FA-4), or to bind the EVIDENCE static choice.
2. An owner decision that Phase 2 (or later) must claim output stability or quality for the production synthesis model
   `gpt-oss-120b`, or reliability of the safety-judge model `gpt-oss-safeguard-20b` (FA-5) — then synthesis/judging
   themselves, not the W8 roles, are studied.
3. Any reliance on the marginal REWRITE retention or on escalation-composition values.

## Outline design, if triggered (fixed and reviewed before any call)

| element | proposal |
|---|---|
| models | only the arm(s) named by the trigger |
| roles and items | the trigger's role; its full W8 held-out set (as the FA §4 floors require), identical inputs and request configuration as W8 |
| repeats | 3 passes, serial, quota-paced (wait for fresh windows to avoid 429s); comparisons pairwise item by item |
| quota feasibility | the provider's 200k tokens/day/model limit: gpt-oss-20b needs ~159k tokens per EXTRACT+REWRITE pass, so 3 same-day passes are not feasible and the MAO-P2-FA section 4 stability floor (non-relaxable) cannot be met for that model at these role sizes: it stays unpromotable (FA-4) rather than the floor being redefined; gpt-oss-120b (~61k per pass) is marginal for 3 same-day passes |
| REWRITE scope | the metric needs the query encoder and retrieval (model-bearing, local) in every repeat |
| contrasts | within-window repeat variance vs the historical-vs-fresh difference (is the W8 discrepancy within same-day variance?); this contrast cannot by itself separate provider drift from non-determinism, and k = 3 gives only a weak variance estimate |
| metrics / estimators | per-item parsed-value agreement per pair (mean, min over 3 pairs); primary-metric range; TOST between repeats (+/-0.02); reasoning-token variance (descriptive) |
| decision use | the FA §4 stability floor |
| cost ceiling | fresh gpt-oss-120b EXTRACT+REWRITE ~USD 0.032 per pass -> USD 0.20 ceiling adequate for 120b alone; a gpt-oss-20b study needs its own estimate (429 bounds included); separate from the closed W8 budget |
| stop rules | any 403/egress/integrity failure -> stop and escalate; ceiling reached -> stop; results never alter W8 verdicts |
| authority | its own versioned contract, independent review, separate owner authorization |
