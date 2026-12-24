# W8 fresh reproduction — final outcome and scientific discrepancy report

Basis: independent assessment P2-W8-IA-1 (`reports/groupd/reviews/P2_W8_IA_1_independent_assessment.md`, recomputed
numbers `reports/groupd/w8_reproduction/assessment/P2_W8_IA_1_recomputed.json`), ledger head 1870 (sha256
`6117853eb9142c7e736d6f8213016ce6cd5d216a897b07303d84f00a5ece7037`), branch `p2/final-gate` at `869787a` when assessed,
protocol v1.2.8 (blob sha256 `d77697ec…ce45`), contract `MAO-P2-W8R@1.0.1` (sha256 `294d8e8c…4981`), runner `48f8d0d`.

## Verdict

**`P2-PREREQ-W8-REPRO = NOT MET`. `PHASE 2 = NOT PASSED`.**

The independent assessment confirms all 35 classifications and finds no assessment defect: 23 REPRODUCED, 7
NOT_REPRODUCED, 3 NOT_MEASURABLE (pending cells, under the E-2 reassessment v2), and 2 VERIFIED (not re-executed). The
verdict is the same under the original assessment v1 and would stand even if the three NOT_MEASURABLE cells were later
measured and reproduced. The original and reassessed records are kept separately and unchanged.

## 1. Which criteria failed, and by how much

Criterion for a hosted cell: parsed-value agreement >= 0.95 AND TOST interval [d100, d1900] inside (-0.02, +0.02).
Values independently recomputed (match the recorded ones to 1e-12):

| cell | agreement | TOST d [lower, upper] | fails on |
|---|---|---|---|
| ROUTE:LLM | 0.982 | -0.0172 [-0.0403, 0.0000] | TOST (lower bound) |
| VERIFY:SLM_HOSTED_OSS20B | 0.986 | +0.0111 [0.0000, +0.0319] | TOST (upper bound) |
| EXTRACT:SLM_HOSTED_QWEN | 0.903 | +0.0021 [0.0000, +0.0053] | agreement only (TOST passes) |
| EXTRACT:SLM_HOSTED_OSS20B | 0.516 | -0.0457 [-0.1825, +0.0896] | agreement and TOST |
| EXTRACT:LLM | 0.323 | +0.0351 [-0.0317, +0.1235] | agreement and TOST |
| REWRITE:SLM_HOSTED_OSS20B | 0.115 | +0.0385 [-0.0385, +0.1154] | agreement and TOST |
| REWRITE:LLM | 0.077 | 0.0000 [-0.0769, +0.0769] | agreement and TOST |

NOT_MEASURABLE: ROUTE:SLM_HOSTED_OSS20B (HTTP 403 on all three attempts, level 1, never retried); EVIDENCE:SLM_HOSTED_OSS20B
and EVIDENCE:LLM (not started: the remaining USD headroom, 0.0179 of 0.3462, could not cover them; the owner declined a
ceiling increase).

## 2. Roles and metrics affected

All 20 local cells reproduce text-exactly (every raw text identical). Hosted reproduction holds for VERIFY:QWEN,
VERIFY:LLM and REWRITE:QWEN (text-identical) and fails on the long-output and open-generation roles: EXTRACT (span-F1;
span and type differences, truncation-edge flips for gpt-oss-20b), REWRITE (hop_recall_at_10 after fresh retrieval;
paraphrased rewrites, median word overlap 0.65-0.69), and narrowly on ROUTE:LLM (2 label flips) and VERIFY:OSS20B (1 item
historically empty after truncation, now answered).

## 3. Established and unproven causes

Established (from existing raw evidence, no new calls): the hosted generations themselves differ. Excluded as causes:
429/retry handling (every raw row is the content of the item's last 200 response); incomplete results; parser behaviour
(re-parsing both campaigns reproduces both records); input or configuration drift (prompt tokens identical per item;
`max_tokens`, temperature 0, model ids, prompts, harness, parser and gateway code identical); assessment defects
(pairing, order, floors, seeds, REWRITE `value_sha256`, EXTRACT span comparison verified). On the gpt-oss models the
reasoning-token counts differ on many items even where the visible answer is identical; qwen is near-deterministic.

Unproven: whether the differences are same-day provider-side non-determinism at temperature 0 or a provider-side change
of the served models since the W8 runs (2026-10-01/02). The original W8 runs recorded no provider model/version field
and no replicate calls; every executed hosted cell now shows many distinct `system_fingerprint` values (3-35 per cell,
including the text-identical ones), so the fingerprint is not evidence either way.

## 4. Comparability of historical and fresh evaluations

Everything the project controls was identical (model ids, prompts, parameters, harness, parser, gateway, Python and
transformers versions). Not observable: the historical groq SDK version, provider-side changes between W8 and
2026-10-20, and same-day variance. The historical hosted evaluations and the fresh reproductions are therefore
comparable in configuration but not provably comparable in the served model's behaviour. The deployed configuration
uses the same pinned model ids, so the same uncertainty applies to it.

## 5. Is a separate prospective investigation justified?

Yes, as a separately authorized study (stated, not launched): repeated same-day calls on a small fixed item set per
gpt-oss model and role would separate provider non-determinism from provider drift and quantify hosted variance against
the +/-0.02 margin. It would need its own contract, budget and review, and could not change the W8 verdicts.

## 6. Authority a different Phase-2 acceptance route would require

The prerequisite is defined by `MAO-P2-GD-S1@1.0.0` (immutable) and measured under protocol v1.2.8 and contract
`MAO-P2-W8R@1.0.1`. A different acceptance route (for example, accepting the local reproduction and documenting hosted
non-determinism) would require the owner to supersede or amend that prerequisite through a new, versioned Phase-2
acceptance contract or recorded ruling, with independent review, stating explicitly that it is a rule change and leaving
the frozen historical decisions and these verdicts unaltered. Separately: running the two EVIDENCE cells needs an
owner-authorized ceiling change, and re-measuring the 403 cell needs the W8R-S1 successor (new contract, new runner pin,
review). Neither can make the original prerequisite MET while the seven NOT_REPRODUCED verdicts stand.

## Assessment findings carried forward (non-blocking)

A-2 the 30-minute anchor interval exceeded by up to ~2 minutes in eight intervals of long local cells (the per-item
check); A-3 the E-3 START records no writing-process identity; A-6 local cells should be labelled "text-exact" in the
coverage report; A-8 PROVIDER_FINGERPRINT_CHANGED on every executed hosted cell, disposition: not material to any
verdict; A-10 EVIDENCE:OSS20B might have fitted the remaining headroom with very few 429s (the stop was a compliant,
prudent projection); A-15 the contract file is local-only. Owner reporting of anchors is not independently verifiable
(it happened in the executor's session).
