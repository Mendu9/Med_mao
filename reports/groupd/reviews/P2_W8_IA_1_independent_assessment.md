# P2-W8-IA-1: Independent assessment of the W8 fresh reproduction (ledger head 1870)

Assessor: independent, fresh-context. Date: 2026-10-20. Read-only: nothing in `<repo>`, the reproduction namespace,
the ledger, the anchors or the historical cache was written. There was no inference, no provider call, no weight
loading, no query encoder, no Qdrant access and no network. Throwaway scripts and outputs are in `<scratch>/final_assessment/`
(`s1*.py` … `s10_combine.py`, `recomputed.json`).

**Verdict: `P2-PREREQ-W8-REPRO` (all 33 pending cells REPRODUCED) is NOT MET.** I recomputed 23 REPRODUCED,
7 NOT_REPRODUCED and 3 NOT_MEASURABLE, plus the 2 VERIFIED cells that were not re-executed. That matches the E-2 v2
reassessment exactly. The seven failures are genuine non-reproduction findings: I found no assessment defect and no
execution artefact that could explain them.

---

## 1. Scope and evidence identities

| item | identity (verified by me) |
|---|---|
| branch / tip | `p2/final-gate` at `869787afe680dbcc229e06fd9382599487932363`, clean tree |
| protocol 1.2.8 | committed-blob sha256 `d77697ec25da7ad8f3cd7e82049113118f9752268a0e9e97bcf087b88befce45` (last changed `e614315`) |
| contract `MAO-P2-W8R@1.0.1` | file sha256 `294d8e8ca7355b2822596694411e3dd848ab6414fd327ab0bc8ae993bd064981`. The file is local only: it is excluded through `.git/info/exclude` and has no git history. Its ceilings are 15.42 h, 1,484,398 tokens and USD 0.3462, with at most 2 resumptions. |
| inference runner | `scripts/w8_repro` last changed at `48f8d0db8f3852480aa88147d102cb3fa522db4f`. Every END of every unit records the reproduction modules `pinned_at` 48f8d0d with blob = expected, and no module problems. |
| E-2 reassessment code | `scripts/w8_reassess` (`72cdd14`, `ef5cf74`) |
| pinned evaluation code / records | `git diff --quiet 92ee54d` holds for `mao/benchmarks/static_router`, `scripts/w8_downstream.py`, `reports/w8`, `reports/groupd/w8_recompute.json`. `boundary_problems()` returns no problems: the historical raw outputs and the ranking cache match their fingerprints. |
| ledger `<cache>/w8/reproduction/ATTEMPTS.jsonl` | 1,870 entries (43 START, 1,784 CHECKPOINT, 43 END, 0 RECONCILE). File sha256 `906cdf0d9f22db5e11890af5cea1c9e31691421b3c93a29f58c86aa7bb82ca58`. **Head sha256 `6117853eb9142c7e736d6f8213016ce6cd5d216a897b07303d84f00a5ece7037`**. |
| anchors `ledger_anchors.jsonl` | 107 rows, blob sha256 `303d2c6768b591d9163e721d0345167885a4dbb73df0bf9e0530140a1c47d4b5`; last anchor commit `f63c7cb` (head 1870) |
| records (blob sha256 at HEAD) | ASSESSMENT_v1_at_entry_1248 `37c1b6f9…d018` (only commit `026e2c0`); REASSESSMENT_v2_E2_at_entry_1249 `d4237a9e…e3d6` (`ef5cf74`); ASSESSMENT_v1_at_entry_1870 `ef30ea24…990c` and REASSESSMENT_v2_E2_at_entry_1870 `0ee41942…751d` (`869787a`); PROVIDER_DIAGNOSTIC `959b8058…148c`; EXECUTION_AUTHORIZATION `104710c6…127f`; EXECUTION_NOTES `3fdf8376…2121`; SUCCESSOR_PROPOSAL_ROUTE_OSS20B `22ca04ec…6917` |
| canonical comparison inputs | `reports/w8/arms/<role>/<arm>.json` read from the `92ee54d` blobs; `reports/w8/downstream/rewrite.json` `c95ec5f0…505e`; `reports/groupd/w8_recompute.json` `7fb52e0a…9e14`; historical ranking cache `33882c78…2e8b`; reproduction ranking file `307a016e…4c07` (156 rows) |

## 2. Method

I wrote and ran my own read-only scripts with the repository venv python. I imported only pure modules:
`ledger` file-state helpers, `gold`, `parsing`/`arms.parse_for`/`route_floor`, `metrics._seed`,
`scripts.w7s1_common.metrics`, and the assessment modules, the last only to reproduce the recorded records. The checks
were:

* the ledger chain hash by hash, and every anchor against the ledger and against git history;
* per cell, the file digests (result, raw, run and capture files against the END entry), freshness, provenance, a
  re-parse of every fresh and every historical raw output with the pinned parser, and the comparisons against the
  canonical record;
* hosted capture analysis and a full recomputation of the accounting from the protocol rules;
* **my own implementations** of macro-F1, mention-F1 (exact) and the mean `hop_recall_at_10`, with my own paired TOST
  written from the protocol text (2000 resamples; `random.Random(metrics._seed("tost","ROLE:ARM:split"))`; `d[100]`
  and `d[1900]`; strict ±0.02), cross-checked against `compare.tost_for_role`;
* the REWRITE preflights and scoring recomputed from the reproduction ranking file, the historical cache and
  `rewrite.json`;
* `assess()` and `reassess()` re-run at 1870, and on a truncated scratch copy of the namespace at 1248 and 1249.

## 3. Results of checks 1–10

### Check 1: ledger chain and anchors (verified)

* The chain verifies from genesis through all 1,870 lines. No line is torn.
* All 107 anchors verify. Each anchored head equals the sha256 of ledger line N, the `last_kind` matches, and the
  entry counts never decrease. The last anchor covers 1,870 (END).
* Git: the anchors file has exactly 107 commits, all on `p2/final-gate`, all ancestors of the tip, and none on any
  other ref. Each commit:
  * appends exactly one row (each version is a prefix of the next, so the file history is append-only);
  * changes only that file;
  * has the message `chore: anchor W8 reproduction ledger head N`;
  * records a head that matches the ledger.

  The working-tree file equals the last committed version.
* Every START and every END (43 + 43) is anchored at exactly its entry. Each START anchor commit is no later than the
  attempt's `process_started` CHECKPOINT, and each END anchor commit is no later than the next START (1 s
  granularity).
* The 50-item rule holds: at most 50 item checkpoints lie between anchors.
* The 30-minute rule is exceeded slightly: eight anchor intervals inside long local cells are an estimated
  30.2–32.0 min (finding A-2).
* The first CHECKPOINT of all 43 attempts carries `supplied_anchors` equal to that attempt's START anchor (commit and
  head) and to the latest preceding END anchor, or null for the run's first attempt.
* **Not verifiable by me:** whether, and when, each anchor was reported to the owner before the next model-bearing
  operation. Those reports were made in the executor's session; only the owner can compare the recorded
  `supplied_anchors` with the reports received.

### Check 2: E-3, START entry 1249 (verified, with a residual)

* Entry 1249 is `START cell:ROUTE:LLM:held_out` with attempt 1, `cause_of_previous` null and empty `raw`/`capture`
  baselines (0 lines, the empty sha256). It was written at 08:16:15 local and anchored by `550eb8c` (08:16:15+02:00,
  head `d909f853…`, changing only the anchors file).
* Entry 1250 follows it directly: the CHECKPOINT `process_started` of the ordinary run process (pid 16916), written
  at 13:04:33. It records `supplied_anchors` start=`550eb8c`/`d909f853…`/1249 and previous_end=`28c5477`/`d02cc8cb…`
  (END 1248), and the baselines re-verified as empty. No entry of any unit lies between them.
* **Attempt counting:** this is attempt 1. The cell ran once (END 1363, completed), with 0 resumptions charged.
* **Validity:** the test process produced no file and no CHECKPOINT, and made no call. All 110 model items are backed
  by `resumed:false` events and captured 200 responses of the ordinary run.
* **Provenance effect:** limited to the fact that the START was written by a pytest process rather than by the launch
  form. The START schema carries no pid or launch identity, so the ledger itself cannot show this. The attribution
  rests on the executor's E-3 report and on the anchor timing (A-3).
* The 4.8-hour open-START window also contained non-runner commits (`72cdd14`, `ef5cf74`) and the owner-authorized
  provider diagnostic (11:04Z). None of these touched the cell's files.

### Check 3: REWRITE preflights (verified)

For each arm (QWEN, OSS20B, LLM) I rebuilt every question's query from the frozen historical rewrites with the pinned
`parse_rewrite` and the w8_downstream rules, and computed `key = sha256(package_digest|query|)`. I then compared:

* the CHECKPOINT key against my recomputed key;
* the reproduction ranking row (by append position) against the CHECKPOINT top-10 and ranking50;
* the historical-cache entry's first 10 documents;
* `metrics()` recomputed from the fresh ranking, against the CHECKPOINT and against `rewrite.json`.

All three arms are comparable at **26/26 questions**. The keys, the ordered top-10, `hop_recall_at_10` and all other
metrics are identical, and there is no divergence even in ranks 11–50.

The three scoring passes also verify. Each END `per_question` equals `metrics()` recomputed from the 26 fresh ranking
rows. All 156 rows of the reproduction ranking file are accounted for. The QWEN fresh queries are identical to the
historical queries for 26/26 questions, OSS20B for 3/26 and LLM for 2/26. There was no fallback to the question in
either campaign.

### Check 4: the v1 and v2 assessments (verified)

* `assess()` at head 1870 reproduces `ASSESSMENT_v1_at_entry_1870.json` exactly (normalized JSON).
* `reassess()` at 1870 reproduces `REASSESSMENT_v2_E2_at_entry_1870.json` exactly.
* On a truncated scratch copy of the namespace:
  * v1 at 1248 reproduces `ASSESSMENT_v1_at_entry_1248.json` exactly (33 NOT_MEASURABLE).
  * v2 at 1249 reproduces every verdict (20 REPRODUCED, 13 NOT_MEASURABLE). Only its accounting block differs, and
    that is an artefact of my simulation: the ROUTE:LLM capture written later was kept.
* v1 is unchanged in git: each assessment record has a single commit.
* v2 differs from v1 only through check (i):
  * After removing the reason "N reproduction raw row(s) are copies of historical rows", the v1 reasons equal the v2
    reasons for all 33 cells.
  * The EXTRACT:LLM entry (0 byte-identical rows) is identical in v1 and v2.
  * 29 cells change verdict (23 to REPRODUCED, 6 to NOT_REPRODUCED). `attribution_problems` is empty.

### Check 5: the 20 local cells (verified)

For all 20 cells:

* There was one attempt, completed with no failures. START had an empty raw file.
* The result, raw, run and capture files equal their END digests.
* There is exactly one run file. Raw rows = `resumed:false` events, linked by position and item id, with
  `provider_ok` true everywhere and 0 `resumed:true` events.
* Every item CHECKPOINT grows the raw file by exactly one row of that item (floor items by 0), and its prefix digest
  verifies.
* The `weights_verified` CHECKPOINT precedes the first item CHECKPOINT, and its time precedes the first `model.called`
  timestamp.
* Item order equals the canonical order. The ROUTE floor items (2 per cell) recompute through `route_floor` to their
  recorded values.

**Exactness:** `(valid, value)` is identical on every item of all 20 cells (0 differing). Every raw text is also
identical, so these cells are **text-exact**, although the records label them "parsed-value exact" (A-6). Re-parsing
every fresh raw row with the pinned parser reproduces every fresh record, and re-parsing the historical rows
reproduces the canonical records.

### Check 6: hosted attempts, provenance and accounting (verified)

**Hosted attempts.** There were 868 HTTP attempts: **520 × 200, 345 × 429, 3 × 403**. There were no other statuses,
no exceptions and no attempt without an outcome. Every 200 response:

* returned `model` equal to the requested id;
* has a request model equal to the pinned id;
* has a non-null `id`, and the 520 ids are unique across the reproduction;
* carries usage.

| cell | attempts | 200 | 429 (tokens/requests) | distinct fp | request max_tokens |
|---|---|---|---|---|---|
| ROUTE:SLM_HOSTED_OSS20B | 3 | 0 | – (3 × 403) | – | 832 |
| ROUTE:LLM | 194 | 110 | 84 (56/28) | 35 | 832 |
| REWRITE:SLM_HOSTED_QWEN | 36 | 26 | 10 (0/10) | 3 | 256 |
| REWRITE:SLM_HOSTED_OSS20B | 44 | 28 | 16 (16/0) | 20 | 896 ×41, 2432 ×3 |
| REWRITE:LLM | 35 | 27 | 8 (8/0) | 18 | 896 ×34, 2432 ×1 |
| EXTRACT:SLM_HOSTED_QWEN | 54 | 31 | 23 (23/0) | 4 | 1152 |
| EXTRACT:SLM_HOSTED_OSS20B | 101 | 52 | 49 (49/0) | 31 | 1792 ×58, 3328 ×43 |
| EXTRACT:LLM | 59 | 32 | 27 (27/0) | 19 | 1792 ×57, 3328 ×2 |
| VERIFY:SLM_HOSTED_QWEN | 112 | 71 | 41 (0/41) | 7 | 160 |
| VERIFY:SLM_HOSTED_OSS20B | 118 | 72 | 46 (46/0) | 33 | 800 ×116, 2336 ×2 |
| VERIFY:LLM | 112 | 71 | 41 (27/14) | 31 | 800 |

The request `max_tokens` values equal the pinned gateway arithmetic in every case: the role answer budget plus the
overhead (128 for qwen, 768 for gpt-oss), and the role budget plus 3× the overhead for a truncation retry. Every
system_fingerprint is non-null.

**PROVIDER_FINGERPRINT_CHANGED** is set in all 10 executed hosted cells, including the three that reproduced. The
disposition is in A-8.

**Accounting.** I recomputed the accounting from the capture files with my own implementation of the V-14 rules:

* **Observed:** 392,997 tokens, USD 0.113766.
* **Bounded-unknown:** 348 attempts (345 × 429 and 3 × 403), 529,351.5 tokens, USD 0.214504. The output bound is
  the request `max_tokens`. The input bound is max(historical per-call input, fresh prompt) × R. **R = 1.10 for all
  three models**, because the largest observed ratio of fresh prompt tokens to historical per-call input is exactly
  1.000. No item lacked a bound.
* **Local CPU:** 7.454 h from the END totals.

These equal the v2 accounting exactly. With the diagnostic (246 tokens, USD 0.000059, outside the captures) the totals
are **922,594.5 tokens and USD 0.328329**, against ceilings of 1,484,398 tokens and USD 0.3462. Local CPU is 7.454 of
15.42 h. Bounded 429 charges are 65% of the hosted USD.

### Check 7: the unexecuted cells and the 403 cell (verified)

* **ROUTE:SLM_HOSTED_OSS20B:** one attempt, 3 × HTTP 403 (`PermissionDeniedError`, no provider error type or code),
  END failed with `authentication` ×3, level 1, `cell_not_measurable`, not retried. The raw file has 3
  `provider_ok:false` rows. It is NOT_MEASURABLE, correctly classified under the protocol's fail-closed class table.
* **EVIDENCE:SLM_HOSTED_OSS20B and EVIDENCE:LLM:** no ledger entry and no raw, run or capture file. They are
  NOT_MEASURABLE ("not run") because the USD headroom after the diagnostic is USD 0.01787.
  * The historical cost of EVIDENCE:LLM (USD 0.03496) exceeds that headroom outright.
  * The historical cost of EVIDENCE:OSS20B is USD 0.01664, which is below it. It would have fitted only with at most
    about two or three bounded 429 attempts, against the observed rate of 0.35–1.6 429s per item on the gpt-oss-20b
    cells. An F10 run stop part-way through the cell was therefore near-certain (A-10).

### Check 8: the seven hosted NOT_REPRODUCED cells (verified)

My own metric and TOST code, using the recorded item order, all n items (ROUTE floors included), the protocol seed
and the `stat_for(role, primary)` metric, reproduces the recorded numbers **to within 1e-12** and agrees with
`compare.tost_for_role`. REWRITE used the scoring END `per_question` against `rewrite.json`. The numbers are in the
35-cell table below.

### Check 9: causes other than model non-determinism or drift

* **(a) 429 handling and the source of the final raw.** For every hosted item:
  * the last outcome is a 200;
  * the record's `input_tokens` and `output_tokens` equal the sums of `prompt_tokens` and `completion_tokens` over the
    item's 200 responses;
  * `calls` equals the number of 200 responses;
  * the CHECKPOINT `response_ids` equal those responses' ids.

  The 0 mismatches mean no raw row came from a failed or truncated-and-aborted attempt. A 429 carries no generation.
  Disagreement is not associated with 429 retries: for example REWRITE:LLM disagrees on 8/8 items with a 429 and
  16/18 without, and ROUTE:LLM on 1/80 and 1/30. Truncation retries occurred in both campaigns at similar rates
  (EXTRACT:OSS20B items with calls > 1: 21 fresh, 24 historical).
* **(b) Completeness.** All 10 executed hosted cells have n items, 0 provider failures and complete runs.
* **(c) Parser.** Re-parsing every fresh raw with the pinned parser reproduces every fresh record (0 mismatches), and
  re-parsing the historical raw reproduces every canonical record. The disagreements are in the generations
  themselves:

  * **ROUTE:LLM:** 2 label flips, both away from the gold label (RT-B28 tool→graphrag, RT-C33 multimodal→clinical).
  * **VERIFY:OSS20B:** 1 item (VF-GPT-B-04-h2-P). It was historically empty after truncation (invalid) and is now a
    valid "yes", equal to gold.
  * **EXTRACT:QWEN:** 3 items with span-boundary or type differences (one added or merged span; two spans
    retyped).
  * **EXTRACT:OSS20B:** dominated by flips at the token-budget edge. 6 items went from valid to empty-after-truncation,
    6 from empty to valid, and the rest differ in span sets. 16 items are truncated in each campaign.
  * **EXTRACT:LLM:** 20 of 21 disagreements are span-set or type differences on valid outputs. One item was
    historically invalid (truncated, not JSON) and is now valid.
  * **REWRITE (OSS20B, LLM):** the rewrites are paraphrases, not empty or truncated outputs. All are valid in both
    campaigns, with no fallback. Token Jaccard against the historical rewrite has a median of 0.65 and 0.69 (minimum
    0.39 and 0.31), with similar lengths.
  * There are 0 order-only differences in EXTRACT.

  On the gpt-oss endpoints, completion (reasoning plus answer) token counts differ even when the visible answer is
  byte-identical: ROUTE:LLM 62 of 108 identical texts, VERIFY:LLM 32/71, VERIFY:OSS20B 20/70. qwen3.8-27b shows
  identical output token counts on 97/97 items in REWRITE and VERIFY, and 28/31 in EXTRACT.
* **(d) Provider identity.** The returned model equals the requested id on all 520 responses. The fingerprints vary
  widely within every cell (A-8). A historical fingerprint baseline does not exist.
* **(e) Assessment defects.** None found:
  * pairing and order equal the recorded order;
  * floors are included in n, agreement and payload;
  * the seed string is `ROLE:ARM:held_out`;
  * the REWRITE comparison value is `value_sha256` of the strictly parsed rewrite, as the protocol defines;
  * EXTRACT compares the typed span list, which is the parsed value;
  * the TOST statistic and indices follow the protocol text.
* **Request configuration.** The prompt tokens of every fresh item equal the historical per-call input tokens: the
  ratio is 1.000 for every model, and on all items where the historical call count was 1. So the messages are the
  same. `max_tokens` is as pinned. Temperature is not captured at the transport. It is fixed at 0 by the pinned
  `arms.py`/`spec.py` blobs, whose identity the ENDs record (A-14).

### Check 10: comparability (verified, with stated limits)

* **The same in both campaigns:** model ids; prompts (`prompts.py` blob pinned; identical prompt token counts);
  parser, harness and gateway code; temperature 0; role `max_tokens`; python 3.10.10, transformers 4.57.1, torch
  threads 6, `OMP_NUM_THREADS` unset.
* **Historical run commits:** the hosted W8 runs ran at `ee7756f`, `d2c0fc1`, `1dda59b` and `a268de0` (2026-10-01/02).
  They differ from `92ee54d` in the static_router package only by the GD-R3 type-ignore comments (`arms.py`) and the
  `_load_raw` resume filter (`harness.py`). Neither affects the request.
* **Unobservable:**
  * the historical groq SDK and httpx versions (fresh: groq 0.37.1, httpx 0.28.1);
  * any provider-side change of weights, quantization, kernels or serving between 2026-10-01/02 and 2026-10-20
    (protocol PROVIDER_DRIFT note);
  * whether gpt-oss outputs vary run to run within a single day. No historical replicate calls exist: no item has
    more than one provider-successful historical row.

## 4. The 35 cells

`pv` = parsed-value agreement; `d [lo, hi]` = TOST point difference and `d[100]`, `d[1900]`.

| cell | v1 (1870) | v2 (1870) | confirmed | key numbers |
|---|---|---|---|---|
| ROUTE:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 112/112 exact, text 110/110, 2 floors |
| ROUTE:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 40/40, text 38/38 |
| ROUTE:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 112/112, text 110/110 |
| ROUTE:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 40/40, text 38/38 |
| ROUTE:SLM_HOSTED_OSS20B:held_out | NM | NM | **NOT_MEASURABLE** | 3 × 403, authentication, level 1 |
| ROUTE:LLM:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** | pv 110/112 = 0.982; macro-F1 0.9036 vs 0.9208; d −0.0172 [−0.0403, 0.0000] |
| REWRITE:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 26/26, text 26/26 |
| REWRITE:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 26/26 |
| REWRITE:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 26/26 |
| REWRITE:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 26/26 |
| REWRITE:SLM_HOSTED_QWEN:held_out | NM (check i) | REPRODUCED | **REPRODUCED** (within margin) | pv 26/26; hop@10 0.7692 both; d 0 [0, 0] |
| REWRITE:SLM_HOSTED_OSS20B:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** | pv 3/26 = 0.115; 0.8269 vs 0.7885; d +0.0385 [−0.0385, +0.1154] |
| REWRITE:LLM:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** | pv 2/26 = 0.077; 0.7115 both; d 0.0000 [−0.0769, +0.0769] |
| EXTRACT:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 31/31, text 31/31 |
| EXTRACT:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 15/15 |
| EXTRACT:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 31/31 |
| EXTRACT:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 15/15 |
| EXTRACT:SLM_HOSTED_QWEN:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** | pv 28/31 = 0.903 (< 0.95); F1 0.5959 vs 0.5938; d +0.0021 [0.0000, +0.0053] (TOST passes) |
| EXTRACT:SLM_HOSTED_OSS20B:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** | pv 16/31 = 0.516; validity 21/31; 0.2840 vs 0.3297; d −0.0457 [−0.1825, +0.0896] |
| EXTRACT:LLM:held_out | NOT_REPRODUCED | NOT_REPRODUCED | **NOT_REPRODUCED** | pv 10/31 = 0.323; 0.6076 vs 0.5725; d +0.0351 [−0.0317, +0.1235] |
| EVIDENCE:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 132/132, text 132/132 |
| EVIDENCE:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 40/40 |
| EVIDENCE:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 132/132 |
| EVIDENCE:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 40/40 |
| EVIDENCE:SLM_HOSTED_OSS20B:held_out | NM (not run) | NM (not run) | **NOT_MEASURABLE** | not started (USD ceiling, E-5) |
| EVIDENCE:LLM:held_out | NM (not run) | NM (not run) | **NOT_MEASURABLE** | not started (USD ceiling, E-5) |
| VERIFY:SLM_LOCAL_MINICPM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 71/71 |
| VERIFY:SLM_LOCAL_MINICPM:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 40/40 |
| VERIFY:SLM_LOCAL_QWEN06:held_out | NM (check i) | REPRODUCED | **REPRODUCED** | 71/71 |
| VERIFY:SLM_LOCAL_QWEN06:tuning | NM (check i) | REPRODUCED | **REPRODUCED** | 40/40 |
| VERIFY:SLM_HOSTED_QWEN:held_out | NM (check i) | REPRODUCED | **REPRODUCED** (within margin) | pv 71/71, text 71/71; d 0 [0, 0] |
| VERIFY:SLM_HOSTED_OSS20B:held_out | NM (check i) | NOT_REPRODUCED | **NOT_REPRODUCED** | pv 70/71 = 0.986; 1.0000 vs 0.9889; d +0.0111 [0.0000, +0.0319] |
| VERIFY:LLM:held_out | NM (check i) | REPRODUCED | **REPRODUCED** (within margin) | pv 71/71, text 71/71; d 0 [0, 0] |
| ROUTE:SLM_HOSTED_QWEN:held_out | VERIFIED | VERIFIED | **VERIFIED** (Join 244/244, not re-executed) | — |
| EVIDENCE:SLM_HOSTED_QWEN:held_out | VERIFIED | VERIFIED | **VERIFIED** (Join 244/244, not re-executed) | — |

Totals:

* v1: 1 NOT_REPRODUCED, 32 NOT_MEASURABLE.
* v2 and confirmed: 23 REPRODUCED, 7 NOT_REPRODUCED, 3 NOT_MEASURABLE, 2 VERIFIED.

The confirmed classification of every cell equals v2. Under v1 the prerequisite is also NOT MET, so the verdict does
not depend on the E-2 ruling.

## 5. Findings

| id | severity | status | finding |
|---|---|---|---|
| A-1 | INFO | verified | The ledger chain (1,870), all 107 anchors, anchor-commit content, ancestry and append-only history verify. The supplied anchors in all 43 first CHECKPOINTs match. The owner-report timing is unverifiable by me (executor session). |
| A-2 | LOW | verified (times estimated) | The "at least every 30 minutes" anchoring is implemented at item granularity. Eight intervals in long local cells run an estimated 30.2–32.0 min. All of that evidence is anchored, and no reconciliation occurred, so integrity and verdicts are unaffected. It deviates from the protocol letter in the reviewed runner; a note for future runners. |
| A-3 | LOW | verified | E-3: START 1249 came from a pytest process and was consumed as attempt 1 by the ordinary run, with matching supplied anchors and empty baselines. There is no effect on outputs, attempt counts or validity. Residual: the START entry records no writer identity, so the attribution rests on the executor's report and the anchor timing. |
| A-4 | INFO | verified | All three REWRITE preflights are comparable at 26/26: exact keys, top-10, ranks 11–50 and all metrics. The scoring END `per_question` values equal my recomputation from the fresh rankings. |
| A-5 | INFO | verified | v1@1248, v1@1870 and v2@1870 reproduce exactly, and the v2@1249 verdicts reproduce. v1 is unchanged in git. v2 differs from v1 only in check (i), in 29 cells. |
| A-6 | LOW | verified | All 20 local cells are text-exact (every raw text identical), but the records label them only "parsed-value exact". The protocol's Wording permits, and the coverage report should state, "text-exact". No verdict effect. |
| A-7 | INFO | verified | Hosted provenance is clean: 868 attempts (520 × 200, 345 × 429, 3 × 403), all returned models = requested, 520 unique non-null ids, no unmatched attempt. Every item's raw row is the content of its last 200 response (tokens, calls and ids reconcile). |
| A-8 | MEDIUM | verified (disposition) | PROVIDER_FINGERPRINT_CHANGED in all 10 executed hosted cells (3–35 distinct values per cell), including VERIFY:QWEN, VERIFY:LLM and REWRITE:QWEN, which reproduced text-identically. **Disposition:** the fingerprint varies response to response (it appears to identify the serving backend), and it changes just as much in cells that reproduced text-identically, so a within-cell change is not evidence of a model change and is not material to any verdict. It does mean no constant backend configuration can be asserted within a cell, and drift relative to W8 remains unobservable (no historical fingerprints). It is escalated as an unresolved provider-identity uncertainty for the *cause* of the gpt-oss failures, not for the verdicts. |
| A-9 | INFO | verified | My recomputed accounting equals the recorded totals: observed 392,997 tokens / USD 0.113766; bounded-unknown 529,351.5 / USD 0.214504; R = 1.10 for every model (max prompt ratio 1.000); with the diagnostic, 922,594.5 tokens / USD 0.328329; local 7.454 h. All ceilings were respected. |
| A-10 | LOW | verified (projection) | E-5's statement that either EVIDENCE cell "would exhaust the ceiling" is a projection. It is certain for EVIDENCE:LLM (historical USD 0.0350 > headroom 0.0179). For EVIDENCE:OSS20B the historical cost (USD 0.0166) is below the headroom and fits only with at most about two or three 429s, so the risk of an F10 whole-run stop was very high. Not starting the cell and escalating is compliant (W-3, Cap definition). The classification is correct. |
| A-11 | INFO | verified | ROUTE:SLM_HOSTED_OSS20B is correctly NOT_MEASURABLE (3 × 403 `PermissionDeniedError`, level 1, never retried). The later 200 diagnostic on the same model after the network change is consistent with an access-path cause, but the protocol classifies by exception class only. A re-measurement needs the drafted, unratified successor W8R-S1 with a new runner pin and authorization. |
| A-12 | INFO | verified | The seven NOT_REPRODUCED cells are independently recomputed with my own metric and TOST code (protocol text, recorded order, all n, floors, seed); they match the recorded numbers and the repository implementation within 1e-12. No assessment defect: pairing, ordering, floors, the REWRITE `value_sha256` comparison and the EXTRACT span-list comparison are all correct, with 0 order-only differences. |
| A-13 | INFO | verified / hypothesis | **Established:** the inputs were identical (prompt tokens equal on every item; same model ids; pinned `max_tokens`); the parser is deterministic and reproduces both campaigns; the outputs come from successful calls; there is no 429 or truncation-retry artefact. The differences are in the generations. **Hypothesis (not established):** run-to-run non-determinism of the gpt-oss endpoints at temperature 0, versus a provider-side model or serving change between 2026-10-01/02 and 2026-10-20. Reasoning-length variation on most items, even when the answers are identical, supports non-determinism, but no same-day replicate exists to separate the two. |
| A-14 | LOW | verified | Temperature is not captured at the transport; only `max_tokens` and `model` are. Temperature 0 is established indirectly through the pinned module identity recorded at each END. |
| A-15 | INFO | verified | The contract file is local-only, excluded from git. Its sha256 matches the ratified value, but it has no tracked history. |

**No finding blocks or changes any verdict.** No versioned correction is proposed, because no assessment defect was
found.

## 6. Definitive prerequisite verdict

**`P2-PREREQ-W8-REPRO` / `p2_prereq_w8_fresh_reexecution`: NOT MET.**

* 7 cells are NOT_REPRODUCED, and those genuine failures alone decide the verdict.
* 3 cells are NOT_MEASURABLE (the 403 cell and the 2 unexecuted EVIDENCE cells).
* The verdict holds under v1 and v2 alike, and it would hold even if the three NOT_MEASURABLE cells were later
  measured and reproduced.
* Every one of the 35 final classifications in section 4 is confirmed.

## 7. Scientific discrepancy

**Which criteria failed, and by how much:**

| cell | agreement (≥ 0.95) | TOST (d[100] > −0.02 and d[1900] < +0.02) |
|---|---|---|
| ROUTE:LLM | passes (0.982) | lower −0.0403 misses by 0.020 |
| VERIFY:OSS20B | passes (0.986) | upper +0.0319 misses by 0.012; the single difference is a fresh *improvement* |
| EXTRACT:QWEN | fails: 0.903; at most 1 of 31 items may differ, 3 differ | passes [0.000, +0.005] |
| EXTRACT:OSS20B | fails: 0.516 | fails [−0.183, +0.090] |
| EXTRACT:LLM | fails: 0.323 | fails [−0.032, +0.124] |
| REWRITE:OSS20B | fails: 0.115 | fails [−0.038, +0.115] |
| REWRITE:LLM | fails: 0.077 | fails [−0.077, +0.077], although the point difference is 0.000 |

With n = 26–112, a single metric-relevant item flip already pushes `d[1900]` or `d[100]` beyond ±0.02. The protocol
states this stringency is intended.

**Roles and metrics affected:**

* gpt-oss-120b (LLM): ROUTE macro-F1, EXTRACT mention-F1 exact, REWRITE hop_recall@10. VERIFY reproduced.
* gpt-oss-20b (SLM_HOSTED_OSS20B): VERIFY macro-F1, EXTRACT, REWRITE. ROUTE is not measurable and EVIDENCE was not
  run.
* qwen3.8-27b (SLM_HOSTED_QWEN): EXTRACT agreement only. Its REWRITE and VERIFY reproduced text-identically.
* All 20 local cells reproduced text-exactly. No local role is affected.

**Established and unproven causes:**

* Established: identical inputs and code paths; a deterministic parser; complete runs whose outputs come from
  successful calls, with no retry, truncation or parsing artefact; and the returned model id equals the requested id.
  The discrepancies are in the hosted generations. They concentrate on the reasoning (gpt-oss) models and on
  long-output roles (REWRITE paraphrases; EXTRACT span sets, plus truncation-edge flips for gpt-oss-20b with
  1,792/3,328-token budgets).
* Unproven: whether the cause is within-day provider non-determinism (batching, kernels, replicas) or a provider-side
  model or serving change since W8 (2026-10-01/02). This cannot be determined from existing evidence: there are no
  historical fingerprints, no same-day replicates, and the historical SDK version was not recorded.

**Comparability.** Historical and fresh evaluations are comparable in everything the project controls: model ids,
prompts (identical token counts), parameters (temperature 0, pinned `max_tokens`), harness, parser and gateway code,
and the python and transformers versions. They are not comparable in what the provider controls, which is
unobservable.

**A separate prospective investigation is justified but not launched.** It would be a separately declared and
authorized study, for example k same-day repeated calls per item for gpt-oss-20b and gpt-oss-120b on the affected
roles, with fingerprint capture, to measure within-day agreement and TOST behaviour. It would characterize hosted
reproducibility for future acceptance criteria. It cannot retroactively change these verdicts or establish what the
provider served on 2026-10-01/02.

**Authority required for a different Phase-2 acceptance route.** The prerequisite is defined by the immutable
successor contract `MAO-P2-GD-S1@1.0.0`, and the protocol forbids re-tuning or reinterpreting it. Any different route
needs the owner, as the authority behind GD-R1, E-GD-2 and GD-S1, to issue a new versioned contract or ruling that
supersedes or amends the prerequisite, with an independent review. Examples:

* accepting hosted non-reproduction as a documented limitation;
* re-scoping the prerequisite to the local cells plus a hosted-variability characterization;
* re-deciding the W8 selections that depend on the hosted gpt-oss arms. This is the W8 acceptance authority's
  decision, because the protocol is separate from W8's selection rule.

Separately:

* running the two EVIDENCE cells needs the owner's authorization of a ceiling change (Cap definition);
* re-measuring ROUTE:SLM_HOSTED_OSS20B needs ratification and authorization of W8R-S1, with a new runner pin.

Neither could make the prerequisite MET while the seven NOT_REPRODUCED verdicts stand.
