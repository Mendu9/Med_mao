# DRAFT — successor execution proposal W8R-S1 for `cell:ROUTE:SLM_HOSTED_OSS20B:held_out`

Status: **PROPOSED, NOT RATIFIED, NOT AUTHORIZED.** Drafted under the owner ruling on E-1/E-2, item 4. Nothing in this
document authorizes any execution; the failed cell must not be executed again until this proposal (or a successor of
it) is explicitly ratified and separately authorized.

## 1. Why a new, prospective reproduction is justified

The original attempt (`cell:ROUTE:SLM_HOSTED_OSS20B:held_out`, attempt 1, ledger entries 417-422, END anchor
`d9a31df8bf995a57e4b1ee30f2b8c1518422a467`) produced **no model output**: all three HTTP attempts were refused by the
provider with status 403 before generation (captured outcomes; 0 observed tokens). The captured provider error type
and code are null, so the cause of the refusal is NOT established (E-1: account/project permission, or model access);
what is established is that no output was generated, so the attempt carries no reproduction evidence either way. Under the governing rules it is correctly and permanently
NOT_MEASURABLE in the original campaign (authentication failure, Failure precedence level 1; contract
`non_infrastructure_failure_retry: 0`). A successor would measure the same frozen question prospectively, once access is
restored, as a separately identified execution — not as a retry of the failed attempt.

## 2. What is measured (unchanged from the ratified protocol)

| item | value |
|---|---|
| role / arm / split | ROUTE / SLM_HOSTED_OSS20B / held_out |
| provider model id | `openai/gpt-oss-20b` (Groq), as pinned in `mao.benchmarks.static_router.spec` / `mao/providers/registry.py` at `92ee54d` |
| inputs | the 112 recorded item ids, in recorded order, of `reports/w8/arms/route/slm_hosted_oss20b.json` (`splits.held_out.items`); frozen gold; frozen prompts (`w8.route.classify`) |
| request configuration | the pinned harness and gateway path exactly as in the original campaign (temperature 0, role `max_tokens`, SDK retries, timeout, base URL recorded in the environment record) |
| comparison | the historical canonical record of that file |
| criterion | protocol 1.2.8 hosted criterion: parsed-value agreement >= 0.95 AND TOST equivalence within +/-0.02 (d[100], d[1900] of 2000 resamples seeded `metrics._seed("tost", "ROUTE:SLM_HOSTED_OSS20B:held_out")`); freshness (with check (i) as interpreted by ruling E-2), provenance (PROVIDER_DRIFT, PROVENANCE_MISSING, fingerprints) unchanged |

## 3. Separate execution and evidence identity

* Execution identity `W8R-S1-ROUTE-OSS20B`, its own hash-chained ledger and its own tracked anchors file, in a new,
  empty namespace (proposed `<cache>/w8/reproduction_s1/route_oss20b/` and
  `reports/groupd/w8_reproduction_s1/ledger_anchors.jsonl`), never the original namespace.
* **Implementation consequence:** the authorized runner (`48f8d0d`) has no namespace option — `default_paths()` and the
  anchors path are fixed. Running in a separate namespace needs a minimal runner change (an explicit namespace/anchors
  option), i.e. a new runner pin with L0/L1/L4, focused independent L3 and renewed execution authorization. A wrapper
  outside `scripts/w8_repro` is not viable: the loaded-module identity check would (correctly) record it as a pin
  mismatch.
* The original campaign's records are not touched: its ledger, anchors, capture of the three 403 attempts, run file and
  the NOT_MEASURABLE outcome stay as they are and are reported alongside the successor.

## 4. Budget and accounting (no implicit reset)

* Aggregate ceilings stay the contract's (15.42 local CPU wall hours, 1,484,398 hosted tokens, USD 0.3462) and are
  **cumulative across the original campaign and the successor**: the successor's accountant starts from the original
  campaign's totals (including the 4,762 bounded-unknown tokens of the three 403 attempts) and every later hosted cell.
* Resumptions: the original cell's resumption budget is NOT transferable. A resumption only continues the same pass
  after an infrastructure interruption; a level-1 failure is "never retried or resumed", so no budget is "left over".
  The successor needs its own explicitly authorized budget in a new, versioned execution contract (proposed: one pass
  plus at most 2 infrastructure resumptions, inside the cumulative ceilings). Any non-infrastructure failure in the
  successor is terminal (NOT_MEASURABLE).
* Every successor attempt, its tokens and cost are reported separately and in the combined totals.

## 5. Safeguards against reuse and repeat-until-pass

* Exactly one successor execution: one pass plus at most the 2 resumptions above. Its result is reported whatever it is
  (REPRODUCED, NOT_REPRODUCED or NOT_MEASURABLE); no second successor for the same cell may be proposed on the ground
  of its outcome.
* The successor raw file must start empty (first START baseline 0 lines) and every row must be provenance-linked to a
  fresh, checkpointed call (E-2 check (i)); no historical row, no row of the original attempt and no cached response is
  a source.
* Preconditions recorded before the first call: provider access established through approved provider controls
  (account, project, key permission for `openai/gpt-oss-20b`), with non-secret evidence; no extra hosted call made to
  probe permissions.
* Sequencing (F-13): changing the runner moves `runner_commit()` and would break the authorization gate and the module
  pins of any later original-campaign step. The runner change is therefore made only after the original campaign's last
  model-bearing or reconcile step, and after its coverage report and reassessment are recorded at `48f8d0d`.
* Pre-registration (F-14): before the first call, record the comparison digest (canonical record blob), the TOST seed,
  and the analysis exactly as in section 2.
* The successor is always reported alongside the original NOT_MEASURABLE, never in its place. It creates no precedent
  for the twelve untouched hosted cells: a 403 or any other level-1 failure there is NOT_MEASURABLE in the campaign and
  needs its own ruling. The E-2 provenance check applies from the successor's first START.

## 6. Combining the evidence — CONFLICT TO REPORT

The governing rules do not accommodate a re-execution or a substitution:

* Protocol 1.2.8, "The criterion as a whole": `p2_prereq_w8_fresh_reexecution` is met only if **all 33 cells are
  REPRODUCED**; "Any NOT_REPRODUCED or NOT_MEASURABLE cell leaves the criterion NOT MET and is escalated to the owner
  with its numbers; nothing is re-tuned."
* Contract `MAO-P2-W8R@1.0.1`: `non_infrastructure_failure_retry: 0`; stop-and-escalate: "any NOT_REPRODUCED or
  NOT_MEASURABLE cell ... escalate as the protocol states (no re-run, no re-tuning)".
* Protocol 1.2.8: "One pass per cell"; "No model or provider is substituted and no budget is reset".
* Contract `MAO-P2-W8R@1.0.1`: its scope (the 33 cells under protocol 1.2.8) and `material_replan_under_same_contract: 0`.
* Execution authorization: "A cell is never re-tuned, relaxed or silently repeated".
* Runner `48f8d0d`: `begin` refuses a cell that is NOT_MEASURABLE (an executed safeguard, not an incidental behaviour).
* Owner ruling E-2: the inference runner pin stays unchanged during remaining model execution.
* Previous owner directions exclude reopening the protocol.

So, under the documents as they stand, the original cell remains NOT_MEASURABLE and the prerequisite cannot be met by
the original campaign; a REPRODUCED successor result could not be counted toward it. `MAO-P2-GD-S1@1.0.0` is immutable,
so a combination rule cannot be made under it: it would have to come from the Phase-2 final-acceptance contract or an
equivalent recorded owner ruling, and it would be a rule change, stated as such. This proposal does not make that rule.
Options for the owner: (a) accept the prerequisite as NOT MET with the 403 cell documented as a provider-access failure
of undetermined cause; (b) a recorded rule change, in the final-acceptance authority, allowing a ratified,
independently assessed successor result for this single cell to be considered for the acceptance decision alongside
(never replacing) the original NOT_MEASURABLE; (c) other.

## 7. Review

Reviewed by P2-W8-E2-REV-1 (`reports/groupd/reviews/P2_W8_E2_REV_1.md`): **CONFLICT** under the ratified documents,
as section 6 states. This revision applies its corrections F-10 to F-14. The draft can go to the owner as a decision
proposal only, under a new, versioned execution contract; it is not ratifiable under `MAO-P2-W8R@1.0.1`.
