# F4-3: a streamed request's audit records its real outcome

**Status: INTEGRATED** into `phase/3-integration` by local fast-forward to `6634f8e` (not pushed). See
`reports/p3/INTEGRATION_RECORD_6634f8e.json`. **F4-3-R1 below remains OPEN.**

* **Authority:** owner ruling "Phase-3 closeout and applicability re-gate" s.2 (repair), then "Applicability 0.1.4
  ratification and F4-3 integration" s.2 (integration gate).
* **Commits:** `28e576a` (fix and tests), `913a582` (provenance and W8 identity declarations), `ff984c6` (review
  findings 2-3), `f68d9fd` (R2 residual record), `e9e4360` (the F4-3-R1 test and this record), `6634f8e` (declares
  the Join-owned `main.py` and `tracing.py` changes to the W8 identity check).

## Change

* **Both stream generators report exactly one outcome when they end:** `completed`, `refused`, `failed` or
  `cancelled`. These are `raw_token_stream` and the verified `chunked_text_stream` in `mao/api/sse.py`.
  * `completed` is set only after the trailer has been yielded.
  * A refusal or failure is set before the error frame, so a later disconnect cannot override it.
* **`tracing.stream_audit`** is built in the route, with a copy of the request context. That copy carries the RE-1
  recorder and the run's start time.
  * It writes the trace and the RE-1 run once, with the terminal state: `SUCCEEDED`, `FAILED` or `CANCELLED`.
  * It adds a content-free flag: `stream_refused_identifier_at_egress`, `stream_failed` or `stream_cancelled`.
  * It persists the ChatSession row **only** for `completed`, and even when the trace store fails.
* **`trace_to_run` and `emit_trace_run`** take the terminal state. The default stays `SUCCEEDED`, so every earlier
  caller and record is unchanged.
* **F4-4 closed:** a `BaseException` in the producer is a terminal error, not a success trailer.

## Evidence

* **Tests:** `tests/p3_privacy/test_stream_audit_reflects_the_outcome.py`, 21 tests.
  * 18 were written before the fix, and 17 of them failed on the pre-repair code.
  * 3 were added later: 2 for review findings 2-3 (`ff984c6`), and 1 pinning F4-3-R1 (`e9e4360`).
* **Independent review: PASS WITH NON-BLOCKERS.** It found no path that records a refusal, failure or cancellation
  as success, or persists it as an answer. Findings 2 and 3 are fixed in `ff984c6`.
* **Integration gate:**
  * **Full guarded L4 at `6634f8e`:** 58,965 passed, 47 skipped, 5 xfailed, 0 failed, 0 guard trips.
  * **Compared with the `8d3bec4` L4:** 0 removed, 0 new failures, 0 outcome changes. The comparison is in
    `reports/p3/f4/L4_compare_6634f8e.json`.
  * **Final independent review:** READY WITH NON-BLOCKERS.
* **The `e9e4360` L4 failure:** its one failure was the W8 identity test. `main.py` and `tracing.py` were unchanged
  from the W8 campaign freeze until F4-3, so once F4-3 changed them they were reported whenever an earlier test had
  imported them. `6634f8e` declares both.
  * An earlier note attributed that failure to an uncommitted edit during the run. That explanation was wrong.

## OPEN: F4-3-R1, a stream closed before its body starts leaves no audit row

**Scenario:** the client disconnects after the route returns, but before the server requests the first body chunk.
The body generator never runs, so no outcome is reported and no trace, run or ChatSession row is written. The same
applies if the event loop stops before the async-generator finaliser runs.

**Risk disposition:**

| aspect | assessment |
|---|---|
| False success | **none**: nothing is recorded, so in particular no `SUCCEEDED`. |
| Disclosure | **none**: no data left the server, because no body chunk was sent. |
| Audit completeness | **gap**: a request that passed every refusal check has no terminal record. Request audit coverage is therefore **not complete**, and no claim of complete coverage is made. |
| Likelihood | low: a window of one event-loop turn between headers and the first chunk, or a process stop. |

**Pinned:** `test_open_a_stream_closed_before_its_body_starts_leaves_no_audit_row_and_never_a_success` fails if this
behaviour silently changes.

**Candidate fix, not in scope:** report `cancelled` from a `StreamingResponse` wrapper whose close hook runs whether
or not the body started. It needs its own test-first change, or formal acceptance under the applicable contract.
