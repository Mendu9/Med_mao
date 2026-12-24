# F4: identifier refusals at egress fail the request, without disclosure

**Status: INTEGRATED** into `phase/3-integration` with the combined candidate `8d3bec4` (local, not pushed).

* **Owner decision:** a genuine identifier-egress refusal at any optional sink fails the whole request.
* **Design:** `PROPOSED_P3_PRIVACY_DESIGNS.v0.1.0`, the F4 sections.
* **Branch:** `p3/f4`.
* **Commits:** `df204a4` (feature), `dc83ee0` (provenance and W8 identity declarations), `9aaf7dd` (review fix
  F4-1), `9875cd3` (declaration of the `finalize.py` pin).

## Change

* **`mao/trust/egress/gateway.py`:**
  * `IdentifierAtEgress(EgressRefused)` is raised by `authorise()`;
  * it carries closed categories only: `NAME`, `DATE_OF_BIRTH`, `RECORD_ID`, `CONTACT`, `ADDRESS` and
    `OTHER_IDENTIFIER`;
  * `RequestProtection.refusals` is the request-level refusal record;
  * the log line names the categories only.
* **`mao/api/protected_input.py`:** `identifier_at_egress()` builds the structured 422.
  * The body is `{code: IDENTIFIER_AT_EGRESS, categories, request_id, remedy}`.
  * No value, key or text is echoed.
* **`mao/api/invocation.py`:** `run_graph` answers the refusal with the 422 in three cases:
  * the refusal propagates;
  * the graph fails after a refusal;
  * the refusal is recorded but was swallowed by an agent.

  The check comes before finalisation, persistence, caching or any response.
* **`mao/api/finalize.py`:** after the memory write, `finalize_response` re-checks the refusal record.
  * That write is itself an egress, and it happens after `run_graph`'s check.
  * Both routes call `finalize_response` before metrics, traces, session persistence and the query cache.
* **`mao/api/sse.py`:** after headers are sent, a failure ends the stream with **one** terminal `event: error` frame,
  then `[DONE]`, and never a success trailer.
  * The frame is `{code: IDENTIFIER_AT_EGRESS | STREAM_FAILED, categories?, request_id, discard_partial}`.
  * `discard_partial` is true when tokens were already sent; the client must void them.
  * The log line records the exception type only.
* **`mao/api/main.py` is unchanged.**

## Tests (written first)

`tests/p3_privacy/test_identifier_refusal_responses.py`, 32 tests. They cover:

* the closed vocabulary and the category mapping;
* the 422 shape and its non-disclosure, in the body and in the logs;
* a propagated refusal, a swallowed refusal, and a failure after a refusal, on `/chat` and `/chat/stream`;
* a memory-write refusal on both routes, with no persist or cache call;
* the terminal stream frame, `discard_partial`, and the absence of a trailer after an error.

## Review

Independent privacy and API review:

* **First pass: BLOCKED on F4-1.** A refusal at the `remember_node` memory write was swallowed after `run_graph`'s
  check, and both routes answered 200.
* **Re-gate at `9875cd3`: F4-1 CLOSED.** Item 1 is PASS WITH NON-BLOCKERS.
  * The reviewer's probe now gives 422 on both routes.
  * The cache-hit path never reaches finalisation and serves only entries that passed every check.
  * There is no unchecked egress after `finalize_response`.
  * On `/chat/stream`, the `finalize_response` raise happens before any `StreamingResponse` exists.

## Deferred (non-blocking)

* **F4-3:** on `/chat/stream`, `emit_trace` and `_persist_session` run before the deferred raw-token call. A refused
  stream therefore leaves a success-looking audit row with an empty response.
  * The client still receives the terminal error, and no data leaves.
  * Owner: the F4 follow-up or the audit-trail owner.
* **F4-2:** detector kinds without a specific category map to `OTHER_IDENTIFIER`: SSN, PASSPORT, IBAN, MEDICARE,
  DRIVING_LICENCE, DEVICE_ID, IP_ADDRESS, URL and ORGANISATION. This is coarse, but safe and closed.
* **F4-4:** `raw_token_stream` catches `Exception` only. A `BaseException` in the producer would end the stream with a
  success trailer and no error frame.
