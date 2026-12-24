# Phase 3: consuming RE-1 over SSE

W10 / P2-15 · resolution R10 of MAO-P2-W10D4@1.0.0 · RE-1 = `mao.observability.run_event/1.0.0` (frozen in MAO-P2-GD@1.0.0)

Phase 3 streams execution progress to clients over server-sent events (SSE). It does this by
**transporting RE-1**, not by adding a second execution model. An event that RE-1 cannot express
is a schema change, which needs a successor of MAO-P2-GD. The transport has no extension point.

Reference projection: `mao/observability/sse_projection.py`.
Offline demonstration: `tests/observability/test_sse_projection.py`, which renders recorded runs
(a request-shaped fixture and an imported W7 benchmark run) into SSE byte streams, parses them
back, and validates the result.

## 1. Frame

One SSE frame per RE-1 event, in `seq` order:

```
id: <seq>
event: <RE-1 event type>
data: <canonical JSON of the projected event>

```

- **`id` is the event's `seq`.** A client that reconnects with `Last-Event-ID: n` receives
  exactly the events with `seq > n`, so nothing is skipped or duplicated
  (`project_run(..., last_event_id=n)`). A resumed stream carries no header frame.
- **`event` is the RE-1 type itself** (`run.started`, `retrieval.completed`, …), so clients
  subscribe by type. On the operator channel, a single `event: header` frame (with no `id`)
  precedes the events and carries the RE-1 header.
- **`data` is canonical JSON** (sorted keys, compact) on one line. RE-1 values are tokens, IDENT-1
  strings, numbers and booleans, so a newline cannot occur. `text/event-stream` is UTF-8.

The existing chat stream (`mao/api/sse.py`: unnamed `data:` token frames, `__meta__`, `[DONE]`)
is unchanged. Phase 3 adds the RE-1 stream next to it and must not reuse its unnamed frames for
run events.

## 2. Channels: what is client-safe

Every RE-1 event is content-free by construction: the writer refuses query, passage, answer and
patient text, and hashes of them. Channels therefore decide which **internals** a requester sees.
They are not a privacy boundary; RE-1 already is one.

| Channel | Events | Attributes |
|---|---|---|
| `operator` | all 22 | all. Lossless: `parse_stream` followed by `validate_run` reproduces the run exactly (tested). |
| `client` | `run.started`, `route.selected`, `rewrite.produced`, `retrieval.completed`, `expansion.applied`, `evidence.selected`, `tool.called`, `verification.completed`, `run.completed`, `run.failed`, `run.cancelled` | progress only: route; rewrite kind and count; retriever and result count; expansion kind; evidence count and **sources**; tool and ok; verifier and passed; terminal state and latency; failure class |

The client channel never carries scores or ranks, model or package identities, token counts or
costs, cache, retry, repair or fallback events, or checkpoint/replay keys. The allow-list is
`CLIENT_ATTRS`; a test asserts that none of those internals appear in the client byte stream.

Changing what a client may see is a change to `CLIENT_ATTRS` plus its test. It is never a change
to RE-1.

## 3. Ordering

- Frames go out in `seq` order. `seq` starts at 1 and has no gaps (the writer assigns it), so a
  client can detect a lost frame as a gap in `id`.
- `run.started` is first. A terminal event (`run.completed` / `run.failed` / `run.cancelled`) is
  last, and the server closes the stream after it. A run with no terminal event is still in
  progress, or it was interrupted.
- Live streaming needs no new code path. `RunWriter` already accepts any line sink, so a writer
  whose sink is `frame_line` emits the same frames, in the same order, as projecting the finished
  run (tested: `test_a_writer_with_an_sse_sink_emits_the_same_frames_live`).

## 4. Cancellation

- When a client disconnects, the request's owner records `run.cancelled` as the run's terminal
  event and stops work. The transport never synthesises a terminal event. Nothing may be emitted
  after `run.cancelled`: the writer refuses it (tested).
- `run.cancelled` carries no attributes. Why the run was cancelled is not an RE-1 field; if
  Phase 3 needs one, that is a schema change, needing a successor contract.
- Server-side abandonment (a timeout or a failure) is `run.failed` with a failure class
  (F1–F12) and a reason token, not `run.cancelled`.

## 5. What Phase 3 must build (not built here)

- The async execution that produces events while a request runs. W10 records a request's events
  in memory and writes the run once it finishes (`emit_trace_run`). Phase 3 attaches a streaming
  sink to the same recorder and writer.
- The HTTP route that serves the stream, its authentication, and the client channel's
  per-requester scoping (a client sees only its own run ids).
- Backpressure: a slow client must never slow execution. The W10 sink's bounded, non-blocking
  queue (drop and count) is the model to follow.
