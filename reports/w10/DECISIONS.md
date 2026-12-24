# W10 / D4 / P2-15: decisions

Contract MAO-P2-W10D4@1.0.0 (parent MAO-P2-GD@1.0.0), baseline `e653825`. These are the
interpretations W10 made inside the contract. None of them adds, renames or re-types an RE-1
field or event. Each one cites the code that implements it.

## W10-D1: RE-1 lives in `mao/observability`, stdlib-only, with no `mao.control` import

The package is on the request path, so it must not import `mao.control`, and nothing in it does.
`adapters.replay_key` re-derives `mao.control.trace.replay_key` rather than importing it, and
`test_adapters.py::test_replay_keys_equal_the_control_layer_definition` pins the two to the same
value. `mao/observability/sse_projection.py` (D8) lives here rather than in `mao/api`, so that the
observability package does not depend on the API layer.

## W10-D2: event attribute lists are a closed permitted set plus a required core

MAO-P2-GD lists each event's attribute keys and marks two of them optional (`ttft_ms?`,
`chunk_id?`). Read literally, every unmarked key would be mandatory. A source that does not record
a key could then not emit the event at all: a historical checkpoint has ranks but no fused scores,
and a hosted model has no IDENT-1 revision. The listed keys are therefore enforced as the **closed
set of permitted keys** (no other key can be written), and only a minimal identifying core is
required (`REQUIRED_CORE_ATTRS`, `RESULT_REQUIRED_CORE` in `run_event.py`). `expansion.applied`'s
"contribution counts" are admitted as further `n_<token>` integer keys. Tested in
`test_run_event.py::TestTheSchemaIsExactlyAsFrozen`.

## W10-D3: `torch_num_threads == 0` means "torch not loaded"

W7-R5 (resolution R8) requires a reason token when torch is not loaded, but RE-1's `environment`
has no field to carry it. torch never reports fewer than one thread, so `0` is an unambiguous
sentinel for "not loaded". The validator admits `0` only on `request` runs. Runs of the measuring
kinds (benchmark, experiment, evaluation, replay) must record a pinned count ≥ 1, because S1
requires one for anything whose numbers are compared (`validate.py`, `environment.py`;
`test_w7r5_thread_counts.py`). The sink never imports torch in order to read its thread count.

## W10-D4: historical imports state only what the records state

`mao/observability/importers.py` projects the tracked W4–W7S1 records into RE-1, in memory:

- **Code identity.** A record that names its producing `git_sha` keeps it, including `-dirty`.
  The W7S1 records name none, so they take the commit that first tracked them, with
  `dirty: true`: "not exactly this tree", never claimed clean.
- **Threads.** A record with no pinned thread count is **not imported**, because RE-1 would refuse
  it. `reports/w7s1/rerank/lists.json` is in this category; `NOT_IMPORTED` lists it with the
  reason. The W7S1 ablation run's count comes from its own S1 note ("serial, alone, threads 4",
  `ablation/latency.json`). OMP's own setting was not recorded and is written as `unrecorded`,
  as are an unrecorded Python version (`0.0.0`) and platform.
- **Terminal state.** A run gets `run.completed` only when its record covers every declared unit
  *and* has a latency to report. The W7S1 ablation lists record no execution latency, so those 14
  runs have no terminal event and show as `OPEN`.
- **Content.** Only identifiers, ranks, scores and counts are imported.
  `lists.json`'s `normalisation_terms` (query-derived text) is never read into a run, and a test
  asserts that it is absent. For graph arms, the hop node ids are reduced to counts.
- **No bulk files in Git.** Run files are rebuilt deterministically from the tracked records.
  `reports/w10/imported_runs.json` commits each run's id, event count, terminal state and the
  sha256 of its canonical lines (28 runs), and a test checks that a fresh import reproduces it.
  `scripts/w10_import_runs.py write` writes the run files to `MAO_RUN_DIR` for the explorer.

## W10-D5: the W7-R9 guard refuses on the name at the API and on the resolved target at the writer

The resolution is R6. The ingestion router refuses, with a 409 and before any work is scheduled,
a configured target whose name alone is protected: the served alias `mao_retrieval`, plain or
workspace-qualified, or an identity-addressed `__dx_`/`__hx_` replay. Every Qdrant write path
(`upsert` before its create-or-verify, and `drop_collection`) then resolves the name against the
cluster's alias listing and refuses three kinds of name:
- any alias;
- the target of any alias;
- the protected names above.

The Chroma writer refuses protected names (Chroma has no aliases). An alias listing that fails is
a refusal, **fail closed**, because a target that cannot be resolved cannot be shown not to be
served. `ProtectedTargetError` is a `VectorStoreError`, so it is typed and is never mistaken for a
transport failure. Tested against a store double and `QdrantClient(":memory:")`, with no cluster
write.

## W10-D6: W7-R10 re-checks on a TTL and immediately after a failed query

The resolution is R7. `check_serving` caches `(package digest, target)` for
`MAO_SERVING_RECHECK_TTL_S` seconds (default 300; an invalid, negative or NaN value falls back to
the default; `0` checks on every query). After a failed hybrid query it re-resolves at once. A
moved alias raises `PackageServingError`. A re-check that cannot itself run leaves the cache
invalidated, so the next query resolves again. Each resolution records `verification.completed`
(`retrieval.serving_alias`), and the degraded empty result records `fallback`
(`query_failed`). Results for a stable alias are unchanged (tested).

## W10-D7: the Run Explorer API is read-only and content-free

`mao/api/routes/runs.py` serves `GET /runs`, `/runs/stats`, `/runs/{id}` and `/runs/{id}/tree`,
with no other verbs. It follows the existing unauthenticated read-only `/eval` routes. This is
acceptable because every value it can return is an RE-1 value (ids, tokens, IDENT-1 strings,
counts, scores and timings), never content. Filter parameters must themselves be tokens or IDENT-1
strings, and a refused filter is not echoed back. A malformed run id never builds a path. A run
file that does not validate is counted, not served. **Router registration is Join-owned.**
Authentication and per-requester scoping are for Phase 3 to decide when this is exposed beyond
operators (see `PHASE3_RUN_EVENT_CONSUMPTION.md` §5).

## W10-D8: SSE is a projection of RE-1, with an operator channel and a client channel

The resolution is R10, and `PHASE3_RUN_EVENT_CONSUMPTION.md` has the details. Each frame is
`id = seq`, `event = RE-1 type`, `data = canonical JSON`. The operator channel is lossless. The
client channel is an allow-list of events and attributes. No async execution is built.

## W10-D9: explorer percentiles are nearest-rank and for inspection only

`explorer.percentile` is nearest-rank, with no interpolation, so it is deterministic. The UI
labels p50/p95 "inspection only – not S1 measurements". Every latency or resource number that a
decision cites comes from the Group-D Join's serial measurement window, not from here.

## W10-D10: the Run Explorer pages are standalone and are not added to the app navigation

`app/run_explorer/run_list.py` and `run_detail.py` run on their own (`streamlit run …`) and are
tested headlessly with `AppTest`. Adding them to `app/streamlit_app.py`'s navigation is
Join-owned.

## W10-E1: escalation. The read client's replay guard (`dense.py:91`) is not edited

The resolution is R6 (G7D-4): "the legacy client's replay guard compares the RESOLVED target".
That guard is in `mao/rag/retrieval/dense.py`. No Group-D owner owns that file, and W10's grant in
`mao/rag/retrieval/**` covers the W7-R10 serving-check cache only. Under the MAO-P2-GD conflict
rule, W10 stops and escalates instead of editing it.

- **Risk:** low. The guard is reachable only when `QDRANT_COLLECTION` names an alias or a served
  collection. A2 forbids that configuration, and the new W7-R9 ingestion guard now refuses it
  with a 409. In that case the read client would still add two payload indexes, through the
  alias, to the served replay.
- **Proposed change (for the owner the Join assigns):** in `_get_qdrant_client`, replace the
  substring test with
  `from mao.rag.vector_store import ProtectedTargetError, protected_target_reason`,
  then `try: skip = protected_target_reason(_qdrant_client, target.collection) is not None`
  `except ProtectedTargetError: skip = True`, then `if skip:` log and return without indexing.
- **Proposed test:** a `:memory:` cluster with `QDRANT_COLLECTION=mao_retrieval` gets no payload
  index on the `__hx_` replay.

## Join-owned changes (recorded, not made)

1. **`mao/api/tracing.py`: the RE-1 call site beside `emit_trace`.**
   - Bind a `RunRecorder` (`mao.observability.recorder.bind`) around each request's work, in the
     thread that does the work.
   - Install the retrieval observer once at startup (`mao.observability.retrieval_observer.install()`).
   - After `emit_trace`, call
     `mao.observability.sink.emit_trace_run(trace, recorder=…, started_at=…, identities={"package": package_identity(PROMOTED)})`.
     It never raises. `request_id` (`uuid4().hex`) is already the 32-hex trace id that RE-1
     request run ids need.
2. **`mao/api/routes/__init__.py` / `mao/api/main.py`:** add `mao.api.routes.runs.router` to
   `ALL_ROUTERS`.
3. **`app/streamlit_app.py`:** add navigation entries for `app/run_explorer/run_list.py` and
   `run_detail.py`.
4. **`mao/control/context.py`:** the Group-D context profiles that reference RE-1 runs
   (MAO-P2-GD J2).
5. **Serial measurement window:** measure the overhead of request-path emission (recorder,
   observer and sink) and the cost of the W7-R10 re-check. W10 produced no latency or resource
   numbers.
6. **W10-E1 above:** assign an owner for `mao/rag/retrieval/dense.py`, or authorize W10.
