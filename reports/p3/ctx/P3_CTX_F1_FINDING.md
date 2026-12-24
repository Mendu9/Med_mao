# P3-CTX-F1: sub-query retrieval threads run without the request's egress protection (HIGH, OPEN, not repaired)

* **Found by:** the independent privacy re-gate of 2026-10-28 (review item F4-2a), then confirmed and reproduced
  here.
* **Status:** pre-existing on `phase/3-integration` (`ba3161b`, and earlier).
* **Not repaired.** A privacy-control change needs its own authority (00_RULES).

## Defect

`mao/agents/graphrag_agent.py:127-129` retrieves decomposed sub-queries in parallel with a bare
`ThreadPoolExecutor().submit(retrieve, ...)`. `submit` does not copy ContextVars, so in those worker threads
`current_protection()` is `None`.

`gateway.authorise` runs the identifier assertion only `if protection is not None`. So every egress sink reached from
a sub-query thread, such as `authorise_vector_query` (VECTOR_STORE) and any web or scholarly fallback inside
`retrieve`, is authorised **without** checking for this request's identifiers. The run-scoped backstop is silently
off on that path.

* **Scope:** this is the only bare thread hand-off on an egress path.
  * `api/invocation.py` runs the graph through `contextvars.copy_context().run`, so it is correct.
  * The `main.py` `run_in_executor` jobs only persist or cache locally and reach no `authorise`.
  * The reranker is local.
* **Practical exposure:**
  * The sub-queries come from the decomposer over already de-identified text. An identifier reaches them only if the
    boundary missed it, and that is exactly the case the backstop exists for.
  * Today's dense leg sends a locally computed vector, not text, to the vector store. But the sink is authorised
    as text-bearing by policy (`authorise_vector_query`: "a deployment that turns on a remote host must not
    silently become an unguarded egress").

## Reproduction (`tests/p3_privacy/test_subquery_threads_carry_the_request_protection.py`)

* **Hermetic:** retrieval is recorded, and the LLM and web seams are stubbed. Offline guard: 0 trips.
* **Today:** `current_protection()` in both worker threads is `['NoneType', 'NoneType']`. The test is a strict xfail.
* **Detection proof:** with a context-copying pool substituted in-process (each `submit` runs through
  `contextvars.copy_context().run`), the same test **passes**.

## Proposed repair (needs a ruling)

* **The smallest fix:** submit `contextvars.copy_context().run(retrieve, ...)`, with one context per task, in
  `graphrag_agent`.
* **The general fix:** a tiny `mao.core.context.submit_with_context(pool, fn, ...)` used at every pool on a request
  path, plus a static test that no request-path module calls a bare `submit` or `Thread`.
* Either way the strict xfail flips. F4's `protection.refusals` route check then also sees refusals from these
  threads.

## Repaired and integrated (owner directive "Close critical Phase-3 boundaries" s.2)

* **Repair:** `p3/ctx-fix`. The fix is `ff56a8a`; the declarations are `87b5134` and `2cf199b`; the all-sinks test is
  `209b5ef`; the AST guard is `69ebfa6`. Integrated into `phase/3-integration` at `9220047`, together with R1.
* **Change:**
  * `mao/core/context_pool.submit_in_context` runs each task in its own copy of the submitting request's context;
  * graphrag sub-queries use it, and their failure log carries no query or exception text;
  * an **AST guard over all of `mao/`** fails on any new thread hand-off that is not through the helper or an
    allowlisted, justified site. It covers pools, `Thread`/`Timer`, `submit`/`map`/`starmap`, `run_in_executor`,
    `to_thread`, and bound `submit=` references.
* **Tests:**
  * copy-per-task, nested submissions, cancellation, exceptions, reused workers;
  * two concurrent synthetic requests, each seeing only its own protection;
  * the vector, web and scholarly sinks refusing inside a worker;
  * no identifier in the logs;
  * revert check: 5 tests fail with a bare `submit`.
* **Independent security review: PASS WITH NON-BLOCKERS.** Findings 1-2 (a narrow regex, unscanned packages) were
  fixed by the AST guard over all of `mao/`. Findings 3-6 were confirmed sink-free or low risk. The review found
  **no** request-path route to a sink with protection `None`.
* **Residual (non-blocking):** `mao/core/web_search.py` and `mao/rag/retrieval/pipeline.py` log query text at
  WARNING or DEBUG, after the identifier assertion has passed. This goes to log hygiene.
* **L4 at `9220047`** (worktree, Idle priority): 58,728 passed, 0 failed, 0 regressed, 0 guard trips.
