# W8 reproduction — Gate 1, M-4: hermetic default test selection (verification report)

Owner ruling: Phase-2 Gate 1 ("AUTHORIZE TARGETED REPAIRS AND PUBLICATION PREPARATION. NO MODEL EXECUTION
AUTHORIZED"), item 3. No production module, no accepted evidence, no assertion and no guard was changed. The
test-session guard `scripts/w8_repro/pytest_guard.py` stayed enabled for every run below and no prohibited operation was
reclassified as acceptable.

## 1. The original Join L4 comparator (kept, not erased)

| | commit | passed | failed | skipped | xfailed | deselected | record |
|---|---|---|---|---|---|---|---|
| Join reference (unguarded) | `9fbbd04` | 57,893 | 0 | 39 | 3 | 48 | `reports/groupd/L4_compare_9fbbd04.json` (unchanged) |

The comparator is the W3.5 item-level JUnit diff (local-only harness) against the W7-S1 acceptance JUnit
(57,161 passed / 39 skipped / 3 xfailed). The Join run declared 1 removal
(`tests.deploy.test_deployment_manifests::test_a_build_time_extra_is_named_by_exactly_one_module[pyarrow-mao.corpus.source]`)
and 733 added ids, every one passed; skipped and xfailed sets identical.

## 2. Guard-trip inventory (what the Join reference really did)

Running the Join default selection under the guard (`e065046`) tripped **159 times in 19 modules**; the guard raises at
the first prohibited operation of a test, so this is a lower bound of what the unguarded reference performed:

| operation | trips |
|---|---|
| query-encoder construction (`SentenceTransformer`, app start-up warm-up and dense read) | 119 |
| `QdrantClient` connected to the configured server (dense read leg, vector store, `/health`) | 26 |
| HTTP request to a non-loopback host (hosted Groq calls, live ingestion downloads) | 8 |
| DNS lookup of a non-loopback host (example domains, Redis, provider hosts) | 5 |
| transformers weights load (reranker warm-up) | 1 |

Modules (trips): `tests/api/test_ingest_requires_authorization.py` (24), `tests/api/test_chat_says_what_it_removed.py`
(18), `tests/agents/test_audio_transcript_is_protected.py` (16), `tests/api/test_caller_cannot_name_a_server_resource.py`
(15), `tests/api/test_oversized_input_is_refused.py` (14), `tests/api/test_a_refused_handoff_reaches_the_caller.py`
(11), `tests/trust/test_canonical_identifier_forms.py` (9), `tests/api/test_history_enters_the_protected_boundary.py`
(9), `tests/trust/test_events_and_notices_agree.py` (8), `tests/api/test_phi_never_reaches_the_provider.py` (8),
`tests/api/test_missing_ground_truth_is_not_a_zero.py` (7), `tests/trust/test_every_sink_is_authorised.py` (4),
`tests/api/test_ingestion_reads_no_caller_supplied_path.py` (4), `tests/api/test_cache_hit_is_audited.py` (4),
`tests/trust/test_residue_crosses_no_real_boundary.py` (2), `tests/app/test_health_panel_matches_the_api.py` (2),
`tests/api/test_no_raw_query_leaves_the_process.py` (2), `tests/api/test_retrieval_egress_carries_no_phi.py` (1),
`tests/agents/test_clinical_agent.py` (1).

Call-stack tracing (diagnostic plugin, not committed) attributed the trips to: model warm-up at app start-up (reranker,
encoder), hosted Groq calls with the configured key (domain classifier, clinical synthesis, GraphRAG, the health probe),
server Qdrant access (the dense read client also creates payload indexes, i.e. writes), live background ingestion
(Wikipedia, PubMed and knowledge-base downloads with Qdrant upserts), mem0 and Redis.

A 20th module, `tests/core/test_query_cache.py`, surfaced at `6f755a5`: it had passed only because an earlier tripped
test left `mao.core.redis_client`'s "unavailable" latch set for the rest of the session (order dependence). Once the
hermetic fixture restored that state after each module, the test resolved the configured Redis host and tripped. It is
now hermetic too.

## 3. The change

`tests/conftest.py` (commits `da2a8c6`, `c9bce5d`): an autouse, module-scoped fixture `hermetic_external` that acts only
for the 20 modules listed in `HERMETIC_MODULES` (every other module is untouched) and replaces exactly the external
seams, in process:

| seam | hermetic replacement |
|---|---|
| reranker warm-up | `MAO_DISABLE_RERANKER=1` (the app's own switch) |
| query encoder | a deterministic 768-d encoder (unit vectors from sha256 of the text) |
| server `QdrantClient` | the same class constructed `location=":memory:"`; cached dense/hybrid clients reset |
| live ingestion (Wikipedia, PMC, PubMed, knowledge bases) | recorders (the request path is exercised, nothing is fetched) |
| public example hosts in two fetch-policy cases | fixed public addresses for `example.com` / `example.org` (no lookup) |
| hosted Groq clients | real `groq.Groq` / `AsyncGroq` SDK clients whose transport refuses (`httpx.ConnectError`) |
| mem0 | `MAO_DISABLE_MEM0=1` |
| Redis | `redis_client` marked unavailable (the in-process cache fallback is used) |

The modules opt in by being listed, not by being edited: the Phase-1 corpora `tests/trust/*.py`, `tests/safety/*.py`
and `tests/guardrails/*.py` are registered evidence (`phase1-*-corpus` datasets, `tests/evallab/test_arenas.py`) and stay
byte-identical. A first variant that added a `pytestmark` line to each module (`da2a8c6`) changed four registered
`tests/trust` files and was caught by `test_phase1_corpus_is_registered_by_reference_and_unchanged`; `c9bce5d` restored
all twenty modules byte-for-byte.

## 4. Coverage differences (what these tests no longer exercise)

No assertion changed; every test keeps its meaning for the property it names (trust boundary, refusal, egress, audit,
authorization). What the hermetic run does not exercise, and the replacement that now covers it:

| previously exercised (unguarded) | now | related tests that remain (not a claim of equivalence) |
|---|---|---|
| hosted LLM success path through the app | provider-unreachable path (the app's degraded answer) | `tests/providers/test_gateway_*.py`; the live provider tests are `slow` and deselected by protocol |
| real Qdrant retrieval through the app | an empty in-process store | `tests/rag/` retrieval tests; W5-W7 accepted retrieval evidence (not re-run) |
| the real query encoder | a deterministic fake encoder | `tests/rag/test_embedding_registry.py` (pins only); W5 dense evidence (not re-run) |
| reranker warm-up at start-up | skipped | `tests/rag/test_reranker_revision_pin.py`, `tests/rag/test_reranker_fallback_comparability.py` |
| live ingestion side effects | recorders (authorization and path checks still run) | `tests/corpus/test_legacy_ingestion_retired.py` |
| Redis-backed query cache | the in-process cache | `tests/core/test_redis_client.py` (fakes) |
| mem0 memory | disabled | `tests/memory/` |

Proposed reviewed replacement: none is proposed. The "previously exercised" behaviours were never the subject of these
tests' assertions, and the success paths they reached depended on prohibited operations (a configured provider key, a
live cluster, network downloads). The independent review below examined whether any listed test lost its meaning.

## 5. New hermetic baseline

| | commit | passed | failed | skipped | xfailed | deselected | guard trips |
|---|---|---|---|---|---|---|---|
| hermetic L4 | `c9bce5d` (runner `6f755a5`) | 58,087 | 0 | 39 | 3 | 48 | 0 |
| hermetic L4, final | `47ffa75` (runner `58fec5c`) | 58,100 | 0 | 39 | 3 | 48 | 0 |

The final run (`reports/groupd/L4_compare_47ffa75.json`) shows the same comparison: no regression, identical skipped
and xfailed sets, the same declared removal, 940 added ids = the Join's 733 + 207 reproduction tests, all passed.

Comparison with the Join reference (same comparator, same baseline): `baseline_passed_now_not_passed` [],
`outcome_changed` [], `new_failures_vs_baseline` [], `candidate_failures` [], skipped set identical, xfailed set
identical, the same declared removal, 927 added ids = the Join's 733 + the 194 reproduction tests
(`tests/w8_reproduction`), all passed. Command: `HF_HUB_OFFLINE=1 pytest -p scripts.w8_repro.pytest_guard` with
`pytest.ini`'s `addopts` (`-m "not slow"`), all of `tests/`; no MAO API or UI server listening; record
`reports/groupd/L4_compare_c9bce5d.json`.

Intermediate run (kept for the record): `6f755a5` before `c9bce5d` — 58,085 passed, 2 failed (the two registered-corpus
checks above), 1 trip (`tests/core/test_query_cache.py`); both causes fixed by `c9bce5d`.

Zero unexplained failures, zero prohibited operations. Independent reviews: `reports/groupd/reviews/P2_G1_L3_4_delta_review_6f755a5.md` ("M-4 is satisfied") and
`reports/groupd/reviews/P2_G1_L3_5_delta_review_58fec5c.md`.

## 6. Notes

* The repository's `core.hooksPath` points to a directory that does not exist on this machine, so no git hook runs
  for any commit; none was bypassed.
* The read-only investigation of the external Qdrant cluster asked for by the same ruling is
  `reports/groupd/W8_REPRO_QDRANT_READONLY_INVESTIGATION.md`.
