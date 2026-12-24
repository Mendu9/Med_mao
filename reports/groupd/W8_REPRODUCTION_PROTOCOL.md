# W8 model-arm fresh reproduction — protocol 1.2.8 (PROPOSED)

**Status: PROPOSED.** 1.1.0 (sha256 `30a34efa…849d`, commit `9b8233c`) was independently reviewed and found
ratifiable, but its text did not state three conditions of owner ruling GD-R1 (evaluation-code pinning beyond the
parser, preservation of the historical outputs, and a complete coverage report with an independent assessment
before Phase-2 acceptance), so it was **not** ratified under the ruling's bounded authority. 1.2.0 adds exactly those
clauses (marked *[1.2.0]*) and changes nothing else. 1.2.1 applies the wording findings F2–F4 of the independent
review of `af6a271` (marked *[1.2.1]*). *[1.2.2]* 1.2.2 resolves the findings R-1…R-13 of the fresh independent review
of 1.2.1 (committed blob sha256 `8097375d9a2a1cfd73249065e49362b57e012599f920f612276d6539e1c488cb`, NOT RATIFIABLE:
five blocking findings), under the owner's Gate-0 ruling of 2026-10-13 (authorize amendment, not ratification). Its
changes are marked *[1.2.2]*; they define, pin and account — the cell set, the criteria table, the thresholds, the
margin, α, the exactness requirement, the historical outputs and every W8 decision are unchanged. It needs an
independent review and owner ratification before any inference.
*[1.2.3]* 1.2.3 resolves the findings S-1…S-11 of the fresh independent review of 1.2.2 (commit `19bb159`, committed
blob sha256 `177c71343af001e56cc2cc2ac1a8e592972913cdfad1004d230f5a6b881491c6`, NOT RATIFIABLE: four blocking
findings, three owner decisions) under owner ruling P2-G0-R2 (2026-10-13), which decided S-5 (report and escalate),
S-6 (top-10 preflight) and S-7 (a separate execution contract). Its changes are marked *[1.2.3]*; the cell set, the
criteria table, the thresholds, the margin, α and the exactness requirement are unchanged. The reviews of 1.2.1 and
1.2.2 are in `reports/groupd/reviews/`; the owner rulings and the execution contract's identity are recorded in
`reports/groupd/W8_REPRO_EXECUTION_RECORD.md`. Execution additionally requires the ratified Phase-2 W8 reproduction
execution contract (Stop rule).
*[1.2.4]* 1.2.4 resolves the findings T-1…T-14 of the fresh independent review `P2-G0-REV-3` of 1.2.3 (commit `42acb54`,
committed blob sha256 `bdefe6f926b63161813bc009d78f2e47a36609188c322a3228c1765bb760a3c6`, NOT RATIFIABLE: three
blocking findings) under owner ruling P2-G0-R3 (2026-10-13). Its changes are marked *[1.2.4]*; they define failure
observation, failure classes, provenance and records — the cell set, the criteria table, the thresholds, the margin, α
and the exactness requirement are unchanged. The governing execution contract is now `MAO-P2-W8R@1.0.1` (successor of
the never-ratified proposal `MAO-P2-W8R@1.0.0`).
*[1.2.5]* 1.2.5 resolves the non-blocking findings U-1…U-12 of the fresh independent review `P2-G0-REV-4` of 1.2.4
(commit `4a656e2`, committed blob sha256 `22fb10c8255568d9e070d32ce760be15758def503de5954bc52f304f49e601a3`,
RATIFIABLE WITH NON-BLOCKING NOTES) under owner ruling P2-G0-R4 (2026-10-14): anchored attempt integrity and
reconciliation (U-1), the read-only boundary (U-2), status-free transport classes (U-3), Qdrant observation scope
(U-4), a single failure precedence (U-5, U-6), complete usage accounting (U-7), harness labels versus diagnosis (U-8),
graph identity (U-9), test selection and guards (U-10) and content-free diagnostics (U-12). Its changes are marked
*[1.2.5]*; the cell set, the criteria table, the thresholds, the margin, α, the exactness requirement and the budget
ceilings are unchanged. The execution contract `MAO-P2-W8R@1.0.1` is unchanged.
*[1.2.6]* 1.2.6 resolves the findings V-1…V-12 of the focused independent delta review `P2-G0-REV-5` of 1.2.5 (commit
`30b8a7f`, committed blob sha256 `b59e5939ce8530a353f93f71ca490e14598a3634f09b1460f54a942db42bf50c`, NOT RATIFIABLE: one
blocking finding, V-1) and records the owner decisions V-13 and V-14, under owner ruling P2-G0-R5 (2026-10-14): a
request-captured output bound and an evidence-based input bound for unknown usage (V-1), durable capture (V-2),
cause-based `APIConnectionError` classification (V-3), package-guard observation (V-4), single outcomes for the residual
cases (V-5), the Evaluation Lab and successor-record boundary (V-6), anchor reporting and the `START` baseline (V-7),
content-free capture and failure records (V-8), guard wording and child processes (V-9), the harness `run.failed`
label (V-10) and graph wording (V-12); V-11 concerns the records. Its changes are marked *[1.2.6]*; the cell set, the
criteria table, the thresholds, the margin, α, the exactness requirement, the model identities, the frozen inputs, the
resumption budget and the ceilings are unchanged. The execution contract `MAO-P2-W8R@1.0.1` is unchanged.
*[1.2.7]* 1.2.7 applies, verbatim from the review, the actionable criterion-neutral findings of the fresh focused
independent review `P2-G0-REV-6` of 1.2.6 (commit `76d319e`, committed blob sha256
`ce4cccb367d5991621c3759e0c5dbd727639db1e2e0f55165ba08dc745e30f39`, RATIFIABLE WITH NON-BLOCKING NOTES, 0 blocking), as
owner ruling P2-G0-R5 requires before the ratification request: W-1 (harness completion lines), W-2 (capture write
failures and capture-file integrity), W-3 (forward-looking ceiling check), W-4 (heartbeat-bounded CPU accounting), W-5
(enforced anchor reporting), W-6 (shared-file baseline), W-7 (no persisted log content), W-8 (repeated-id scope), W-11
(verdicts after a whole-run stop), W-12 (local `httpx` defects not infrastructure) and the editorial W-13, W-14. Its
changes are marked *[1.2.7]* (W-13 is an unmarked wording fix; W-2 and W-7 carry one clarifying phrase each beyond
the review's text).
*[1.2.8]* 1.2.8 resolves the actionable findings of the delta verification `P2-G0-REV-7` of 1.2.7 (commit `0286f1c`,
committed blob sha256 `77fe4f016124a12dcae4657d069d25227e381fe2b0e64b43af46e4c44a8309f4`, RATIFIABLE WITH NON-BLOCKING
NOTES, 0 blocking): X-1 (the heartbeat moves to its own per-process file outside the reconciled unit files, and its
thread is joined before `END`), X-2 (after an unflushable outcome the capture refuses every later attempt of the
process) and X-6 (the `httpx` local-defect exclusion stated once more). Its changes are marked *[1.2.8]*; nothing else
changed.
Revision history: 1.0.0 `686aa99`, 1.1.0 `9b8233c` (after the review of `a4c4ea2`), 1.2.0 `5f1fa78`, 1.2.1 `a707dc0`, 1.2.2 `19bb159`, 1.2.3 `42acb54`, 1.2.4 `4a656e2`, 1.2.5 `30b8a7f`, 1.2.6 `76d319e`, 1.2.7 `0286f1c`. Declared prospectively at the Group-D Join under owner ruling E-GD-2, before any additional model inference.
It takes effect only after owner ratification. The declaration point is the commit that introduces this revision
(`git log -1 -- reports/groupd/W8_REPRODUCTION_PROTOCOL.md`). No tolerance is declared for any run already made.
*[1.2.2]* Ratification cites this file's **committed git-blob sha256** (`git cat-file blob <commit>:reports/groupd/W8_REPRODUCTION_PROTOCOL.md | sha256sum`),
not a checkout digest. The immutable successor contract's protocol line (`MAO-P2-GD-S1@1.0.0`, "1.2.0 PROPOSED") is a
snapshot at authorization; later status is recorded *[1.2.6]* in `reports/groupd/W8_REPRO_EXECUTION_RECORD.md` and the
owner-authorization record (`SUCCESSOR_CONTRACT_MAO-P2-GD-S1.md` is accepted Group-D evidence and is not edited), never
by editing the contract.

**Separation from W8's selection rule.** The protocol decides only whether each cell *reproduces*. It does not use,
change or re-apply W8's selection rule (`mao/benchmarks/static_router/spec.py`). A re-application of the unchanged
rule to fresh outputs may be reported afterwards as a labelled sensitivity check; it is never a criterion and can
never change a W8 outcome or binding.

## Scope

The 33 cells marked `NOT_YET_VERIFIED` in `reports/groupd/w8_recompute.json` and listed in
`reports/groupd/E_GD_2_exception.json` (every W8 model arm × role × split except the two hosted cells already
re-executed exactly).
*[1.2.2]* (`w8_recompute.json` spells the status `FRESH_REEXECUTION_PENDING`; the 33 cells are its 33 coverage-matrix
rows with that status — 20 local, 13 hosted — and they equal `E_GD_2_exception.json` `not_yet_verified` exactly. The
2 `VERIFIED` cells, SLM_HOSTED_QWEN ROUTE and EVIDENCE held_out, are not re-executed and are reported.) The
`downstream-extract` runs of the model arms are not among the 35 model-arm results and are not re-executed.

## Held fixed (any change makes the cell NOT_MEASURABLE, never "adjusted")

Local SLMs: the pinned 40-hex weights revision and per-file sha256 (candidate manifest), dtype, torch threads 6.
*[1.2.4]* Hosted: the requested provider model id and the request configuration the pinned request path builds from
the role (messages from the role prompt, temperature, `max_tokens`). Provider **response** metadata — `id`, `model`,
`system_fingerprint` — is not held fixed: it is recorded per call and evaluated under PROVIDER_DRIFT, where a returned
`model` other than the requested id makes the cell NOT_MEASURABLE ((a)) and a `system_fingerprint` change is reported
and escalated ((c)) without by itself changing the numerical verdict. All cells: `prompts.py` sha256 and role prompt, temperature 0, the role's
`max_tokens`, the frozen gold digests, W8's strict parser. No provider substitution, prompt or parser change.

*[1.2.3]* **Local weight identity.** The candidate manifest is `manifests/candidates/model.openbmb--minicpm5-1b.json`
and `manifests/candidates/model.qwen--qwen3-0.6b.json` (Appendix A), which record the bytes and sha256 of every file
under `<cache>/w8/models/<model>/<revision>/` as downloaded on 2026-09-27/28, before the original runs; the directory
also carries a `W8_PINNED_REVISION` marker whose content, stripped of surrounding whitespace, equals the revision (as
`local_hf.load` reads it) *[1.2.4]*. Before a local run process makes its first `resumed: false` call, every file the
manifest lists *[1.2.4]* (README files included) is verified: its size and sha256 equal the manifest's. The directory holds no other file except README files, the marker and `.cache/`; in particular no
unlisted file a model or tokenizer loader could read. Appendix B gives the download-time Hugging Face etags (LFS etag
= sha256; non-LFS etag = `git hash-object --no-filters`) as corroboration only: the download metadata is reported,
never a substitute for the manifest and not required. A missing, extra or differing file, or a missing or differing
marker, makes the cell NOT_MEASURABLE (escalated; no re-download, no other revision). Local inference runs offline
(`HF_HUB_OFFLINE=1`, local files only).

*[1.2.2]* **Digest convention.** A pinned file's sha256 is that of its git blob content
(`git cat-file blob 92ee54d:<path> | sha256sum`), never of a checkout. For `prompts.py` this is
`8e33d54e0ae50fe72a00332f4f86999ac0ac46c163a87e5385fa06cccf4b3e47`; the `319605a6…7130` recorded in
`w8_recompute.json` is the same content in the CRLF working tree (`core.autocrlf=true`). A run on a CRLF checkout is
measurable when `git diff --quiet 92ee54d -- <path>` holds for every pinned path.

*[1.2.0]* **Evaluation code** is pinned to the W8 accepted candidate `1fcae88` plus the authorized Join delta GD-R3
(three import-type ignores, no behaviour change) — *[1.2.3]* i.e. their blobs at `92ee54d` in Appendix A, which
governs: `mao/benchmarks/static_router/{arms,parsing,metrics,harness,
selection,spec,prompts,gold,candidates,identity,records}.py`, `scripts/w8_downstream.py`, and the inference adapters
`mao/providers/llm/local_hf.py`, `mao/providers/gateway.py` and `mao/providers/registry.py` *[1.2.1]*. The run/compare
script and the TOST implementation are written, independently reviewed and committed **before** the first inference,
and pinned the same way *[1.2.1]*. All their sha256 are recorded before the run; any difference makes the run
NOT_MEASURABLE.

*[1.2.2]* **Complete pin set.** The pin set is the table in Appendix A — git blob sha256 at the frozen Join
`92ee54d4ec6744fa06aa8fe495ebed8056da5967`, with every change since `1fcae88` named (GD-R3 `66e201f` in `arms.py`;
W7-R10 `7db847a` in `mao/rag/retrieval/hybrid.py`; the Join's JC-1 downstream scores `28ee70f` in
`reports/w8/downstream/rewrite.json`). It adds to the list above: `mao/benchmarks/static_router/__init__.py`; the
hosted request path `mao/providers/llm/base.py`, `mao/providers/llm/groq_provider.py`, `mao/core/llm.py`,
`mao/core/retry.py`, `mao/trust/egress/*`; the ROUTE label set `mao/core/state.py`; the ROUTE floor
`mao/agents/router.py`, `mao/safety/policy.py`; artifact resolution `mao/artifacts/resolve.py`; the REWRITE scoring
path (see *REWRITE metric*); the frozen inputs (gold, evaluation set, judgments) and the historical comparison
records. Beyond the table, **every in-repository module the run process loads** must have the same git blob id as at
`92ee54d` *[1.2.3]* — except the newly authorized reproduction modules *[1.2.4]* (runner and attempt ledger,
provider-metadata and failure capture, REWRITE fresh scoring, comparability preflight and retrieval-observation
wrappers, comparison/TOST), which are pinned at the commit of their independent review (Execution order). Every
other loaded module is held to its `92ee54d` blob. *[1.2.3]* For each cell the run records
the path, the git blob id (`git hash-object <path>`, which applies the repository's line-ending normalisation and, for
unchanged content on a CRLF checkout, equals `git rev-parse 92ee54d:<path>`) and, separately, the on-disk sha256 of
every loaded in-repository module; a module that was not recorded, or whose blob id differs from its pinned blob
(`92ee54d`, or for the reproduction modules their review commit), makes the cell NOT_MEASURABLE. An on-disk sha256
that differs only by checkout line endings is not a difference.

*[1.2.2]* **Environment.** Recorded before the run and reported per cell: python, torch, transformers, tokenizers,
huggingface_hub, safetensors, numpy, groq, qdrant-client and the query-encoder library versions; `OMP_NUM_THREADS`,
torch thread count, dtype, `HF_HUB_OFFLINE`, platform; and the absolute artifact-cache root `<cache>` as resolved by
the pinned `mao.artifacts.resolve.artifact_cache_root` with the repository `.env` loaded (the historical root is
the original host's `HF_HOME`). *[1.2.3]* For REWRITE scoring and its preflight also: the `pronto` version, the sha256
of the graph file loaded by `mao.rag.retrieval.graph.load_graph`, and the query encoder's torch thread count. Where a
historical value exists (python 3.10.10, transformers 4.57.1, `OMP_NUM_THREADS`
unset, torch threads 6) a difference is reported beside the cell's verdict. A library difference is not itself a
verdict; it cannot make a cell pass and it is reported, never hidden.

*[1.2.0]* **Historical outputs are preserved:** the frozen raw outputs (`<cache>/w8/raw/**`, fingerprints in
`reports/groupd/w8_recompute.json`), the W8 arm results, run files and EXP-1 records are read only and never
overwritten; fresh outputs are written to a separate namespace (`<cache>/w8/reproduction/**`) and their own run files.
*[1.2.2]* The same holds for the historical ranking cache `<cache>/w8/downstream_rankings.jsonl` (sha256
`33882c78f8a2aa1e0080dc6fd709503c4938bc92eed98ed9ab0907fa8c022e8b`), `reports/w8/**` and `reports/groupd/**`.
*[1.2.5]* **Read-only boundary.** Immutable: every file under `reports/w8/**`, `reports/groupd/**` *[1.2.6]* and
`reports/w9/**` that exists at `92ee54d` (the accepted W8, Group-D and W9 Evaluation Lab evidence), except this
protocol file, which changes only by a new blob-digested revision before ratification; the historical cache files
above. Added, never replacing or regenerating an existing file, and only at these designated Phase-2 paths: the Gate-0
records (`reports/groupd/reviews/` review records, `reports/groupd/W8_REPRO_EXECUTION_RECORD.md`,
`reports/groupd/W8_REPRO_GATE0_FACTS.json`), *[1.2.6]* the Evaluation Lab import of the fresh runs, which adds new
record files only under `reports/w9/lab/imported/w8_reproduction/` (if the import would require changing an existing
Lab file, such as a shared index, it is not done and is escalated), the owner-authorization record
`reports/groupd/W8_REPRO_OWNER_AUTHORIZATION.md`, and the reproduction records under `reports/groupd/w8_reproduction/`
(the ledger anchors file `ledger_anchors.jsonl`, which is only appended to, and the coverage report). The Gate-0
records may be revised until ratification and are frozen at the ratification commit. A file of the
accepted evidence that is rewritten or regenerated, at any time, stops the run and is escalated. The sha256 of every
frozen raw-output file, of the ranking cache and the clean state of *[1.2.6]* the immutable set above (including
`reports/w9/**`) are verified before the first and after the last unit; any change stops the run and is
escalated. No function that writes to
those locations is called (in particular not `w8_downstream.score`, `w8_downstream._Retriever` or `harness.run_arm`
with a historical `raw_dir`).

## *[1.2.2]* REWRITE metric (hosted REWRITE cells)

REWRITE's primary metric is `hop_recall_at_10` (`spec.py`), measured downstream through the served package. The
recorded value of each held-out question is the per-question `hop_recall_at_10` of that arm in
`reports/w8/downstream/rewrite.json` (`arms.<ARM>.per_question`, 26 questions), written by the Group-D Join's JC-1
scoring (`28ee70f`) after the W7-R10 retrieval change, i.e. with the pinned retrieval code. A fresh rewrite is scored
exactly as `scripts/w8_downstream.py score` scores that arm at `92ee54d` (query construction from the strictly parsed
rewrite, its fallback to the question for an invalid or failed rewrite, the same extra terms), using only the pinned
functions `scripts.w7s1_common.control_retriever`, `load_judgments` and `metrics` with the frozen evaluation set
(`reports/w7s1/evalset/evalset.json`, evalset sha256 `435b668f…0811`) and judgments
(`reports/w7s1/judgments/judgments.jsonl`).

* **Package guard.** Retrieval is read-only through the accepted promoted package: `w8_downstream.package_state()`
  must satisfy `w8_downstream._assert_unchanged` — package digest
  `b00a8ef71ab0de664b2aab0c49f6d9e6d0ee3e8fdb7986207d55429f62f5af25`, combined manifest checksum
  `bc697902016a55e1f4183f973b8d5db12d10d33a468c31de1b755afaa574eb52`, alias `mao_retrieval` resolving to the package
  collection `mao_knowledge__hx_73380376ef0e`, `PROMOTED_POLICY` None — before the first REWRITE preflight or scoring
  *[1.2.6]* and after the last REWRITE scoring. A guard failure is handled by *Failure precedence* *[1.2.5]*: a digest, checksum, alias-target or policy
  mismatch fails closed (every hosted REWRITE cell whose scoring the guard brackets is NOT_MEASURABLE, escalated, never
  retried); an alias that could not be read because of an infrastructure cause (`alias_target` =
  `unreadable:<exception>`, with a timeout, transport or 5xx cause observed by the runner's `get_aliases` wrapper per
  *Failure classes*) is a recoverable retrieval infrastructure failure, charged as stated there.
* *[1.2.3]* **Scoring-path comparability preflight.** Before any fresh rewrite is scored, the recorded per-question
  values of each hosted REWRITE arm are recomputed from its frozen raw rewrites (read only) through the same path.
  For each of the 3 arms and each of its 26 historical questions: the recomputed ordered top-10 document list must
  equal the first 10 documents of the historical cache's entry for the same key, and the recomputed per-question
  `hop_recall_at_10` must equal the recorded value exactly. Otherwise the scoring path is not comparable and that
  arm's REWRITE cell is NOT_MEASURABLE *[1.2.5]* (a completed preflight that is not comparable is a result, not a
  failure: it is never resumed or repeated). Differences beyond rank 10 and in the other recorded metrics are recorded and
  reported, never a failure of this precondition. The preflight establishes only that the frozen scoring path still
  reproduces the historical scores of the historical rewrites; it does **not** require fresh rewrites to reproduce
  historical metrics — fresh rewrites are scored under the same frozen procedure and then subjected to the declared
  comparison (Criteria). It is model-bearing retrieval, so it runs only after ratification of this protocol and the
  execution contract, under the serial rule and the resource accounting. *[1.2.4]* It runs only with the
  independently reviewed reproduction modules (Execution order) and records its environment and loaded-module digests
  as a cell does. Its unit is the **arm**: there are three preflight units (SLM_HOSTED_QWEN, SLM_HOSTED_OSS20B, LLM),
  run one at a time, each belonging to that arm's hosted REWRITE cell.
* **Fresh namespace.** All rankings computed for the reproduction are computed fresh and written only to
  `<cache>/w8/reproduction/downstream_rankings.jsonl`; the historical cache is read only as comparison data and is
  never a lookup source for a fresh rewrite. Fresh per-question scores are written only to
  `<cache>/w8/reproduction/` and the reproduction report.
* *[1.2.4]* **Retrieval integrity (positive observation).** The frozen path can fail without raising:
  `hybrid.native_hybrid_search` returns an empty list when the vector-store `query_points` call raises,
  `graph._expand_query` returns the un-expanded query when expansion raises, and `load_graph` returns an empty graph
  when its file is missing or `MAO_DISABLE_GRAPH` is `"1"` *[1.2.6]*. Inspecting the ranking alone cannot detect all of these, so
  every scoring process (preflight and fresh scoring) positively establishes, for every query it scores, that the
  required operations completed:
  1. before its first query *[1.2.5]*: the graph is enabled exactly as the pinned `load_graph` decides it
     (`MAO_DISABLE_GRAPH` is not `"1"`; any other value or absence is the frozen code's enabled state, so no stricter
     condition is added), the file it loads (`cfg.data_dir / "entity_graph.json"`) has the git blob id of
     `mao/data/entity_graph.json` at `92ee54d` (`git hash-object --path=mao/data/entity_graph.json <file>` =
     `28c402dcddb5627a4f8fadc02eaab3a107609603`; content sha256 `24a5cc2b0f7402e6b182d31e05c427100ebcd96849dc9afb5cc9eff25029ff57`),
     and the loaded graph has more than 0 nodes. This is an input-identity check, not a criterion; the executor also
     verifies the environment and the file before launching the process;
  2. per query: the expansion step ran to completion — within that `_expand_query` call `load_graph` returned
     normally a graph with more than 0 nodes and `mao.rag.ontology_loader.build_synonym_map` returned normally (its
     size is recorded; an empty map is the frozen procedure's own outcome, not a failure), and no
     `Ontology query expansion failed` record was emitted by `mao.rag.retrieval.graph` (the two retrieval loggers are
     set to emit DEBUG records to the observing handler; this changes no retrieval result);
  3. per query: exactly one vector-store `query_points` call was made by `native_hybrid_search` and it returned
     normally with at least one point; no `native hybrid search failed` record was emitted by
     `mao.rag.retrieval.hybrid`, and no `fallback` event was recorded;
  4. per query: the resulting ranking is non-empty.
  These are observed only by the reviewed reproduction modules, outside the pinned files: pass-through wrappers around
  the vector-store client's `query_points`, around the module attributes `mao.rag.retrieval.graph.load_graph` and
  `mao.rag.ontology_loader.build_synonym_map` (resolved at call time by the pinned code), a log handler on the two
  retrieval loggers, and a bound recorder for `fallback` events. A wrapper passes the same arguments through and
  returns the same value or re-raises the same exception object; it never changes retrieval, the promoted package,
  the alias, the historical cache or any Qdrant state. Their pass-through equivalence and their detection of each
  failure are proven by deterministic fault-injection tests (Execution order): vector-store failure returning `[]`;
  swallowed expansion failure; failed graph load (missing file, `MAO_DISABLE_GRAPH`, 0 nodes); missing or empty
  ranking; and a successful retrieval without fallback, which must pass.
  *[1.2.5]* **Qdrant observation scope.** The pinned code reaches Qdrant through two clients — the hybrid leg's cached
  client (`hybrid._read_client`) and the client `w8_downstream.package_state` constructs itself — so the wrappers are
  installed on the class methods `qdrant_client.QdrantClient.query_points` and `qdrant_client.QdrantClient.get_aliases`
  (instance-level wrapping would miss one of them). They are installed by a context manager that wraps exactly one
  preflight unit, scoring pass or package-guard check *[1.2.6]* inside its process, records the original methods, and restores them in a `finally` clause
  on every exit path (normal, exception, interruption); no other code runs inside it. The `fallback` recorder is a fresh
  `mao.observability.recorder.RunRecorder` bound with `mao.observability.recorder.bind` around each query, and a query's check 3 also
  requires that recorder's `refused` and `dropped` counts to be 0. No ranking is read from any cache, the reproduction
  namespace included: each scored query is retrieved once in its pass. Tests with a fake client class (never a real
  Qdrant) prove: identical arguments, return values and exception objects with and without the wrappers; detection
  of a `query_points` exception that the pinned `native_hybrid_search` swallows into `[]`; detection of a failing
  `get_aliases` inside `package_state`; and restoration of the original methods after normal exit and after an
  exception.
  *[1.2.5]* **Content-free diagnostics.** Retrieval observation, including the DEBUG log handler, persists only
  content-free structured diagnostics: question id, unit, logger name, level, the message template (never the
  formatted message), call and point counts, exception class, HTTP status and `.source` class, graph node count, synonym
  map size and digests. Query, rewrite, prompt or passage text, credentials and request payloads are never written to
  a record, a ledger, a log file or the report; a formatted log message is discarded after it is classified.
  *[1.2.6]* The same holds for the hosted capture and the failure wrappers: they persist only exception class, HTTP
  status, `__cause__`/`.source` class, provider error `type`/`code`, response `id`/`model`/`system_fingerprint`,
  `usage`, the request's `max_tokens` and timings; never headers, credentials, request or response bodies, or an
  exception message (a message may be kept only as its sha256 and length). Raw model outputs stay only in the
  reproduction raw files under `<cache>`, as the W8 harness already keeps them, never in Git.
  *[1.2.7]* No model-bearing process persists a formatted log record. Only the content-free handler is attached,
  propagation from the `mao`, `groq`, `httpx` and `httpcore` loggers to any other handler is disabled, and a process's
  stderr is not persisted. `GROQ_LOG` is unset and LangSmith tracing is disabled (`mao.core.llm._LANGSMITH_ENABLED` is
  False, i.e. `LANGSMITH_API_KEY` absent from the process environment); both are recorded in the environment record.
* *[1.2.4]* **Retrieval failure classes.** *[1.2.5]* Every retrieval-side failure — a failed check 1–4, a guard
  failure, a crash of a preflight or scoring process — is classified and charged by the single rule *Failure
  precedence* (Recovery budget); no other section assigns it an outcome. A preflight or scoring pass with a retrieval
  failure is never scored or declared comparable until its failed and unvisited questions have been recomputed
  successfully within the budget. Each arm's REWRITE cell has a single budget of 2 resumptions shared by its model
  passes, its preflight unit and its fresh-scoring pass. A whole preflight is never repeated, and a failure is never
  charged to another arm.
* The retrieval query encoder is a model-bearing process (serial rule, resource accounting below). Local REWRITE cells
  are compared on parsed values only and need no retrieval.

## Criteria (per cell)

| cell kind | REPRODUCED iff |
|---|---|
| local SLM (greedy, fixed threads/dtype) | parsed value identical on **every** item, and structured validity identical |
| hosted (temperature 0, provider-side batching) | parsed-value agreement ≥ 0.95 **and** the primary-metric difference fresh − recorded is shown equivalent within ±0.02 absolute by a TOST (two one-sided paired-bootstrap tests, α = 0.05 each, W8 bootstrap settings) |

*[1.2.2]* **Items.** A cell's items are exactly the `item_id`s, in order, of `splits.<split>.items` in
`reports/w8/arms/<role>/<arm>.json` at `92ee54d` (n in the coverage matrix; *[1.2.3]* the local ROUTE, EXTRACT,
EVIDENCE and VERIFY tuning cells are W8's declared subsample (`subsample` true); the local REWRITE tuning cells cover
all 26 tuning questions (`subsample` false)). That record is the historical canonical comparison record: per item
`valid`, `value` (REWRITE: `value_sha256`), `provider_ok`, `floor`, `truncated`. In each ROUTE cell the 2 items decided
by the deterministic floor (hence raw `rows` = n − 2) are recomputed by the pinned `arms.route_floor`; they count in n,
in the primary metric (as in W8) and in agreement, and their recomputed value must equal the recorded one.
*[1.2.3]* A floor item counts as an evaluated item and in agreement, never as a fresh model call (it needs no
`model.called` event or response id); a recomputed floor value that differs from the recorded one makes the cell
NOT_MEASURABLE (pin failure).

*[1.2.2]* **Parsed value and validity.** An item's parsed value and validity are the `value` and `valid` the pinned
arm and harness produce from the fresh raw output (REWRITE: `parse_rewrite(raw).value`, compared through
`value_sha256`, both None for an invalid rewrite). *Local:* "identical on every item" means fresh
`(valid, value)` = recorded `(valid, value)` for every one of the n items (per item, not as a rate). *Hosted:*
parsed-value agreement = (number of the n items whose fresh `value` equals the recorded `value` and whose fresh call
succeeded *[1.2.3]* or which the floor decided) / n — the measure used for the 244/244 precedent.

*[1.2.2]* **Provider failures never agree.** An item whose fresh call failed (`provider_ok` false, including an
exhausted retry, an egress refusal or a local runtime failure) never counts as agreeing, as reproduced or in a TOST
payload, even when the recorded output was invalid. A cell that still has such an item after the recovery allowed
below is NOT_MEASURABLE.

*[1.2.2]* **TOST construction.** Per hosted cell: resample the n item indices with replacement 2000 times (W8
`BOOTSTRAP_RESAMPLES`) with `random.Random(metrics._seed("tost", "<role>:<arm>:<split>"))` (W8 `SEED` 20260927;
*[1.2.4]* role as in `spec.ROLES`, e.g. `ROUTE`; arm id as in `spec`, e.g. `SLM_HOSTED_QWEN`; split `held_out`), the
same indices for fresh and recorded *[1.2.3]* (resample k = 1…2000 is `[rng.randrange(n) for _ in range(n)]`, drawn in
sequence from that one generator, with fresh and recorded statistics computed on resample k before resample k + 1 is
drawn, exactly as in `metrics.paired_bootstrap`). Statistic: W8's primary metric of the role on the resampled items —
`harness.stat_for(role, primary_metric)` over `harness.payloads(...)` of the records; REWRITE: the mean per-question
`hop_recall_at_10`. d = statistic(fresh) − statistic(recorded); the 2000 values of d are sorted ascending (indices
0…1999). The two one-sided tests at α = 0.05 each are the 90% two-sided percentile interval: lower = d[100]
(`int(0.05 × 2000)`), upper = d[1900] (`int(0.95 × 2000)`), W8's index convention. Equivalent iff lower > −0.02 **and**
upper < +0.02 (strict). W8's `CONFIDENCE` 0.95 (a 95% interval) is not used for the TOST. The point difference and
both bounds are reported.

*[1.2.1]* **Wording.** "Exact" is reserved for identical parsed values (and, where reported, identical text). A hosted
cell that is REPRODUCED by the agreement and TOST criteria is reported as *reproduced within the declared equivalence
margin* and is never described as exact.
*[1.2.2]* "Exact" is always qualified: **parsed-value exact** when every `(valid, value)` pair is identical;
**text-exact** only when every raw text is also identical. Every cell reports separately: parsed-value agreement,
structured-validity agreement, provider failures, and raw-text agreement (fresh raw text vs the latest
provider-successful historical raw row per item, read only).

Small cells make the TOST hard to pass; that is intended — an underpowered cell is NOT_REPRODUCED and escalated,
never passed by default. Exact-text match rate is reported for every cell but is not a criterion.

*[1.2.2]* **PROVIDER_DRIFT.** The original W8 runs recorded no provider-reported model or version field (raw rows hold
only the item, the text and the call record; `reports/w8/reachability.json` records model-id liveness only), so
**provider-side drift relative to the original runs is unobservable**; every hosted result states this. For every
fresh hosted call the reproduction runner captures from the provider response object — without changing the request
or any pinned module — the response `id`, `model` and `system_fingerprint` (null when absent). If this cannot be done
without modifying a pinned module, the run stops and is escalated. *[1.2.4]* Every HTTP attempt is captured (its
status; for a successful response its `id`, `model` and `system_fingerprint`); an item's response id is that of the
response whose content became its raw text (after a gateway truncation retry: the retry's response), and all of the
item's ids are reported. The capturing client keeps the timeout, SDK retry count and base URL of
`mao.core.llm._get_groq_client()`, which are recorded in the environment record; SDK-internal retries are attempts of
one call and are counted. *[1.2.5]* **Usage capture.** The capture sits at the HTTP transport of that client, so it
sees every attempt the SDK sends — first attempts, SDK-internal retries, `with_groq_retry` repetitions and the
gateway's truncation retry, whether they succeed or fail — and records for each its status and, when the response
carries it, `usage` (prompt and completion tokens) as **observed** usage. An attempt whose usage is not reported
(a failed, timed-out or interrupted attempt) has **unknown** usage, which is never counted as zero and is charged for
ceiling enforcement at a bound *[1.2.6]*:
* **Output (a hard cap).** The `max_tokens` of that attempt's own request as captured at the transport — the provider
  cannot return more completion (reasoning included) than the request allows. For orientation, the pinned gateway
  requests the role's `max_tokens` plus the bound model record's `reasoning_overhead_tokens` on a first call, and the
  role's `max_tokens` plus three times that overhead on its truncation retry (`gateway.py` 224-245; overheads in
  `mao/providers/registry.py`: 128 for `qwen/qwen3.8-27b`, 768 for `openai/gpt-oss-20b` and `openai/gpt-oss-120b`). An
  attempt whose request `max_tokens` was not captured is charged the truncation-retry ceiling of its role and model,
  the largest request the pinned path can send.
* **Input (an evidence-based bound, not a guarantee).** The item's own request-specific evidence — the larger of
  (i) its historical per-call input tokens (`input_tokens` ÷ `calls` of the provider-successful item in its
  `reports/w8/arms/<role>/<arm>.json` record; the same messages to the same model id) and (ii) the largest observed
  `prompt_tokens` of a successful fresh attempt for the same item — multiplied by the model's drift factor
  R = max(1.10, the largest ratio of observed fresh `prompt_tokens` to historical per-call input tokens over all items
  of that model in the reproduction so far). When R rises, every earlier unknown-usage attempt of that model is
  re-charged at the new R and the ceilings are re-checked at once. Before the first successful fresh attempt of a
  model R is unobserved (1.10 is a margin, not evidence); if a model's cells end with unknown-usage attempts and no
  successful fresh attempt, its bound is reported as unverified and escalated. If neither (i) nor (ii) exists for an
  item, no defensible bound is available: the run stops and is escalated at that attempt.
* **USD.** The token charges at the provider prices pinned in `mao/providers/registry.py` (the prices the W8 caller
  bills with).
* **Rate-limited attempts** (owner ruling P2-G0-R5, V-14): an attempt answered by HTTP 429, or any other failed
  attempt without reported usage, is charged at these bounds even though provider billing is probably zero. The
  runner schedules hosted work against the provider's quota windows (waiting for a fresh window rather than sending
  into an exhausted one) to avoid such attempts; it never omits an attempt, loosens a ceiling or resets a budget, and
  it escalates when a ceiling would be exhausted.

Observed and bounded-unknown usage are recorded and reported separately; a bound is never reported as an observed
measurement, and an evidence-based bound is never described as a guarantee.
*[1.2.6]* **Durable capture.** The capture appends a content-free attempt record (unit, item id, attempt index,
request `max_tokens`, send time) and flushes it (`fsync`) before the request is sent, and appends the outcome (status,
`id`, `model`, `system_fingerprint`, `usage`) and flushes it before the response is returned to the SDK *[1.2.7]*; for
an attempt that raised, the outcome is the exception class and its `__cause__` class, appended and flushed before the
exception propagates. At reconciliation every attempt record without an outcome is charged as bounded-unknown, and the
local CPU wall time of an interrupted process is counted up to *[1.2.7]* the earlier of the time the interruption is
detected and the process's last flushed heartbeat plus one heartbeat interval (every model-bearing local process
flushes a content-free heartbeat *[1.2.8]* — a timestamp only — at least every 60 s from a separate thread to its own
append-only heartbeat file `<cache>/w8/reproduction/heartbeats/<run id>.jsonl`, which is not one of the unit's files
whose digests the ledger records or reconciliation verifies; the thread is stopped and joined before the unit's `END`
is written, and the file's last complete line is used; without a heartbeat, up to detection). The capture never raises into the SDK, except to refuse sending (nothing is sent or
charged) when a ceiling is reached or when its attempt record cannot be appended and flushed *[1.2.7]*; that ceiling
refusal is recorded by the runner as F10 and stops the run, and the resulting exception is not classified as a provider
failure. *[1.2.7]* A refusal for an unflushable attempt record is a ledger discrepancy (*Failure precedence*, level 1).
So is an outcome that cannot be appended and flushed: the response is then returned unchanged, *[1.2.8]* the capture
refuses every later attempt of that process (nothing is sent or charged, including SDK-internal, `with_groq_retry` and
truncation retries inside the same call), and the runner stops. The capture file is one of the unit's files whose sha256 and line count every `START`,
`CHECKPOINT` and `END` entry records and which reconciliation verifies; beyond the last `CHECKPOINT` it may extend only
by the in-progress item's attempt and outcome records. A hosted cell is NOT_MEASURABLE if:
(a) any provider-successful call returns a `model` other than the requested provider model id (PROVIDER_DRIFT);
*[1.2.4]* (b) the response of any provider-successful call lacks `model` or `id`, or an `id` repeats within the
reproduction (PROVENANCE_MISSING). *[1.2.6]* A repeated `id` across distinct captured responses is PROVENANCE_MISSING
for every cell holding a captured response with that `id` *[1.2.7]* (cell-level); the same captured response recorded twice is a ledger discrepancy (*Failure precedence*, level 1). A call that failed at the provider has no response to capture: it is classified by
*Failure classes* (Recovery budget) and governed by *Provider failures never agree*; it is never reproduction or
agreement evidence;
(d) the provider no longer serves the model id (PROVIDER_DRIFT; observed as `groq.NotFoundError` or as absence from
the provider's model list — a non-infrastructure failure).
*[1.2.3]* (c) **`system_fingerprint` — reported and escalated, not a measurability condition** (owner ruling P2-G0-R2,
S-5). For each hosted cell the report gives the distinct non-null `system_fingerprint` values, the item ranges in which
each occurred, and the number and positions of null values. If the non-null values within a cell are not all equal to
the cell's first non-null value, the cell is flagged `PROVIDER_FINGERPRINT_CHANGED` and escalated with its numbers. The
flag alone does not change the cell's verdict, which is decided by the agreement and TOST criteria; but the
significance of every flagged cell receives an explicit disposition in the independent assessment before Phase-2 final
acceptance, and a material provider-identity concern left unresolved by that disposition is escalated to the owner,
never accepted silently. A cell with no non-null fingerprint states that within-cell drift was undetectable.
Fingerprints are compared within a cell only; a difference between cells is reported, never applied across cells.

## The criterion as a whole

*[1.2.1]* The Phase-2 prerequisite `p2_prereq_w8_fresh_reexecution` (MAO-P2-GD-S1; it supersedes MAO-P2-GD@1.0.0's
`gd_w8_registered_reproducible`, which is not claimed) is met only if **all 33** cells are REPRODUCED (an intersection of per-cell tests,
so no multiplicity correction applies). Any NOT_REPRODUCED or NOT_MEASURABLE cell leaves the criterion NOT MET and
is escalated to the owner with its numbers; nothing is re-tuned.

## Coverage report and independent assessment *[1.2.0]*

Before Phase-2 final acceptance: a complete coverage report — every one of the 33 cells (and the 2 already verified)
with its identity, inputs, code digests, measurements, verdict (REPRODUCED / NOT_REPRODUCED / NOT_MEASURABLE) and
run references — and an independent fresh-context assessment of the run and the report. Neither the executor's own
review nor a partial report discharges the obligation.
*[1.2.2]* The report also gives, per cell, the separate agreement measures, the TOST bounds (hosted), provider
metadata and drift findings, environment and deviations, loaded-module digests, attempts, resumptions, quota waits
and resources. The fresh runs are imported into the Evaluation Lab as **new, append-only records linked to the W8
EXP-1 records they reproduce**; the W8 records are never replaced or edited. *[1.2.4]* It also includes the attempt
ledger with its anchors *[1.2.5]* (and the owner-reported anchor heads), the observed and bounded-unknown usage
separately, every failure with its observed exception/status and class, the preflight results
per arm (top-10 and `hop_recall_at_10` comparisons, divergences beyond rank 10 and in the other metrics), and the
retrieval-integrity observations of every scored query.

## Stop rule and spend cap

*[1.2.2]* **One pass per cell**, serially. A pass is the cell's first execution plus at most the resumptions below.

*[1.2.2]* **Serial rule.** "Model-bearing" covers every process that runs local inference, makes hosted model calls,
or runs the retrieval query encoder; at most one runs at a time.

*[1.2.2]* **Freshness.** Each cell starts with new, empty reproduction directories under `<cache>/w8/reproduction/`
(raw outputs) and its own reproduction run directory. No historical row is copied there or used as a resume source.
*[1.2.3]* Every non-floor item in the cell's final record is backed by a `model.called` event with `resumed: false` and
`provider_ok: true` in a run file of that cell's own reproduction execution, and by the raw row that call appended to
the cell's reproduction raw file (same `item_id`, linked by position: the k-th `resumed: false` event of a run file
corresponds to the k-th row that run appended). A `resumed: true` event is accepted only where a `resumed: false`
event with `provider_ok: true` exists for the same item in an earlier run file of the same cell's reproduction. Across
all of the cell's attempts, the number of rows in its reproduction raw file equals the number of its `resumed: false`
`model.called` events. Hosted items also carry the captured provider response `id` of that call, non-null and unique
within the reproduction. A local run process verifies the pinned weights (Local weight identity) before its first
`resumed: false` call. An item without this evidence is not freshly produced and the cell is NOT_MEASURABLE.
*[1.2.3]* **Freshness tests.** The runner's test suite, passing at the runner's independently reviewed commit and
before the first model-bearing process *[1.2.4]*, includes negative tests showing that freshness is NOT satisfied by: (i) a reproduction raw
file pre-populated with historical rows; (ii) a cell whose items carry only `resumed: true` events; (iii) a
`resumed: true` event without an earlier fresh successful call for that item in the same cell; (iv) a raw-row count
that differs from the `resumed: false` event count; (v) a hosted item with a missing or duplicated response `id`; and
(vi) a local process whose weight verification did not precede its first fresh call.
*[1.2.4]* A difference between the raw-row count and the `resumed: false` event count makes the cell NOT_MEASURABLE; a
row appended without its event (a crash between the two writes, `harness.py` 85-93) is never repaired or removed.

*[1.2.4]* **Append-only evidence.** Nothing under `<cache>/w8/reproduction/` or the reproduction run directories is
edited, truncated, moved or deleted; a failed or interrupted attempt stays on record when its cell resumes.

*[1.2.5]* **Attempt ledger and anchors.** Every attempt of every unit (a cell's model pass or resumption, a preflight
unit or its resumption, a scoring pass or its resumption, a guard re-check) is recorded in the hash-chained ledger
`<cache>/w8/reproduction/ATTEMPTS.jsonl`. Each entry is one line carrying the sha256 of the previous line; it is
written and flushed to disk (`fsync`) before the action it precedes. Entry kinds:
* `START` — unit, attempt number, run id, start time, cause of the previous interruption *[1.2.6]*, and the sha256 and
  line counts of the unit's existing files, which must equal those of its preceding `END` (*[1.2.7]* for a file several
  units append to, such as the reproduction ranking file, the prefix up to the line count that `END` recorded) — and,
  for a scoring pass, its cell's reproduction raw file must equal the record of the model pass's last `END` — and are
  verified again
  immediately before the harness (or the scoring code) is invoked — a difference is a ledger discrepancy;
* `CHECKPOINT` — after every item or question (for a model pass through the harness's `on_item` callback): its index
  and id, the sha256 and line count of the unit's raw, run and ranking files at that moment, the response ids
  obtained, observed and bounded-unknown usage, local CPU wall time;
* `END` — outcome (completed, failed, interrupted), every failure with its class and observed exception/status, totals
  and the final sha256 and line counts of the unit's files;
* `RECONCILE` — the result of a reconciliation (below).

An **anchor** is a commit on `p2/final-gate` that appends the ledger head (entry count, head sha256, last entry kind)
to the tracked file `reports/groupd/w8_reproduction/ledger_anchors.jsonl`. Required anchors: the `START` entry is
anchored before the attempt's first model-bearing operation; during the attempt the head is anchored at least every 50
items or questions and at least every 30 minutes; the `END` (or `RECONCILE` + `END`) entry is anchored before any
other attempt of any unit starts. `p2/final-gate` is never rewritten (no amend, reset, rebase or force-push); every
anchor commit must be an ancestor of the final tip and each anchored head must extend the previous one. Each anchor's
commit SHA and head sha256 are also included in the executor's progress reports to the owner as they are made.
*[1.2.6]* The `START` anchor of every attempt, and the `END` (or `RECONCILE` + `END`) anchor of every attempt, are
reported to the owner before the next model-bearing operation; a report needs no reply, and no model-bearing operation
starts until the report has been made. A model-bearing operation that started before its required report is a ledger
discrepancy (*Failure precedence*, level 1). *[1.2.7]* The runner enforces this. It starts an attempt's first
model-bearing operation only when invoked with the commit SHA and head sha256 of that attempt's `START` anchor and of
the preceding `END` anchor; the executor supplies them only after reporting them. The runner records them in the
attempt's first `CHECKPOINT`, and the independent assessment compares them with the reports the owner received. A lapse
found afterwards makes NOT_MEASURABLE the cells whose attempts started before their required report.

**What is protected, and what is not.** Evidence covered by an anchor that has been reported to the owner is
independently witnessed: a later change to it is detectable against the reported head. Evidence covered only by an
anchor not yet reported, or only by the unanchored tail of the ledger, is protected solely by the hash chain from the
last witnessed head; the protocol claims no cryptographic protection for it beyond that and no protection at all for
an event never written to the ledger.

**Interruption and reconciliation.** An attempt with a `START` but no `END` was interrupted (a process crash or any
other interruption). Before anything else is done for that unit, its evidence is reconciled against the last anchor:
the ledger lines after the last anchored head must form a valid chain; for every `CHECKPOINT` after it, each recorded
file must still have the recorded content up to the recorded line count (the sha256 of that prefix matches); and the
files may extend beyond the last `CHECKPOINT` only by the one item or question that was in progress *[1.2.6]* (and,
for a new run file, its header and `run.started`; on an abort, `run.failed`; after the last item of a completed pass,
`cost.updated` and `run.completed` — the lines the pinned harness writes after its last `on_item` call, `harness.py`
128-135 *[1.2.7]*), and every capture attempt record
without an outcome is charged as bounded-unknown (Durable capture). If all of this
holds, a `RECONCILE` entry (listing the verified tail and the in-progress remainder) and an `END` entry with outcome
`interrupted` are written and anchored, and the unit is resumable under *Failure precedence*. Anything missing,
altered, truncated (including a torn last ledger line) or unexplained stops the run and is escalated: nothing is
deleted, repaired or reconstructed to make reconciliation pass.

**What a resumption may reuse.** Exactly the provider-successful raw rows of that unit's own reproduction raw file
that are covered by a verified `CHECKPOINT` (anchored, or reconciled and then anchored), plus the in-progress item
only if both its raw row and its `resumed: false`, `provider_ok: true` `model.called` event exist and were reconciled;
nothing else. For a scoring or preflight unit: the per-question results recorded in verified `CHECKPOINT`s. A raw row
without its event remains subject to the count rule above (the cell is NOT_MEASURABLE).

**Ledger tests.** Deterministic crash and fault-injection tests (fakes only) demonstrate: a crash after the anchored
`START` and before the first call; a crash between a raw-row write and its event; a crash after an event and before
its `CHECKPOINT`; a torn last ledger line; a modified, truncated or deleted file in the unanchored tail; an extension
beyond the in-progress item; a duplicate response id; a deleted earlier attempt; an anchor that does not extend the
previous one; and a clean resumption reusing exactly the permitted evidence. The independent assessment verifies the
chain, every anchor against the reported heads and its ancestry, and every recorded file digest against the files;
any discrepancy makes the affected cell NOT_MEASURABLE, stops the run and is escalated (*Failure precedence*, level 1).

*[1.2.2]* **Recovery budget (Phase-2 reproduction budget).** *[1.2.3]* The authority for this budget is the Phase-2 W8
reproduction execution contract `MAO-P2-W8R@1.0.1` *[1.2.4]* (owner rulings P2-G0-R2, P2-G0-R3; identity and digest recorded in
`reports/groupd/W8_REPRO_EXECUTION_RECORD.md`), which must be independently reviewed and owner-ratified before any
model-bearing process *[1.2.4]*; this protocol does not itself authorize a budget, and the immutable `MAO-P2-GD-S1@1.0.0` is not amended. It
is a separate Phase-2 reproduction budget — not an interpretation or reset of the Group-D Join budget — of **at most 2
infrastructure resumptions per cell**. *[1.2.3]* An infrastructure interruption is a process crash, or a pass of the
cell that ends — completed, or aborted by W8's abort after 3 consecutive provider failures — with one or more items
whose fresh call failed for an infrastructure cause: rate limit or daily quota (HTTP 429, including one that exhausted
`with_groq_retry`), a timeout, a network or transport error, or a provider 5xx. A resumption re-calls exactly the failed
items and the items not yet reached. A failure for any other cause — a request rejected by the provider as invalid
(other 4xx), a model id no longer served, a refusal by the `mao.trust.egress` policy, or a local runtime defect other
than a process crash — is never retried or resumed: the cell is NOT_MEASURABLE and escalated.
*[1.2.4]* **Failure classes.** The cause of a failed hosted call is taken from the exception the provider call raised,
recorded for every failed call by the runner's pass-through wrapper of the `caller` it hands to `ModelArm` (class,
HTTP `status_code` where the exception carries one, `__cause__` class, provider error `type`/`code`, and the message only
as its sha256 and length *[1.2.6]*) — W8's own record keeps only the class name, and no pinned module is changed. Infrastructure causes, and only these:
| observed exception (groq SDK as installed and recorded) | cause |
|---|---|
| `groq.RateLimitError` (HTTP 429), or `mao.core.retry.DeadlineExceeded` raised by `with_groq_retry` for a rate-limit wait | rate limit or quota |
| `groq.APITimeoutError`, or `groq.APIStatusError` with recorded status 408 | timeout |
| `groq.APIConnectionError` (other than a timeout) | transport |
| `groq.InternalServerError`, or `groq.APIStatusError` with recorded status ≥ 500 | provider 5xx |
Not infrastructure, never retried or resumed (NOT_MEASURABLE, escalated): `groq.NotFoundError` (model not served);
`groq.BadRequestError` and every other `groq.APIStatusError` 4xx (invalid request); `groq.AuthenticationError`,
`groq.PermissionDeniedError`; `EgressRefused` / `LocalEgressRefused` (egress-policy refusal, F9); any non-groq exception
in a local or hosted process that is not a process crash (runtime defect). **Unclassifiable is not infrastructure:**
*[1.2.5]* an exception whose class is missing from the record; an exception of a class that is classified by status
(`groq.APIStatusError` and its subclasses not named in the table by class, and `UnexpectedResponse` below) whose HTTP
status is missing or not a valid status code; or one that matches no row — each is fail-closed: the cell is
NOT_MEASURABLE and the ambiguity is escalated. A recognized transport or timeout class (`groq.APIConnectionError`,
`groq.APITimeoutError` with the `__cause__` stated below; `httpx.TransportError` other than `httpx.UnsupportedProtocol`
and `httpx.LocalProtocolError` *[1.2.8]*, including `httpx.TimeoutException`, as the `.source` of a
`ResponseHandlingException`) carries no HTTP status and needs none. A status is never inferred from a message.
*[1.2.6]* `groq.APIConnectionError` and `groq.APITimeoutError` count as transport or timeout only when their
`__cause__` is observed and is an `httpx.TransportError` other than `httpx.UnsupportedProtocol` and
`httpx.LocalProtocolError` *[1.2.7]* (for `APITimeoutError`, an `httpx.TimeoutException`): the SDK
wraps any exception raised while sending into `APIConnectionError`, so any other or missing `__cause__` is
unclassifiable (level 1). The capture's own ceiling refusal is F10, not a provider failure (Durable capture).
A process crash is defined in *Failure precedence*. Retrieval failures are classified there too; their cause is taken
from the exception observed by the runner's pass-through wrappers of `QdrantClient.query_points` and `.get_aliases`
(class; `status_code` for `UnexpectedResponse`; the class of `.source` for `ResponseHandlingException`), with this
mapping (qdrant-client as installed and recorded): `qdrant_client.http.exceptions.ResponseHandlingException` whose
`.source` is an `httpx.TimeoutException`, or `UnexpectedResponse` with status 408 — timeout;
`ResponseHandlingException` whose `.source` is another `httpx.TransportError`, other than `httpx.UnsupportedProtocol`
and `httpx.LocalProtocolError` *[1.2.7]* — transport; `UnexpectedResponse` with
status ≥ 500 — 5xx. Every other vector-store exception or status (including a 429), and any case whose class, or
whose status or `.source` class where the exception carries one, is not recorded, is not infrastructure (fail-closed,
escalated).
*[1.2.5]* *[1.2.6]* The `retry` and `run.failed` events with `failure_class: "F4"` that the pinned harness writes
(`harness.py` 94-96 for every failed call, 128-130 on its abort after 3 consecutive failures) are fixed W8 labels, not a
diagnosis; the failure class is the one this section derives from the
wrapper's record, and both are reported side by side.

*[1.2.5]* **Failure precedence.** This is the single rule that gives every failure its outcome; where any other
section names an outcome for a failure, it does so by reference to this rule. *[1.2.6]* Where an earlier passage
(Held fixed, Freshness, Recovery budget, the REWRITE section) states an outcome without citing this rule, it is read as
an instance of it; on any difference in scope, this rule governs. A failure is tested against the levels in order and
the first level that applies decides:
1. **Integrity and identity — fail closed, never retried.** A pin, loaded-module, weight, graph-file, package digest,
   combined-checksum, alias-target or policy mismatch; `MAO_DISABLE_GRAPH="1"`, a missing graph file or a 0-node graph;
   an egress-policy refusal (F9); a model id no longer served; an invalid request; any unclassifiable failure;
   *[1.2.6]* a reconciled interruption that leaves a raw row without its `model.called` event (Freshness count rule);
   PROVIDER_DRIFT (a), (b) or (d); a hosted attempt without a defensible usage bound; a ceiling reached (F10); a failed
   reconciliation or any ledger, anchor or read-only-boundary discrepancy. The affected cells are NOT_MEASURABLE
   *[1.2.6]* (for a guard failure: every hosted REWRITE cell whose scoring it brackets; for a graph-identity failure:
   every hosted REWRITE cell whose preflight or scoring has not yet completed with check 1 satisfied), work on them
   stops and the failure is escalated. The whole run stops and escalates for an egress-policy refusal, a hosted attempt
   without a defensible usage bound, a ceiling reached, a failed reconciliation, any ledger, anchor or
   read-only-boundary discrepancy, or any change to historical evidence; otherwise the remaining cells proceed.
   *[1.2.7]* On a whole-run stop, every pending cell without a verdict is reported NOT_MEASURABLE (run stopped, with
   the stopping failure named) and escalated.
2. **Recoverable infrastructure — consumes one resumption.** A process crash: a reproduction process *[1.2.6]* (a
   cell's model pass, a preflight or scoring unit, a guard re-check) that ended without writing its ledger `END` entry,
   reconciled successfully and not caught by level 1; a call or a retrieval check that failed with an infrastructure cause of *Failure classes*; an alias
   read that failed with such a cause. One resumption of the charged cell's budget is consumed per interrupted pass,
   whatever the number of failed items in it.
3. **Everything else** that reaches here is treated as level 1.

**Charging.** A failure is charged to the pending cell whose unit was running: a cell's model pass to that cell; a
preflight unit, a scoring pass or a crash of either to the hosted REWRITE cell of its arm; the opening guard to the
arm whose unit is about to start; the closing guard to the arm whose scoring pass it closes ("running" includes the
pass a guard brackets). Never to another arm.
**What a resumption does.** A model pass: re-calls the failed and the not-yet-reached items. A preflight or scoring
pass: recomputes the failed and the not-yet-visited questions of that pass, and only those. A guard: repeats only
`package_state()` and `_assert_unchanged`. In each case only the evidence permitted by *What a resumption may reuse*
is reused.
**Exhaustion.** When the charged cell has used its 2 resumptions, a further level-2 failure makes that cell
NOT_MEASURABLE and is escalated (F10); if it is the opening or the closing guard *[1.2.6]* that remains unreadable,
the package state is unverified and every hosted REWRITE cell whose scoring that guard brackets is NOT_MEASURABLE.
A resumption reuses only
provider-successful rows produced by that cell's own reproduction execution (failed items are re-called, as
`harness._load_raw` does) and is recorded with its run file and cause. The attempts and waits inside
`mao.core.retry.with_groq_retry` and the gateway's single truncation retry belong to one call and are not
resumptions, but every attempt, with its tokens and cost, is counted and reported. Waiting for a quota window before
starting or resuming a cell is not a retry; such waits are recorded separately with their duration. A cell still
incomplete after 2 resumptions is NOT_MEASURABLE (budget exhausted) and escalated. A non-infrastructure failure
(unavailable or mismatched weights revision, model id no longer served, pin failure or package-guard mismatch
*[1.2.4]*) is never
resumed: the cell is NOT_MEASURABLE and escalated. No model or provider is substituted and no budget is reset.

Cap: 2× the estimate in `E_GD_2_exception.json` (local CPU hours, hosted tokens, USD); reaching it stops the
run and escalates.
*[1.2.2]* **Cap definition.** The cap is the declared absolute ceiling, applied in aggregate across all cells, per
dimension: local CPU wall hours 15.42 (2 × 7.71), hosted tokens 1,484,398 (2 × 742,199), USD 0.3462 (2 × 0.1731).
Disclosure: the estimate's basis includes the `downstream-extract` runs of the model arms (0.211 h; 55,724 tokens),
which are not re-executed; the 33 cells alone account for 7.501 h and 686,475 tokens. The ceilings are kept as
declared unless the owner separately authorizes a change. Counted: every attempt, including failed and resumed ones;
local CPU wall hours include every model-bearing local process — local SLM inference **and** the retrieval query
encoder used for REWRITE scoring and its scoring-path verification. Reaching any one ceiling stops the run and
escalates. *[1.2.5]* Ceilings are enforced on observed plus bounded-unknown usage (Usage capture) and checked before
every attempt and after every item *[1.2.7]*; before an attempt the check adds that attempt's own bound (its request
`max_tokens` as output, the item's input bound, and their USD), and the attempt is refused (F10) if the total would then
exceed any ceiling; the report gives observed and bounded-unknown totals separately.

## *[1.2.4]* Execution order

1. Owner ratification of this protocol (citing its committed-blob sha256) together with the execution contract
   `MAO-P2-W8R@1.0.1` (citing its sha256), recorded in a separate tracked owner-authorization record. Nothing below
   starts before it.
2. Implementation, on `p2/final-gate`, of the reproduction modules only (runner and attempt ledger, provider-metadata
   and failure capture, REWRITE fresh scoring, comparability preflight and retrieval-observation wrappers,
   comparison/TOST), without modifying any pinned module, with their tests under `tests/w8_reproduction/`: the
   Freshness negative tests, the ledger crash and tamper tests, the retrieval fault-injection and Qdrant-observation
   tests, the failure-class mapping tests, the usage-bound tests and pass-through-equivalence tests. Tests use fakes and
   fixtures only: no model call, no query encoder, no Qdrant access. *[1.2.6]* They also cover every behaviour that
   could affect provenance, resource enforcement, recovery or scientific validity: (a) usage bounds — the output charge
   equals the captured request `max_tokens` for a first call and a truncation retry, the truncation-retry ceiling when
   it was not captured, R re-charging of earlier attempts when drift rises, and the stop when no defensible bound
   exists; (b) durable capture — a crash before and after the flushed attempt record and before and after the flushed
   outcome, with the attempt charged or recorded exactly once; (c) `APIConnectionError`/`APITimeoutError` classified by
   `__cause__`, including a non-transport cause and a missing cause (unclassifiable) and the capture's ceiling refusal
   (F10); (d) the wrapper scope covering a package-guard check, including an unreadable alias; (e) a table-driven test
   that every failure kind named in this protocol receives exactly one level, one outcome and one charge under
   *Failure precedence*; (f) the Lab import adding files only under its designated path and refusing to change an
   existing Lab file; (g) content-free records — no header, credential, request or response body, exception message,
   query or prompt text in any capture, ledger, log or report record; (h) the `START` baseline check and the
   report-before-next-operation rule; (i) the test-session guard tripping on each forbidden action and not tripping on
   a constructed or intercepted `groq` client or an in-process `:memory:` Qdrant client.
3. Verification at that commit as the execution contract states, and an independent fresh-context review of that
   exact commit. The reviewed commit is the pin of the reproduction modules; any later change to them needs a new
   review before use. *[1.2.5]* **Test selection and guards (no model-bearing operation in any test run before
   step 4):**
   * L0: `ruff` on the changed files and `mypy` (zero new errors vs `92ee54d`); static only.
   * L1: `pytest tests/w8_reproduction -m "not slow"`.
   * L4: the repository's default selection — `pytest` with `pytest.ini`'s `addopts` (`-m "not slow"`), all of
     `tests/` — compared with the Join L4 reference; the comparison must also show the identical skipped set.
   * Exclusions: every test marked `slow` (among them the real local-inference test in
     `tests/providers/test_w8_local_hf.py` and the live provider tests in `tests/providers/test_live_call_sites.py` and
     `tests/providers/test_bound_models_are_available.py`) is deselected; `-m` is never overridden and no `slow` test is
     run by any level.
   * Guards for L1 and L4: a test-session guard, loaded with `-p` from `tests/w8_reproduction/`, fails the session
     immediately if any test opens a socket to a non-loopback address, *[1.2.6]* sends an HTTP request through a real
     `groq` client (constructing a client, or a call intercepted by a test double before a request is built, is not a
     trip), loads local model weights or the query encoder, or calls a method of a `QdrantClient` connected to a server
     URL. *[1.2.6]* Owner ruling P2-G0-R5 (V-13): `QdrantClient(":memory:")` and equivalent strictly in-process
     local-path fixtures are permitted, as some existing tests use them; no external Qdrant connection, network egress,
     model inference, query encoder or service mutation is. L1 and L4 run with `HF_HUB_OFFLINE=1`. The in-process guard
     does not see child processes: every default test that starts a child Python process is listed in the L3 review
     with what that child does, and a child that could make network, model-loading or server-connected Qdrant access is
     a guard gap that is escalated before L4 runs. Before L4 the executor verifies
     that no MAO API or UI server is listening (the `integration` tests then skip, as at the Join reference, which the
     identical skipped set confirms). A guard trip, or a skipped set different from the reference, is escalated; the
     run is not repeated with a weaker guard.
4. Only then, under the serial rule, the first model-bearing process of any kind: the three REWRITE preflight units
   first (an arm whose preflight is not comparable after its permitted resumptions has a NOT_MEASURABLE REWRITE cell,
   escalated; the other cells proceed), then
   the 33 cells serially, hosted cells within quota windows.
5. Coverage report and the independent assessment (Coverage report), including the disposition of every
   `PROVIDER_FINGERPRINT_CHANGED` flag; then the owner.

## Rationale

The original evidence depends on the parsed values and the decision-relevant metric, not on text. Local greedy
decoding with fixed inputs is expected to be exact, so it is required exactly; hosted inference may vary through
provider-side batching, so it is held to a declared equivalence margin instead (the two hosted cells already
re-executed matched 244/244, which this protocol does not use to set anything).

## Appendix A — pins *[1.2.2]*

Git blob sha256 at `92ee54d4ec6744fa06aa8fe495ebed8056da5967`. "=" means the blob equals the W8 accepted candidate
`1fcae88`; otherwise the change is named. Historical raw-output fingerprints are those recorded per cell in
`reports/groupd/w8_recompute.json` (pinned below); *[1.2.3]* local weight revisions and per-file sizes and sha256 are
those of the candidate manifests `manifests/candidates/model.*.json` (pinned below; the revisions also in
`candidates.py`). This table governs every pin stated elsewhere in this protocol.

| path | git-blob sha256 | since `1fcae88` |
|---|---|---|
| `mao/benchmarks/static_router/__init__.py` | `0a30f10f2135c7079d5a894449de286046a7c342ae2290a67e8eecb942a50c0a` | = |
| `mao/benchmarks/static_router/arms.py` | `c9011d08cea1ea4b9fa55eefe763ddcf04bb822934f6d889787c4189c3a10b80` | GD-R3 `66e201f` (3 type-ignore comments) |
| `mao/benchmarks/static_router/candidates.py` | `f2c0287b36e3c20abfeb970dd557b82db71f384f93bb18f15fabf653e6300054` | = |
| `mao/benchmarks/static_router/gold.py` | `43a9cf853e3c36c94c574ab172dcfca5e9d615a81f49890314dba156e0b9e98a` | = |
| `mao/benchmarks/static_router/harness.py` | `e74a21c5fa7175e071ff435ac63a77f6f80244eeda3ae60cfebcb93171e3d732` | = |
| `mao/benchmarks/static_router/identity.py` | `3a4f40a18b026d9da127e9c3a2e222c72909afb61b8fd00a2c480b76ec9d2e70` | = |
| `mao/benchmarks/static_router/metrics.py` | `ecaa472180598d9554a8c24b113b98019378872825faccb927905a04d17a4327` | = |
| `mao/benchmarks/static_router/parsing.py` | `0f6cb24c4b935453cafafb0cc4f273643cfa30b86fd65751b27406e493f771f2` | = |
| `mao/benchmarks/static_router/prompts.py` | `8e33d54e0ae50fe72a00332f4f86999ac0ac46c163a87e5385fa06cccf4b3e47` | = |
| `mao/benchmarks/static_router/records.py` | `6aa9fcd359fc170fc90cad9c1723fe6399691c026d47a759feeb62ab91302c38` | = |
| `mao/benchmarks/static_router/selection.py` | `0867516cf2798e1db9d834742f7981fc54649a80827f991499cb471e15dab4a0` | = |
| `mao/benchmarks/static_router/spec.py` | `bd985b26a6fbe1807da8786a9e7f941b289639fe58250feb3f9f800b59c7326d` | = |
| `scripts/w8_downstream.py` | `854e49dd4a95002da4c96c47d9b6e0db1c6b2eafe5cad6a8af4a9d78d03ebfbe` | = |
| `mao/providers/llm/local_hf.py` | `2a598f9bb454249afa17aabd3bda1d27491e4c547f444b064bc1bcb4ae36cc76` | = |
| `mao/providers/gateway.py` | `e263dfd4738e2589876efaeb43185258050763f6eda30765deeeebf859c83856` | = |
| `mao/providers/registry.py` | `ecdc01c453fcd97354456ce14fb85df3432d506561151df8284d99d6b55e416a` | = |
| `mao/providers/llm/base.py` | `f2651ebedb57e876ad59cd6d5bf4499caf2441bc7f9a1f1838403046a6879f8b` | = |
| `mao/providers/llm/groq_provider.py` | `eb50e4c2ec1191d38a3d0bb5f9b423516830fff9e74cc18347b1709c3f3c1b4e` | = |
| `mao/core/llm.py` | `f4a69f5340f44697e6557cb122e3c56d247d2c1089a6d56678486f1df2028bc1` | = |
| `mao/core/retry.py` | `3107e8bd5e96d6cc97c0785a9b4ee46d6d499d1767743c093cc07587eb6644fc` | = |
| `mao/trust/egress/__init__.py` | `3bac1516c830980330292dd7cb2c2648669679c64c31b9fb0bc1cc0d6662a501` | = |
| `mao/trust/egress/gateway.py` | `8469a6e62f2c176cf03540567a0b4f05afd8d4fa1d026b7b050bf9d1683be52e` | = |
| `mao/trust/egress/policy.py` | `5891a77dfae5e839bfc08fdba8a704880f944b9d72b6a5ee4080b10324839b50` | = |
| `mao/trust/egress/sinks.py` | `74bfd9bc77169e57bd0486a57db6704920d8dc115e0ab93424f44b3221f099be` | = |
| `mao/core/state.py` | `2230522320382e16036175a49735be16168c3940300f9140bacf2a147fba888a` | = |
| `mao/agents/router.py` | `5d5780859ba3b943fc8b33befb3a2187a511c214fb4c98a0ce4abedd7b084705` | = |
| `mao/safety/policy.py` | `34f534ffef4f5d8d95f26c11d140ae9eab58bc3eb5ebf974afb5aba2e28b771b` | = |
| `mao/artifacts/resolve.py` | `c63c3e0f34a25ad4f0de4e36d9cee78d282e6a89b55ecf60bb473bd2bc2527bf` | = |
| `scripts/w7s1_common.py` | `02ed5e5dc44a260e97635066f96e439ee7dea1c8587a95ef99f40ec28b94ff85` | = |
| `scripts/w7s1_evalset.py` | `4f834c51f4490c237eb192bc22f16209052b1a722b81fed4faf64d5fff0f422f` | = |
| `mao/rag/retrieval/__init__.py` | `ab40f60e9448efaafcf201e32316461a3e6776de5337cc4e600ab52f861622b3` | = |
| `mao/rag/retrieval/dense.py` | `6e156bdf97bf1a20a6314ad20085365cb7f07b8db0b5443d4cbaa96ed1506e36` | = |
| `mao/rag/retrieval/fusion.py` | `5488b6a34025376130135e6d31353daaea6033fd4d21a2994ea281d62bc4f60c` | = |
| `mao/rag/retrieval/fusion_config.py` | `ebd5eade222e867241ddd44a2ae9a5580f5f1a5d9be82ea6aa75237c2b667ae6` | = |
| `mao/rag/retrieval/graph.py` | `0d4c37575149707f6309aacae8f07fecb2c5607a754f992fccc5e908cbffd1d4` | = |
| `mao/rag/retrieval/hybrid.py` | `a50221fadba7b14415678ec7939bd26b73d1b9af7dd8dafd28ef3c15d364531b` | W10 W7-R10 `7db847a` (alias re-check; precedes the recorded REWRITE scores) |
| `mao/rag/retrieval/pipeline.py` | `d544f891de6ea34441d4403bd53e826dd7d3a6092227577cc041129bd23f818b` | = |
| `mao/rag/retrieval/scales.py` | `a547bbf4839652713ab3bf08e4c3d889b609f237fa43512e87ea7bd037202f52` | = |
| `mao/rag/retrieval/sparse.py` | `f9746b02f5f951e4e7ed7180b43e28aeb6d8a8b17c0a43f1b713660b30ae1dd3` | = |
| `mao/rag/retrieval/sparse_corpus.py` | `0b6de79eb8c80752b1f425d32a18a2a57a4f1ccd8b53350f3c755b5429c59be1` | = |
| `mao/rag/retrieval/tokenize.py` | `1565829cc983b079c81e960cb510faacdc0a3fb03112bcdf02237095e8a8a9c5` | = |
| `mao/agents/sufficiency.py` | `16e7ce582817cbcdb896180fef2226fe81f9f09c87bc343744be8f3909ecb551` | = |
| `mao/artifacts/index_manifest.py` | `838d9bb092c4baa4c0d4baed4c326f7f2e1b5c28d20bbc57039339750bf1d126` | = |
| `manifests/candidates/model.openbmb--minicpm5-1b.json` | `b7c5fdb2d32c42a33aca8a3842e73eda1ef0f9698840de24c4ceb12de7789e2d` | = *[1.2.3]* |
| `manifests/candidates/model.qwen--qwen3-0.6b.json` | `cca22481fd5ac3b6221ce37d9cc0a35859864a627f432995386e28f376b220c3` | = *[1.2.3]* |
| `manifests/retrieval_package.manifest.json` | `ce3f5a5fc0837965ae33346ac25266eade0ab58da637c411cb067b92acb6de4e` | = |
| `reports/w8/gold/DIGESTS.json` | `aade781d05079defb32fd7c2a505fdd394af0d755eb6db76c4466faf29b0f474` | = |
| `reports/w8/gold/route.json` | `d55437f772c8287d2491426f410aa681002aa4f53edaf4725c5b0ca45d889802` | = |
| `reports/w8/gold/extract.json` | `7ce080f60c77bfb9a565bfc4937c6af9db8b9d50d98b8750552f91581531183e` | = |
| `reports/w8/gold/evidence.json` | `71359ddf2487c6c0598cbe1f18c0aa6da0b0cd6f10c4de2ee0189e54ffb7e845` | = |
| `reports/w8/gold/verify.json` | `14598aa1a3455cb45852ca0fa2914a968ac9cdae85ac2abf943b1d81c7ec7a4f` | = |
| `reports/w8/gold/rejections_route.json` | `e91a6fee926095122d9364f0e6a3d177f7e8cb0c84ea02a7864f1486ff0e4ff1` | = |
| `reports/w8/gold/rejections_derived.json` | `bb7c52569bb4d92c2a0a91f40eadc9fe73d2fe12ce0a7c70d06db532cd79789f` | = |
| `reports/w7s1/evalset/evalset.json` | `552484115c00385ebf365876d245f3351342ece821afc1b3558b88467ff728c4` | = |
| `reports/w7s1/judgments/judgments.jsonl` | `7d0e6c3467f4e2543f7784ec1fd56096a713515e5e89d34160c09fad9c7fe3a3` | = |
| `reports/w8/downstream/rewrite.json` | `c95ec5f0d81bd025bebd3ab7510e89d2bacec51481896b48ec53be198722505e` | Join `28ee70f` (JC-1 served downstream scores) |
| `reports/groupd/w8_recompute.json` | `7fb52e0a516f8ccd66306dccc3413b28fd474ea36971c7c25416817ff9e69e14` | Join record (created at the Join; not a W8 file) |
| `reports/groupd/E_GD_2_exception.json` | `8e678d9590c68348d856918838889e41eb4ec2d36601b6065301ee4a608c2a4b` | Join record (created at the Join; not a W8 file) |
| `reports/w8/arms/route/slm_local_minicpm.json` | `7bb5487d5a360d35f69e800f56ac50182cde30790861bf4c460cec5e879350a2` | = |
| `reports/w8/arms/route/slm_local_qwen06.json` | `f6f006f11497edd852995d47e7f9f37ac925799120a308de2deb68b043a9e2aa` | = |
| `reports/w8/arms/route/slm_hosted_qwen.json` | `0a7cb90234b6af9facafba02659eaf373ab711c8ed66f24ce0518182a837c99e` | = |
| `reports/w8/arms/route/slm_hosted_oss20b.json` | `501a70850eaa24842090395b915706ce7d58c7071c5e99a7eba0d3fd0f38177e` | = |
| `reports/w8/arms/route/llm.json` | `2135aa9bbd84eee38eaf799a5d5e6eb953840280bdd30eed46832c3c1a386c87` | = |
| `reports/w8/arms/rewrite/slm_local_minicpm.json` | `a7421311cb413ae8d7071047564c4467f2ea0b72a83e2d7be0d40b8252daa2a5` | = |
| `reports/w8/arms/rewrite/slm_local_qwen06.json` | `f2193c7c4b73009426fb92c0fc862f404ae5ec771bf71ef15a2d18706499a65d` | = |
| `reports/w8/arms/rewrite/slm_hosted_qwen.json` | `677021b26d20edceaa29df5e11e316d07c1d7cb51e94b6520621c159693b3db0` | = |
| `reports/w8/arms/rewrite/slm_hosted_oss20b.json` | `36ebd353ff4a173b6b2ba49ec0a0cd5d58779090390429989684d151bcfd0c69` | = |
| `reports/w8/arms/rewrite/llm.json` | `2de7becb236a00922233c78adaf9ce20fddd8651f2fee99abdf75a806edb7ebc` | = |
| `reports/w8/arms/extract/slm_local_minicpm.json` | `fc43dc88b26c062cb4624aae8a732055be1cc5551062b584e1e7ea8669d3567c` | = |
| `reports/w8/arms/extract/slm_local_qwen06.json` | `b8a5b3219f822a88bc92c96756438f462b67e7c5a2aca354557a738ee40e1c15` | = |
| `reports/w8/arms/extract/slm_hosted_qwen.json` | `0ddf1e5a4291b18b534468c00d5490fd99f101ac75a48045830b20603655ca24` | = |
| `reports/w8/arms/extract/slm_hosted_oss20b.json` | `fb29a8191eb44fedbbb8fa3584a184ff0b42e168a625778c0fec43fcab43a786` | = |
| `reports/w8/arms/extract/llm.json` | `47165642a742de807d6e8f22e2a21b9ed38612ec17c96defd7e3704dc67f0d47` | = |
| `reports/w8/arms/evidence/slm_local_minicpm.json` | `baedd47e48bce625b593cd1ae19111a09e81ca450ecfa3475543b2219d89231c` | = |
| `reports/w8/arms/evidence/slm_local_qwen06.json` | `8e0e108b0822bcaf6653e2f95058b0d776689b3a4cc5427940fe401a17755fe3` | = |
| `reports/w8/arms/evidence/slm_hosted_qwen.json` | `6628f8850143950f30575f8ffa12c4ec23209263dbd4b2d1365c131eb2b3ab3a` | = |
| `reports/w8/arms/evidence/slm_hosted_oss20b.json` | `0d71d6c81f08cdb019833afc4183345be0beaccccd361890688c8d16d3820d47` | = |
| `reports/w8/arms/evidence/llm.json` | `bf83ba45c006b021bed252bb108a48a4f0970ef71f7d642f8c6e6fc5bb4be7ad` | = |
| `reports/w8/arms/verify/slm_local_minicpm.json` | `536c87c00ad20bc54e482715aaa672622563224e6666408a82efcb55275e5d94` | = |
| `reports/w8/arms/verify/slm_local_qwen06.json` | `0e4158e58d53189a73ca4354536c2a5514299bdb1703c2273df9e4849d31e685` | = |
| `reports/w8/arms/verify/slm_hosted_qwen.json` | `28e74c8a8fb741b58dd3a1d0780ecfa2f7affd4a810a5f0499d2379c84663fd2` | = |
| `reports/w8/arms/verify/slm_hosted_oss20b.json` | `9426f608c63b4bedefe067299789f0938f28b7441d4b99b335b6b7f5c7836a93` | = |
| `reports/w8/arms/verify/llm.json` | `9fbde1f89ef41a0c8e26657e6cc4ba5b5bf95c224b801db9122c03729c55adfa` | = |

## Appendix B — local weight files *[1.2.2]*

Download-time Hugging Face etags (revision line verified equal to the pinned revision for every file). README files are not read by the loader and have no etag row here; *[1.2.4]* the manifests pin them. *[1.2.3]* Corroboration only: the governing per-file identity is the size and sha256 in the candidate manifests (Appendix A, Local weight identity); a non-LFS etag is `git hash-object --no-filters` of the file.

| model @ revision | file | etag kind | expected |
|---|---|---|---|
| `openbmb--MiniCPM5-1B` @ `87179e5c1f455ef22e6223592d2d61351b525bfc` | `chat_template.jinja` | git blob id | `cb2934c459c6eff41b15e45bd6adc13c93846259` |
| `openbmb--MiniCPM5-1B` @ `87179e5c1f455ef22e6223592d2d61351b525bfc` | `config.json` | git blob id | `e088beb7e7343bc5620ecd7618cebd255516879b` |
| `openbmb--MiniCPM5-1B` @ `87179e5c1f455ef22e6223592d2d61351b525bfc` | `generation_config.json` | git blob id | `73dc79c289226ae520cef51a057667aa3d958094` |
| `openbmb--MiniCPM5-1B` @ `87179e5c1f455ef22e6223592d2d61351b525bfc` | `model-00000-of-00001.safetensors` | LFS sha256 | `7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d` |
| `openbmb--MiniCPM5-1B` @ `87179e5c1f455ef22e6223592d2d61351b525bfc` | `model.safetensors.index.json` | git blob id | `cf879b05899b5bc495992c2a7759b283957e573c` |
| `openbmb--MiniCPM5-1B` @ `87179e5c1f455ef22e6223592d2d61351b525bfc` | `special_tokens_map.json` | git blob id | `492d4b2966a1763442d426d880dbc29f94906e4c` |
| `openbmb--MiniCPM5-1B` @ `87179e5c1f455ef22e6223592d2d61351b525bfc` | `tokenizer.json` | git blob id | `ec0bf9a34dc884738494ed1f74d0c5327b06d690` |
| `openbmb--MiniCPM5-1B` @ `87179e5c1f455ef22e6223592d2d61351b525bfc` | `tokenizer_config.json` | git blob id | `2a7bb43f24b04fc8e733b3af8c4ce73eaa974e9a` |
| `Qwen--Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` | `config.json` | git blob id | `f5c3703b78ae2a478ae15b247e9f855e0ce2107b` |
| `Qwen--Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` | `generation_config.json` | git blob id | `20a8a9156fc8c3f25295ca067f61fdf120d517c5` |
| `Qwen--Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` | `merges.txt` | git blob id | `31349551d90c7606f325fe0f11bbb8bd5fa0d7c7` |
| `Qwen--Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` | `model.safetensors` | LFS sha256 | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |
| `Qwen--Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` | `tokenizer.json` | LFS sha256 | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| `Qwen--Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` | `tokenizer_config.json` | git blob id | `417d038a63fa3de29cfde265caedae14d1a58d92` |
| `Qwen--Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` | `vocab.json` | git blob id | `4783fe10ac3adce15ac8f358ef5462739852c569` |
