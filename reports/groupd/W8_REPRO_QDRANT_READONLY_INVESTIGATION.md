# W8 reproduction — Gate 1: read-only investigation of the external Qdrant cluster

Owner ruling: Phase-2 Gate 1, item 3 ("Separately investigate, read-only, whether historical L4 activity modified the
external Qdrant environment. Do not attempt an automatic repair."). Date: 2026-10-19. Nothing was written, repaired,
deleted or re-indexed. No URL, key, point id, payload or vector is recorded here.

## Method

Two read-only probes with the configured credentials (diagnostic scripts, not committed):

1. `get_aliases`, `get_collections`, `get_collection` — collection names, point counts, payload-index schema, status.
2. For each `mao_knowledge_wt_*` collection: `scroll` (ids only, `with_payload=False`, `with_vectors=False`), then
   `retrieve` of those ids in `mao_knowledge` (`with_payload=False`, `with_vectors=False`) — a count of shared ids.

Local, offline: the worktree suffix of every current git worktree recomputed with `mao.core.workspace` (the suffix is a
digest of the worktree root's file identity).

## Observed state

Alias: `mao_retrieval` → `mao_knowledge__hx_73380376ef0e`.

| collection | points | payload indexes | note |
|---|---|---|---|
| `mao_knowledge` | 154,584 | domain, entities | equals the W5 served-collection audit of 2026-09-24 (154,584; same index schema) |
| `mao_knowledge__dx_9b2c6e5ac067` | 18,581 | doc_id, index_identity | Wave-5 candidate, recorded (W5-R5) |
| `mao_knowledge__dx_e9e0f4cda01f` | 584 | doc_id, domain, entities, index_identity | Wave-5 candidate, recorded (W5-R5) |
| `mao_knowledge__hx_73380376ef0e` | 584 | doc_id, hybrid_identity, index_identity | promoted, served through the alias |
| `mao_knowledge_wt_1e97e782` | 334 | domain, entities | worktree collection |
| `mao_knowledge_wt_300d0230` | 334 | domain, entities | worktree collection |
| `mao_knowledge_wt_44c13007` | 334 | domain, entities | worktree collection |
| `mao_knowledge_wt_64a569a3` | 334 | — | worktree collection |
| `mao_knowledge_wt_86c85bab` | 334 | domain, entities | worktree collection |
| `mao_knowledge_wt_cc87bce5` | 334 | — | worktree `p2-w10-runs` (created 2026-09-27) |
| `mao_knowledge_wt_e7cb70fa` | 334 | domain, entities | worktree `p2-w3-5` |
| `mao_memory` | 50 | actor_id, agent_id, run_id, user_id | mem0 store |
| `mao_memory_entities` | 0 | actor_id, agent_id, run_id, user_id | mem0 store |
| `mem0migrations` | 0 | actor_id, agent_id, run_id, user_id | mem0 store |

Shared ids: every one of the seven worktree collections holds the **same 334 point ids**, and **all 334 also exist in
`mao_knowledge`**.

## Findings

1. **Worktree collections were created by test or development runs in linked worktrees.** The W5 closeout recorded
   six `mao_knowledge_wt_*` collections of 334 points (W5-R5, "no shared collection deleted"); there are now seven. The
   seventh is most likely `mao_knowledge_wt_cc87bce5`, whose suffix is that of the `p2-w10-runs` worktree created on
   2026-09-27, after the W5 record (the W5 record does not name the six, so this is an inference). Five suffixes match
   no current worktree (worktrees since removed). These collections are additive: they do not touch the served alias or
   `mao_knowledge`.
2. **The ingestion that the route-level tests triggered writes a fixed set of 334 deterministic points.** Ingestion
   upserts with `point_id_for(chunk_id)` (`mao/rag/vector_store.py`), and the collection is qualified per workspace
   (`mao.core.workspace.qualify_collection`): from a linked worktree it lands in `mao_knowledge_wt_<suffix>`, from the
   primary checkout in `mao_knowledge` itself. The 334 ids are present in `mao_knowledge`.
3. **Whether historical L4 runs in the primary checkout modified `mao_knowledge` cannot be decided read-only.** Its
   point count and index schema equal the W5 audit, so no point was added or deleted. But an upsert of the same 334
   deterministic ids overwrites payload and vectors in place without changing the count, and the unguarded Join
   reference performed live ingestion (see `W8_REPRO_GATE1_M4_VERIFICATION.md`, section 2). No content digest of
   `mao_knowledge` was recorded before, so in-place overwrites are neither confirmed nor excluded. If the sources and
   encoder were unchanged, such an overwrite would be byte-identical; live sources (for example Wikipedia) may have
   changed.
4. **Idempotent index calls.** At app start-up the dense read client calls `create_payload_index` for `entities` and
   `domain` on its target (`mao/rag/retrieval/dense.py`). The schema already held both indexes at the W5 audit, so these
   calls were no-ops; they are nevertheless write-path calls that the unguarded reference made.
5. **The served path shows no sign of change.** The alias still resolves to the target recorded in the Join acceptance
   manifest (`gd_contracts_no_drift.alias_target`), whose 584 points equal the pinned corpus's declared chunk items
   (W5 audit `declared.chunk_items`). The ingestion path addresses `mao_knowledge` or a worktree collection, never the
   alias target. (A content check of the served collection is what the protocol's REWRITE preflight does; it was not run.)
6. **`mao_memory` holds 50 points.** The unguarded reference reached mem0. Attributing those points to tests rather than
   to development use would require reading payloads, which this investigation did not do.

## Disposition

No repair was attempted. For the owner to decide: whether to delete the seven worktree collections (the W5-R5 cleanup
decision is still open), whether `mao_knowledge` needs a content verification against a fresh re-derivation, and
whether the mem0 collections should be inspected. Since `c9bce5d` the default test selection cannot reach the cluster:
the hermetic fixture replaces it in-process, and the guard would trip on any server-connected client.
