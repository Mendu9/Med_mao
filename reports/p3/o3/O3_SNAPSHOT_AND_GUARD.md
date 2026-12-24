# O3: legacy `mao_knowledge` protection (snapshot, restore check, opt-in guard)

Authority: owner ruling "Phase-3 Entry Ratification, Safe Publication and Cloud Pilot" §6. The sequence is option A
now, then option B as an opt-in guard covering every mutation path, with the default target unchanged. Global
read-only must never be claimed while the guard is off. Option C is not authorized.

## Option A: protected local snapshot (done)

Machine-readable record: `O3_SNAPSHOT_RECORD.json`, alongside this file.

| item | value |
|---|---|
| collection | `mao_knowledge` (server 1.18.0); served alias `mao_retrieval` points elsewhere (`mao_knowledge__hx_73380376ef0e`) |
| snapshot | `mao_knowledge-1659220360039669-2026-10-24-19-09-14.snapshot`, 687,560,704 bytes |
| checksum | sha256 `cfe0953963d3076f843a58f3812a533e3e93e5b01e2efa824cc52756f95a9694`, equal to the server-reported checksum |
| point count | 154,584 before and after the snapshot |
| configuration identity | 768-dim Cosine vectors; payload indexes `domain`, `entities` |
| storage | `<archive>/qdrant/` (local protected archive); the snapshot also remains on the cluster |
| restore verification | Restored into an isolated, digest-pinned container (`qdrant/qdrant@sha256:b3063c67…dea9`) bound to `127.0.0.1` only, as collection `mao_knowledge_restore_check`. Count 154,584 equals the cluster. Vector configuration is equal. 500 of 500 sampled points (seed 20261024) are identical in id, vector and payload. The container was then removed. |

## Option B: opt-in guard (implemented, OFF by default)

Branch `p3/o3-guard`:

* `04496ac`: feature;
* `395e5d6`: blob pin `RULING_P3_O3` in `tests/integration/test_groupd_provenance.py`.

The guard is one check in `mao.rag.vector_store.protected_name_reason`. It applies only when
`MAO_LEGACY_READ_ONLY` is exactly `1`, and covers `mao_knowledge` and its worktree-qualified name. Every in-application
mutation path already routes through that function: `require_writable_target` / `protected_target_reason` and
`refuse_protected_name`.

| mutation path | under `MAO_LEGACY_READ_ONLY=1` | test (`tests/p3_o3/test_legacy_read_only_guard.py`) |
|---|---|---|
| Qdrant writer (`write_chunks`) | refused before any write | `test_the_qdrant_writer_refuses_before_any_write` |
| drop | refused | `test_drop_is_refused` |
| `ensure_qdrant_collection` | refused | `test_ensure_collection_is_refused` |
| every ingestion API route | HTTP 409, nothing scheduled | `test_every_ingestion_route_answers_409_and_schedules_nothing` |
| read client's payload-index creation | no index added | `test_the_read_client_adds_no_payload_index` |
| other collections | still writable | `test_other_collections_stay_writable_with_the_guard_on` |
| default (unset, or any value other than `1`) | legacy collection still an ingestion target, unchanged | `test_off_by_default_…`, `test_only_the_exact_opt_in_value_enables_the_guard` |

Results: 16 guard tests pass; the full `tests/rag` suite passes (964 tests); mypy shows no new errors.

## Status and limits (must be stated with any claim)

* **The guard is OFF.** The default configuration is unchanged. `mao_knowledge` is **NOT read-only** today and must not
  be described as read-only, globally or otherwise.
* With the guard on, protection is **application-level only**. It covers MAO code paths. It does not cover direct
  cluster access with the same API key (console, `curl`, other tools), because the key still carries write
  permission. Server-side enforcement (a read-only key or collection-level permissions, option C) is not authorized
  and not done.
* Turning the guard on is an operator action (set `MAO_LEGACY_READ_ONLY=1` in the serving environment). It needs no
  code change, and the rollback is to unset it. The verified snapshot above is the recovery point if the collection is
  modified while the guard is off.

---

## Addendum 1 (append-only): independent security review of `fc43878..65eb423`, PASS WITH NON-BLOCKERS

Read-only, with no network and no Qdrant server. `tests/p3_o3` reproduced: 16 passed. The payload-index test was shown
to be non-vacuous: with the guard off an indexing call is recorded, with it on none is.

The reviewer enumerated every Qdrant mutation call in `mao/`, `scripts/` and `app/`. None can write `mao_knowledge`
under `MAO_LEGACY_READ_ONLY=1`.

| path | how it is covered |
|---|---|
| `QdrantVectorWriter.upsert` | guarded |
| `ensure_qdrant_collection`, and `mirror_to_qdrant` through it | guarded |
| `drop_collection` | guarded |
| the Chroma writer | guarded by name |
| the ingestion routes | guarded, 409 |
| the read client's `create_payload_index` | guarded |
| `vector_topology` replay and `point_alias` | structurally unable to target it: suffix rule and served-name refusal |
| benchmark scripts | in-memory clients only |
| `set_payload`, `update_collection`, snapshot recover and the other low-level calls | no call sites |

* **Alias bypass:** none. An alias that points at the collection is refused, and a failed alias listing fails closed.
* **Default:** unchanged for every value other than exactly `1`.

Non-blocking notes (LOW), recorded rather than fixed now:

* **Process-start setting.** `QdrantVectorWriter._collection_ready` caches the first successful check, so the guard
  must be set before the process starts. Flipping it on mid-process does not re-check an existing writer instance.
* **Test gaps.** There are no direct tests for `mirror_to_qdrant`, for the Chroma writer under the guard, for a
  guard-off payload-index control in the file, or for an alias that points at `mao_knowledge`. Each is covered
  transitively or by the existing W10 alias tests.
* **The guard table above under-claims.** The Chroma writer and `mirror_to_qdrant` are also covered.
* **Read-side Chroma.** `get_or_create_collection` (`dense.py`) can create an empty Chroma collection. That is
  outside the Qdrant scope of O3.

The reviewer did not re-run the 964-test `tests/rag` and mypy results; they rest on this lane's own runs.
