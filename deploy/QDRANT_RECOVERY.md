# Qdrant: keeping the library alive and rebuilding it

The public demo's library is the retrieval package 1.0.0 collection on Qdrant Cloud:
`mao_knowledge__hx_73380376ef0e` (584 documents), reached through the alias `mao_retrieval`
(`manifests/retrieval_package.manifest.json`). The Space carries **no copy of the index** (owner
decision, 2026-12-11): there is no tier 2. If the cluster cannot be queried, every search answers with
the tier-3 refusal (`evidence_service_unavailable`, `mao/agents/evidence_refusal.py`): no answer is
generated and no other source is consulted. A lost cluster therefore stops the demo's searches until
it is rebuilt. This page covers the two things that keep the cluster itself healthy.

## 1. Read-only ping, twice a week

The Space pings Qdrant every 23 hours (`deploy/huggingface/space_entrypoint.py`), but only while the
Space is awake. A sleeping Space sends nothing, and Qdrant Cloud suspends a free cluster that has
been idle too long (check Qdrant's current policy for the exact limits). So a ping also runs from
outside the Space:

* **Where:** a scheduled GitHub Actions workflow on the public repository, run on
  Mondays and Thursdays at 06:00 UTC, plus `workflow_dispatch` so it can be run by hand.
* **Key:** a **read-only** Qdrant API key made for this purpose only, stored as the repository secret
  `QDRANT_READ_KEY`, with the URL in `QDRANT_URL`. Never the read-write key.
* **What it does:** one `GET {QDRANT_URL}/collections/mao_knowledge__hx_73380376ef0e` with header
  `api-key: ${{ secrets.QDRANT_READ_KEY }}`. It fails the run unless the status is 200 and
  `result.points_count` is 584. A failed run emails the repository owner, which is the alert.
* **What it never does:** write, create, delete or change anything; send any question text.

The workflow is kept at `deploy/github/qdrant-weekly-ping.yml` (owner decision OD-P11-5, 2026-12-13) and
installed as `.github/workflows/qdrant-weekly-ping.yml`. `tests/rag/test_rebuild_retrieval_collection.py`
checks that it is read-only and that both copies match. Its core:

```yaml
name: qdrant-weekly-ping
on:
  schedule: [{cron: "0 6 * * 1,4"}]
  workflow_dispatch: {}
permissions: {}
jobs:
  ping:
    runs-on: ubuntu-latest
    timeout-minutes: 5
    steps:
      - name: Read the collection's point count
        env:
          QDRANT_URL: ${{ secrets.QDRANT_URL }}
          QDRANT_READ_KEY: ${{ secrets.QDRANT_READ_KEY }}
        run: |
          count=$(curl -fsS --max-time 30 -H "api-key: $QDRANT_READ_KEY" \
            "$QDRANT_URL/collections/mao_knowledge__hx_73380376ef0e" | jq -r '.result.points_count')
          test "$count" = "584" || { echo "points_count=$count, expected 584"; exit 1; }
```

It needs a read-only key on Qdrant Cloud and the two repository secrets. GitHub stops a scheduled
workflow after 60 days without activity in the repository; re-enable it on the Actions page.

## 2. Rebuilding the 1.0.0 collection from local files

Use this when the cluster has lost the collection (a suspended cluster that was deleted, a new
cluster), or to prove that a rebuild is still possible.

**Inputs (all local):** the pinned corpus (`mao-corpus-source` at the revision in the manifest) and
the dense artifact `dx_e9e0f4cd…` under `~/.cache/mao/artifacts/`. No model is run and nothing is
downloaded. The script refuses before any write unless these inputs give exactly the digests the
manifest pins (hybrid identity `73380376ef0e…`, dense identity `e9e0f4cd…`, collection name).

**Rehearsal (offline; touches no cluster):**

```bash
python -m scripts.rebuild_retrieval_collection --local <empty directory>
```

It replays the collection into a Qdrant local-mode store with the same code that built the cluster's
collection (`mao.rag.vector_topology.replay_hybrid`), verifies every point (dense vector, sparse
vector, payload), and points the `mao_retrieval` alias at it. Expected output: `"collection":
"mao_knowledge__hx_73380376ef0e"`, `"points": 584`, `"created": true`. Rehearsed 2026-12-13 with
that result.

**Real rebuild (owner only; this writes to Qdrant):**

1. Pause the Space (see `deploy/LAUNCH_RUNBOOK.md`), or accept that every search answers with the
   tier-3 refusal meanwhile. There is no in-image copy to serve from.
2. Set `QDRANT_URL` and the **read-write** `QDRANT_API_KEY` for the target cluster in your shell.
3. Run `python -m scripts.rebuild_retrieval_collection --cluster --confirm-cluster-write`.
   It is idempotent: an existing collection that already verifies is left alone, and the alias is
   switched only if it points elsewhere.
4. If the cluster is new, update the Space's `QDRANT_URL` and `QDRANT_API_KEY` secrets and restart it.
5. Check: `python -m scripts.check_replica_equivalence` (the default `--pass verify`, against the
   pinned digest), then one search on the Space.

**Tests:** `tests/rag/test_rebuild_retrieval_collection.py` runs the same rebuild on an in-memory
Qdrant: it builds and verifies the collection and points the alias; a second run writes nothing;
inputs that are not the package are refused before any write; the pins are the manifest's; and the
cluster is never opened without both flags.
