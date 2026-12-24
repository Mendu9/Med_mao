"""P2-7: replay a dense-index artifact into its identity-addressed collection, and verify it.

Replays twice (the second must be a verified no-op), records the served
collection's point count and config before and after (it must not move), and —
given query vectors — measures HNSW recall against exact search on the replayed
collection. Writes only ``<qualified base>__dx_<identity>``; the served name is
refused by :func:`mao.rag.vector_topology.require_candidate_name`.

``--local`` replays into Qdrant local mode instead of the configured cluster.

Usage (J2, primary checkout)::

    python -m scripts.replay_dense_index --artifact <dir>/dx_<digest> --queries-npy q.npy \\
        --out reports/w5/j2/replay.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

from mao.rag.dense_index import load_artifact  # noqa: E402
from mao.rag.vector_store import QDRANT, collection_name  # noqa: E402
from mao.rag.vector_topology import (  # noqa: E402
    ann_recall_against_exact,
    candidate_collection_name,
    observed_config,
    replay,
)

EF_VALUES: tuple[int | None, ...] = (None, 128, 256)


def _served_state(client: Any, name: str) -> dict[str, Any]:
    if name not in {c.name for c in client.get_collections().collections}:
        return {"collection": name, "present": False}
    observed = observed_config(client, name)
    return {"collection": name, "present": True, "points": int(client.count(name, exact=True).count),
            "config": {k: v for k, v in observed.items() if k != "points"}}


def _wait_until_indexed(client: Any, name: str, *, timeout_s: float = 900.0, poll_s: float = 10.0) -> dict[str, Any]:
    """Block until the collection is green, its optimizer idle, and the indexed count stable.

    ANN recall measured while segments are still unindexed is partly exact search,
    so it would flatter HNSW. Records the state the measurement ran against.
    """
    deadline = time.monotonic() + timeout_s
    previous = None
    while True:
        info = client.get_collection(name)
        state = {"status": str(getattr(info.status, "value", info.status)),
                 "optimizer": str(info.optimizer_status), "points": info.points_count,
                 "indexed_vectors": info.indexed_vectors_count}
        if state["status"] == "green" and state["optimizer"] == "ok" and state == previous:
            return state | {"settled": True}
        if time.monotonic() > deadline:
            return state | {"settled": False}
        previous = state
        time.sleep(poll_s)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", action="store_true", help="replay into Qdrant local mode")
    parser.add_argument("--queries-npy", type=Path, default=None)
    args = parser.parse_args(argv)
    from mao.corpus.source import load_corpus_documents

    def refuse(**kwargs: object) -> None:
        raise RuntimeError(f"attempted to download the corpus ({kwargs})")

    artifact = load_artifact(args.artifact)
    texts = {d.pmcid: d.text for d in load_corpus_documents(fetch=refuse)}

    def text_for(ref: Any) -> str:
        return str(ref.text_from(texts[ref.doc_id]))

    if args.local:
        from mao.rag.vector_topology import local_qdrant_client

        client: Any = local_qdrant_client()
    else:
        from mao.rag.vector_store import build_qdrant_client

        client = build_qdrant_client()
    served = collection_name(QDRANT)
    name = candidate_collection_name(artifact.identity)
    served_before = _served_state(client, served)
    started = time.perf_counter()
    first = replay(artifact, client, name, text_for, served=served)
    first_seconds = time.perf_counter() - started
    second = replay(artifact, client, name, text_for, served=served)
    served_after = _served_state(client, served)
    ann = []
    index_state: dict[str, Any] = {}
    if args.queries_npy is not None:
        index_state = _wait_until_indexed(client, name)
        queries = np.load(args.queries_npy, allow_pickle=False)
        ann = [ann_recall_against_exact(client, name, artifact, list(queries), ks=(10, 50), hnsw_ef=ef)
               for ef in EF_VALUES]
    report = {
        "schema": "mao.reports.w5.replay/1.0.0",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "backend": "qdrant-local-mode" if args.local else "configured cluster",
        "artifact": {"directory": artifact.directory.name, "identity": artifact.identity.digest,
                     "rows": artifact.n_rows, "vectors_sha256": artifact.vectors_sha256,
                     "chunks_sha256": artifact.chunks_sha256, "chunker_id": artifact.identity.chunks.chunker_id,
                     "model": f"{artifact.identity.embedding.model_id}@{artifact.identity.embedding.revision}"},
        "collection": name,
        "first_replay": first.as_dict() | {"wall_seconds_not_S1": round(first_seconds, 1)},
        "second_replay": second.as_dict(),
        "second_replay_is_noop": (not second.created and second.upserted == 0
                                  and second.verification.points == first.verification.points),
        "served_collection_before": served_before,
        "served_collection_after": served_after,
        "served_collection_unchanged": served_before == served_after,
        "index_state_at_ann": index_state,
        "ann_vs_exact": ann,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("collection", "second_replay_is_noop", "served_collection_unchanged")}))
    for row in ann:
        print(json.dumps(row))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
