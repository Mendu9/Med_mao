"""Rebuild the retrieval package 1.0.0 collection from local files (P11; runbook: deploy/QDRANT_RECOVERY.md).

    python -m scripts.rebuild_retrieval_collection --local DIR                       # rehearsal, offline
    python -m scripts.rebuild_retrieval_collection --cluster --confirm-cluster-write # owner only

The inputs are the package's own (the pinned corpus and dense artifact, read from the local cache),
replayed by the code that built the cluster's collection (``replay_hybrid``), verified point by point,
and then the serving alias is pointed at it. It refuses before any write unless the inputs derive the
digests the promoted manifest pins. A second run against a collection that already verifies writes
nothing. ``--cluster`` writes to the cluster named by QDRANT_URL and is for the owner alone: it is
used only when the cluster has lost the collection (a suspended or deleted free cluster).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

MANIFEST = _REPO_ROOT / "manifests" / "retrieval_package.manifest.json"


class Pins(NamedTuple):
    hybrid_digest: str
    dense_identity: str
    collection: str
    alias: str


def package_pins(path: Path = MANIFEST) -> Pins:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != "1.0.0":
        raise SystemExit(f"{path.name} is version {manifest.get('version')!r}, not 1.0.0; refusing")
    parts = manifest["components"]
    return Pins(hybrid_digest=parts["sparse"]["hybrid_identity_digest"], dense_identity=parts["dense"]["identity"],
                collection=parts["serving"]["collection"], alias=parts["serving"]["alias"])


def _package_inputs() -> tuple[Any, Any, Any, list[Any], Any]:  # pragma: no cover - needs the local cache
    from scripts.promote_retrieval_package import hybrid_inputs

    return hybrid_inputs()


def rebuild(client: Any, pins: Pins, *, inputs: Callable[[], tuple[Any, Any, Any, list[Any], Any]] = _package_inputs,
            served: str | None = None) -> dict[str, Any]:
    """Make *pins.collection* the verified replay on *client* and point *pins.alias* at it."""
    from mao.rag.vector_topology import alias_target, hybrid_collection_name, point_alias, replay_hybrid

    artifact, _, hybrid, vectors, text_for = inputs()
    base = pins.collection.rsplit("__hx_", 1)[0]
    derived = Pins(hybrid_digest=hybrid.digest, dense_identity=artifact.identity.digest,
                   collection=hybrid_collection_name(hybrid.digest, base=base), alias=pins.alias)
    if derived != pins:
        diff = [field for field in Pins._fields if getattr(derived, field) != getattr(pins, field)]
        raise SystemExit(f"the local inputs are not the 1.0.0 package (differs in: {', '.join(diff)}); refusing")
    report = replay_hybrid(artifact, hybrid.digest, vectors, client, pins.collection, text_for, served=served,
                           sample=artifact.n_rows)
    previous = None
    if alias_target(client, pins.alias) != pins.collection:
        previous = point_alias(client, pins.alias, pins.collection, served=served)
    return {"collection": pins.collection, "created": report["created"], "upserted": report.get("upserted", 0),
            "points": client.count(pins.collection, exact=True).count, "alias": pins.alias,
            "alias_previous": previous}


def _cluster_client() -> Any:  # pragma: no cover - the owner's hand-run path
    from mao.rag.vector_store import build_qdrant_client

    return build_qdrant_client()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--local", type=Path, help="rehearse into a new local-mode store at this directory")
    target.add_argument("--cluster", action="store_true", help="write to the cluster named by QDRANT_URL")
    parser.add_argument("--confirm-cluster-write", action="store_true")
    args = parser.parse_args(argv)
    if args.cluster:
        if not args.confirm_cluster_write:
            raise SystemExit("--cluster writes to Qdrant; add --confirm-cluster-write (owner only)")
        client = _cluster_client()
    else:
        if args.local.exists() and any(args.local.iterdir()):
            raise SystemExit(f"{args.local} is not empty; a rehearsal starts from nothing")
        from mao.rag.local_qdrant import local_qdrant_client

        args.local.mkdir(parents=True, exist_ok=True)
        client = local_qdrant_client(args.local)
    print(json.dumps(rebuild(client, package_pins()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
