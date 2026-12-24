"""Does the in-image replica return the same evidence as the cloud package? (D-03 HA, gate 3)

Read-only, and the owner runs it: the cloud side needs the Space's Qdrant credentials. It opens a
temporary COPY of the replica, so Qdrant never writes into the image copy. For every question of the
frozen W7-S1 evalset it compares the ordered chunk ids of the top-N fused candidates. A different
order is a different retrieval, so it fails; score differences are only reported.

    QDRANT_URL=... QDRANT_API_KEY=... python -m scripts.check_replica_equivalence --pass gate > gate.json

1. ``--pass gate`` (no pin yet): the only caller that waives "a digest must be pinned". If the verdict
   is EQUIVALENT, the owner pins the reported ``content_digest`` in
   ``mao/rag/retrieval/replica_identity.py::EXPECTED_CONTENT_DIGEST``.
2. ``--pass verify`` (the default): the same comparison with the pin required.

Exit status: 0 every question matches, 1 any does not, 2 the check could not run. Run it, and the build, in the
image's own environment: ``environment_differs`` in the report must be empty. The report carries
exception types, never messages: it is pasted into the record, and a transport message names the cluster.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.build_retrieval_replica import DEFAULT_OUTPUT, built_with, environment_differs

DEFAULT_TOP = 10
#: Above this a score difference says the stores are configured differently; below it is float noise.
SCORE_TOLERANCE = 1e-4
#: What the report may carry of the replica's self-reported identity. Project, do not dump.
IDENTITY_FIELDS = ("schema", "package_digest", "collection", "points_count", "vocabulary_sha256", "embedder")

Search = Callable[[str], Sequence[Mapping[str, Any]]]


def projected_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    return {field: identity[field] for field in IDENTITY_FIELDS if field in identity}


def compare(cloud: Sequence[Mapping[str, Any]], replica: Sequence[Mapping[str, Any]],
            top: int = DEFAULT_TOP) -> dict[str, Any]:
    """One question's verdict. Pure. Two empty lists do not match: a comparison of nothing proves nothing."""
    a, b = list(cloud)[:top], list(replica)[:top]
    cloud_ids, replica_ids = [str(c["chunk_id"]) for c in a], [str(c["chunk_id"]) for c in b]
    delta = max((abs(float(x["score"]) - float(y["score"])) for x, y in zip(a, b)), default=0.0)
    return {"ids_match": bool(cloud_ids) and cloud_ids == replica_ids, "max_score_delta": delta,
            "scores_within_tolerance": delta <= SCORE_TOLERANCE, "cloud_ids": cloud_ids, "replica_ids": replica_ids}


def compare_all(questions: Sequence[Mapping[str, Any]], cloud: Search, replica: Search, top: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for question in questions:
        row: dict[str, Any] = {"question_id": question.get("question_id", ""), "ids_match": False}
        lists = []
        for side, search in (("cloud", cloud), ("replica", replica)):
            try:
                lists.append(search(str(question["question"])))
            except Exception as exc:  # noqa: BLE001 - the type only
                row["error"] = f"{side}: {type(exc).__name__}"
                break
        if len(lists) == 2:
            row.update(compare(lists[0], lists[1], top))
        out.append(row)
    return out


def report(package: Any, identity: Mapping[str, Any], digest: str, results: Sequence[Mapping[str, Any]],
           top: int) -> dict[str, Any]:
    from mao.rag.retrieval.replica_identity import CONTENT_DIGEST_SPEC

    matched = sum(1 for r in results if r["ids_match"])
    return {"schema": "mao.p04b.replica_equivalence/2.0.0", "package_digest": package.digest,
            "replica_identity": projected_identity(identity), "content_digest": digest,
            "content_digest_spec": CONTENT_DIGEST_SPEC, "checked_with": built_with(),
            "environment_differs": environment_differs(), "top": top,
            "questions": len(results), "matched": matched,
            "verdict": "EQUIVALENT" if results and matched == len(results) else "NOT EQUIVALENT",
            "results": list(results)}


def check(root: Path, *, gate: bool, top: int, limit: int = 0) -> dict[str, Any]:
    """Verify a copy of the replica at *root* and compare it with the cloud."""
    from mao.rag.local_qdrant import local_qdrant_client
    from mao.rag.retrieval import hybrid, replica
    from mao.rag.retrieval.pipeline import promoted_package
    from mao.rag.retrieval.replica_identity import read_identity, verify_replica
    from scripts.w7s1_evalset import load_frozen

    package = promoted_package()
    depth = package.fusion.depth
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        copy = Path(scratch) / "replica"
        shutil.copytree(root, copy)
        identity = read_identity(copy)
        client = local_qdrant_client(copy / replica.STORE_DIR)
        try:
            digest = verify_replica(client, package, identity, require_pinned_digest=not gate)

            def from_replica(query: str) -> list[dict[str, Any]]:
                return replica._chunks(replica._query(client, package, *replica._query_vectors(query, package), depth),
                                       package)

            questions = load_frozen()["questions"]
            results = compare_all(questions[:limit] if limit else questions,
                                  lambda q: hybrid.native_hybrid_search(q, package, depth=depth), from_replica, top)
        finally:
            client.close()
    return report(package, identity, digest, results, top)


def main(argv: Sequence[str] | None = None) -> int:
    from mao.rag.retrieval.replica_identity import ReplicaRefused

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pass", dest="which", choices=("gate", "verify"), default="verify")
    parser.add_argument("--replica", type=Path, default=DEFAULT_OUTPUT, help="the built replica")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP)
    parser.add_argument("--limit", type=int, default=0, help="first N questions only; never EQUIVALENT")
    args = parser.parse_args(argv)
    try:
        body = check(args.replica, gate=args.which == "gate", top=args.top, limit=args.limit)
    except Exception as exc:  # noqa: BLE001
        reason = str(exc) if isinstance(exc, ReplicaRefused) else type(exc).__name__
        print(f"the check could not run: {reason}", file=sys.stderr)
        return 2
    if args.limit:
        body["verdict"] = "PARTIAL"
    json.dump(body, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0 if body["verdict"] == "EQUIVALENT" else 1


if __name__ == "__main__":  # pragma: no cover - operator entry point
    raise SystemExit(main())
