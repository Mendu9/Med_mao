"""W9 / L9R shared core: the frozen sets, the frozen control (arm A) in-process, and the W7-S1 evaluation core.

Arm A is the FROZEN CONTROL exactly as served - ``retrieval.graph._expand_query`` then
``retrieval.hybrid.native_hybrid_search`` (and, for the served top-5, ``pipeline.retrieve``) with the
promoted package - but executed against an IN-PROCESS Qdrant local-mode replica of the promoted hybrid
collection (resolution R5). A worktree must not touch shared Qdrant (its alias is workspace-qualified and
absent), so the replica is built from the package's pinned inputs with the same functions the promotion
used (``scripts.promote_retrieval_package.hybrid_inputs`` + ``vector_topology.replay_hybrid``), named as the
package's collection, and only this process's read client and serving check are pointed at it. Nothing
is written to any server. Fidelity is checked against the W7-S1 arm-A lists before any W9 use
(``reproduce``).

Metrics, the seeded paired bootstrap and the blind-judgment relevance are REUSED from
``scripts.w7s1_common`` (no second implementation).
"""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w7s1_common import (  # noqa: E402  (re-exported: one implementation)
    DECIDING,
    PRIMARY,
    answerable,
    gold_hop_docs,
    hop_docs,
    mean,
    metrics,
    paired,
    write_json,
)

OUT = _REPO_ROOT / "reports" / "w9" / "residuals"
RUNS = _REPO_ROOT / "reports" / "w9" / "runs"
W9_JUDGMENTS = OUT / "judgments" / "judgments.jsonl"
W7S1_LISTS = _REPO_ROOT / "reports" / "w7s1" / "ablation" / "lists.json"
DEPTH = 100
CONTRACT_REF = "MAO-P2-W9D3@1.0.0"


# --------------------------------------------------------------------------- the sets


def w9_set() -> dict[str, Any]:
    from scripts.w9_evalset import load_frozen

    return load_frozen()


def w7s1_set() -> dict[str, Any]:
    from scripts.w7s1_evalset import load_frozen

    return load_frozen()


def load_judgments(path: Path) -> dict[tuple[str, str], list[int]]:
    """(question_id, doc_id) -> hops the blind judge found supported (empty = judged not relevant)."""
    out: dict[tuple[str, str], list[int]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[(row["question_id"], row["doc_id"])] = sorted(int(h) for h in row.get("supports_hops") or [])
    return out


def w7s1_judgments() -> dict[tuple[str, str], list[int]]:
    from scripts.w7s1_common import load_judgments as w7s1_load

    return w7s1_load()


def split_ids(questions: Sequence[Mapping[str, Any]], split: str) -> list[str]:
    return [q["question_id"] for q in answerable(questions) if q["split"] == split]


# --------------------------------------------------------------------------- arm A in-process

_local: dict[str, Any] = {}


def install_local_control() -> Any:
    """Build the in-process replica once and point this process's hybrid read path at it. Returns the package."""
    if "package" in _local:
        return _local["package"]
    from mao.rag.retrieval import hybrid, pipeline
    from mao.rag.vector_topology import hybrid_collection_name, local_qdrant_client, replay_hybrid
    from scripts.promote_retrieval_package import hybrid_inputs

    package = pipeline.promoted_package()
    artifact, _, identity, vectors, text_for = hybrid_inputs()
    name = hybrid_collection_name(identity.digest, base="mao_knowledge")
    if name != package.collection:
        raise SystemExit(f"re-derived hybrid collection {name} != package collection {package.collection}; refusing")
    client = local_qdrant_client()
    report = replay_hybrid(artifact, identity.digest, vectors, client, name, text_for, sample=artifact.n_rows)
    hybrid._client = client  # this process only: the read client is the in-process replica
    hybrid.check_serving = lambda _client, pkg: pkg.collection  # type: ignore[assignment]
    _local.update(package=package, client=client, replay=report)
    return package


def control_retriever() -> tuple[Any, Any]:
    """(package, run) - run(query, extra_terms='') -> (doc ranking, doc scores) through the served query path."""
    from mao.rag.retrieval.graph import _expand_query
    from mao.rag.retrieval.hybrid import native_hybrid_search

    package = install_local_control()

    def run(query: str, extra_terms: str = "") -> tuple[list[str], list[float], list[dict[str, Any]]]:
        expanded = _expand_query(query)
        if extra_terms:
            expanded = f"{expanded} {extra_terms}"
        chunks = native_hybrid_search(expanded, package, depth=package.fusion.depth)
        docs: list[str] = []
        scores: list[float] = []
        for c in chunks:
            if c["doc_id"] not in docs:
                docs.append(str(c["doc_id"]))
                scores.append(float(c["score"]))
        return docs, scores, chunks

    return package, run


def served_retrieve() -> Any:
    """``pipeline.retrieve`` (served top-K after the package's reranker/fallback and MMR), no cache."""
    from mao.rag.retrieval import pipeline
    from scripts.promote_retrieval_package import _NoCache

    install_local_control()
    pipeline._cache = _NoCache()  # type: ignore[assignment]
    return pipeline.retrieve


def reproduce() -> dict[str, Any]:
    """Arm A in-process vs the W7-S1 arm-A lists (measured on the cluster): identical document rankings?"""
    data = w7s1_set()
    recorded = json.loads(W7S1_LISTS.read_text(encoding="utf-8"))
    if recorded["evalset_sha256"] != data["evalset_sha256"]:
        raise SystemExit("W7-S1 lists were not made on the frozen W7-S1 set")
    package, run = control_retriever()
    same10 = same100 = 0
    diffs = []
    for q in data["questions"]:
        docs = run(q["question"])[0][:DEPTH]
        want = recorded["questions"][q["question_id"]]["A"]
        same10 += docs[:10] == want[:10]
        same100 += docs == want
        if docs[:10] != want[:10]:
            diffs.append({"question_id": q["question_id"], "overlap_at_10": len(set(docs[:10]) & set(want[:10]))})
    result = {"schema": "mao.w9.control_reproduction/1.0.0", "package": package.label, "package_digest": package.digest,
              "collection": package.collection, "backend": "qdrant-client local mode (in-process); no server",
              "replay": {k: v for k, v in _local["replay"].items() if k != "verification"},
              "replay_verified": bool(_local["replay"].get("verification")),
              "w7s1_questions": len(data["questions"]), "identical_top10": same10, "identical_top100": same100,
              "differences": diffs,
              "rule": "arm A in-process is used for W9 only if its top-10 document ranking equals the recorded "
                      "W7-S1 cluster ranking for every W7-S1 question"}
    write_json(OUT / "control" / "reproduction.json", result)
    return result


__all__ = ["CONTRACT_REF", "DECIDING", "DEPTH", "OUT", "PRIMARY", "RUNS", "W9_JUDGMENTS", "answerable",
           "control_retriever", "gold_hop_docs", "hop_docs", "install_local_control", "load_judgments", "mean",
           "metrics", "paired", "reproduce", "served_retrieve", "split_ids", "w7s1_judgments", "w7s1_set", "w9_set",
           "write_json"]
