"""W60 (W5-J2-2): how deep can the dense leg be read before ANN stops being exact?

Fusion reads the dense leg to depth 20-200, not 10. Wave 5 measured HNSW recall
only at @10/@50 (0.9943 @50 at the default ``hnsw_ef``). This probe measures
ANN-vs-exact recall at every depth the Wave-6 fusion grid may read, for every
``hnsw_ef`` it may pin, on both W5 candidate collections - read-only:

* ``mao_knowledge__dx_e9e0f4cda01f`` - the accepted J2 whole-document replay (584
  points, below Qdrant's full-scan threshold, so HNSW should never be consulted);
* ``mao_knowledge__dx_9b2c6e5ac067`` - the section-aware replay (18,581 points,
  HNSW-indexed): the >=10k-point case any chunked promotion would face.

Queries are the benchmark queries in the form every Wave-6 arm uses: the
production ``_expand_query`` output, embedded with the pinned incumbent encoder.
The declared rule (W6 resolution R6) is applied mechanically at the end.

Usage (primary checkout)::

    python -m scripts.probe_ann_depth --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

SCHEMA = "mao.reports.w6.ann_depth/1.0.0"
DEPTHS: tuple[int, ...] = (20, 50, 100, 200)
EF_GRID: tuple[int | None, ...] = (None, 128, 256, 512)
RECALL_FLOOR = 0.999
DEFAULT_OUT = _REPO_ROOT / "reports" / "w6" / "w60" / "ann_depth.json"
DEFAULT_ARTIFACT_ROOT = Path.home() / ".cache" / "mao" / "artifacts" / "mao-dense"


def smallest_sufficient_ef(rows: Sequence[Mapping[str, Any]], depth: int, floor: float = RECALL_FLOOR) -> Any:
    """The R6 rule: the smallest measured ``hnsw_ef`` whose mean recall@depth >= floor, else "exact".

    ``None`` (Qdrant's default ef) counts as the smallest when it suffices.
    """
    key = f"recall_at_{depth}"
    ordered = sorted(rows, key=lambda r: -1 if r["hnsw_ef"] is None else int(r["hnsw_ef"]))
    for row in ordered:
        if row[key]["mean"] >= floor:
            return row["hnsw_ef"] if row["hnsw_ef"] is not None else "default"
    return "exact"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--benchmark", type=Path, default=_REPO_ROOT / "mao" / "data" / "benchmark_v1.json")
    # W5-R6: .env's HF_HOME holds an incomplete snapshot; resolve the pinned files explicitly.
    parser.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache" / "huggingface" / "hub")
    # Where the W5 artifacts were built (PROJECT_STATE); .env's HF_HOME would move artifact_root().
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)

    from mao.eval.benchmark_contract import load_benchmark
    from mao.rag.dense_index import load_artifact
    from mao.rag.embedding_registry import INCUMBENT_SPEC_ID, resolver_at
    from mao.rag.retrieval.graph import _expand_query
    from mao.rag.vector_store import build_qdrant_client
    from mao.rag.vector_topology import ann_recall_against_exact
    from scripts.dense_encoders import load_encoder
    from scripts.run_baseline_benchmark import git_sha

    benchmark = load_benchmark(args.benchmark)
    expanded = [_expand_query(q.query) for q in benchmark.queries]
    encoder = load_encoder(INCUMBENT_SPEC_ID, resolve=resolver_at(args.hf_cache))
    vectors = encoder.encode_queries(expanded, batch_size=32)
    client = build_qdrant_client()
    root = args.artifact_root
    collections: dict[str, Any] = {}
    for label, directory, name in (
        ("whole_document", "dx_e9e0f4cda01f", "mao_knowledge__dx_e9e0f4cda01f"),
        ("section_aware", "dx_9b2c6e5ac067", "mao_knowledge__dx_9b2c6e5ac067"),
    ):
        path = next(p for p in root.iterdir() if p.name.startswith(directory))
        artifact = load_artifact(path)
        info = client.get_collection(name)
        rows = [
            ann_recall_against_exact(client, name, artifact, list(vectors), ks=DEPTHS, hnsw_ef=ef)
            for ef in EF_GRID
        ]
        collections[label] = {
            "collection": name,
            "artifact": artifact.directory.name,
            "points": int(client.count(name, exact=True).count),
            "indexed_vectors": int(info.indexed_vectors_count or 0),
            "full_scan_threshold_kb": int(info.config.hnsw_config.full_scan_threshold),
            "rows": rows,
            "rule_R6": {f"depth_{d}": smallest_sufficient_ef(rows, d) for d in DEPTHS},
        }
    report = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "git_sha": git_sha(),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "<unset: randomised>"),
        "threads": {"OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"], "torch": torch.get_num_threads()},
        "queries": len(expanded),
        "query_form": "production retrieval.graph._expand_query(query), pinned incumbent encoder",
        "encoder": INCUMBENT_SPEC_ID,
        "depths": list(DEPTHS),
        "hnsw_ef_grid": [e if e is not None else "default" for e in EF_GRID],
        "recall_floor": RECALL_FLOOR,
        "collections": collections,
        "access": "read-only query_points / count / get_collection; nothing written",
        "latency": "not recorded (S1)",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    for label, entry in collections.items():
        print(label, json.dumps(entry["rule_R6"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
