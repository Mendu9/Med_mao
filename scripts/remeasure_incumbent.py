"""P2-12-REQ-W5-1 (Wave 7, E7): verify the served replay, then re-measure the incumbent on it.

``verify``  read-only. The identity-addressed collection is checked as the replay of its
            dense-index artifact (``vector_topology.verify_collection``: config, point count,
            identity on every point, seeded vectors within 1e-6, payload incl. text) and censused
            against the pinned corpus (``vector_topology.audit_collection``: 0 non-C2 points, 0
            out-of-corpus documents, 0 admitted documents absent). Writes ``replay_verification.json``.

``fusion``  the incumbent configuration through the production ``retrieve()`` with its dense leg
            reading the verified collection (``QDRANT_COLLECTION`` set for this process only), up to
            the fusion observation (reranker never loaded) - ``scripts.run_fusion_ablation``'s
            incumbent arm, full set.

``rerank``  the same, end to end with the incumbent reranker (bge-reranker-v2-m3 @953dc6f6) on
            sorted-id-prefix/44+16@1 (the W6 A1 bound): the served top_k is recorded per query.

``verify`` writes nothing. ``fusion``/``rerank`` drive the legacy dense client, which at 6d0a1c6
created two payload indexes (``entities``, ``domain``) on the collection it reads - the W7 run left
them on ``mao_knowledge__dx_e9e0f4cda01f`` (G7-1; no point, vector or payload value changed). That
client now refuses to index identity-addressed replays (``mao/rag/retrieval/dense.py``), so a re-run
writes nothing. Usage (primary checkout)::

    python -m scripts.remeasure_incumbent verify --artifact dx_<64 hex>
    python -m scripts.remeasure_incumbent fusion --artifact dx_<64 hex>
    python -m scripts.remeasure_incumbent rerank --artifact dx_<64 hex>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_ARTIFACT_ROOT = Path.home() / ".cache" / "mao" / "artifacts" / "mao-dense"
DEFAULT_OUT = _REPO_ROOT / "reports" / "w7" / "incumbent"
IDENTITY_SEPARATOR = "__dx_"
SERVED_BASE = "mao_knowledge"


def collection_for(artifact_dir: str) -> str:
    """The identity-addressed replay name of an artifact directory (``dx_<64 hex>``)."""
    if not artifact_dir.startswith("dx_") or len(artifact_dir) != 67:
        raise SystemExit(f"{artifact_dir!r} is not a dense-index artifact directory name")
    return f"{SERVED_BASE}{IDENTITY_SEPARATOR}{artifact_dir[3:15]}"


def _text_for(artifact: Any) -> Any:
    from scripts.run_sparse_benchmark import load_whole_document_corpus

    corpus = load_whole_document_corpus()
    text_of_doc = dict(zip(corpus.doc_ids, corpus.texts, strict=True))
    return lambda ref: ref.text_from(text_of_doc[ref.doc_id])


def verify(artifact_dir: str, out: Path) -> dict[str, Any]:
    from mao.corpus.source import corpus_manifest, load_corpus_documents
    from mao.rag.dense_index import load_artifact
    from mao.rag.vector_store import build_qdrant_client
    from mao.rag.vector_topology import audit_collection, verify_collection

    artifact = load_artifact(DEFAULT_ARTIFACT_ROOT / artifact_dir)
    name = collection_for(artifact_dir)
    client = build_qdrant_client()
    report = verify_collection(client, name, artifact, _text_for(artifact), sample=min(artifact.n_rows, 2048))
    from scripts.run_sparse_benchmark import _refuse_fetch

    admitted = [d.pmcid for d in load_corpus_documents(fetch=_refuse_fetch)]
    census = audit_collection(client, name, admitted_doc_ids=admitted, declared={
        "chunker_id": artifact.identity.chunks.chunker_id, "corpus_revision": corpus_manifest().revision,
    })
    ok = (census["c2_chunk_id_points"] == census["points"] == artifact.n_rows
          and census["documents_in_pinned_corpus"] == census["distinct_documents"] == len(admitted)
          and census["admitted_documents_absent"] == 0)
    record = {
        "schema": "mao.reports.w7.replay_verification/1.0.0",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "requirement": "P2-12-REQ-W5-1",
        "collection": name,
        "artifact": artifact_dir,
        "verification": report.as_dict(),
        "census": {k: v for k, v in census.items() if k != "top_documents_by_points"},
        "admitted_documents": len(admitted),
        "verified": ok,
        "writes": "none (read-only: get_collection, count, retrieve, scroll)",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "replay_verification.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8", newline="\n")
    return record


def _set_collection(artifact_dir: str) -> str:
    """Point this process's dense leg at the verified replay. Must run before mao.core.config is imported."""
    if "mao.core.config" in sys.modules:
        raise SystemExit("mao.core.config was imported before the collection override; refusing")
    name = collection_for(artifact_dir)
    os.environ["QDRANT_COLLECTION"] = name
    return name


def fusion(artifact_dir: str, out: Path, threads: int) -> int:
    name = _set_collection(artifact_dir)
    from scripts.run_fusion_ablation import main as ablation_main

    code = ablation_main(["--full", "--arms", "incumbent", "--threads", str(threads), "--out-dir", str(out / "fusion")])
    from mao.core.config import cfg

    note = {"collection_read": cfg.qdrant_collection, "requested": name}
    (out / "fusion" / "collection.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8", newline="\n")
    return code if cfg.qdrant_collection == name else 3


def rerank(artifact_dir: str, out: Path, threads: int) -> int:
    name = _set_collection(artifact_dir)
    from scripts.run_baseline_benchmark import _doc_id_of, git_sha
    from scripts.run_fusion_ablation import _pin_and_read_threads, isolated_cache

    omp, torch_threads, device = _pin_and_read_threads(threads)
    from mao.core.config import cfg
    from mao.eval.benchmark_contract import load_benchmark
    from mao.eval.benchmark_metrics import document_ranking_from_chunks
    from mao.eval.run_record import QuerySubset
    from mao.rag.reranker_registry import pinned_revision
    from mao.rag.retrieval import pipeline

    if cfg.qdrant_collection != name:
        raise SystemExit(f"the dense leg reads {cfg.qdrant_collection!r}, not {name!r}")
    if os.getenv("MAO_DISABLE_RERANKER", "0") == "1":
        raise SystemExit("MAO_DISABLE_RERANKER=1: the incumbent's rerank stage cannot be measured")
    benchmark = load_benchmark(_REPO_ROOT / "mao" / "data" / "benchmark_v1.json")
    subset = QuerySubset.stratified_id_prefix(benchmark, n_tuning=44, n_held_out=16)
    rows: list[dict[str, Any]] = []
    stages: dict[str, list[Any]] = {}

    def observer(stage: str, chunks: Sequence[Any], elapsed: float) -> None:
        stages[stage] = [list(chunks), elapsed]

    previous = pipeline.set_stage_observer(observer)
    (out / "rerank").mkdir(parents=True, exist_ok=True)
    try:
        with isolated_cache(pipeline, "w7inc", datetime.now(timezone.utc).strftime("%H%M%S")):
            for index, query in enumerate(subset.restrict(benchmark).queries, start=1):
                stages.clear()
                started = time.perf_counter()
                pipeline.retrieve_incumbent(query.query, domain=query.domain)
                if set(stages) != {"fusion", "rerank"}:
                    raise SystemExit(f"{query.query_id}: stages observed {sorted(stages)}; a cache hit is not a measurement")
                rows.append({
                    "query_id": query.query_id, "split": query.split,
                    "fusion_docs": list(document_ranking_from_chunks(d for d in map(_doc_id_of, stages["fusion"][0]) if d)),
                    "rerank_docs": list(document_ranking_from_chunks(d for d in map(_doc_id_of, stages["rerank"][0]) if d)),
                    "rerank_scores": [float(getattr(c, "score", 0.0)) for c in stages["rerank"][0]],
                    "total_ms": (time.perf_counter() - started) * 1000.0,
                })
                print(f"  [incumbent rerank] {index}/60 {rows[-1]['total_ms']:.0f} ms", flush=True)
    finally:
        pipeline.set_stage_observer(previous)
    record = {
        "schema": "mao.reports.w7.incumbent_rerank/1.0.0",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "git_sha": git_sha(),
        "collection": name,
        "reranker": {"model": cfg.reranker_model, "revision": pinned_revision(cfg.reranker_model)},
        "top_n": cfg.reranker_top_n, "top_k": cfg.reranker_top_k,
        "subset": subset.as_dict(),
        "threads": {"OMP_NUM_THREADS": omp, "torch_num_threads": torch_threads, "device": device},
        "latency_note": "wall time per query as run; an S1 number only if the machine was otherwise idle "
                        "(see the probe for the S1 profile)",
        "queries": rows,
    }
    (out / "rerank" / "incumbent_rerank.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                                           encoding="utf-8", newline="\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("verify", "fusion", "rerank"))
    parser.add_argument("--artifact", required=True, help="dense-index artifact directory name (dx_<64 hex>)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.mode == "verify":
        record = verify(args.artifact, args.out)
        print(json.dumps({k: record[k] for k in ("collection", "verified", "census")}, indent=1))
        return 0 if record["verified"] else 1
    if args.mode == "fusion":
        return fusion(args.artifact, args.out, args.threads)
    return rerank(args.artifact, args.out, args.threads)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
