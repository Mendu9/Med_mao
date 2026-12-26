"""P2-12 (Wave 7, P7): materialise the promoted retrieval package on the cluster, prove it, switch it.

Steps, in order (primary checkout; each writes its evidence under ``reports/w7/promotion/``)::

    python -m scripts.promote_retrieval_package replay        # the hybrid replay, verified (writes one new
                                                               # identity-addressed collection; nothing else)
    python -m scripts.promote_retrieval_package equivalence   # server DBSF lists vs the measured local-mode lists
    python -m scripts.promote_retrieval_package manifest      # manifests/retrieval_package.manifest.json
    python -m scripts.promote_retrieval_package alias         # verify, then point alias mao_retrieval at it
    python -m scripts.promote_retrieval_package drill         # rollback drill: move the alias away, prove the
                                                               # request path refuses, restore, prove it serves
    python -m scripts.promote_retrieval_package reproduce     # production retrieve() over the alias reproduces
                                                               # the evaluated package lists (full set)

``mao_knowledge`` is never written: every write goes through ``mao.rag.vector_topology``, which
refuses the served name, and the alias refuses to point at it or to shadow it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

OUT = _REPO_ROOT / "reports" / "w7" / "promotion"
FROZEN = _REPO_ROOT / "manifests" / "candidates" / "fusion.candidate.json"
SELECTED = _REPO_ROOT / "reports" / "w7" / "eval" / "selected_lists.json"
ALIAS = "mao_retrieval"
PACKAGE_ID = "mao-retrieval"
PACKAGE_VERSION = "1.0.0"
LEGACY = "mao_knowledge"


@dataclass(frozen=True)
class PromotionTarget:
    """What a promotion run writes and switches (P08B B1.7). The module constants above are V1's."""

    version: str
    alias: str
    out: Path
    selected: Path
    frozen: Path
    manifest: Path


def _promoted_path() -> Path:
    from mao.rag.retrieval_package import PROMOTED_PACKAGE_PATH

    return PROMOTED_PACKAGE_PATH


#: Wave 7: package 1.0.0, served to chat through ``mao_retrieval``. Exactly the constants above.
V1 = PromotionTarget(version=PACKAGE_VERSION, alias=ALIAS, out=OUT, selected=SELECTED, frozen=FROZEN,
                     manifest=_promoted_path())
#: MAO-CORPUS-V2@0.1.0: package 2.0.0, served to the slice through ``mao_retrieval_v2`` (GO-3), never to chat.
V2 = PromotionTarget(version="2.0.0", alias="mao_retrieval_v2",
                     out=_REPO_ROOT / "reports" / "p3" / "corpus_v2" / "promotion",
                     selected=_REPO_ROOT / "reports" / "p3" / "corpus_v2" / "eval" / "selected_lists.json",
                     frozen=_REPO_ROOT / "manifests" / "candidates" / "fusion.corpus_v2.json",
                     manifest=_REPO_ROOT / "manifests" / "packages" / "retrieval_package.2.0.0.manifest.json")
TARGETS = {V1.version: V1, V2.version: V2}


def plan(target: PromotionTarget) -> dict[str, Any]:
    return {"version": target.version, "alias": target.alias, "out": target.out, "selected": target.selected,
            "frozen": target.frozen, "manifest": target.manifest}


def manifest_path(target: PromotionTarget) -> Path:
    """Where *target*'s manifest step may write. Only 1.0.0 owns the promoted (chat) manifest and alias."""
    promoted = _promoted_path()
    if target.version != V1.version and target.manifest.resolve() == promoted.resolve():
        raise SystemExit(f"package {target.version} may not write the 1.0.0 (chat) manifest; refusing")
    if target.version != V1.version and target.alias == V1.alias:
        raise SystemExit(f"package {target.version} may not use alias {V1.alias!r}; refusing")
    return target.manifest


class _NoCache:
    """A measurement reads nothing from, and writes nothing to, the shared query cache."""

    def make_semantic_key(self, query: str, **kwargs: Any) -> str:
        return "w7-promotion"

    def get(self, key: str) -> None:
        return None

    def set(self, key: str, value: Any) -> None:
        return None

    def clear(self) -> None:
        return None


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write(name: str, record: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return path


# --------------------------------------------------------------------------- the hybrid derivation


def hybrid_inputs() -> tuple[Any, Any, Any, list[Any], Any]:
    """(artifact, texts-by-row, HybridIdentity, sparse vectors by row, text_for) for the promoted identity."""
    from mao.rag.hybrid_index import HybridIdentity, document_vector
    from mao.rag.retrieval.sparse import INCUMBENT_BM25
    from mao.rag.retrieval.tokenize import get_tokenizer
    from scripts import fusion_legs

    identity = fusion_legs.load_common_identity()  # refuses unless dense, sparse and chunk manifest agree
    artifact = identity.artifact
    text_of = fusion_legs.text_for(identity)
    texts = [text_of[(ref.chunk_id, ref.doc_id)] for ref in artifact.refs]
    params = INCUMBENT_BM25
    hybrid, vocab = HybridIdentity.derive(artifact.identity.digest, texts, tokenizer_id=params.tokenizer_id,
                                          k1=params.k1, b=params.b)
    tokenize = get_tokenizer(params.tokenizer_id)
    vectors = [document_vector(tokenize(t), vocab, avgdl=hybrid.avgdl, k1=params.k1, b=params.b) for t in texts]
    return artifact, texts, hybrid, vectors, (lambda ref: text_of[(ref.chunk_id, ref.doc_id)])


def replay() -> dict[str, Any]:
    from mao.rag.vector_store import build_qdrant_client
    from mao.rag.vector_topology import hybrid_collection_name, replay_hybrid

    artifact, _, hybrid, vectors, text_for = hybrid_inputs()
    name = hybrid_collection_name(hybrid.digest)
    client = build_qdrant_client()
    legacy_before = _legacy_state(client)
    report = replay_hybrid(artifact, hybrid.digest, vectors, client, name, text_for, sample=artifact.n_rows)
    legacy_after = _legacy_state(client)
    record = {"schema": "mao.reports.w7.hybrid_replay/1.0.0", "generated_utc": _now(), "collection": name,
              "hybrid_identity": hybrid.as_dict(), "hybrid_identity_digest": hybrid.digest,
              "dense_artifact": artifact.directory.name, "replay": report,
              "legacy_unchanged": legacy_before == legacy_after, "legacy": legacy_after}
    _write("hybrid_replay.json", record)
    return record


def _legacy_state(client: Any) -> dict[str, Any]:
    from mao.rag.vector_topology import observed_config

    config = observed_config(client, LEGACY)
    return {"points": config["points"], "config": {k: v for k, v in config.items() if k != "points"}}


# --------------------------------------------------------------------------- server equivalence (W6-C1-1)


def equivalence() -> dict[str, Any]:
    """The cluster's DBSF lists against the local-mode lists W6/W7 measured, same query vectors."""
    from qdrant_client import models

    from mao.eval.benchmark_contract import load_benchmark
    from mao.eval.benchmark_metrics import STAGE_FUSION, evaluate_benchmark
    from mao.eval.comparison import compare, ranking_from_results
    from mao.eval.run_record import QuerySubset
    from mao.rag.contracts import UNCALIBRATED, RetrievalResult
    from mao.rag.hybrid_index import DENSE_VECTOR, PAYLOAD_ROW, SPARSE_VECTOR, query_vector, vocabulary
    from mao.rag.retrieval.fusion_config import load_frozen
    from mao.rag.vector_store import build_qdrant_client
    from mao.rag.vector_topology import hybrid_collection_name
    from scripts import fusion_legs
    from scripts.run_package_evaluation import DEFAULT_BENCHMARK, lists_digest, load_selected

    config, frozen = load_frozen(FROZEN)
    artifact, texts, hybrid, _, _ = hybrid_inputs()
    vocab = vocabulary(texts, hybrid.tokenizer_id)
    name = hybrid_collection_name(hybrid.digest)
    payload, local = load_selected(SELECTED.parent)
    if payload["lists_sha256"] != frozen["candidate_lists_sha256"]:
        raise SystemExit("the E7 selected lists are not the frozen candidate's; refusing")
    benchmark = load_benchmark(DEFAULT_BENCHMARK)
    query_ids = [q.query_id for q in benchmark.queries]
    expanded = fusion_legs.expand_queries([q.query for q in benchmark.queries])
    vectors = fusion_legs.encode_queries(expanded)
    client = build_qdrant_client()
    depth = config.depth
    server: dict[str, tuple[RetrievalResult, ...]] = {}
    for i, query_id in enumerate(query_ids):
        sparse = query_vector(expanded[i], vocab, hybrid.tokenizer_id)
        prefetch = [models.Prefetch(query=[float(x) for x in vectors[i]], using=DENSE_VECTOR, limit=depth,
                                    params=models.SearchParams(exact=True))]
        if sparse.indices:
            prefetch.append(models.Prefetch(query=models.SparseVector(indices=list(sparse.indices),
                                                                      values=list(sparse.values)),
                                            using=SPARSE_VECTOR, limit=depth))
        hits = client.query_points(name, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.DBSF),
                                   limit=2 * depth, with_payload=True).points
        ordered = sorted(hits, key=lambda h: (-float(h.score), int(h.payload[PAYLOAD_ROW])))
        server[query_id] = tuple(
            RetrievalResult.for_chunk(artifact.refs[int(h.payload[PAYLOAD_ROW])], score=float(h.score),
                                      score_scale=UNCALIBRATED, retriever_id="fusion.native_dbsf", rank=rank)
            for rank, h in enumerate(ordered, start=1))
    exact = sum(1 for q in query_ids if [(r.chunk_id, r.doc_id) for r in server[q]]
                == [(r.chunk_id, r.doc_id) for r in local[q]])
    top10 = sum(1 for q in query_ids if [r.doc_id for r in server[q][:10]] == [r.doc_id for r in local[q][:10]])
    max_score_diff = max(abs(a.score - b.score) for q in query_ids for a, b in zip(server[q], local[q], strict=False)
                         if (a.chunk_id, a.doc_id) == (b.chunk_id, b.doc_id))
    subsets = (QuerySubset.stratified_id_prefix(benchmark, n_tuning=44, n_held_out=16), QuerySubset.whole_set(benchmark))
    comparisons = []
    for subset in subsets:
        bench = subset.restrict(benchmark)

        def report(lists: Any, bench: Any = bench) -> Any:
            return evaluate_benchmark(bench, {q.query_id: ranking_from_results(lists[q.query_id], require_c2=True)
                                              for q in bench.queries}, stage=STAGE_FUSION)

        comparisons.append(compare(report(local), report(server), subset_id=subset.subset_id,
                                   baseline_label="local-mode native_dbsf", candidate_label="cluster native_dbsf",
                                   subset=subset).as_dict())
    record = {
        "schema": "mao.reports.w7.server_equivalence/1.0.0", "generated_utc": _now(), "residual": "W6-C1-1",
        "collection": name, "queries": len(query_ids), "depth": depth,
        "local_lists_sha256": payload["lists_sha256"], "server_lists_sha256": lists_digest(server),
        "identical_lists": exact, "identical_top10_documents": top10,
        "max_abs_score_diff_on_shared_items": max_score_diff,
        "comparisons": comparisons,
        "equivalent": exact == len(query_ids) or all(c["verdict"] != "worse" for c in comparisons),
        "note": "same query vectors (the benchmark encoder at the pinned revision) on both sides, so only the "
                "fusion engine differs; dense prefetch searched exactly (584 points)",
    }
    _write("server_equivalence.json", record)
    return record


# --------------------------------------------------------------------------- the package manifest


def _sha256_lf(path: Path) -> str:
    """sha256 of the file with CRLF normalised to LF: core.autocrlf rewrites line endings on checkout,
    so a raw-byte digest of a tracked text file would be a property of the machine, not the repository."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def manifest() -> dict[str, Any]:
    from mao.artifacts.index_manifest import combined_manifest_checksum, shipped_index_manifest
    from mao.rag.retrieval.fusion_config import load_frozen
    from mao.rag.retrieval_package import PACKAGE_SCHEMA, PROMOTED_PACKAGE_PATH, load_package, with_digest
    from mao.rag.vector_topology import HYBRID_CONTRACT_VERSION, hybrid_collection_name

    config, frozen = load_frozen(FROZEN)
    artifact, _, hybrid, _, _ = hybrid_inputs()
    chunk, sparse, vector = (shipped_index_manifest(k) for k in ("chunk", "sparse", "vector"))
    replay_record = json.loads((OUT / "hybrid_replay.json").read_text(encoding="utf-8"))
    equivalence_record = json.loads((OUT / "server_equivalence.json").read_text(encoding="utf-8"))
    if replay_record["hybrid_identity_digest"] != hybrid.digest or not equivalence_record["equivalent"]:
        raise SystemExit("the replay or the server-equivalence proof does not support this package; refusing")
    body = {
        "schema": PACKAGE_SCHEMA,
        "package_id": PACKAGE_ID,
        "version": PACKAGE_VERSION,
        "status": "promoted (Wave 7 / D1 / P2-12, MAO-P2-W7D1@1.0.0)",
        "components": {
            "corpus": {"artifact_id": chunk.source.artifact_id, "repo": chunk.source.repo,
                       "revision": chunk.source.revision, "documents_sha256": chunk.source.sha256,
                       "manifest": "manifests/corpus.manifest.json",
                       "manifest_sha256_lf": _sha256_lf(_REPO_ROOT / "manifests" / "corpus.manifest.json")},
            "chunking": {"manifest_id": chunk.manifest_id, "chunker_id": chunk.chunker_id,
                         "chunk_ids_digest": chunk.output.sha256},
            "sparse": {"manifest_id": sparse.manifest_id, "output_sha256": sparse.output.sha256,
                       "tokenizer_id": hybrid.tokenizer_id, "k1": hybrid.k1, "b": hybrid.b,
                       "chunker_id": sparse.chunker_id,
                       "implementation": "qdrant-native-sparse (Modifier.IDF) over client-side BM25 tf "
                                         "(mao.rag.hybrid_index), vocabulary derived from the mao-sparse-v1 corpus",
                       "vocabulary_sha256": hybrid.vocabulary_sha256, "hybrid_identity": hybrid.as_dict(),
                       "hybrid_identity_digest": hybrid.digest},
            "dense": {"manifest_id": vector.manifest_id, "model_id": artifact.identity.embedding.model_id,
                      "model_revision": artifact.identity.embedding.revision,
                      "identity": artifact.identity.digest, "vectors_sha256": artifact.vectors_sha256,
                      "artifact": artifact.directory.name, "chunker_id": artifact.identity.chunks.chunker_id,
                      "collection_contract": HYBRID_CONTRACT_VERSION, "search": {"mode": "exact"},
                      "build_environment": json.loads((_REPO_ROOT / "reports" / "w5" / "dense" / "dense_benchmark.json")
                                                      .read_text(encoding="utf-8"))["build_environment"],
                      "build_environment_note": "W5-J2-1: not part of the identity; bytes reproduce only under it; "
                                                "serving equality is verified at 1e-6"},
            "fusion": {"config": config.as_dict(), "config_digest": config.digest(),
                       "candidate_lists_sha256": frozen["candidate_lists_sha256"],
                       "source": "manifests/candidates/fusion.candidate.json",
                       "execution": "server-side (Qdrant Query API FusionQuery DBSF); proven equivalent on the "
                                    "cluster: reports/w7/promotion/server_equivalence.json"},
            "reranker": None,
            "graph": None,
            "ontology": {"query_expansion": "mao.rag.retrieval.graph._expand_query",
                         "manifest_id": "manifests/ontology.manifest.json",
                         "manifest_sha256_lf": _sha256_lf(_REPO_ROOT / "manifests" / "ontology.manifest.json")},
            "benchmark": {"benchmark_id": frozen["benchmark"]["benchmark_id"],
                          "fingerprint": frozen["benchmark"]["fingerprint"],
                          "known_bias": "title-derived, positive qrels only (W5-B1-1); P2-14 gold set pending"},
            "serving": {"alias": ALIAS, "collection": hybrid_collection_name(hybrid.digest), "top_n": config.depth,
                        "top_k": "cfg.reranker_top_k (unchanged)"},
            "rollback": {"previous": "legacy-incumbent @ 7ff76b6 (RRF k60 1:1 depth 20, graph expansion, "
                                     "bge-reranker-v2-m3 @953dc6f6), served from mao_knowledge",
                         "collection": LEGACY,
                         "procedure": "(a) alias: python -m scripts.promote_retrieval_package drill shows the "
                                      "request path refuses when the alias leaves the package collection; "
                                      "(b) full: revert the promotion merge on phase/2-integration - "
                                      "retrieve() then runs the incumbent against mao_knowledge (untouched)"},
        },
        "combined_manifest_checksum": combined_manifest_checksum(),
        "evidence": {"decision": "reports/w7/DECISIONS.md", "fusion_stage": "reports/w7/eval/fusion_stage.json",
                     "rerank_stage": "reports/w7/eval/rerank_stage.json",
                     "replay": "reports/w7/promotion/hybrid_replay.json",
                     "server_equivalence": "reports/w7/promotion/server_equivalence.json",
                     "incumbent_remeasured": "reports/w7/incumbent/"},
    }
    document = with_digest(body)
    PROMOTED_PACKAGE_PATH.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                                     newline="\n")
    package = load_package(PROMOTED_PACKAGE_PATH)
    return {"path": PROMOTED_PACKAGE_PATH.relative_to(_REPO_ROOT).as_posix(), "label": package.label,
            "digest": package.digest}


# --------------------------------------------------------------------------- alias + drill


def alias() -> dict[str, Any]:
    from mao.rag.retrieval_package import PROMOTED_PACKAGE_PATH, load_package, verify_against_shipped_manifests
    from mao.rag.vector_store import build_qdrant_client
    from mao.rag.vector_topology import point_alias, verify_hybrid_collection

    package = load_package(PROMOTED_PACKAGE_PATH)
    verify_against_shipped_manifests(package)
    artifact, _, hybrid, vectors, text_for = hybrid_inputs()
    if hybrid.digest != package.sparse_parameters["hybrid_identity_digest"]:
        raise SystemExit("the rebuilt hybrid identity is not the package's; refusing to switch")
    client = build_qdrant_client()
    legacy_before = _legacy_state(client)
    verification = verify_hybrid_collection(client, package.collection, artifact, hybrid.digest, vectors, text_for,
                                            sample=artifact.n_rows)
    previous = point_alias(client, package.alias, package.collection, served=LEGACY)
    record = {"schema": "mao.reports.w7.alias/1.0.0", "generated_utc": _now(), "alias": package.alias,
              "collection": package.collection, "previous_target": previous, "package": package.label,
              "package_digest": package.digest, "verification_before_switch": verification,
              "legacy_unchanged": legacy_before == _legacy_state(client), "legacy": _legacy_state(client)}
    _write("alias.json", record)
    return record


def drill() -> dict[str, Any]:
    """Rollback drill (a): alias away -> the request path refuses; alias back -> it serves the package."""
    from mao.rag.retrieval import hybrid as hybrid_leg
    from mao.rag.retrieval import pipeline
    from mao.rag.retrieval_package import RetrievalPackageError
    from mao.rag.vector_store import build_qdrant_client
    from mao.rag.vector_topology import alias_target, point_alias

    package = pipeline.promoted_package()
    client = build_qdrant_client()
    decoy = next(c.name for c in client.get_collections().collections if c.name.startswith(f"{LEGACY}__dx_"))
    steps: list[dict[str, Any]] = []
    query = "donepezil in patients with bradycardia"

    pipeline._cache = _NoCache()  # type: ignore[assignment]  # this process ends with the drill

    def attempt(label: str) -> None:
        hybrid_leg._serving_checked_for = None  # a fresh process would check again
        try:
            results = pipeline.retrieve(query)
            steps.append({"step": label, "alias_target": alias_target(client, package.alias), "served": len(results)})
        except RetrievalPackageError as exc:
            steps.append({"step": label, "alias_target": alias_target(client, package.alias),
                          "refused": type(exc).__name__, "reason": str(exc)[:200]})

    attempt("promoted")
    point_alias(client, package.alias, decoy, served=LEGACY)
    try:
        attempt("alias moved to another verified replay")
    finally:
        point_alias(client, package.alias, package.collection, served=LEGACY)
    attempt("alias restored")
    ok = ("served" in steps[0] and "refused" in steps[1] and "served" in steps[2]
          and alias_target(client, package.alias) == package.collection)
    from scripts.run_baseline_benchmark import git_sha

    record = {"schema": "mao.reports.w7.rollback_drill/1.0.0", "generated_utc": _now(), "package": package.label,
              "package_digest": package.digest, "git_sha": git_sha(), "decoy": decoy, "steps": steps, "passed": ok,
              "scope": "fail-closed check: moving the alias away makes a FRESH process refuse (the serving check is "
                       "cached per process); it is not a rollback to a previous package - that is the full rollback",
              "full_rollback": "revert the promotion merge: retrieve() runs the incumbent against mao_knowledge"}
    _write("rollback_drill.json", record)
    return record


def reproduce(out_name: str = "request_path_reproduction.json") -> dict[str, Any]:
    """The production ``retrieve()`` (fusion stage, over the alias) against the evaluated package lists."""
    import time

    from mao.eval.benchmark_contract import load_benchmark
    from mao.eval.benchmark_metrics import STAGE_FUSION, document_ranking_from_chunks, evaluate_benchmark
    from mao.eval.comparison import compare, ranking_from_results
    from mao.eval.run_record import QuerySubset
    from mao.rag.retrieval import pipeline
    from scripts.run_baseline_benchmark import git_sha
    from scripts.run_package_evaluation import DEFAULT_BENCHMARK, load_selected

    payload, local = load_selected(SELECTED.parent)
    benchmark = load_benchmark(DEFAULT_BENCHMARK)
    served: dict[str, tuple[str, ...]] = {}
    latencies: list[float] = []
    captured: dict[str, Any] = {}

    def observer(stage: str, chunks: Sequence[Any], elapsed: float) -> None:
        captured[stage] = list(chunks)

    previous = pipeline.set_stage_observer(observer)
    real_cache, pipeline._cache = pipeline._cache, _NoCache()  # type: ignore[assignment]
    try:
        for query in benchmark.queries:
            captured.clear()
            started = time.perf_counter()
            pipeline.retrieve(query.query, domain=query.domain)
            latencies.append((time.perf_counter() - started) * 1000.0)
            if "fusion" not in captured:
                raise SystemExit(f"{query.query_id}: no fusion observation (a cache hit is not a measurement)")
            served[query.query_id] = tuple(document_ranking_from_chunks(str(c["doc_id"]) for c in captured["fusion"]))
    finally:
        pipeline.set_stage_observer(previous)
        pipeline._cache = real_cache
    evaluated = {q: ranking_from_results(lst, require_c2=True) for q, lst in local.items()}
    identical = sum(1 for q in served if served[q] == evaluated[q])
    identical_top10 = sum(1 for q in served if served[q][:10] == evaluated[q][:10])
    comparisons = []
    for subset in (QuerySubset.stratified_id_prefix(benchmark, n_tuning=44, n_held_out=16), QuerySubset.whole_set(benchmark)):
        bench = subset.restrict(benchmark)
        base = evaluate_benchmark(bench, {q.query_id: evaluated[q.query_id] for q in bench.queries}, stage=STAGE_FUSION)
        cand = evaluate_benchmark(bench, {q.query_id: served[q.query_id] for q in bench.queries}, stage=STAGE_FUSION)
        comparisons.append(compare(base, cand, subset_id=subset.subset_id, baseline_label="evaluated package (E7)",
                                   candidate_label="production retrieve() over the alias", subset=subset).as_dict())
    ordered = sorted(latencies)
    record = {
        "schema": "mao.reports.w7.request_path_reproduction/1.0.0", "generated_utc": _now(), "git_sha": git_sha(),
        "package": pipeline.promoted_package().label, "package_digest": pipeline.promoted_package().digest,
        "queries": len(served), "identical_document_rankings": identical, "identical_top10": identical_top10,
        "comparisons": comparisons,
        "reproduced": all(c["verdict"] != "worse" for c in comparisons),
        "latency_ms": {"p50": ordered[len(ordered) // 2], "p95": ordered[int(0.95 * (len(ordered) - 1))],
                       "note": "end-to-end retrieve() wall time incl. the cluster round trip, query embedding "
                               "and MMR; S1 only if the run was alone (recorded in the verification ledger)"},
        "threads": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")},
        "note": "production embeds with mao.rag.embedder (sentence-transformers at the pinned revision); the "
                "evaluation encoded with scripts.dense_encoders at the same revision (W5: cosine >= 0.99999999)",
    }
    _write(out_name, record)
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("replay", "equivalence", "manifest", "alias", "drill", "reproduce"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--target", choices=sorted(TARGETS), default=V1.version)
    args = parser.parse_args(argv)
    if args.target != V1.version:
        manifest_path(TARGETS[args.target])
        raise SystemExit(f"package {args.target}: the steps need its B4 inputs (dense artifact, frozen fusion "
                         "candidate, selected lists); they are implemented in B5/B6 under GO-2/GO-3")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)
    record = {"replay": replay, "equivalence": equivalence, "manifest": manifest, "alias": alias, "drill": drill,
              "reproduce": reproduce}[args.step]()
    summary = {k: v for k, v in record.items() if k not in ("replay", "comparisons", "verification_before_switch",
                                                           "hybrid_identity", "steps")}
    print(json.dumps(summary, indent=1, default=str)[:3000])
    if args.step == "drill":
        print(json.dumps(record["steps"], indent=1))
        return 0 if record["passed"] else 1
    if args.step == "equivalence":
        return 0 if record["equivalent"] else 1
    if args.step == "reproduce":
        return 0 if record["reproduced"] else 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
