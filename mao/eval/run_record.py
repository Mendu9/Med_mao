"""§5.4: the run record a benchmark run must emit, or the run does not count.

Audit §5.4 lists what every benchmark run has to record::

    corpus revision (immutable HF sha)      + documents.parquet sha256
    chunker_id and parameters
    embedding model id + revision + dimension + normalization
    index manifest checksum
    BM25 parameters (k1, b) and tokenizer id
    RRF k and per-list weights
    reranker model id + revision + top_n/top_k
    seed, library versions, device (cpu/cuda), thread count
    git SHA of the code that ran it

and §5.3 adds the cost metrics and the requirement that **Recall@k at the fusion
stage is reported separately from the rerank stage** — "otherwise a reranker gets
credit for recall it cannot create".

Three design decisions, each of which exists because the alternative has already
gone wrong somewhere in this repository:

**The provenance is read, not typed.** Almost every field above is derived from
the shipped C6 manifests (:mod:`mao.artifacts.index_manifest`) and from
:data:`mao.core.config.cfg`, which are the same sources the production path
reads. A run record whose numbers are re-typed by the person writing it is a
caption; one that is read from the artifacts is a record. The exceptions are the
values that have no other home — the pipeline's RRF ``k`` and list weights, the
seed, and the git SHA — and each of those is a required constructor argument, so
omitting one raises rather than defaulting.

**The fusion/rerank pairing is structural.** A
:class:`~mao.eval.benchmark_metrics.BenchmarkReport` carries one ``stage``, so
pairing a fusion report with its rerank report used to be a convention: two
objects a caller was trusted to put side by side, with nothing checking that they
came from the same run, covered the same queries, or were even labelled the way
the caller believed. :class:`StagedRunRecord` refuses a pair that disagrees on
the benchmark fingerprint, on the query ids in either split, or on which stage is
which. §5.3's requirement is then a property of the type rather than of the
caller's care.

**The known bias travels with the numbers.** The benchmark set is on the derived
branch: every query is its own document's title, so the set systematically
favours lexical retrieval (BM25) over dense. Task 5 made ``load_benchmark`` and
``evaluate_benchmark`` warn. The run record is the artifact a later wave reads
when it wants to beat this baseline, and a baseline compared against without that
sentence in view is a trap — so :class:`StagedRunRecord` refuses an empty
``known_bias`` on the derived branch, exactly as ``BenchmarkSet`` does.

Nothing here reaches a network, and nothing here changes what the pipeline does.
"""
from __future__ import annotations

import json
import platform
import sys
from importlib import metadata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from mao.artifacts.index_manifest import (
    combined_manifest_checksum,
    manifest_checksums,
    shipped_index_manifest,
)
from mao.eval.benchmark_contract import (
    PROVENANCE_CORPUS_DERIVATION,
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
    BenchmarkSet,
)
from mao.eval.benchmark_metrics import (
    STAGE_FUSION,
    STAGE_RERANK,
    BenchmarkReport,
)

#: The schema of the JSON this module emits. Bumped when a field is added or
#: removed, so a later wave reading an older record knows what it is holding.
RUN_RECORD_SCHEMA = "mao.eval.run_record/1.0.0"

#: The declared id of "we measured every query in the set". A subset must name
#: itself, and the full set names itself too, so that a record never leaves the
#: question open — see :class:`QuerySubset`.
FULL_SET = "full"


class RunRecordError(ValueError):
    """A run record is missing something §5.4 requires, or contradicts itself."""


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RunRecordError(
            f"{name} must be a non-empty string, got {value!r}. §5.4 requires it, and "
            "a record carrying a blank where a pin belongs is not a record."
        )
    return value


@dataclass(frozen=True)
class QuerySubset:
    """Which queries were measured, declared so a later wave can measure the same.

    R-36: "a subset chosen at measurement time and not recorded makes the
    incumbent baseline unreproducible and incomparable with every later wave that
    beats it." So the subset is a value with an id, a human-readable definition
    and the resolved query ids — not a slice taken in a loop.

    ``subset_id`` is :data:`FULL_SET` when every query in the set was measured.
    That is stated rather than inferred: "no subset was declared" and "the full
    set was measured" must not share a representation.
    """

    subset_id: str
    definition: str
    query_ids: tuple[str, ...]
    n_available: int
    source_benchmark_id: str
    source_fingerprint: str

    def __post_init__(self) -> None:
        _require_text(self.subset_id, "subset_id")
        _require_text(self.definition, "definition")
        _require_text(self.source_benchmark_id, "source_benchmark_id")
        _require_text(self.source_fingerprint, "source_fingerprint")
        if not isinstance(self.query_ids, tuple) or not self.query_ids:
            raise RunRecordError("a subset with no queries measures nothing")
        if len(set(self.query_ids)) != len(self.query_ids):
            raise RunRecordError("query_ids contains a duplicate")
        if self.n_available < len(self.query_ids):
            raise RunRecordError(
                f"{len(self.query_ids)} queries measured out of {self.n_available} "
                "available; a subset cannot be larger than the set it came from"
            )
        if self.subset_id == FULL_SET and len(self.query_ids) != self.n_available:
            raise RunRecordError(
                f"subset_id is {FULL_SET!r} but only {len(self.query_ids)} of "
                f"{self.n_available} queries were measured. A partial run labelled as "
                "the full set is the exact misreading R-36 exists to prevent."
            )
        object.__setattr__(self, "query_ids", tuple(sorted(self.query_ids)))

    @property
    def is_full(self) -> bool:
        return self.subset_id == FULL_SET

    @classmethod
    def whole_set(cls, benchmark: BenchmarkSet) -> "QuerySubset":
        """Every query in *benchmark*, declared as such."""
        return cls(
            subset_id=FULL_SET,
            definition=(
                f"all {len(benchmark.queries)} queries of {benchmark.benchmark_id}, "
                "both splits, no sampling"
            ),
            query_ids=tuple(query.query_id for query in benchmark.queries),
            n_available=len(benchmark.queries),
            source_benchmark_id=benchmark.benchmark_id,
            source_fingerprint=benchmark.fingerprint(),
        )

    @classmethod
    def stratified_id_prefix(
        cls, benchmark: BenchmarkSet, *, n_tuning: int, n_held_out: int
    ) -> "QuerySubset":
        """The first *n* query ids of each split in ascending lexicographic order.

        Deterministic, declared, and reproducible from the benchmark file alone —
        the three properties R-36 requires of any subset, and the reason the
        selection is not a sample drawn at measurement time.

        Ordering by ``query_id`` is what makes this unbiased without a random
        seed: a query id is ``c5_`` followed by the SHA-256 of the query's
        content, so lexicographic order is a fixed permutation that has nothing
        to do with the document's subject, length, grade count or position in the
        corpus. Sorting by anything a human would recognise — the query text, the
        document id, generation order — would stratify the subset along an axis
        the benchmark is measured on.

        Both splits are subsetted proportionally and reported separately, so the
        held-out split stays a held-out split rather than becoming a rounding
        error.
        """
        if n_tuning < 1 or n_held_out < 1:
            raise RunRecordError(
                f"both splits must be represented (n_tuning={n_tuning}, "
                f"n_held_out={n_held_out}); dropping the held-out split loses the only "
                "thing it is for"
            )
        chosen: list[str] = []
        for split, want in ((SPLIT_TUNING, n_tuning), (SPLIT_HELD_OUT, n_held_out)):
            available = sorted(query.query_id for query in benchmark.split(split))
            if want > len(available):
                raise RunRecordError(
                    f"asked for {want} {split!r} queries but the set has {len(available)}"
                )
            chosen.extend(available[:want])
        return cls(
            subset_id=f"sorted-id-prefix/{n_tuning}+{n_held_out}@1",
            definition=(
                "the first N query_ids of each split in ascending lexicographic order: "
                f"{n_tuning} of {len(benchmark.split(SPLIT_TUNING))} tuning and "
                f"{n_held_out} of {len(benchmark.split(SPLIT_HELD_OUT))} held_out. "
                "query_id is 'c5_' + sha256 of the query's content, so this order is "
                "independent of subject, length and corpus position. Reproduce with "
                "mao.eval.run_record.QuerySubset.stratified_id_prefix("
                f"load_benchmark(...), n_tuning={n_tuning}, n_held_out={n_held_out})."
            ),
            query_ids=tuple(chosen),
            n_available=len(benchmark.queries),
            source_benchmark_id=benchmark.benchmark_id,
            source_fingerprint=benchmark.fingerprint(),
        )

    def restrict(self, benchmark: BenchmarkSet) -> BenchmarkSet:
        """*benchmark* narrowed to this subset, refusing a query it does not hold."""
        if benchmark.fingerprint() != self.source_fingerprint:
            raise RunRecordError(
                "this subset was declared against benchmark "
                f"{self.source_fingerprint!r}, not {benchmark.fingerprint()!r}"
            )
        wanted = set(self.query_ids)
        queries = tuple(query for query in benchmark.queries if query.query_id in wanted)
        if len(queries) != len(wanted):  # pragma: no cover - the fingerprint check precedes it
            raise RunRecordError("the subset names a query the benchmark does not hold")
        return BenchmarkSet(
            benchmark_id=benchmark.benchmark_id,
            generator_version=benchmark.generator_version,
            corpus_revision=benchmark.corpus_revision,
            provenance_branch=benchmark.provenance_branch,
            known_bias=benchmark.known_bias,
            queries=queries,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "subset_id": self.subset_id,
            "definition": self.definition,
            "source_benchmark_id": self.source_benchmark_id,
            "source_fingerprint": self.source_fingerprint,
            "is_full": self.is_full,
            "n_measured": len(self.query_ids),
            "n_available": self.n_available,
            "query_ids": list(self.query_ids),
        }


@dataclass(frozen=True)
class RunProvenance:
    """Every §5.4 field. Frozen, validated, and mostly read from the artifacts.

    Construct it with :meth:`from_environment` rather than by hand: the hand-built
    path exists for tests, and a field typed by hand is a field that can disagree
    with what ran.
    """

    corpus_revision: str
    corpus_documents_sha256: str
    chunker_id: str
    chunker_parameters: Mapping[str, object]
    embedding_model_id: str
    embedding_revision: str
    embedding_dimension: int
    embedding_normalization: str
    index_manifest_checksum: str
    index_manifest_checksums: Mapping[str, str]
    bm25_k1: float
    bm25_b: float
    bm25_tokenizer_id: str
    rrf_k: int
    rrf_list_weights: Mapping[str, float]
    reranker_model_id: str
    reranker_revision: str
    reranker_top_n: int
    reranker_top_k: int
    reranker_enabled: bool
    seed: int
    library_versions: Mapping[str, str]
    device: str
    omp_num_threads: str
    torch_num_threads: int
    git_sha: str

    def __post_init__(self) -> None:
        for name in (
            "corpus_revision",
            "corpus_documents_sha256",
            "chunker_id",
            "embedding_model_id",
            "embedding_revision",
            "embedding_normalization",
            "index_manifest_checksum",
            "bm25_tokenizer_id",
            "reranker_model_id",
            "reranker_revision",
            "device",
            "omp_num_threads",
            "git_sha",
        ):
            _require_text(getattr(self, name), name)
        if self.device not in {"cpu", "cuda"}:
            raise RunRecordError(f"device must be 'cpu' or 'cuda', got {self.device!r}")
        for name in ("embedding_dimension", "rrf_k", "reranker_top_n", "reranker_top_k"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise RunRecordError(f"{name} must be a positive int, got {value!r}")
        if self.torch_num_threads < 1:
            raise RunRecordError(
                "torch_num_threads must be pinned and positive; S1 requires the thread "
                f"count recorded, got {self.torch_num_threads!r}"
            )
        if not self.index_manifest_checksums:
            raise RunRecordError("index_manifest_checksums is empty; §5.4 requires them")
        if not self.library_versions:
            raise RunRecordError("library_versions is empty; §5.4 requires them")
        if not self.rrf_list_weights:
            raise RunRecordError(
                "rrf_list_weights is empty; §5.4 requires the per-list weights, and "
                "'they were all 1.0' is a value to record rather than one to omit"
            )
        for name in ("chunker_parameters", "index_manifest_checksums", "library_versions",
                     "rrf_list_weights"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    @classmethod
    def from_environment(
        cls,
        *,
        rrf_k: int,
        rrf_list_weights: Mapping[str, float],
        seed: int,
        git_sha: str,
        reranker_enabled: bool,
        omp_num_threads: str,
        torch_num_threads: int,
        library_versions: Mapping[str, str],
        device: str,
    ) -> "RunProvenance":
        """Read every derivable §5.4 field from the shipped manifests and config.

        The arguments are the values that live nowhere else: the pipeline's RRF
        parameters, the seed, the SHA of the code that ran, whether the reranker
        was on, and the pinned thread counts. They are required rather than
        defaulted, because a thread count that defaults is a thread count nobody
        pinned.
        """
        from mao.core.config import cfg
        from mao.rag.reranker_registry import pinned_revision

        vector = shipped_index_manifest("vector")
        sparse = shipped_index_manifest("sparse")
        chunk = shipped_index_manifest("chunk")
        if vector.model is None:  # pragma: no cover - the parser requires it
            raise RunRecordError("the vector manifest carries no model pin")
        return cls(
            corpus_revision=vector.source.revision,
            corpus_documents_sha256=vector.source.sha256,
            chunker_id=chunk.chunker_id,
            chunker_parameters=dict(chunk.build_parameters),
            embedding_model_id=vector.model.model_id,
            embedding_revision=vector.model.revision,
            embedding_dimension=vector.model.dimension,
            embedding_normalization=vector.model.normalization,
            index_manifest_checksum=combined_manifest_checksum(),
            index_manifest_checksums=dict(manifest_checksums()),
            bm25_k1=float(sparse.build_parameters["k1"]),
            bm25_b=float(sparse.build_parameters["b"]),
            bm25_tokenizer_id=str(sparse.build_parameters["tokenizer_id"]),
            rrf_k=rrf_k,
            rrf_list_weights=dict(rrf_list_weights),
            reranker_model_id=cfg.reranker_model,
            reranker_revision=pinned_revision(cfg.reranker_model),
            reranker_top_n=cfg.reranker_top_n,
            reranker_top_k=cfg.reranker_top_k,
            reranker_enabled=reranker_enabled,
            seed=seed,
            library_versions=dict(library_versions),
            device=device,
            omp_num_threads=omp_num_threads,
            torch_num_threads=torch_num_threads,
            git_sha=git_sha,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "corpus": {
                "revision": self.corpus_revision,
                "documents_parquet_sha256": self.corpus_documents_sha256,
            },
            "chunker": {"chunker_id": self.chunker_id, "parameters": dict(self.chunker_parameters)},
            "embedding": {
                "model_id": self.embedding_model_id,
                "revision": self.embedding_revision,
                "dimension": self.embedding_dimension,
                "normalization": self.embedding_normalization,
            },
            "index_manifest_checksum": self.index_manifest_checksum,
            "index_manifest_checksums": dict(self.index_manifest_checksums),
            "bm25": {"k1": self.bm25_k1, "b": self.bm25_b, "tokenizer_id": self.bm25_tokenizer_id},
            "rrf": {"k": self.rrf_k, "list_weights": dict(self.rrf_list_weights)},
            "reranker": {
                "model_id": self.reranker_model_id,
                "revision": self.reranker_revision,
                "top_n": self.reranker_top_n,
                "top_k": self.reranker_top_k,
                "enabled": self.reranker_enabled,
            },
            "seed": self.seed,
            "library_versions": dict(self.library_versions),
            "device": self.device,
            "threads": {
                "OMP_NUM_THREADS": self.omp_num_threads,
                "torch_num_threads": self.torch_num_threads,
            },
            "git_sha": self.git_sha,
        }


@dataclass(frozen=True)
class StagedRunRecord:
    """A whole benchmark run: provenance, subset, bias, and BOTH stages.

    The fusion and rerank reports are separate fields rather than a list, so
    §5.3's "Recall@k at the FUSION stage separately from the RERANK stage" cannot
    be satisfied by two reports that happen to be adjacent. ``__post_init__``
    refuses a pair that is not what it claims.
    """

    schema: str
    provenance: RunProvenance
    subset: QuerySubset
    known_bias: str
    provenance_branch: str
    benchmark_id: str
    benchmark_fingerprint: str
    fusion: BenchmarkReport
    rerank: BenchmarkReport
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _require_text(self.schema, "schema")
        _require_text(self.benchmark_id, "benchmark_id")
        _require_text(self.benchmark_fingerprint, "benchmark_fingerprint")
        if self.fusion.stage != STAGE_FUSION:
            raise RunRecordError(
                f"the fusion slot holds a {self.fusion.stage!r} report. §5.3 requires "
                "Recall at fusion reported separately from rerank, and a mislabelled "
                "pair credits the reranker with recall it cannot create."
            )
        if self.rerank.stage != STAGE_RERANK:
            raise RunRecordError(
                f"the rerank slot holds a {self.rerank.stage!r} report; see the fusion "
                "slot's message"
            )
        for name in ("fusion", "rerank"):
            report: BenchmarkReport = getattr(self, name)
            if report.benchmark_fingerprint != self.benchmark_fingerprint:
                raise RunRecordError(
                    f"the {name} report was scored against benchmark "
                    f"{report.benchmark_fingerprint!r}, not {self.benchmark_fingerprint!r}. "
                    "Two stages scored against different sets are not a pair."
                )
            if report.cost is None:
                raise RunRecordError(
                    f"the {name} report carries no cost. §5.3 requires p50/p95 latency "
                    "per stage, peak RSS and CPU seconds per query; a run record "
                    "without them describes quality at an unknown price."
                )
            if not (report.index_manifest_checksum or "").strip():
                raise RunRecordError(
                    f"the {name} report carries no index_manifest_checksum. §5.4 requires "
                    "it, and the C6 manifests exist — leaving the field at its "
                    "placeholder None would emit a record that cannot say which index "
                    "the numbers were taken against."
                )
        for split in (SPLIT_TUNING, SPLIT_HELD_OUT):
            left = _split_query_ids(self.fusion, split)
            right = _split_query_ids(self.rerank, split)
            if left != right:
                raise RunRecordError(
                    f"the two stages cover different queries in the {split!r} split "
                    f"({len(left ^ right)} differ); per-stage comparison over different "
                    "query sets is not a comparison"
                )
        if not _split_query_ids(self.fusion, SPLIT_HELD_OUT):
            # F-2: the held-out split is the one a comparison decides on
            # (mao.eval.comparison). A record without it carries nothing that could
            # confirm a result, however it reads.
            raise RunRecordError(
                f"the record scores no {SPLIT_HELD_OUT!r} query. A run record must carry "
                "both splits; the held-out one is where a later wave's claim is decided."
            )
        measured = set(self.subset.query_ids)
        covered = _split_query_ids(self.fusion, SPLIT_TUNING) | _split_query_ids(
            self.fusion, SPLIT_HELD_OUT
        )
        if measured != covered:
            raise RunRecordError(
                f"the declared subset names {len(measured)} queries but the reports "
                f"score {len(covered)}. The declaration must describe the run that "
                "happened, or R-36 buys nothing."
            )
        if self.provenance_branch == PROVENANCE_CORPUS_DERIVATION and not self.known_bias.strip():
            raise RunRecordError(
                "a run record for a benchmark on the "
                f"{PROVENANCE_CORPUS_DERIVATION!r} branch must carry known_bias. A later "
                "wave reads this record to decide whether it beat the incumbent; without "
                "the bias statement in view, a BM25-flattering set reads as a result."
            )
        object.__setattr__(self, "notes", tuple(self.notes))

    def recall_at_fusion(self, split: str, metric: str) -> float:
        """The fusion stage's mean for *metric* in *split*. Never the rerank's."""
        return self.fusion.split(split).mean_of(metric)

    def recall_at_rerank(self, split: str, metric: str) -> float:
        return self.rerank.split(split).mean_of(metric)

    def as_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "benchmark_id": self.benchmark_id,
            "benchmark_fingerprint": self.benchmark_fingerprint,
            "provenance_branch": self.provenance_branch,
            "known_bias": self.known_bias,
            "subset": self.subset.as_dict(),
            "provenance": self.provenance.as_dict(),
            "stages": {
                STAGE_FUSION: self.fusion.as_dict(),
                STAGE_RERANK: self.rerank.as_dict(),
            },
            "notes": list(self.notes),
        }

    def write(self, path: str | Path) -> Path:
        location = Path(path)
        location.parent.mkdir(parents=True, exist_ok=True)
        location.write_text(
            json.dumps(self.as_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return location


def _split_query_ids(report: BenchmarkReport, split: str) -> set[str]:
    for candidate in report.splits:
        if candidate.split == split:
            return {score.query_id for score in candidate.per_query}
    return set()


def build_run_record(
    benchmark: BenchmarkSet,
    *,
    subset: QuerySubset,
    provenance: RunProvenance,
    fusion: BenchmarkReport,
    rerank: BenchmarkReport,
    notes: Sequence[str] = (),
) -> StagedRunRecord:
    """Assemble the record, taking the bias and identity from the set itself."""
    return StagedRunRecord(
        schema=RUN_RECORD_SCHEMA,
        provenance=provenance,
        subset=subset,
        known_bias=benchmark.known_bias,
        provenance_branch=benchmark.provenance_branch,
        benchmark_id=benchmark.benchmark_id,
        benchmark_fingerprint=benchmark.fingerprint(),
        fusion=fusion,
        rerank=rerank,
        notes=tuple(notes),
    )


def observed_library_versions() -> Mapping[str, str]:
    """The versions §5.4 asks for, read from the installed distributions."""
    versions: dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    # Read from the installed DISTRIBUTION metadata, not from a module's
    # ``__version__`` attribute: several of the libraries that matter here
    # (``rank_bm25``, ``qdrant_client``, ``FlagEmbedding``) do not define one, and
    # a record that reports "unknown" for the BM25 implementation has not recorded
    # the BM25 implementation. ``__version__`` is kept only as a fallback.
    for distribution, module_name in (
        ("torch", "torch"),
        ("sentence-transformers", "sentence_transformers"),
        ("rank-bm25", "rank_bm25"),
        ("qdrant-client", "qdrant_client"),
        ("networkx", "networkx"),
        ("numpy", "numpy"),
        ("FlagEmbedding", "FlagEmbedding"),
        ("transformers", "transformers"),
    ):
        try:
            versions[module_name] = metadata.version(distribution)
            continue
        except metadata.PackageNotFoundError:
            pass
        except Exception:  # noqa: BLE001 - a broken distribution is a value, not a crash
            pass
        try:
            module = __import__(module_name)
            versions[module_name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # noqa: BLE001 - an absent optional library is a value, not a crash
            versions[module_name] = "absent"
    return MappingProxyType(versions)


__all__ = [
    "FULL_SET",
    "RUN_RECORD_SCHEMA",
    "QuerySubset",
    "RunProvenance",
    "RunRecordError",
    "StagedRunRecord",
    "build_run_record",
    "observed_library_versions",
]
