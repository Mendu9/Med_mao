"""§5.4's run record, and the structural fusion/rerank pairing §5.3 requires.

The properties under test are the ones that make a run record worth reading a
wave later:

* a cost that is absent, negative, zero-observation or pinned to the wrong stage
  is REFUSED, so a record cannot report quality at an unknown price;
* the fusion and rerank reports are a checked PAIR rather than two adjacent
  objects — swapped slots, different benchmarks, different query sets and a
  missing cost are each refused;
* a subset is DECLARED (R-36), and a partial run labelled as the full set is
  refused outright;
* the known-bias statement is required on the derived branch, because the run
  record is the artifact a later wave reads when it claims to beat this baseline;
* the index-manifest checksums are READ FROM THE SHIPPED MANIFESTS, not typed —
  proved here by re-deriving them from the files independently.
"""
from __future__ import annotations

import dataclasses
import json

import pytest

from mao.artifacts.index_manifest import (
    MANIFEST_DIR,
    MANIFEST_FILENAMES,
    combined_manifest_checksum,
    manifest_checksums,
)
from mao.eval.benchmark_contract import (
    PROVENANCE_CORPUS_DERIVATION,
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
    BenchmarkQuery,
    BenchmarkSet,
    Judgement,
    query_id_for,
)
from mao.eval.benchmark_metrics import (
    STAGE_FINAL,
    STAGE_FUSION,
    STAGE_RERANK,
    MetricError,
    StageCost,
    evaluate_benchmark,
    percentile,
)
from mao.eval.run_record import (
    FULL_SET,
    QuerySubset,
    RunProvenance,
    RunRecordError,
    StagedRunRecord,
    build_run_record,
    observed_library_versions,
)

BIAS = (
    "DERIVED BENCHMARK — every query is its own document's title, so this set "
    "systematically favours lexical retrieval (BM25) over dense."
)


def _query(text: str, doc_id: str, split: str) -> BenchmarkQuery:
    return BenchmarkQuery(
        query_id=query_id_for("test/1.0.0", text),
        query=text,
        qrels=(Judgement(doc_id=doc_id, grade=3),),
        domain="general_health",
        split=split,
    )


def _benchmark(n_tuning: int = 4, n_held_out: int = 2) -> BenchmarkSet:
    queries = [
        _query(f"tuning title number {i}", f"PMC{i:07d}", SPLIT_TUNING)
        for i in range(n_tuning)
    ] + [
        _query(f"held out title number {i}", f"PMC{100 + i:07d}", SPLIT_HELD_OUT)
        for i in range(n_held_out)
    ]
    return BenchmarkSet(
        benchmark_id="test-set",
        generator_version="test/1.0.0",
        corpus_revision="a" * 40,
        provenance_branch=PROVENANCE_CORPUS_DERIVATION,
        known_bias=BIAS,
        queries=tuple(queries),
    )


def _cost(stage: str, n: int) -> StageCost:
    return StageCost(
        stage=stage,
        p50_latency_ms=100.0,
        p95_latency_ms=200.0,
        peak_rss_bytes=2 * 2**30,
        cpu_seconds_per_query=1.5,
        n_observations=n,
    )


def _reports(benchmark: BenchmarkSet):
    rankings = {
        query.query_id: tuple(judgement.doc_id for judgement in query.qrels)
        for query in benchmark.queries
    }
    built = []
    for stage in (STAGE_FUSION, STAGE_RERANK):
        report = dataclasses.replace(
            evaluate_benchmark(benchmark, rankings, stage=stage),
            index_manifest_checksum=combined_manifest_checksum(),
        )
        built.append(report.with_cost(_cost(stage, len(benchmark.queries))))
    return built[0], built[1]


def _provenance() -> RunProvenance:
    return RunProvenance.from_environment(
        rrf_k=60,
        rrf_list_weights={"dense": 1.0, "sparse": 1.0},
        seed=1234,
        git_sha="f736ce55d9406dc7f1dc2508f5c4ff1977434af1",
        reranker_enabled=True,
        omp_num_threads="4",
        torch_num_threads=4,
        library_versions=observed_library_versions(),
        device="cpu",
    )


# ---------------------------------------------------------------------------
# §5.3 cost
# ---------------------------------------------------------------------------


class TestPercentileIsNearestRank:
    def test_it_returns_an_observation_not_an_interpolation(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0]
        assert percentile(values, 0.5) in values
        assert percentile(values, 0.5) == 20.0
        assert percentile(values, 0.95) == 40.0

    def test_a_single_observation_is_its_own_p50_and_p95(self) -> None:
        assert percentile([7.0], 0.5) == 7.0
        assert percentile([7.0], 0.95) == 7.0

    def test_it_refuses_an_empty_sequence(self) -> None:
        with pytest.raises(MetricError, match="zero observations"):
            percentile([], 0.5)

    def test_it_refuses_a_fraction_outside_the_unit_interval(self) -> None:
        with pytest.raises(MetricError, match="fraction"):
            percentile([1.0], 0.0)


class TestStageCostRefusesWhatItCannotMean:
    def test_p95_below_p50_is_refused(self) -> None:
        with pytest.raises(MetricError, match="below p50"):
            StageCost(
                stage=STAGE_FUSION,
                p50_latency_ms=200.0,
                p95_latency_ms=100.0,
                peak_rss_bytes=1,
                cpu_seconds_per_query=1.0,
                n_observations=1,
            )

    def test_zero_observations_is_refused(self) -> None:
        with pytest.raises(MetricError, match="zero queries"):
            StageCost(
                stage=STAGE_FUSION,
                p50_latency_ms=1.0,
                p95_latency_ms=1.0,
                peak_rss_bytes=1,
                cpu_seconds_per_query=1.0,
                n_observations=0,
            )

    def test_a_zero_peak_rss_is_refused_rather_than_reported(self) -> None:
        with pytest.raises(MetricError, match="peak_rss_bytes must be positive"):
            StageCost(
                stage=STAGE_FUSION,
                p50_latency_ms=1.0,
                p95_latency_ms=1.0,
                peak_rss_bytes=0,
                cpu_seconds_per_query=1.0,
                n_observations=1,
            )

    def test_a_negative_latency_is_refused(self) -> None:
        with pytest.raises(MetricError, match="cannot be negative"):
            StageCost(
                stage=STAGE_FUSION,
                p50_latency_ms=-1.0,
                p95_latency_ms=1.0,
                peak_rss_bytes=1,
                cpu_seconds_per_query=1.0,
                n_observations=1,
            )

    def test_an_undeclared_stage_is_refused(self) -> None:
        with pytest.raises(MetricError, match="not declared"):
            StageCost(
                stage="postprocess",
                p50_latency_ms=1.0,
                p95_latency_ms=1.0,
                peak_rss_bytes=1,
                cpu_seconds_per_query=1.0,
                n_observations=1,
            )

    def test_from_observations_derives_the_summary_from_the_observations(self) -> None:
        cost = StageCost.from_observations(
            STAGE_RERANK,
            latencies_ms=[10.0, 20.0, 30.0, 40.0],
            cpu_seconds=[1.0, 1.0, 1.0, 2.0],
            peak_rss_bytes=1024,
        )
        assert cost.p50_latency_ms == 20.0
        assert cost.p95_latency_ms == 40.0
        assert cost.cpu_seconds_per_query == pytest.approx(1.25)
        assert cost.n_observations == 4

    def test_from_observations_refuses_mismatched_observation_counts(self) -> None:
        with pytest.raises(MetricError, match="same queries"):
            StageCost.from_observations(
                STAGE_RERANK,
                latencies_ms=[1.0, 2.0],
                cpu_seconds=[1.0],
                peak_rss_bytes=1024,
            )


class TestAReportRefusesACostFromAnotherStage:
    def test_a_fusion_report_will_not_hold_a_rerank_cost(self) -> None:
        benchmark = _benchmark()
        rankings = {q.query_id: (q.qrels[0].doc_id,) for q in benchmark.queries}
        report = evaluate_benchmark(benchmark, rankings, stage=STAGE_FUSION)
        with pytest.raises(MetricError, match="cost is for stage"):
            report.with_cost(_cost(STAGE_RERANK, 6))

    def test_a_report_without_a_cost_is_still_constructible(self) -> None:
        """§S2 permits quality-only runs; those legitimately have no cost."""
        benchmark = _benchmark()
        rankings = {q.query_id: (q.qrels[0].doc_id,) for q in benchmark.queries}
        report = evaluate_benchmark(benchmark, rankings, stage=STAGE_FINAL)
        assert report.cost is None
        assert report.as_dict()["cost"] is None


# ---------------------------------------------------------------------------
# R-36: the subset must declare itself
# ---------------------------------------------------------------------------


class TestTheSubsetIsDeclaredNotSliced:
    def test_the_whole_set_says_so_explicitly(self) -> None:
        benchmark = _benchmark()
        subset = QuerySubset.whole_set(benchmark)
        assert subset.is_full
        assert subset.subset_id == FULL_SET
        assert len(subset.query_ids) == len(benchmark.queries)

    def test_a_partial_run_labelled_as_the_full_set_is_refused(self) -> None:
        benchmark = _benchmark()
        with pytest.raises(RunRecordError, match="R-36"):
            QuerySubset(
                subset_id=FULL_SET,
                definition="all of them, honest",
                query_ids=tuple(q.query_id for q in benchmark.queries[:2]),
                n_available=len(benchmark.queries),
                source_benchmark_id=benchmark.benchmark_id,
                source_fingerprint=benchmark.fingerprint(),
            )

    def test_the_stratified_prefix_is_deterministic(self) -> None:
        benchmark = _benchmark()
        first = QuerySubset.stratified_id_prefix(benchmark, n_tuning=2, n_held_out=1)
        second = QuerySubset.stratified_id_prefix(benchmark, n_tuning=2, n_held_out=1)
        assert first.query_ids == second.query_ids
        assert first.subset_id == second.subset_id == "sorted-id-prefix/2+1@1"

    def test_the_stratified_prefix_keeps_both_splits(self) -> None:
        benchmark = _benchmark()
        subset = QuerySubset.stratified_id_prefix(benchmark, n_tuning=2, n_held_out=1)
        restricted = subset.restrict(benchmark)
        assert len(restricted.split(SPLIT_TUNING)) == 2
        assert len(restricted.split(SPLIT_HELD_OUT)) == 1

    def test_dropping_the_held_out_split_is_refused(self) -> None:
        with pytest.raises(RunRecordError, match="both splits"):
            QuerySubset.stratified_id_prefix(_benchmark(), n_tuning=2, n_held_out=0)

    def test_asking_for_more_than_the_split_holds_is_refused(self) -> None:
        with pytest.raises(RunRecordError, match="but the set has"):
            QuerySubset.stratified_id_prefix(_benchmark(), n_tuning=99, n_held_out=1)

    def test_restrict_refuses_a_different_benchmark(self) -> None:
        subset = QuerySubset.stratified_id_prefix(_benchmark(), n_tuning=2, n_held_out=1)
        with pytest.raises(RunRecordError, match="was declared against benchmark"):
            subset.restrict(_benchmark(n_tuning=5, n_held_out=3))

    def test_the_definition_names_how_to_reproduce_it(self) -> None:
        subset = QuerySubset.stratified_id_prefix(_benchmark(), n_tuning=2, n_held_out=1)
        assert "stratified_id_prefix" in subset.definition
        assert "ascending lexicographic order" in subset.definition


# ---------------------------------------------------------------------------
# §5.4 provenance
# ---------------------------------------------------------------------------


class TestTheProvenanceIsReadFromTheShippedManifests:
    def test_the_checksums_are_the_manifests_own_bytes(self) -> None:
        """Re-derived from the files, not from the function under test."""
        expected = {}
        for kind, filename in MANIFEST_FILENAMES.items():
            payload = json.loads((MANIFEST_DIR / filename).read_text(encoding="utf-8"))
            expected[kind] = payload["output"]["sha256"]
        assert dict(manifest_checksums()) == expected

    def test_all_four_c6_manifests_are_represented(self) -> None:
        assert set(manifest_checksums()) == {"chunk", "sparse", "vector", "graph"}

    def test_the_combined_checksum_moves_when_one_manifest_moves(self) -> None:
        import mao.artifacts.index_manifest as module

        before = combined_manifest_checksum()
        original = module.manifest_checksums
        try:
            module.manifest_checksums = lambda: {  # type: ignore[assignment]
                **dict(original()),
                "sparse": "0" * 64,
            }
            assert combined_manifest_checksum() != before
        finally:
            module.manifest_checksums = original  # type: ignore[assignment]

    def test_from_environment_carries_every_5_4_field(self) -> None:
        provenance = _provenance()
        payload = provenance.as_dict()
        assert payload["corpus"]["revision"]
        assert payload["corpus"]["documents_parquet_sha256"]
        assert payload["chunker"]["chunker_id"]
        assert payload["chunker"]["parameters"]
        assert payload["embedding"]["model_id"]
        assert payload["embedding"]["dimension"] > 0
        assert payload["embedding"]["normalization"]
        assert payload["index_manifest_checksum"]
        assert payload["bm25"]["k1"] and payload["bm25"]["b"]
        assert payload["bm25"]["tokenizer_id"]
        assert payload["rrf"]["k"] and payload["rrf"]["list_weights"]
        assert payload["reranker"]["model_id"]
        assert payload["reranker"]["top_n"] and payload["reranker"]["top_k"]
        assert payload["seed"] == 1234
        assert payload["library_versions"]["python"]
        assert payload["device"] == "cpu"
        assert payload["threads"]["OMP_NUM_THREADS"] == "4"
        assert payload["threads"]["torch_num_threads"] == 4
        assert payload["git_sha"]

    def test_no_installed_library_is_reported_as_an_unknown_version(self) -> None:
        """§5.4 asks for library versions; "unknown" is not one.

        ``rank_bm25``, ``qdrant_client`` and ``FlagEmbedding`` define no module
        ``__version__``, so reading that attribute reported ``unknown`` for the
        BM25 implementation, the vector client and the reranker — three of the
        components the record exists to identify. The versions are read from the
        installed distribution metadata instead.
        """
        versions = observed_library_versions()
        installed = {}
        for name, version in versions.items():
            if name in {"python", "platform"}:
                continue
            try:
                __import__(name)
            except Exception:  # noqa: BLE001 - absent is a legitimate answer
                continue
            installed[name] = version
        assert installed, "no optional library is installed; this assertion proves nothing"
        assert [name for name, v in installed.items() if v in {"unknown", "absent"}] == []

    def test_an_unpinned_thread_count_is_refused(self) -> None:
        with pytest.raises(RunRecordError, match="S1 requires the thread count"):
            RunProvenance.from_environment(
                rrf_k=60,
                rrf_list_weights={"dense": 1.0},
                seed=1,
                git_sha="abc",
                reranker_enabled=True,
                omp_num_threads="4",
                torch_num_threads=0,
                library_versions={"python": "3.10"},
                device="cpu",
            )

    def test_empty_rrf_weights_are_refused(self) -> None:
        with pytest.raises(RunRecordError, match="rrf_list_weights is empty"):
            RunProvenance.from_environment(
                rrf_k=60,
                rrf_list_weights={},
                seed=1,
                git_sha="abc",
                reranker_enabled=True,
                omp_num_threads="4",
                torch_num_threads=4,
                library_versions={"python": "3.10"},
                device="cpu",
            )

    def test_an_undeclared_device_is_refused(self) -> None:
        with pytest.raises(RunRecordError, match="device must be"):
            RunProvenance.from_environment(
                rrf_k=60,
                rrf_list_weights={"dense": 1.0},
                seed=1,
                git_sha="abc",
                reranker_enabled=True,
                omp_num_threads="4",
                torch_num_threads=4,
                library_versions={"python": "3.10"},
                device="mps",
            )


# ---------------------------------------------------------------------------
# §5.3: the fusion/rerank pairing, made structural
# ---------------------------------------------------------------------------


class TestTheStagePairingIsStructural:
    def test_a_well_formed_record_carries_both_stages_separately(self) -> None:
        benchmark = _benchmark()
        fusion, rerank = _reports(benchmark)
        record = build_run_record(
            benchmark,
            subset=QuerySubset.whole_set(benchmark),
            provenance=_provenance(),
            fusion=fusion,
            rerank=rerank,
        )
        payload = record.as_dict()
        assert set(payload["stages"]) == {STAGE_FUSION, STAGE_RERANK}
        assert payload["stages"][STAGE_FUSION]["stage"] == STAGE_FUSION
        assert payload["stages"][STAGE_RERANK]["stage"] == STAGE_RERANK
        assert record.recall_at_fusion(SPLIT_HELD_OUT, "recall_at_50") == pytest.approx(1.0)
        assert record.recall_at_rerank(SPLIT_HELD_OUT, "recall_at_50") == pytest.approx(1.0)

    def test_swapped_slots_are_refused(self) -> None:
        benchmark = _benchmark()
        fusion, rerank = _reports(benchmark)
        with pytest.raises(RunRecordError, match="the fusion slot holds"):
            build_run_record(
                benchmark,
                subset=QuerySubset.whole_set(benchmark),
                provenance=_provenance(),
                fusion=rerank,
                rerank=fusion,
            )

    def test_a_final_stage_report_cannot_stand_in_for_rerank(self) -> None:
        benchmark = _benchmark()
        fusion, _ = _reports(benchmark)
        rankings = {q.query_id: (q.qrels[0].doc_id,) for q in benchmark.queries}
        final = evaluate_benchmark(benchmark, rankings, stage=STAGE_FINAL).with_cost(
            _cost(STAGE_FINAL, len(benchmark.queries))
        )
        with pytest.raises(RunRecordError, match="the rerank slot holds"):
            build_run_record(
                benchmark,
                subset=QuerySubset.whole_set(benchmark),
                provenance=_provenance(),
                fusion=fusion,
                rerank=final,
            )

    def test_two_stages_from_different_benchmarks_are_refused(self) -> None:
        benchmark = _benchmark()
        other = _benchmark(n_tuning=3, n_held_out=2)
        fusion, _ = _reports(benchmark)
        _, rerank = _reports(other)
        with pytest.raises(RunRecordError, match="not a pair"):
            build_run_record(
                benchmark,
                subset=QuerySubset.whole_set(benchmark),
                provenance=_provenance(),
                fusion=fusion,
                rerank=rerank,
            )

    def test_a_stage_without_a_cost_is_refused(self) -> None:
        benchmark = _benchmark()
        fusion, rerank = _reports(benchmark)
        with pytest.raises(RunRecordError, match="carries no cost"):
            build_run_record(
                benchmark,
                subset=QuerySubset.whole_set(benchmark),
                provenance=_provenance(),
                fusion=fusion,
                rerank=dataclasses.replace(rerank, cost=None),
            )

    def test_a_stage_without_the_index_manifest_checksum_is_refused(self) -> None:
        """Task 5's placeholder must not survive into an emitted record."""
        benchmark = _benchmark()
        fusion, rerank = _reports(benchmark)
        with pytest.raises(RunRecordError, match="no index_manifest_checksum"):
            build_run_record(
                benchmark,
                subset=QuerySubset.whole_set(benchmark),
                provenance=_provenance(),
                fusion=dataclasses.replace(fusion, index_manifest_checksum=None),
                rerank=rerank,
            )

    def test_the_wired_checksum_is_the_shipped_manifests_one(self) -> None:
        benchmark = _benchmark()
        fusion, rerank = _reports(benchmark)
        record = build_run_record(
            benchmark,
            subset=QuerySubset.whole_set(benchmark),
            provenance=_provenance(),
            fusion=fusion,
            rerank=rerank,
        )
        payload = record.as_dict()
        assert (
            payload["stages"][STAGE_FUSION]["index_manifest_checksum"]
            == combined_manifest_checksum()
        )
        assert (
            payload["provenance"]["index_manifest_checksum"] == combined_manifest_checksum()
        )

    def test_stages_covering_different_queries_are_refused(self) -> None:
        """The per-split coverage check, reached PAST the fingerprint check.

        A first version of this test asserted the same thing through two reports
        built from different `BenchmarkSet`s — and it passed, but for the wrong
        reason: two different query sets necessarily have different fingerprints,
        so the fingerprint guard fired and the coverage guard was never reached.
        Deleting the coverage check left the test green (mutation M12 SURVIVED),
        which is exactly the "a mutation is only evidence for a path the mutation
        and production share" lesson.

        So the fingerprint is FORGED here: a report over a narrower query set,
        relabelled with the full set's fingerprint. That is the only shape that
        reaches the coverage check, and it is a real one — a hand-assembled or
        deserialised report can carry any fingerprint string it likes.
        """
        benchmark = _benchmark()
        _, rerank = _reports(benchmark)
        narrower = QuerySubset.stratified_id_prefix(benchmark, n_tuning=2, n_held_out=1)
        partial_fusion, _ = _reports(narrower.restrict(benchmark))
        forged = dataclasses.replace(
            partial_fusion, benchmark_fingerprint=benchmark.fingerprint()
        )
        with pytest.raises(RunRecordError, match="different queries in the"):
            StagedRunRecord(
                schema="mao.eval.run_record/1.0.0",
                provenance=_provenance(),
                subset=QuerySubset.whole_set(benchmark),
                known_bias=BIAS,
                provenance_branch=PROVENANCE_CORPUS_DERIVATION,
                benchmark_id=benchmark.benchmark_id,
                benchmark_fingerprint=benchmark.fingerprint(),
                fusion=forged,
                rerank=rerank,
            )

    def test_a_subset_that_does_not_describe_the_run_is_refused(self) -> None:
        benchmark = _benchmark()
        narrower = QuerySubset.stratified_id_prefix(benchmark, n_tuning=2, n_held_out=1)
        fusion, rerank = _reports(benchmark)
        with pytest.raises(RunRecordError, match="must describe the run that happened"):
            build_run_record(
                benchmark,
                subset=narrower,
                provenance=_provenance(),
                fusion=fusion,
                rerank=rerank,
            )


class TestTheKnownBiasTravelsWithTheNumbers:
    def test_the_bias_sentence_is_in_the_record(self) -> None:
        benchmark = _benchmark()
        fusion, rerank = _reports(benchmark)
        record = build_run_record(
            benchmark,
            subset=QuerySubset.whole_set(benchmark),
            provenance=_provenance(),
            fusion=fusion,
            rerank=rerank,
        )
        assert "favours lexical retrieval" in record.as_dict()["known_bias"]

    def test_a_derived_benchmark_record_without_the_bias_is_refused(self) -> None:
        benchmark = _benchmark()
        fusion, rerank = _reports(benchmark)
        with pytest.raises(RunRecordError, match="must carry known_bias"):
            StagedRunRecord(
                schema="mao.eval.run_record/1.0.0",
                provenance=_provenance(),
                subset=QuerySubset.whole_set(benchmark),
                known_bias="   ",
                provenance_branch=PROVENANCE_CORPUS_DERIVATION,
                benchmark_id=benchmark.benchmark_id,
                benchmark_fingerprint=benchmark.fingerprint(),
                fusion=fusion,
                rerank=rerank,
            )


class TestTheRecordRoundTripsToDisk:
    def test_write_emits_json_carrying_both_stages_and_the_subset(self, tmp_path) -> None:
        benchmark = _benchmark()
        fusion, rerank = _reports(benchmark)
        record = build_run_record(
            benchmark,
            subset=QuerySubset.whole_set(benchmark),
            provenance=_provenance(),
            fusion=fusion,
            rerank=rerank,
            notes=("serial, idle machine",),
        )
        location = record.write(tmp_path / "run.json")
        payload = json.loads(location.read_text(encoding="utf-8"))
        assert payload["subset"]["is_full"] is True
        assert payload["stages"][STAGE_FUSION]["cost"]["p50_latency_ms"] == 100.0
        assert payload["provenance"]["threads"]["torch_num_threads"] == 4
        assert payload["notes"] == ["serial, idle machine"]


def test_f2_a_record_with_no_held_out_split_is_refused() -> None:
    """F-2 (Task-9 review -> Wave 4): a run with no held-out split cannot be a run record.

    The held-out split is the one a later comparison decides on; a record without
    it would read as a result while carrying nothing that can confirm one.
    """
    benchmark = _benchmark(n_tuning=4, n_held_out=0)
    fusion, rerank = _reports(benchmark)
    with pytest.raises(RunRecordError, match="held_out"):
        build_run_record(
            benchmark,
            subset=QuerySubset.whole_set(benchmark),
            provenance=_provenance(),
            fusion=fusion,
            rerank=rerank,
        )


def test_r53_the_runner_does_not_call_cumulative_latency_per_stage() -> None:
    """R-53: both _observe sites time from the query start, so the figure is cumulative.

    The note is read from the runner's source rather than by running it: the
    runner imports torch and the whole stack, and the claim under test is the
    sentence it writes into every record.
    """
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "scripts" / "run_baseline_benchmark.py").read_text(
        encoding="utf-8"
    )
    literals = " ".join(
        node.value for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )
    assert "LATENCY is per stage" not in literals
    assert "CUMULATIVE FROM QUERY START" in literals
    assert "percentiles do not subtract" in literals
