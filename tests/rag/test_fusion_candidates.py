"""P2-8 (Wave 6, C1): the candidate fusion methods and the frozen configuration."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mao.rag.contracts import BM25_OKAPI, COSINE, RRF, UNCALIBRATED, ContractError, RetrievalResult
from mao.rag.retrieval.fusion import (
    MINMAX,
    ZSCORE,
    FusionError,
    _reciprocal_rank_fusion,
    normalized_fusion,
    weighted_rrf,
)
from mao.rag.retrieval.fusion_config import (
    DENSE,
    SPARSE,
    FusionConfig,
    FusionConfigError,
    frozen_payload,
    fuse,
    load_frozen,
)

C = "c2_" + "0" * 64


def _cid(n: int) -> str:
    return "c2_" + f"{n:064x}"


def _leg(ids: list[int], scale: str, retriever: str, scores: list[float] | None = None) -> tuple[RetrievalResult, ...]:
    scores = scores or [1.0 - i * 0.01 for i in range(len(ids))]
    return tuple(
        RetrievalResult(chunk_id=_cid(n), doc_id=f"PMC{n}", score=s, score_scale=scale, retriever_id=retriever, rank=r)
        for r, (n, s) in enumerate(zip(ids, scores, strict=True), start=1)
    )


DENSE_LEG = _leg([1, 2, 3, 4], COSINE, "dense.x", [0.9, 0.8, 0.7, 0.6])
SPARSE_LEG = _leg([3, 5, 1], BM25_OKAPI, "sparse.bm25", [27.0, 20.0, 5.0])


def _ids(results) -> list[str]:
    return [r.doc_id for r in results]


class TestWeightedRRF:
    def test_equal_weights_reproduce_the_incumbent_rrf_order(self) -> None:
        as_dicts = [[{"chunk_id": r.chunk_id, "text": r.doc_id} for r in leg] for leg in (DENSE_LEG, SPARSE_LEG)]
        incumbent = [d["text"] for d in _reciprocal_rank_fusion(as_dicts, k=60)]
        assert _ids(weighted_rrf([(DENSE_LEG, 1.0), (SPARSE_LEG, 1.0)], k=60)) == incumbent

    def test_scores_are_rrf_and_ranks_are_one_based(self) -> None:
        fused = weighted_rrf([(DENSE_LEG, 1.0), (SPARSE_LEG, 1.0)], k=60)
        assert {r.score_scale for r in fused} == {RRF}
        assert [r.rank for r in fused] == list(range(1, len(fused) + 1))
        top = fused[0]
        assert top.doc_id in ("PMC1", "PMC3")
        assert top.score == pytest.approx(1 / 61 + 1 / 63)

    def test_a_dense_weight_moves_dense_only_candidates_up(self) -> None:
        equal = _ids(weighted_rrf([(DENSE_LEG, 1.0), (SPARSE_LEG, 1.0)], k=60))
        dense_heavy = _ids(weighted_rrf([(DENSE_LEG, 4.0), (SPARSE_LEG, 1.0)], k=60))
        assert equal.index("PMC5") < equal.index("PMC4")  # sparse-only rank 2 beats dense-only rank 4
        assert dense_heavy.index("PMC4") < dense_heavy.index("PMC5")

    def test_only_the_weight_ratio_matters(self) -> None:
        a = _ids(weighted_rrf([(DENSE_LEG, 2.0), (SPARSE_LEG, 1.0)], k=30))
        b = _ids(weighted_rrf([(DENSE_LEG, 4.0), (SPARSE_LEG, 2.0)], k=30))
        assert a == b

    def test_ties_break_by_first_appearance_not_hash(self) -> None:
        left = _leg([7], COSINE, "dense.x")
        right = _leg([8], BM25_OKAPI, "sparse.bm25", [3.0])
        assert _ids(weighted_rrf([(left, 1.0), (right, 1.0)], k=60)) == ["PMC7", "PMC8"]
        assert _ids(weighted_rrf([(right, 1.0), (left, 1.0)], k=60)) == ["PMC8", "PMC7"]

    def test_a_shared_chunk_id_on_two_documents_stays_two_candidates(self) -> None:
        twin = (RetrievalResult(chunk_id=C, doc_id="PMC1", score=0.9, score_scale=COSINE, retriever_id="d", rank=1),
                RetrievalResult(chunk_id=C, doc_id="PMC2", score=0.8, score_scale=COSINE, retriever_id="d", rank=2))
        assert _ids(weighted_rrf([(twin, 1.0)], k=60)) == ["PMC1", "PMC2"]

    @pytest.mark.parametrize("bad", [[], [(DENSE_LEG, 0.0)], [(DENSE_LEG, -1.0)], [(DENSE_LEG, float("nan"))]])
    def test_refuses_meaningless_weights(self, bad) -> None:
        with pytest.raises(FusionError):
            weighted_rrf(bad, k=60)

    def test_refuses_a_mixed_scale_leg(self) -> None:
        """R-15: a leg list must be one ranking on one scale."""
        mixed = (DENSE_LEG[0], RetrievalResult(chunk_id=_cid(9), doc_id="PMC9", score=0.5, score_scale=BM25_OKAPI,
                                               retriever_id="sparse.bm25", rank=2))
        with pytest.raises(ContractError):
            weighted_rrf([(mixed, 1.0)], k=60)

    def test_refuses_a_list_that_is_not_ranked_in_order(self) -> None:
        with pytest.raises(FusionError):
            weighted_rrf([(tuple(reversed(DENSE_LEG)), 1.0)], k=60)


class TestNormalizedFusion:
    def test_minmax_normalises_each_leg_within_itself(self) -> None:
        fused = normalized_fusion([(DENSE_LEG, 0.5), (SPARSE_LEG, 0.5)], method=MINMAX)
        by_doc = {r.doc_id: r.score for r in fused}
        # PMC3: dense (0.7-0.6)/(0.3)=1/3, sparse top=1.0 -> 0.5*(1/3) + 0.5*1.0
        assert by_doc["PMC3"] == pytest.approx(0.5 / 3 + 0.5)
        assert by_doc["PMC5"] == pytest.approx(0.5 * (20 - 5) / 22)

    def test_output_is_uncalibrated_under_one_retriever(self) -> None:
        fused = normalized_fusion([(DENSE_LEG, 0.5), (SPARSE_LEG, 0.5)], method=ZSCORE)
        assert {(r.score_scale, r.retriever_id) for r in fused} == {(UNCALIBRATED, "fusion.zscore")}

    def test_zscore_maps_a_constant_list_to_the_middle(self) -> None:
        flat = _leg([1, 2], COSINE, "d", [0.5, 0.5])
        assert {r.score for r in normalized_fusion([(flat, 1.0)], method=ZSCORE)} == {0.5}

    def test_unknown_normalisation_is_refused(self) -> None:
        with pytest.raises(FusionError):
            normalized_fusion([(DENSE_LEG, 1.0)], method="softmax")


class TestFusionConfig:
    def test_digest_is_stable_and_sensitive(self) -> None:
        a = FusionConfig(method="rrf", depth=50, weights={DENSE: 1.0, SPARSE: 1.0}, rrf_k=60)
        b = FusionConfig(method="rrf", depth=50, weights={SPARSE: 1.0, DENSE: 1.0}, rrf_k=60)
        c = FusionConfig(method="rrf", depth=50, weights={DENSE: 1.0, SPARSE: 1.0}, rrf_k=30)
        assert a.digest() == b.digest() != c.digest()

    @pytest.mark.parametrize("kwargs", [
        {"method": "combmnz", "depth": 20, "weights": {DENSE: 1, SPARSE: 1}},
        {"method": "rrf", "depth": 0, "weights": {DENSE: 1, SPARSE: 1}, "rrf_k": 60},
        {"method": "rrf", "depth": 20, "weights": {DENSE: 1}, "rrf_k": 60},
        {"method": "rrf", "depth": 20, "weights": {DENSE: 1, SPARSE: 1}},
        {"method": "minmax", "depth": 20, "weights": {DENSE: 1, SPARSE: 1}, "rrf_k": 60},
        {"method": "minmax", "depth": 20, "weights": {DENSE: 0, SPARSE: 0}},
    ])
    def test_malformed_configs_are_refused(self, kwargs) -> None:
        with pytest.raises(FusionConfigError):
            FusionConfig(**kwargs)

    def test_fuse_reads_each_leg_to_depth(self) -> None:
        config = FusionConfig(method="rrf", depth=1, weights={DENSE: 1.0, SPARSE: 1.0}, rrf_k=60)
        assert _ids(fuse(config, DENSE_LEG, SPARSE_LEG)) == ["PMC1", "PMC3"]

    def test_a_zero_weight_leg_is_not_read(self) -> None:
        config = FusionConfig(method="rrf", depth=10, weights={DENSE: 1.0, SPARSE: 0.0}, rrf_k=60)
        assert _ids(fuse(config, DENSE_LEG, SPARSE_LEG)) == _ids(DENSE_LEG)

    def test_native_methods_have_no_client_side_fuse(self) -> None:
        config = FusionConfig(method="native_rrf", depth=10, weights={DENSE: 1.0, SPARSE: 1.0})
        with pytest.raises(FusionConfigError):
            fuse(config, DENSE_LEG, SPARSE_LEG)


class TestFrozenCandidate:
    def test_round_trip(self, tmp_path: Path) -> None:
        config = FusionConfig(method="rrf", depth=50, weights={DENSE: 2.0, SPARSE: 1.0}, rrf_k=30)
        path = tmp_path / "fusion.candidate.json"
        path.write_text(json.dumps(frozen_payload(config, note="x")), encoding="utf-8")
        loaded, data = load_frozen(path, expected_digest=config.digest())
        assert loaded == config and data["note"] == "x"

    def test_an_edited_frozen_file_is_refused(self, tmp_path: Path) -> None:
        config = FusionConfig(method="rrf", depth=50, weights={DENSE: 2.0, SPARSE: 1.0}, rrf_k=30)
        payload = frozen_payload(config)
        payload["config"]["rrf_k"] = 60  # re-tuned after freezing, digest left alone
        path = tmp_path / "fusion.candidate.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(FusionConfigError, match="edited after it was frozen"):
            load_frozen(path)

    def test_a_different_expected_digest_is_refused(self, tmp_path: Path) -> None:
        config = FusionConfig(method="rrf", depth=50, weights={DENSE: 2.0, SPARSE: 1.0}, rrf_k=30)
        path = tmp_path / "fusion.candidate.json"
        path.write_text(json.dumps(frozen_payload(config)), encoding="utf-8")
        with pytest.raises(FusionConfigError):
            load_frozen(path, expected_digest="0" * 64)
