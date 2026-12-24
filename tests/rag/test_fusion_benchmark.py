"""C1 harness (scripts/run_fusion_benchmark.py): the grid and the development-only selection rule."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from mao.eval.benchmark_contract import SPLIT_HELD_OUT, SPLIT_TUNING
from mao.rag.retrieval.fusion_config import DENSE, SPARSE, FusionConfig
from scripts.run_fusion_benchmark import (
    INCUMBENT,
    INCUMBENT_LABEL,
    NDCG,
    RECALL,
    Arm,
    _neighbours,
    _spearman,
    grid,
    select,
)

FULL = "full"


@dataclass
class _Split:
    means: dict[str, float]

    def mean_of(self, metric: str) -> float:
        return self.means[metric]


@dataclass
class _Report:
    splits: dict[str, _Split]

    def split(self, name: str) -> _Split:
        return self.splits[name]


def _arm(label: str, config: FusionConfig, tuning: tuple[float, float], held_out: tuple[float, float]) -> Arm:
    report = _Report({
        SPLIT_TUNING: _Split({RECALL: tuning[0], NDCG: tuning[1]}),
        SPLIT_HELD_OUT: _Split({RECALL: held_out[0], NDCG: held_out[1]}),
    })
    return Arm(label, config, {}, "", {FULL: report})  # type: ignore[dict-item]


def _rrf(k: int, w: float, d: int) -> FusionConfig:
    return FusionConfig(method="rrf", depth=d, weights={DENSE: w, SPARSE: 1.0}, rrf_k=k)


def test_the_grid_holds_the_incumbent_once_and_every_family() -> None:
    arms = grid()
    labels = [label for label, _ in arms]
    assert labels[0] == INCUMBENT_LABEL and arms[0][1] == INCUMBENT
    assert len(labels) == len(set(labels))
    digests = [c.digest() for _, c in arms]
    assert len(digests) == len(set(digests)), "the incumbent must not reappear as a grid point"
    assert {c.method for _, c in arms} == {"rrf", "minmax", "zscore", "native_rrf", "native_dbsf"}
    assert INCUMBENT == FusionConfig(method="rrf", depth=20, weights={DENSE: 1.0, SPARSE: 1.0}, rrf_k=60)


def test_selection_reads_the_tuning_split_only() -> None:
    """c1_development_only_selection: held-out numbers cannot move the choice."""
    tuning = {INCUMBENT_LABEL: (0.40, 0.60), "a": (0.45, 0.60), "b": (0.44, 0.61)}
    configs = {INCUMBENT_LABEL: INCUMBENT, "a": _rrf(30, 2.0, 100), "b": _rrf(60, 1.0, 50)}
    first = [_arm(k, configs[k], tuning[k], (0.1, 0.1)) for k in tuning]
    flipped = [_arm(k, configs[k], tuning[k], (0.9 if k == "b" else 0.0, 0.9)) for k in tuning]
    assert select(first, full_subset_id=FULL)[0].label == select(flipped, full_subset_id=FULL)[0].label == "a"


def test_the_ndcg_guard_excludes_a_recall_win_that_costs_ranking() -> None:
    arms = [
        _arm(INCUMBENT_LABEL, INCUMBENT, (0.40, 0.60), (0, 0)),
        _arm("recall_only", _rrf(10, 4.0, 100), (0.50, 0.58), (0, 0)),  # nDCG 0.02 below: out
        _arm("balanced", _rrf(60, 1.0, 100), (0.46, 0.599), (0, 0)),
    ]
    chosen, record = select(arms, full_subset_id=FULL)
    assert chosen.label == "balanced"
    assert record["ndcg_floor"] == pytest.approx(0.595)


def test_ties_prefer_ndcg_then_the_simpler_configuration() -> None:
    arms = [
        _arm(INCUMBENT_LABEL, INCUMBENT, (0.40, 0.60), (0, 0)),
        _arm("deep", _rrf(60, 1.0, 100), (0.451, 0.61), (0, 0)),
        _arm("shallow", _rrf(60, 1.0, 50), (0.450, 0.61), (0, 0)),
        _arm("sharper", _rrf(10, 1.0, 50), (0.4505, 0.605), (0, 0)),
    ]
    assert select(arms, full_subset_id=FULL)[0].label == "shallow"  # tie on nDCG -> smaller depth


def test_neighbours_differ_by_one_grid_step_in_one_parameter() -> None:
    chosen = _rrf(30, 1.0, 50)
    arms = [_arm(c.label, c, (0, 0), (0, 0)) for c in (
        _rrf(10, 1.0, 50), _rrf(60, 1.0, 50), _rrf(100, 1.0, 50),  # k: 10 and 60 are one step away, 100 is two
        _rrf(30, 0.5, 50), _rrf(30, 1.0, 100), _rrf(10, 0.5, 50),  # last differs in two parameters
    )]
    assert {a.label for a in _neighbours(chosen, arms)} == {
        _rrf(10, 1.0, 50).label, _rrf(60, 1.0, 50).label, _rrf(30, 0.5, 50).label, _rrf(30, 1.0, 100).label,
    }


def test_spearman() -> None:
    assert _spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert _spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
