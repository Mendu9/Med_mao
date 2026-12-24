"""A chart compares only like with like: one family (dataset, split, baseline) and one metric."""
import dataclasses

import pytest

from app.dashboard.build import Builder, BuildError, GitSource
from app.dashboard.model import DashboardModel
from app.dashboard.spec import SPEC, VIEWS, Comparison
from tests.dashboard.conftest import REPO


def test_family_members_share_dataset_baseline_and_n(bundle):
    for f in bundle["families"]:
        members = [c for c in bundle["comparisons"] if c["family"] == f["id"]]
        assert members, f["id"]
        for key in ("dataset_id", "baseline_id", "n"):
            assert {repr(c.get(key)) for c in members} == {repr(f.get(key))}, (f["id"], key)


def test_each_chart_is_one_family_and_one_metric(bundle):
    model = DashboardModel(bundle)
    n = 0
    for view in VIEWS:
        for fv in model.families(view):
            for chart in fv.charts:
                ids = {c["id"] for c in bundle["comparisons"] if c["family"] == fv.family["id"]
                       and c["metric"] == chart.metric}
                assert len(chart.rows) == len(ids)
                n += 1
            assert len(fv.table) == sum(len(c.rows) for c in fv.charts), "the table shows what the charts show"
    assert n >= 15


def test_differently_sized_subsets_are_separate_families(bundle):
    by_id = {f["id"]: f for f in bundle["families"]}
    assert by_id["w9-package"]["n"] == 74 and by_id["w9-relation"]["n"] == 29
    assert by_id["w9-sparse"]["baseline_id"] is None, "BM25 is compared with the BM25 incumbent, not the package"


def test_a_family_mixing_datasets_stops_the_build(build_commit):
    good = next(c for c in SPEC.comparisons if c.family == "w9-package")
    alien = next(c for c in SPEC.comparisons if c.family == "w7s1-graph")
    mixed = dataclasses.replace(alien, id="mixed", family="w9-package")
    spec = dataclasses.replace(SPEC, comparisons=(good, mixed),
                               families=tuple(f for f in SPEC.families if f.id == "w9-package"))
    with pytest.raises(BuildError, match="incomparable"):
        Builder(GitSource(REPO, build_commit), spec).comparisons()


def test_an_unclassified_decision_stops_the_build(build_commit):
    c = next(c for c in SPEC.comparisons if c.family == "w9-package")
    odd = Comparison(c.id, c.family, c.candidate, c.metric, c.source, {**c.fields, "decision": "/schema"})
    spec = dataclasses.replace(SPEC, comparisons=(odd,),
                               families=tuple(f for f in SPEC.families if f.id == "w9-package"))
    with pytest.raises(ValueError, match="unclassified decision"):
        Builder(GitSource(REPO, build_commit), spec).comparisons()


def test_a_missing_statement_stops_the_build(build_commit):
    s = dataclasses.replace(SPEC.statements[0], literal="**PHASE 2: PROMOTED EVERYTHING.**")
    with pytest.raises(BuildError, match="found 0 times"):
        Builder(GitSource(REPO, build_commit), dataclasses.replace(SPEC, statements=(s,))).statements()
