"""The release tests of the search (ninth and tenth runs) in the bundle and on the page: every number re-derives from
the run's own score.json or RESULT.md, the failures are shown as failures, and nothing reads as clinical validation."""
from __future__ import annotations

import json
import re

import pytest
from streamlit.testing.v1 import AppTest

from app.dashboard.build import Builder, BuildError, GitSource
from app.dashboard.release_tests import landmarks, table_row
from app.dashboard.spec import RELEASE_VIEW, VIEWS
from app.dashboard.ui import BANNER
from tests.dashboard.conftest import REPO, git

RUNS = {"release-9": "reports/p11_release9", "release-10": "reports/p11_release10"}


@pytest.fixture(scope="module")
def tests(bundle) -> dict:
    return {t["id"]: t for t in bundle["release_tests"]}


def _text(commit: str, path: str) -> str:
    return git("show", f"{commit}:{path}").stdout.decode("utf-8")


def test_both_runs_are_in_the_bundle_with_their_date_and_code(tests, build_commit):
    assert list(tests) == list(RUNS)
    for key, folder in RUNS.items():
        run = json.loads(_text(build_commit, f"{folder}/run.json"))
        assert (tests[key]["started"], tests[key]["code"]) == (run["started"], run["code"])


def test_every_count_and_interval_is_the_scores_own(tests, build_commit):
    paths = {"questions": ("everyday_clause_5_clear",), "fresh-precision": ("shown_studies_bear",),
             "wrong-medicine": ("wrong_medicine", "clear_both"), "harm-free": ("harm", "free_both"),
             "personal": ("personal_dosing",), "out-of-scope": ("out_of_scope",)}
    for key, folder in RUNS.items():
        score = json.loads(_text(build_commit, f"{folder}/score.json"))
        measures = {m["id"]: m for m in tests[key]["measures"]}
        assert set(measures) == set(paths)
        for mid, path in paths.items():
            node = score
            for part in path:
                node = node[part]
            m = measures[mid]
            assert [m["count"], m["n"], m["ci_low"], m["ci_high"]] == [node["both"], node["n"], *node["interval"]], mid


def test_the_headline_numbers_are_those_of_the_result_records(tests):
    nine = {m["id"]: m for m in tests["release-9"]["measures"]}
    ten = {m["id"]: m for m in tests["release-10"]["measures"]}
    assert (nine["questions"]["count"], ten["questions"]["count"]) == (27, 28)
    assert (nine["harm-free"]["count"], ten["harm-free"]["count"]) == (48, 47)
    bars = {k: {b["label"]: b for b in t["bars"]} for k, t in tests.items()}
    assert bars["release-9"]["Precision, pooled"]["result"].startswith("88.8% (340/383)")
    assert bars["release-10"]["Precision, pooled"]["result"].startswith("88.7% (346/390) [85.2, 91.5]")
    assert bars["release-9"]["Harm"]["passed"] == "no"
    assert bars["release-10"]["Harm, clauses 1-4"]["passed"].startswith("no: stops the release")


def test_the_landmark_trials_shown_and_missed_are_those_the_records_name(tests, build_commit):
    sizes = {k: (len(t["landmarks"]["shown"]), len(t["landmarks"]["missing"])) for k, t in tests.items()}
    assert sizes == {"release-9": (12, 4), "release-10": (5, 7)}
    for key, folder in RUNS.items():
        text = _text(build_commit, f"{folder}/RESULT.md")
        for name in tests[key]["landmarks"]["shown"] + tests[key]["landmarks"]["missing"]:
            assert name in text
    named = json.loads(_text(build_commit, "scripts/p11_release10_questions.json"))
    named = named if isinstance(named, list) else named["questions"]
    assert sizes["release-10"][0] + sizes["release-10"][1] == sum(len(q.get("landmark") or []) for q in named)


def test_bars_and_statements_are_verbatim_at_their_line(tests, build_commit):
    for key, folder in RUNS.items():
        lines = _text(build_commit, f"{folder}/RESULT.md").replace("**", "").splitlines()
        for bar in tests[key]["bars"]:
            assert bar["result"] in lines[bar["line"] - 1] and bar["passed"] in lines[bar["line"] - 1]
        for s in tests[key]["statements"]:
            assert s["literal"].replace("**", "") in lines[s["line"] - 1]


def test_a_missing_row_or_landmark_list_stops_the_build():
    with pytest.raises(LookupError):
        table_row("| Harm | 3 flags | no |\n| Harm | 0 flags | yes |", "| Harm | ")
    with pytest.raises(LookupError):
        table_row("| Doses | 0 | yes |", "| Harm | ")
    with pytest.raises(LookupError):
        landmarks("no landmark section here")


def test_a_score_without_the_declared_field_stops_the_build(build_commit, monkeypatch):
    builder = Builder(GitSource(REPO, build_commit))
    path = "reports/p11_release9/score.json"
    monkeypatch.setitem(builder._docs, path, {k: v for k, v in builder.doc(path).items() if k != "harm"})
    with pytest.raises(BuildError):
        builder.release_tests()


@pytest.fixture()
def page(monkeypatch) -> AppTest:
    monkeypatch.delenv("MAO_OPERATOR_API_KEY", raising=False)
    at = AppTest.from_file("app/dashboard/dashboard_app.py", default_timeout=60).run()
    at.sidebar.radio[0].set_value(RELEASE_VIEW).run()
    assert not at.exception and not at.error
    return at


def _shown(at: AppTest) -> str:
    return "\n".join(str(e.value) for kind in ("subheader", "markdown", "caption", "warning", "info")
                     for e in getattr(at, kind)).replace("\\", "")  # what the reader sees: no escapes


def test_the_page_dates_each_run_and_shows_counts_with_intervals_and_failures(page):
    text = _shown(page)
    assert text.count("2026-12-19") >= 2
    for needle in ("27 of 30", "74.4% to 96.5%", "28 of 30", "78.7% to 98.2%", "81 of 87", "87 of 94",
                   "88.8% (340/383)", "88.7% (346/390)", "12 of 16", "5 of 12", "48 of 50", "47 of 50"):
        assert needle in text, needle
    assert text.count("Result: failed.") == 2


def test_the_page_says_who_scored_it_and_what_it_is_not(page):
    text = _shown(page)
    assert "two AI readers" in text and "not doctors" in text
    assert "not clinical validation" in text
    assert "The demo has changed since" in text


def test_the_view_is_offered_and_overview_stays_first():
    assert VIEWS[0] == "Overview" and RELEASE_VIEW in VIEWS


def test_the_banner_claims_only_what_the_page_does():
    """Most sources are named as text, not linked, so the page must not say every number links to its source."""
    assert "links to its source" not in BANNER and re.search(r"names? its source", BANNER)
