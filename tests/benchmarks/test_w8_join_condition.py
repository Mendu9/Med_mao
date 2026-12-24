"""W8 / M8D under E-W8-2: downstream scoring is a recorded Join condition, never a passed W8 criterion.

From the Group-D Join on, the Join has executed the condition (JC-1) and attested the one frozen-input delta (JC-3):
reports/w8/downstream/*.json and reports/w8/static_baseline.json now carry the Join's results and hybrid.py carries
W10's accepted change. These tests therefore check the W8 claims on the accepted W8 candidate itself
(``W8_ACCEPTED``); the joined state is checked by tests/integration/test_groupd_provenance.py.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
DOWN = _REPO / "reports" / "w8" / "downstream"
W8_ACCEPTED = "1fcae8881992da2542077a86323d64fd5ea5f1e3"


def _at_w8(rel: str) -> bytes:
    return subprocess.run(["git", "show", f"{W8_ACCEPTED}:{rel}"], cwd=_REPO, capture_output=True, check=True).stdout


pytestmark = pytest.mark.skipif(not (DOWN / "JOIN_CONDITION.json").exists(), reason="join condition not yet recorded")


def _manifest() -> dict:
    return json.loads((DOWN / "JOIN_CONDITION.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("role", ["rewrite", "extract"])
def test_downstream_is_recorded_as_a_join_condition_not_a_pass(role: str) -> None:
    body = json.loads(_at_w8(f"reports/w8/downstream/{role}.json"))
    assert body["status"] == "NOT_MEASURABLE_IN_W8_WORKTREE" and body["classification"] == "JOIN_CONDITION"
    assert body["criterion_m8d_downstream_measured_on_W7S1_evalset"].startswith("NOT PASSED")
    assert {a["status"] for a in body["arms"].values()} == {"NOT_MEASURABLE"}


def test_rewrite_is_hold_pending_the_join() -> None:
    assert json.loads(_at_w8("reports/w8/static_baseline.json"))["roles"]["REWRITE"]["outcome"] == "HOLD"


def test_every_tracked_input_is_frozen_at_its_committed_digest() -> None:
    for rel, sha in _manifest()["tracked_inputs_sha256_of_committed_blob"].items():
        assert hashlib.sha256(_at_w8(rel)).hexdigest() == sha, rel


def test_the_procedure_runs_the_unchanged_scorer_from_the_primary_checkout() -> None:
    manifest = _manifest()
    assert manifest["procedure"]["commands"][1] == "python -m scripts.w8_downstream score"
    assert "primary checkout" in manifest["procedure"]["where"]
    assert manifest["expected_package_state"]["alias"] == "mao_retrieval"
    assert manifest["cache_inputs_sha256"], "the out-of-Git model rewrites are frozen by digest"
