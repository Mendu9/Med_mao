"""L9R: every residual ends in an EXP-1 decision recomputable from its own rule inputs; order and uncertainty hold."""
from __future__ import annotations

import json
import subprocess

import pytest

from mao.evallab import experiment
from mao.evallab.canonical import REPO_ROOT
from scripts import w9_rules as rules

RES = REPO_ROOT / "reports" / "w9" / "residuals"
FREEZE_SHA = "3c911ac389359e844ee4cfca1653e52c252e864a"
RULES_SHA = "6eff252371ef20a67b8e6c720f6e7a1e5561ff74"
REQUIRED = {"R_SUFF", "R_ARMC", "R_GRAPH", "R_RERANK", "R_CHUNK/W7-R1", "R_CHUNK/W4-A2-1", "R_CHUNK/W6-C2-3+W5-B1-1",
            "R_CHUNK/W7-R3"}
RECORDS = sorted(RES.glob("*/experiment.json"))


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)


def _load(path):  # type: ignore[no-untyped-def]
    return json.loads(path.read_text(encoding="utf-8"))


def test_every_residual_sub_item_is_decided() -> None:
    assert {_load(p)["residual"] for p in RECORDS} == REQUIRED


@pytest.mark.parametrize("path", RECORDS, ids=[p.parent.name for p in RECORDS])
def test_record_is_valid_exp1_with_limitations_and_destination(path) -> None:  # type: ignore[no-untyped-def]
    rec = _load(path)
    assert experiment.problems(rec) == []
    assert rec["origin"] == "native" and rec["limitations"] and rec["residual_destination"].strip()
    assert rec["selection_rule_declared_at"] == RULES_SHA
    assert rec["decision"] != "PROMOTE"  # nothing is promoted inside W9; a candidate is HOLD pending the Join
    assert rec["latency_resources_cost"]["status"] == "NOT_MEASURED"


@pytest.mark.parametrize("path", RECORDS, ids=[p.parent.name for p in RECORDS])
def test_decision_recomputes_from_rule_inputs(path) -> None:  # type: ignore[no-untyped-def]
    rec = _load(path)
    inputs, outcome = rec["rule_inputs"], rec["rule_outcome"]
    rule = inputs["rule"]
    if rule == "graph_arm_decision":
        again = rules.graph_arm_decision(inputs["held_out"], inputs["w7s1"], inputs["component"])
    elif rule == "rerank_decision":
        again = rules.rerank_decision(inputs["held_out"], inputs["w7s1"], inputs["licence_verified"])
    elif rule == "chunk_decision":
        again = rules.chunk_decision(inputs["held_out"], inputs["w7s1"])
        if rec["candidate_by_rule"]:  # ESC-W9-2: the pending cost names the caller's own change
            expected = "sparse leg" if rec["arena"] == "sparse" else "passage index"
            assert expected in rec["rationale"], rec["rationale"]
    elif rule == "suff_decision":
        again = rules.suff_decision(inputs["selected"])
    else:
        assert rule in ("descriptive", "not measurable") and rec["decision"] in ("RETAIN_INCUMBENT", "NOT_MEASURABLE")
        return
    assert (again["decision"], again["candidate"]) == (outcome["decision"], outcome["candidate"]) == \
        (rec["decision"], rec["candidate_by_rule"])


@pytest.mark.parametrize("path", RECORDS, ids=[p.parent.name for p in RECORDS])
def test_held_out_deltas_carry_uncertainty(path) -> None:  # type: ignore[no-untyped-def]
    rec = _load(path)
    deltas = rec["metrics"].get("delta_vs_incumbent", {}).get("held_out", {})
    for metric, d in deltas.items():
        assert len(d["ci95"]) == 2 and d["n"] > 0 and d["verdict"] in ("better", "worse", "inconclusive"), metric


def test_git_order_freeze_then_rules_then_measurement() -> None:
    assert _git("merge-base", "--is-ancestor", FREEZE_SHA, RULES_SHA).returncode == 0
    first = _git("log", "--reverse", "--format=%H", "--", "reports/w9/residuals/lists").stdout.split()
    assert first, "no measurement commit"
    assert _git("merge-base", "--is-ancestor", RULES_SHA, first[0]).returncode == 0
    assert first[0] != RULES_SHA
