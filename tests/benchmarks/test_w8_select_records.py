"""E-W8-3 regression: a role with NO downstream measurement still emits a valid EXP-1 record of its M8A candidates."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
ARMS = _REPO / "reports" / "w8" / "arms" / "rewrite"
pytestmark = pytest.mark.skipif(not ARMS.exists(), reason="M8A results not recorded")


def test_a_hold_role_without_downstream_lists_its_m8a_candidates(monkeypatch) -> None:
    from mao.benchmarks.static_router import records
    from mao.benchmarks.static_router.spec import ROLES, RULE
    from scripts import w8_select

    # The precondition is the accepted W8 state (the Group-D Join has since scored REWRITE downstream, JC-1).
    import subprocess

    down = json.loads(subprocess.run(["git", "show", "1fcae8881992da2542077a86323d64fd5ea5f1e3:reports/w8/downstream/"
                                      "rewrite.json"], cwd=_REPO, capture_output=True, check=True).stdout)
    assert {a["status"] for a in down["arms"].values()} == {"NOT_MEASURABLE"}, "precondition: no downstream data"
    real_json = w8_select._json
    downstream = w8_select.W8 / "downstream" / "rewrite.json"
    monkeypatch.setattr(w8_select, "_json", lambda path: down if Path(path) == downstream else real_json(path))

    written: dict = {}
    monkeypatch.setattr(records, "write_experiment", lambda path, record: written.update(path=path, record=record))
    baseline = {"selection_rule_declared_at": "e" * 40,
                "roles": {"REWRITE": {"exp1_decision": "HOLD", "outcome": "HOLD", "selected": None,
                                      "rationale": "a required comparison involves a NOT_MEASURABLE arm"}}}
    w8_select.write_experiments(baseline)

    record = written["record"]
    records.validate_experiment({"schema": records.EXP1_SCHEMA, **record})
    ran = [a for a in ROLES["REWRITE"].arms if (ARMS / f"{a.lower()}.json").exists()
           and json.loads((ARMS / f"{a.lower()}.json").read_text(encoding="utf-8"))["status"] == "MEASURED"]
    identities = {json.loads((ARMS / f"{a.lower()}.json").read_text(encoding="utf-8"))["identity"] for a in ran}
    assert len(ran) == 8 and set(record["candidates"]) == identities
    assert record["candidates"][0] == json.loads((ARMS / f"{RULE.lower()}.json").read_text(encoding="utf-8"))["identity"]
    assert record["decision"] == "HOLD" and record["outcome"] == "HOLD" and record["selected"] is None
    assert all("held_out_downstream" not in m for m in record["metrics"].values())
