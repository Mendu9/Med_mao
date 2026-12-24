"""Execution wiring without execution, verdicts and coverage (protocol 1.2.8: Usage capture across processes,
PROVIDER_DRIFT, Coverage report, Environment, loaded-module identity)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from scripts.w8_repro import envrecord as E
from scripts.w8_repro import evaluate as V
from scripts.w8_repro import execute as X
from scripts.w8_repro.runner import Paths, Refused, Unit
from scripts.w8_repro.compare import canonical_record


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_accounting_is_rebuilt_from_durable_capture_files(tmp_path: Path) -> None:
    paths = Paths(tmp_path / "w8" / "reproduction")
    unit = Unit("cell", "EXTRACT", "SLM_HOSTED_OSS20B", "held_out")
    item = canonical_record("EXTRACT", "SLM_HOSTED_OSS20B", "held_out")[0]["item_id"]
    _write(paths.capture(unit), [
        {"record": "attempt", "item_id": item, "attempt_index": 1, "request_max_tokens": 1792},
        {"record": "outcome", "item_id": item, "attempt_index": 1, "status": 200,
         "usage": {"prompt_tokens": 300, "completion_tokens": 900}},
        {"record": "attempt", "item_id": item, "attempt_index": 2, "request_max_tokens": 3328},
        {"record": "outcome", "item_id": item, "attempt_index": 2, "status": 429},
        {"record": "attempt", "item_id": item, "attempt_index": 3, "request_max_tokens": None},  # no outcome: crash
    ])
    acct = X.accountant_from_captures(paths)
    totals = acct.totals()
    assert totals["observed_tokens"] == 1200
    assert len(acct.unknown) == 2
    bounded, _ = acct.bounded_unknown()
    assert bounded > 3328 + 3328                                         # never zero; uncaptured -> retry ceiling


def test_execution_entry_points_refuse_without_authorization(tmp_path: Path) -> None:
    paths = Paths(tmp_path / "w8" / "reproduction")
    with pytest.raises(Refused):
        X.preconditions(paths, local=False)


def test_provider_findings_drift_provenance_and_fingerprints() -> None:
    rows = [
        {"record": "outcome", "item_id": "a", "status": 200, "id": "x1", "model": "openai/gpt-oss-20b",
         "system_fingerprint": "fp_1"},
        {"record": "outcome", "item_id": "b", "status": 200, "id": "x2", "model": "openai/gpt-oss-20b",
         "system_fingerprint": "fp_2"},
        {"record": "outcome", "item_id": "c", "status": 200, "id": "x3", "model": "openai/gpt-oss-20b",
         "system_fingerprint": None},
    ]
    f = V.provider_findings(rows, "openai/gpt-oss-20b", Counter({"x1": 1, "x2": 1, "x3": 1}))
    assert f["PROVIDER_FINGERPRINT_CHANGED"] and f["null_fingerprints"] == 1
    assert not f["provider_drift_items"] and not f["provenance_missing_items"]
    drift = V.provider_findings([dict(rows[0], model="openai/gpt-oss-20b-v2")], "openai/gpt-oss-20b",
                                Counter({"x1": 2}))
    assert drift["provider_drift_items"] == ["a"] and drift["repeated_ids"] == ["x1"]


def test_a_fingerprint_change_alone_does_not_change_the_verdict() -> None:
    recorded = canonical_record("VERIFY", "LLM", "held_out")
    fresh = [dict(r) for r in recorded]
    from mao.benchmarks.static_router import gold as G

    items, _ = G.load("VERIFY")
    gold = {i["item_id"]: i.get("gold") for i in items}
    provider = {"provider_drift_items": [], "provenance_missing_items": [], "repeated_ids": [],
                "PROVIDER_FINGERPRINT_CHANGED": True}
    out = V.verdict(role="VERIFY", arm="LLM", split="held_out", hosted=True, fresh=fresh, freshness_problems=[],
                    provider=provider, gold_by_id=gold)
    assert out["verdict"] == "REPRODUCED" and out["agreement"] == 1.0
    assert out["wording"] == "reproduced within the declared equivalence margin"


def test_freshness_or_provenance_problems_make_the_cell_not_measurable() -> None:
    recorded = canonical_record("ROUTE", "SLM_LOCAL_QWEN06", "tuning")
    out = V.verdict(role="ROUTE", arm="SLM_LOCAL_QWEN06", split="tuning", hosted=False,
                    fresh=[dict(r) for r in recorded], freshness_problems=["x: no fresh successful model call"],
                    provider=None, gold_by_id={})
    assert out["verdict"] == "NOT_MEASURABLE"


def test_a_local_cell_is_reproduced_only_when_every_item_is_identical() -> None:
    recorded = canonical_record("ROUTE", "SLM_LOCAL_QWEN06", "tuning")
    fresh = [dict(r) for r in recorded]
    out = V.verdict(role="ROUTE", arm="SLM_LOCAL_QWEN06", split="tuning", hosted=False, fresh=fresh,
                    freshness_problems=[], provider=None, gold_by_id={})
    assert out["verdict"] == "REPRODUCED" and out["exactness"] == "parsed-value exact"
    model_item = next(i for i, r in enumerate(fresh) if r.get("floor") is None)
    fresh[model_item] = dict(fresh[model_item], value="__different__")
    assert V.verdict(role="ROUTE", arm="SLM_LOCAL_QWEN06", split="tuning", hosted=False, fresh=fresh,
                     freshness_problems=[], provider=None, gold_by_id={})["verdict"] == "NOT_REPRODUCED"


def test_coverage_after_a_whole_run_stop() -> None:
    pending = ["cell:A", "cell:B"]
    cov = V.coverage({"cell:A": {"verdict": "REPRODUCED"}}, pending, ["cell:V1", "cell:V2"],
                     stopped_by="ceiling (F10)")
    assert cov["cells"]["cell:B"]["verdict"] == "NOT_MEASURABLE"
    assert "ceiling" in cov["cells"]["cell:B"]["reasons"][0]
    assert cov["p2_prereq_w8_fresh_reexecution"] == "NOT MET" and cov["verified"] == 2


def test_loaded_modules_match_their_pins_by_normalized_blob_id() -> None:
    import mao.benchmarks.static_router.spec as spec

    files = E.loaded_repo_modules([spec])
    record, problems = E.module_identity(files, repro_commit="HEAD")
    assert problems == [] and record["mao/benchmarks/static_router/spec.py"]["blob"] == \
        record["mao/benchmarks/static_router/spec.py"]["expected_blob"]


def test_environment_problems() -> None:
    assert E.environment_problems({"GROQ_LOG": "debug", "langsmith_enabled": False}) == ["GROQ_LOG is set"]
    assert E.environment_problems({"GROQ_LOG": "unset", "langsmith_enabled": True})
    assert E.environment_problems({"GROQ_LOG": "unset", "langsmith_enabled": False}) == []
