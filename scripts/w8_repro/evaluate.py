"""Cell verdicts and the coverage report (no model-bearing operation).

A cell is REPRODUCED / NOT_REPRODUCED / NOT_MEASURABLE under protocol 1.2.8: freshness and provenance first (any
failure -> NOT_MEASURABLE), then W8's unchanged criteria. Provider drift: a returned ``model`` other than the
requested id, or a successful response without ``model``/``id``, or a repeated ``id`` -> NOT_MEASURABLE; a
``system_fingerprint`` change within a cell is reported and escalated (PROVIDER_FINGERPRINT_CHANGED) without
changing the verdict.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.w8_repro.compare import (
    canonical_record,
    hosted_agreement,
    hosted_verdict,
    local_exact,
    separate_measures,
    tost_for_role,
)


def capture_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if path.exists() else []


def provider_findings(rows: Sequence[Mapping[str, Any]], requested_model: str,
                      all_ids: Counter[str]) -> dict[str, Any]:
    """PROVIDER_DRIFT (a)/(b), repeated ids, and the fingerprint report for one hosted cell."""
    ok = [r for r in rows if r.get("record") == "outcome" and r.get("status") == 200]
    drift = [r["item_id"] for r in ok if r.get("model") is not None and r.get("model") != requested_model]
    missing = [r["item_id"] for r in ok if not r.get("model") or not r.get("id")]
    repeated = sorted({r["id"] for r in ok if r.get("id") and all_ids[r["id"]] > 1})
    fps: list[tuple[str, str | None]] = [(r["item_id"], r.get("system_fingerprint")) for r in ok]
    non_null = [f for _, f in fps if f]
    ranges: dict[str, list[str]] = {}
    for item, fp in fps:
        if fp:
            ranges.setdefault(fp, []).append(item)
    return {
        "provider_drift_items": drift, "provenance_missing_items": missing, "repeated_ids": repeated,
        "fingerprints": {fp: {"first_item": items[0], "last_item": items[-1], "count": len(items)}
                         for fp, items in ranges.items()},
        "null_fingerprints": sum(1 for _, f in fps if not f),
        "PROVIDER_FINGERPRINT_CHANGED": len(set(non_null)) > 1,
        "within_cell_drift_undetectable": not non_null,
        "historical_drift": "unobservable (W8 recorded no provider model/version fields)",
    }


def response_ids(rows: Sequence[Mapping[str, Any]]) -> dict[str, str | None]:
    """Item -> id of the response whose content became its raw text (the item's last successful response)."""
    out: dict[str, str | None] = {}
    for r in rows:
        if r.get("record") == "outcome" and r.get("status") == 200:
            out[str(r["item_id"])] = r.get("id")
    return out


def verdict(*, role: str, arm: str, split: str, hosted: bool, fresh: Sequence[Mapping[str, Any]],
            freshness_problems: Sequence[str], provider: Mapping[str, Any] | None,
            gold_by_id: Mapping[str, Any], level1_failures: Sequence[str] = (),
            rewrite_recorded: Mapping[str, float] | None = None,
            rewrite_fresh: Mapping[str, float] | None = None,
            recorded_text: Mapping[str, str] | None = None, fresh_text: Mapping[str, str] | None = None
            ) -> dict[str, Any]:
    recorded = canonical_record(role, arm, split)
    reasons: list[str] = list(level1_failures)
    reasons.extend(freshness_problems)
    if any(not f.get("provider_ok", True) and f.get("floor") is None for f in fresh):
        reasons.append("provider failure remaining after recovery")
    if hosted and provider is not None:
        if provider["provider_drift_items"]:
            reasons.append("PROVIDER_DRIFT: returned model differs from the requested id")
        if provider["provenance_missing_items"] or provider["repeated_ids"]:
            reasons.append("PROVENANCE_MISSING")
    out: dict[str, Any] = {"cell": f"{role}:{arm}:{split}", "provider": provider}
    if reasons:  # P-7: no measure is computed or reported for a cell that is not measurable
        return {**out, "verdict": "NOT_MEASURABLE", "reasons": reasons, "measures": None}
    out["measures"] = separate_measures(role, recorded, fresh, recorded_text or {}, fresh_text or {})
    if not hosted:
        exact, differing = local_exact(role, recorded, fresh)
        return {**out, "verdict": "REPRODUCED" if exact else "NOT_REPRODUCED", "differing_items": differing,
                "exactness": "parsed-value exact" if exact else "not exact"}
    agreement = hosted_agreement(role, recorded, fresh)
    t = tost_for_role(role, arm, split, gold_by_id, recorded, fresh, rewrite_recorded, rewrite_fresh)
    return {**out, "verdict": hosted_verdict(agreement, t), "agreement": agreement,
            "tost": {"point_difference": t.point_difference, "lower": t.lower, "upper": t.upper,
                     "equivalent": t.equivalent},
            "wording": "reproduced within the declared equivalence margin" if hosted_verdict(agreement, t) ==
            "REPRODUCED" else "not reproduced"}


def coverage(verdicts: Mapping[str, Mapping[str, Any]], pending: Sequence[str], verified: Sequence[str],
             stopped_by: str | None = None) -> dict[str, Any]:
    """The 35-cell matrix; on a whole-run stop every pending cell without a verdict is NOT_MEASURABLE."""
    rows: dict[str, Any] = {}
    for cell in pending:
        if cell in verdicts:
            rows[cell] = dict(verdicts[cell])
        else:
            rows[cell] = {"verdict": "NOT_MEASURABLE", "reasons": [f"run stopped: {stopped_by}" if stopped_by
                                                                    else "not run"]}
    for cell in verified:
        rows[cell] = {"verdict": "VERIFIED (Join, 244/244)", "re_executed": False}
    met = all(rows[c]["verdict"] == "REPRODUCED" for c in pending)
    return {"cells": rows, "pending": len(pending), "verified": len(verified),
            "p2_prereq_w8_fresh_reexecution": "MET" if met else "NOT MET"}


__all__ = ["capture_rows", "coverage", "provider_findings", "response_ids", "verdict"]
