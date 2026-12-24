"""Group-D Join / owner ruling E-GD-2: recompute every W8 experiment's metrics from its FROZEN raw outputs.

No model is called. For every model arm (local SLMs, hosted SLMs, LLM) on every role and split W8 measured, the
cached raw answer text (``<cache>/w8/raw/<role>/<arm>/<split>.jsonl``, fingerprinted here) is re-parsed with W8's own
strict parser against the frozen gold item, the per-item records are rebuilt, and the split summary is recomputed
with W8's ``harness.summarise`` (same bootstrap keys). The escalation compositions are recomposed from the recomputed
component records; the downstream REWRITE/EXTRACT metrics are re-scored by W8's unchanged scorer from the committed
inputs and the cached served rankings into a TEMPORARY directory (a ranking-cache miss would need retrieval and is
refused); the declared selection is re-applied. Every comparison requires EXACT parity with the committed record.

The output also carries the coverage matrix (model x role x split) with what each cell's evidence is, and the
provenance of each cell (identity, prompt, parameters, raw-output fingerprint, run refs).

``python -m scripts.groupd_w8_recompute run``  -> reports/groupd/w8_recompute.json (exit 1 on any parity failure)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

W8 = _REPO_ROOT / "reports" / "w8"
OUT = _REPO_ROOT / "reports" / "groupd" / "w8_recompute.json"
FRESH_HOSTED = {("EVIDENCE", "SLM_HOSTED_QWEN", "held_out"), ("ROUTE", "SLM_HOSTED_QWEN", "held_out")}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _same(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _arm(role: str, arm: str) -> dict[str, Any]:
    return json.loads((W8 / "arms" / role.lower() / f"{arm.lower()}.json").read_text(encoding="utf-8"))


def _raw_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["item_id"]] = row  # the latest row per item is the one the harness used
    return rows


def _reparse(role: str, record: dict[str, Any], raw: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """The record rebuilt from the raw text alone, through W8's parser (ModelArm.predict's own rules)."""
    from mao.benchmarks.static_router.arms import INTENT_FALLBACK, parse_for

    parsed = parse_for(role, raw["raw"], item)
    value: Any = parsed.value
    if role == "ROUTE" and not parsed.ok:
        value = INTENT_FALLBACK
    if isinstance(value, list) and value and isinstance(value[0], tuple):
        value = [list(v) for v in value]
    rebuilt = dict(record, valid=bool(parsed.ok), reason=parsed.reason)
    if "notes" in record:
        rebuilt["notes"] = dict(parsed.notes)
    if role == "REWRITE":
        rebuilt["value_sha256"] = hashlib.sha256(str(parsed.value).encode("utf-8")).hexdigest() if parsed.value else None
    else:
        rebuilt["value"] = value
    return rebuilt


def recompute_model_arms(cache: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], list[dict[str, Any]]]]:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router.candidates import identity
    from mao.benchmarks.static_router.spec import ARM_MODEL, HOSTED_ARMS, LOCAL_ARMS, ROLES

    previous = {}
    if OUT.exists():  # the fingerprints recorded by the previous recompute must reproduce exactly
        previous = {(r["role"], r["arm"], r["split"]): r["raw_output"]["sha256"]
                    for r in json.loads(OUT.read_text(encoding="utf-8"))["model_arms_raw_recompute"]}

    rows: list[dict[str, Any]] = []
    rebuilt_records: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for role, spec in ROLES.items():
        items, _ = G.load(role)
        by_id = {i["item_id"]: i for i in items}
        gold = {i["item_id"]: i.get("gold") for i in items}
        for arm in (a for a in spec.arms if a in (*LOCAL_ARMS, *HOSTED_ARMS)):
            result = _arm(role, arm)
            if result.get("status") != "MEASURED":
                continue
            for split, block in result["splits"].items():
                raw_path = cache / "raw" / role.lower() / arm.lower() / f"{split}.jsonl"
                raw = _raw_rows(raw_path)
                problems: list[str] = []
                rebuilt: list[dict[str, Any]] = []
                for rec in block["items"]:
                    if rec.get("floor"):  # decided by the deterministic route floor: no model output exists
                        rebuilt.append(rec)
                        continue
                    row = raw.get(rec["item_id"])
                    if row is None:
                        problems.append(f"no raw output for {rec['item_id']}")
                        rebuilt.append(rec)
                        continue
                    new = _reparse(role, rec, row, by_id[rec["item_id"]])
                    if not _same(new, rec):
                        problems.append(f"{rec['item_id']}: re-parsed record differs")
                    rebuilt.append(new)
                summary = harness.summarise(role, gold, rebuilt, key=f"{role}:{arm}:{split}")
                if not _same(summary, block["summary"]):
                    problems.append("summary differs")
                if identity(ARM_MODEL[arm]) != result["identity"]:
                    problems.append("model identity differs from the registry record")
                fingerprint = _sha(raw_path)
                if previous and previous.get((role, arm, split)) not in (None, fingerprint):
                    problems.append("raw-output fingerprint differs from the recorded one")
                rebuilt_records[(role, arm, split)] = rebuilt
                rows.append({"role": role, "arm": arm, "split": split, "n": len(rebuilt), "identity": result["identity"],
                             "raw_output": {"path": f"<cache>/w8/raw/{role.lower()}/{arm.lower()}/{split}.jsonl",
                                            "sha256": fingerprint, "rows": len(raw)},
                             "run_ref": block.get("run_ref"), "exact": not problems, "problems": problems[:5]})
    return rows, rebuilt_records


def recompute_escalations(rebuilt: dict[tuple[str, str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router.spec import ESCALATE_ARMS, LLM, ROLES

    out = []
    for role in ROLES:
        if role == "REWRITE":
            continue  # REWRITE escalation is composed downstream (scored below)
        items, _ = G.load(role)
        gold = {i["item_id"]: i.get("gold") for i in items}
        queries = {i["item_id"]: i.get("query", "") for i in items}
        for esc in ESCALATE_ARMS:
            result = _arm(role, esc)
            if result.get("status") != "MEASURED":
                out.append({"role": role, "arm": esc, "status": result.get("status"), "exact": True})
                continue
            slm, llm = result["components"]["slm"], result["components"]["llm"]
            composed = harness.compose_escalation(role, rebuilt[(role, slm, "held_out")], rebuilt[(role, LLM, "held_out")],
                                                  queries, lambda r, _r=role, _g=gold: harness.item_score(_r, _g[r["item_id"]], r))
            summary = harness.summarise(role, gold, composed, key=f"{role}:{esc}:held_out")
            assert llm == LLM
            out.append({"role": role, "arm": esc, "components": [slm, llm], "split": "held_out",
                        "exact": _same(summary, result["splits"]["held_out"]["summary"])
                        and _same(composed, result["splits"]["held_out"]["items"])})
    return out


def recompute_downstream() -> dict[str, Any]:
    from scripts import w8_downstream as D

    committed = {role: json.loads((W8 / "downstream" / f"{role}.json").read_text(encoding="utf-8"))
                 for role in ("rewrite", "extract")}
    cache_file = D._cache() / "downstream_rankings.jsonl"
    before = cache_file.read_bytes()
    with tempfile.TemporaryDirectory(dir=_REPO_ROOT, prefix=".groupd_recompute_") as tmp:  # the scorer prints repo paths
        import shutil

        # the scorer reads its EXTRACT inputs (the committed extract-queries records) from under OUT
        shutil.copytree(W8 / "downstream" / "extract_queries", Path(tmp) / "extract_queries")
        D.OUT = Path(tmp)
        D.score()
        fresh = {role: json.loads((Path(tmp) / f"{role}.json").read_text(encoding="utf-8")) for role in committed}
    misses = cache_file.read_bytes() != before
    arms = {}
    for role, body in committed.items():
        for arm, entry in body["arms"].items():
            arms[f"{role.upper()}/{arm}"] = _same(entry, fresh[role]["arms"][arm])
    return {"ranking_cache_sha256": hashlib.sha256(before).hexdigest(), "ranking_cache_misses": misses,
            "control_exact": _same(committed["rewrite"]["control"], fresh["rewrite"]["control"]),
            "arms_exact": arms, "exact": not misses and all(arms.values())
            and _same(committed["rewrite"]["control"], fresh["rewrite"]["control"])}


def recompute_selection() -> dict[str, Any]:
    from scripts.w8_select import select_all

    committed = json.loads((W8 / "static_baseline.json").read_text(encoding="utf-8"))
    fresh = select_all()
    roles = {role: _same(committed["roles"][role], fresh["roles"][role]) for role in committed["roles"]}
    return {"roles_exact": roles, "exact": all(roles.values())}


def coverage(model_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Model x role x split: what verifies each cell today (no cell claims a fresh re-execution it did not get)."""
    from mao.benchmarks.static_router.spec import ROLES, TEMPERATURE

    prompts_sha = _sha(_REPO_ROOT / "mao" / "benchmarks" / "static_router" / "prompts.py")
    out = []
    for r in model_rows:
        spec = ROLES[r["role"]]
        fresh = (r["role"], r["arm"], r["split"]) in FRESH_HOSTED
        out.append({
            **{k: r[k] for k in ("role", "arm", "split", "n", "identity", "raw_output", "run_ref")},
            "prompt": {"name": spec.prompt, "prompts_py_sha256": prompts_sha},
            "parameters": {"temperature": TEMPERATURE, "max_tokens": spec.max_tokens},
            "raw_output_recompute": "EXACT" if r["exact"] else "MISMATCH",
            "fresh_re_execution": "EXACT (244/244 incl. the other fresh cell; reports/groupd/w8_latency.json)"
            if fresh else "FRESH_REEXECUTION_PENDING",
            "status": ("VERIFIED" if fresh and r["exact"] else "FRESH_REEXECUTION_PENDING" if r["exact"]
                       else "UNVERIFIED"),
        })
    return out


def run() -> int:
    from mao.artifacts.resolve import artifact_cache_root

    cache = artifact_cache_root() / "w8"
    model_rows, rebuilt = recompute_model_arms(cache)
    escalations = recompute_escalations(rebuilt)
    downstream = recompute_downstream()
    selection = recompute_selection()
    deterministic = json.loads((_REPO_ROOT / "reports" / "groupd" / "w8_reproduction.json").read_text(encoding="utf-8"))
    cells = coverage(model_rows)
    ok = (all(r["exact"] for r in model_rows) and all(e["exact"] for e in escalations) and downstream["exact"]
          and selection["exact"] and deterministic["all_identical"])
    counts: dict[str, int] = {}
    for c in cells:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    body = {
        "schema": "mao.groupd.w8_recompute/1.0.0", "ruling": "E-GD-2 (owner, conditional deferral)",
        "no_model_called": True,
        "deterministic_arms_fresh_rerun": {"cells": len(deterministic["results"]),
                                           "all_identical": deterministic["all_identical"],
                                           "record": "reports/groupd/w8_reproduction.json"},
        "model_arms_raw_recompute": model_rows, "escalations_recomposed": escalations,
        "downstream_rescored": downstream, "selection_reapplied": selection,
        "coverage_matrix": cells, "coverage_counts": counts, "all_exact": ok,
        "verified_meaning": "VERIFIED = fresh re-execution exact AND raw recompute exact; FRESH_REEXECUTION_PENDING = raw "
                            "recompute, identity and fingerprint exact, fresh re-execution NOT yet done (a Phase-2 "
                            "final-gate prerequisite under MAO-P2-GD-S1; NOT a pass); UNVERIFIED = recompute failed",
    }
    OUT.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"all_exact": ok, "coverage": counts, "model_cells": len(model_rows),
                      "escalations": len(escalations), "downstream_exact": downstream["exact"],
                      "selection_exact": selection["exact"]}, indent=1))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("run",))
    parser.parse_args(argv)
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
