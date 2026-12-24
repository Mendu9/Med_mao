"""Group-D Join / gd_end_to_end_trace: decision record -> exact run(s) -> exact versions/manifests -> reproduced result.

Run from a clean checkout (``scripts.groupd_join trace`` makes a fresh detached worktree of HEAD and runs this there).
Reads committed files only; no retrieval, no model call, no network.

``python -m scripts.groupd_trace run``  -> JSON on stdout
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

PROMOTED = "component:package/mao-retrieval@1.0.0#b00a8ef71ab0"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _runs(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Each run_ref resolved to its validated run (strict RE-1, else RE-1 compatibility 1.0.0)."""
    from mao.observability.compat import canonical_run_id, tracked_runs

    by_id = {r.run_id: r for r in tracked_runs(_REPO_ROOT)}
    out = []
    for ref in record["run_refs"]:
        canonical = canonical_run_id(ref.split(":", 1)[1])
        run = by_id[canonical]
        sha = run.run.header.code["git_sha"]
        dirty = bool(run.run.header.code["dirty"])
        ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", sha, "HEAD"], cwd=_REPO_ROOT).returncode == 0
        out.append({"run_ref": ref, "canonical": canonical, "file": run.source["path"], "sha256": run.source["sha256"],
                    "profile": run.source["profile"], "code_sha": sha, "code_dirty": dirty, "code_sha_in_history": ancestor,
                    "identities": dict(run.run.header.identities)})
    return out


def _lab(experiment_id: str) -> dict[str, Any]:
    from mao.evallab.store import load_store

    return load_store().experiments[experiment_id]


def trace_bm25() -> dict[str, Any]:
    from scripts import w9_rules as rules
    from scripts.w9_common import answerable, metrics, paired
    from scripts.w9_score import METRICS, Evidence

    exp_id = "exp:sparse/groupd.r-chunk-bm25-fused@1"
    record = _lab(exp_id)
    out = Path(_REPO_ROOT / "reports" / "groupd" / "bm25_fused")
    decision = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    ev = Evidence()
    lists = {s: json.loads((out / f"lists_{s}.json").read_text(encoding="utf-8"))["questions"] for s in ("w9", "w7s1")}
    judg = {"w9": ev.j9, "w7s1": ev.j7}
    scored = {"w9": [q for q in answerable(ev.w9["questions"]) if q["split"] == "held_out"],
              "w7s1": answerable(ev.w7["questions"])}
    comps = {}
    for s, qs in scored.items():
        base = {q["question_id"]: metrics(lists[s][q["question_id"]]["A"], q, judg[s]) for q in qs}
        cand = {q["question_id"]: metrics(lists[s][q["question_id"]]["bm25_fused"], q, judg[s]) for q in qs}
        comps[s] = {m: paired(base, cand, m, [q["question_id"] for q in qs]) for m in METRICS}
    keys = rules.HOP_PRIMARY + rules.HOP_DECIDING
    outcome = rules.chunk_decision({m: comps["w9"][m] for m in keys}, {m: comps["w7s1"][m] for m in keys},
                                   "serving cost of the changed sparse leg")
    return {"experiment": exp_id, "lab_decision": record["decision"], "runs": _runs(record),
            "versions": {"incumbent": record["candidates"][0], "candidate": record["candidates"][1],
                         "incumbent_is_promoted_package": record["candidates"][0] == PROMOTED,
                         "dataset": record["dataset"], "config": decision["config"],
                         "lists_incumbent_reproduced_w9_A": json.loads((out / "lists_w9.json").read_text(
                             encoding="utf-8"))["incumbent_reproduces_w9_A_top10"]},
            "reproduced": {"rule_outcome": outcome["decision"], "recorded": decision["rule_outcome"]["decision"],
                           "comparisons_identical": json.dumps(comps, sort_keys=True)
                           == json.dumps(decision["comparisons"], sort_keys=True)},
            "ok": outcome["decision"] == decision["rule_outcome"]["decision"] == record["decision"]
            and json.dumps(comps, sort_keys=True) == json.dumps(decision["comparisons"], sort_keys=True)}


def trace_w8_rewrite() -> dict[str, Any]:
    from scripts.w8_select import select_all

    exp_id = "exp:static_router/w8-rewrite@1"
    record = _lab(exp_id)
    baseline = json.loads((_REPO_ROOT / "reports" / "w8" / "static_baseline.json").read_text(encoding="utf-8"))
    fresh = select_all()["roles"]["REWRITE"]
    return {"experiment": exp_id, "lab_decision": record["decision"], "runs": _runs(record)[:3],
            "n_runs": len(record["run_refs"]),
            "versions": {"dataset": record["dataset"], "candidates": record["candidates"],
                         "manifests": record["manifests"], "join_condition": "reports/groupd/jc1_record.json"},
            "reproduced": {"outcome": fresh["outcome"], "selected": fresh["selected"],
                           "recorded": baseline["roles"]["REWRITE"]["outcome"]},
            "ok": json.dumps(fresh, sort_keys=True) == json.dumps(baseline["roles"]["REWRITE"], sort_keys=True)
            and record["decision"] == "RETAIN_INCUMBENT"}


def main() -> int:
    traces = [trace_bm25(), trace_w8_rewrite()]
    body = {"head": _git("rev-parse", "HEAD"), "clean": _git("status", "--porcelain") == "", "traces": traces,
            "ok": all(t["ok"] for t in traces)
            and all(r["code_sha_in_history"] and not r["code_dirty"] for t in traces for r in t["runs"])}
    print(json.dumps(body, sort_keys=True))
    return 0 if body["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
