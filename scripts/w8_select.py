"""W8 / M8S: apply the DECLARED selection rule (spec.SELECTION_RULE) mechanically to the recorded results.

``python -m scripts.w8_select``  reads reports/w8/arms/** and reports/w8/downstream/*.json, compares arms by
seeded paired bootstrap on the held-out items, applies ``selection.select`` per role and writes
``reports/w8/static_baseline.json`` and one EXP-1 record per role in ``reports/w8/experiments/``.
Nothing here changes a production binding: a SELECTED arm is an EXP-1 PROMOTE *proposal* for the P2-14
promotion step at the Group-D Join. Latency is not used or reported (Join measurement window, S1); a
cost-and-tier tie is HOLD for that window.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

W8 = _REPO_ROOT / "reports" / "w8"
SPEC_FILE = "mao/benchmarks/static_router/spec.py"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status": "MISSING"}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def selection_rule_declared_at() -> str:
    """The commit that introduced spec.py (the selection rule), i.e. before any arm was measured."""
    return _git("log", "--diff-filter=A", "--format=%H", "--", SPEC_FILE).splitlines()[-1]


def load_role(role: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, list[Any]]]:
    """(arm id -> {status, held_out summary}, raw arm results, arm id -> held-out payloads in item order)."""
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router.spec import ROLES

    spec = ROLES[role]
    results = {a: _json(W8 / "arms" / role.lower() / f"{a.lower()}.json") for a in spec.arms}
    for a in spec.not_applicable:
        results[a] = {"status": "NOT_APPLICABLE"}
    arms: dict[str, dict[str, Any]] = {}
    payloads: dict[str, list[Any]] = {}
    if role == "REWRITE":
        down = _json(W8 / "downstream" / "rewrite.json")
        qids = sorted(q["item_id"] for q in G.load("REWRITE")[0] if q["split"] == "held_out")
        for a in spec.arms:
            m8a, d = results[a], down.get("arms", {}).get(a, {})
            if a in ("ESCALATE_LOCAL", "ESCALATE_HOSTED") and d.get("status") == "MEASURED":
                # composed downstream (M8D); cost/tokens exact per item from the two components' M8A records
                slm = results[d["components"]["slm"]]["splits"]["held_out"]["items"]
                llm = {x["item_id"]: x for x in results[d["components"]["llm"]]["splits"]["held_out"]["items"]}
                escalated = [x for x in slm if not (x.get("valid", True) and x.get("provider_ok", True))]
                cost = sum(float(x.get("cost_usd", 0.0)) for x in slm) + sum(
                    float(llm[x["item_id"]].get("cost_usd", 0.0)) for x in escalated)
                held = {k: v for k, v in d["summary"].items() if not k.endswith("_vs_control")}
                held.update(structured_validity=1.0 - sum(1 for x in escalated if not llm[x["item_id"]].get("valid", True))
                            / len(slm), provider_failure_rate=sum(1 for x in escalated if not llm[x["item_id"]]
                                                                  .get("provider_ok", True)) / len(slm),
                            cost_per_query_usd=cost / len(slm), escalation_rate=d["escalation_rate"],
                            unnecessary_escalation_rate=d["unnecessary_escalation_rate"])
                arms[a] = {"status": "MEASURED", "held_out": held}
                results[a] = {"status": "MEASURED", "identity": _policy_identity(a, role, results, d),
                              "splits": {"held_out": {"run_ref": [results[d["components"]["slm"]]["splits"]["held_out"]
                                                                  ["run_ref"], results[d["components"]["llm"]]["splits"]
                                                                  ["held_out"]["run_ref"]], "summary": held}}}
                payloads[a] = [d["per_question"][q] for q in qids]
            elif a in ("ESCALATE_LOCAL", "ESCALATE_HOSTED"):
                arms[a] = {"status": d.get("status", "MISSING")}
            elif m8a.get("status") == "MEASURED" and d.get("status") == "MEASURED":
                held = dict(m8a["splits"]["held_out"]["summary"]) if "splits" in m8a else {}
                held.update({k: v for k, v in d["summary"].items() if not k.endswith("_vs_control")})
                held["fallback_rate"] = d.get("fallback_rate", held.get("fallback_rate", 0.0))
                arms[a] = {"status": "MEASURED", "held_out": held}
                payloads[a] = [d["per_question"][q] for q in qids]
            else:
                status = d.get("status") if m8a.get("status") == "MEASURED" else m8a.get("status")
                arms[a] = {"status": status or "MISSING"}
        return arms, results, payloads
    items, _ = G.load(role)
    gold = {i["item_id"]: i.get("gold") for i in items}
    held_ids = sorted(i["item_id"] for i in items if i["split"] == "held_out")
    for a in spec.arms:
        r = results[a]
        if r.get("status") != "MEASURED":
            arms[a] = {"status": r.get("status", "MISSING")}
            continue
        recs = {x["item_id"]: x for x in r["splits"]["held_out"]["items"]}
        if sorted(recs) != held_ids:
            raise SystemExit(f"{role}/{a}: held-out items differ from the frozen gold")
        arms[a] = {"status": "MEASURED", "held_out": r["splits"]["held_out"]["summary"]}
        payloads[a] = harness.payloads(role, gold, [recs[i] for i in held_ids])
    return arms, results, payloads


def _policy_identity(arm_id: str, role: str, results: Mapping[str, Any], down: Mapping[str, Any]) -> str:
    import hashlib

    from mao.benchmarks.static_router.identity import format_component

    slm, llm = (results[down["components"][k]]["identity"] for k in ("slm", "llm"))
    return format_component("policy", f"w8-{arm_id.lower().replace('_', '-')}-{role.lower()}", "1.0.0",
                            hashlib.sha256(f"{slm}|{llm}".encode()).hexdigest())


def comparator(role: str, payloads: Mapping[str, list[Any]]) -> Callable[[str, str, str], str]:
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router import metrics as M

    cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    def stat(metric: str) -> Callable[[list[Any]], float]:
        if role == "REWRITE":
            return lambda rows: sum(r[metric] for r in rows) / len(rows) if rows else 0.0
        return harness.stat_for(role, metric)

    def compare(cand: str, base: str, metric: str) -> str:
        key = (cand, base, metric)
        if key not in cache:
            cache[key] = M.paired_bootstrap(payloads[base], payloads[cand], stat(metric),
                                            key=f"select:{role}:{cand}:{base}:{metric}")
        return str(cache[key]["verdict"])

    compare.cache = cache  # type: ignore[attr-defined]
    return compare


def select_all() -> dict[str, Any]:
    from mao.benchmarks.static_router.selection import exp1_decision, select
    from mao.benchmarks.static_router.spec import ROLES, SELECTION_RULE

    out: dict[str, Any] = {"schema": "mao.w8.static_baseline/1.0.0", "selection_rule": SELECTION_RULE,
                           "selection_rule_declared_at": selection_rule_declared_at(), "roles": {}}
    for role, spec in ROLES.items():
        arms, _, payloads = load_role(role)
        missing = sorted(a for a, v in arms.items() if v["status"] == "MISSING")
        if missing:  # every declared (role, arm) needs a result or a NOT_MEASURABLE record (m8a criterion)
            raise SystemExit(f"{role}: no result or NOT_MEASURABLE record for {missing}")
        compare = comparator(role, payloads)
        decision = select(spec, arms, compare)
        decision["exp1_decision"] = exp1_decision(decision)
        decision["arm_status"] = {a: v["status"] for a, v in arms.items()}
        decision["comparisons"] = {f"{c}|{b}|{m}": {k: v for k, v in r.items() if k != "n"} | {"n": r.get("n")}
                                   for (c, b, m), r in sorted(compare.cache.items())}  # type: ignore[attr-defined]
        decision["primary_by_arm"] = {a: v["held_out"].get(spec.primary_metric) for a, v in arms.items()
                                      if v["status"] == "MEASURED"}
        out["roles"][role] = decision
    return out


def write_experiments(baseline: Mapping[str, Any]) -> None:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router.identity import format_experiment
    from mao.benchmarks.static_router.records import write_experiment
    from mao.benchmarks.static_router.spec import CONTRACT_REF, ROLES

    code_sha = _git("rev-parse", "HEAD")
    for role, decision in baseline["roles"].items():
        spec = ROLES[role]
        arms, results, _ = load_role(role)
        # E-W8-3 (owner-authorised successor repair): the EXP-1 candidates are the arms that actually RAN in M8A,
        # not only those with a downstream measurement - a HOLD role (e.g. REWRITE under the E-W8-2 Join
        # condition) still lists its candidates. Selection is computed in select_all() and is not affected.
        ran = [a for a in spec.arms if results[a].get("status") == "MEASURED" and "identity" in results[a]]
        order = ([spec.incumbent] if spec.incumbent in ran else []) + [a for a in ran if a != spec.incumbent]
        candidates = [results[a]["identity"] for a in order]
        m8a_held = {a: results[a]["splits"]["held_out"]["summary"] for a in order}
        run_refs: list[str] = []
        for a in order:
            for split in results[a].get("splits", {}).values():
                refs = split.get("run_ref")
                run_refs.extend(refs if isinstance(refs, list) else [refs])
        manifests = sorted(str(p.relative_to(_REPO_ROOT).as_posix()) for p in (_REPO_ROOT / "manifests" / "candidates")
                           .glob("model.*.json"))
        _, dataset = G.load(role)
        metrics = {a: {split: dict(s["summary"]) for split, s in results[a]["splits"].items()} for a in order}
        if role == "REWRITE":
            for a in order:
                if "held_out" in arms[a]:
                    metrics[a]["held_out_downstream"] = arms[a]["held_out"]
        record = {
            "experiment_id": format_experiment("static_router", f"w8-{role.lower()}", 1),
            "arena": "static_router",
            "question": f"Best static choice for the low-risk {role} role under {CONTRACT_REF}",
            "dataset": dataset["held_out"],
            "candidates": candidates,
            "manifests": {"candidate_models": manifests, "gold_digests": "reports/w8/gold/DIGESTS.json",
                          "retrieval_package": "component:package/mao-retrieval@1.0.0#b00a8ef71ab0"},
            "code_sha": code_sha,
            "environment": {"device": "cpu", "note": "per-run environment in each RE-1 RunHeader"},
            "metrics": metrics,
            "latency_resources_cost": {"latency": "DEFERRED: Join serial measurement window (S1)",
                                       "cost_per_query_usd": {a: m8a_held[a].get("cost_per_query_usd")
                                                              for a in order},
                                       "tokens": {a: [m8a_held[a].get("input_tokens"),
                                                      m8a_held[a].get("output_tokens")] for a in order}},
            "decision": decision["exp1_decision"],
            "rationale": decision["rationale"],
            "limitations": _limitations(role),
            "residual_destination": "Group-D Join: P2-14 promotion record (any binding change); J3 measurement "
                                    "window (latency tie-breaks, cost-per-time)",
            "run_refs": [r for r in run_refs if r],
            "selection_rule_declared_at": baseline["selection_rule_declared_at"],
            "selected": decision.get("selected"),
            "outcome": decision["outcome"],
            "proposal_only": True,
        }
        write_experiment(W8 / "experiments" / f"w8-{role.lower()}.json", record)


def _limitations(role: str) -> list[str]:
    common = ["latency not measured in W8 (S1); cost from registry token prices",
              "benchmark inputs synthetic (ROUTE) or public literature (others); not production traffic"]
    extra = {
        "ROUTE": ["gold queries written and labelled by LLM agents under the intent brief"],
        "REWRITE": ["W7-S1 evalset reused with its limitations; 26 held-out answerable questions"],
        "EXTRACT": ["W7-S1 NER gold reused; the graph_w7s1 lexicon was measured (not tuned) on it",
                    "scispaCy CLF covers CHEMICAL and DISEASE only"],
        "EVIDENCE": ["negatives mechanical (same-document / judged-not-relevant), not re-judged"],
        "VERIFY": ["single-quote hops only (45 positives); negatives are easy for overlap features",
                   "false-support floor applied to the point estimate; Wilson upper bound reported"],
    }
    return [*common, *extra.get(role, [])]


def main() -> int:
    baseline = select_all()
    (W8 / "static_baseline.json").write_text(json.dumps(baseline, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                            newline="\n")
    write_experiments(baseline)
    for role, d in baseline["roles"].items():
        print(f"{role:8} {d['outcome']:9} selected={d.get('selected')} best={d.get('best')} "
              f"not_measurable={d['not_measurable']} ineligible={sorted(d['ineligible'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
