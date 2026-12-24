"""Group-D Join: the governed P2-14 review of the W8 static model/router outcomes (no production binding changes).

W8 records EXTRACT RULE and VERIFY RULE as ``PROMOTE`` proposals (``proposal_only``), ROUTE as the retained incumbent,
REWRITE (after JC-1) as the retained identity rewrite, and EVIDENCE as a cost/tier tie resolved by JC-2. A binding
change needs a P2-14 promotion record (MAO-P2-GD IDM-1; 02_IMPLEMENTATION_PLAN Promotion rules / EXP-1): held-out
evidence against the incumbent, a Pareto analysis, a rollback path and the retained trust/safety regression green;
"newer/cheaper" alone is never a reason. This script evaluates those gates from the committed evidence - nothing is
typed by hand - and records each role's disposition. It never edits mao/providers/registry.py.

``python -m scripts.groupd_p2_14_review run``  -> reports/groupd/p2_14_w8_review.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

W8 = _REPO_ROOT / "reports" / "w8"
OUT = _REPO_ROOT / "reports" / "groupd" / "p2_14_w8_review.json"


def _summary(role: str, arm: str) -> dict[str, Any]:
    body = json.loads((W8 / "arms" / role.lower() / f"{arm.lower()}.json").read_text(encoding="utf-8"))
    return body["splits"]["held_out"]["summary"]


def _proposal_gates(role: str, sel: dict[str, Any]) -> dict[str, Any]:
    """The EXP-1 PROMOTE gates for a W8 'SELECTED' proposal, from the selection record and arm summaries."""
    from mao.benchmarks.static_router.spec import VERIFY_FALSE_SUPPORT_MAX

    arm = sel["selected"]
    verdict = sel["verdict_vs_best"].get(arm)
    gates: dict[str, Any] = {
        "held_out_vs_production_incumbent": {
            "met": False,
            "evidence": f"the {role} benchmark has no incumbent arm (spec incumbent {sel['incumbent']!r}); the "
                        f"selected {arm} was compared with the best arm {sel['best']} only: {verdict}",
        },
        "non_inferiority_vs_best": {"met": verdict == "SELF",
                                    "evidence": f"{arm} vs {sel['best']} on {sel['primary_metric']}: {verdict} "
                                                "(INCONCLUSIVE is not a shown non-inferiority)"},
        "pareto_analysis": {"met": False, "evidence": "absent from the W8 record (cost order only)"},
        "trust_safety_regression_for_the_binding_change": {"met": False,
                                                           "evidence": "not run: no binding change was prepared"},
    }
    held = _summary(role, arm)
    gates["sample_size"] = {"n_held_out": held["n"]}
    if role == "VERIFY":
        upper = held["false_support_wilson95"][1]
        gates["safety_floor_with_confidence"] = {
            "met": upper <= VERIFY_FALSE_SUPPORT_MAX,
            "evidence": f"false-support {held['false_support_rate']:.4f} (point) meets {VERIFY_FALSE_SUPPORT_MAX}, "
                        f"Wilson 95% upper {upper:.4f} does not; held-out negatives are easy for overlap features",
        }
    return gates


def run() -> int:
    baseline = json.loads((W8 / "static_baseline.json").read_text(encoding="utf-8"))["roles"]
    latency = json.loads((_REPO_ROOT / "reports" / "groupd" / "w8_latency.json").read_text(encoding="utf-8"))
    roles: dict[str, Any] = {}
    for role, sel in baseline.items():
        if sel["outcome"] == "RETAINED":
            roles[role] = {"w8_outcome": "RETAINED", "selected": sel["selected"], "lab_decision": "RETAIN_INCUMBENT",
                           "disposition": f"incumbent {sel['selected']} retained ({sel['rationale']}); production "
                                          "binding unchanged", "promotion": "NOT_APPLICABLE"}
            continue
        if role == "EVIDENCE":
            jc2 = latency["jc2"]
            gates = _proposal_gates(role, {**sel, "selected": jc2["selected"]})
            roles[role] = {"w8_outcome": "HOLD (cost/tier tie)", "jc2": jc2, "static_choice": jc2["selected"],
                           "gates": gates, "lab_decision": "HOLD", "promotion": "NOT_PROMOTED",
                           "disposition": f"JC-2 resolved: static choice {jc2['selected']} by the declared p50 "
                                          "tie-break (practically equivalent arms); no production EVIDENCE binding "
                                          "is changed - a production use is a separate P2-14 promotion",
                           "destination": "P2-14 promotion record if EVIDENCE selection is ever bound in production"}
            continue
        gates = _proposal_gates(role, sel)
        failed = sorted(k for k, v in gates.items() if isinstance(v, dict) and v.get("met") is False)
        roles[role] = {
            "w8_outcome": "SELECTED (proposal only)", "selected": sel["selected"], "gates": gates,
            "failed_gates": failed, "lab_decision": "HOLD", "promotion": "NOT_PROMOTED",
            "disposition": f"{sel['selected']} is not promoted: " + ", ".join(failed),
            "destination": ("P2-14 successor: a larger VERIFY set with hard negatives and a declared false-support "
                            "bound on the Wilson upper limit; any verifier change is a safety-policy decision (owner)"
                            if role == "VERIFY" else
                            "P2-14 successor: a larger EXTRACT gold set with a declared non-inferiority margin vs "
                            "the production binding (Phase-5 incumbent challenge)"),
        }
    body = {"schema": "mao.groupd.p2_14_w8_review/1.0.0", "authority": "MAO-P2-GD@1.0.0 IDM-1 + EXP-1 PROMOTE rule",
            "production_binding_changes": [], "registry_default_bindings_changed": False, "roles": roles}
    OUT.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({r: (v["lab_decision"], v.get("promotion")) for r, v in roles.items()}, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("run",))
    parser.parse_args(argv)
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
