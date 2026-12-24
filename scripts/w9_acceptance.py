"""W9 / L9D: write reports/w9/acceptance_manifest.json - every gate criterion with its evidence pointer.

Counts are read from the committed records; verification results (L0/L1/L2) are passed in from the run that
produced them (``--l2`` etc.), with the commit they were measured at.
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

from mao.evallab.canonical import write_canonical  # noqa: E402

W9 = _REPO_ROOT / "reports" / "w9"


def _j(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build(l0: str, l2: str, measured_at: str) -> dict[str, Any]:
    cons = _j(W9 / "evalset" / "construction.json")
    arenas = _j(W9 / "lab" / "arenas.json")
    records = {r["residual"]: {"experiment_id": r["experiment_id"], "decision": r["decision"],
                               "candidate_by_rule": r["candidate_by_rule"], "destination": r["residual_destination"]}
               for r in (_j(p) for p in sorted(W9.glob("residuals/*/experiment.json")))}
    graph = _j(W9 / "residuals" / "r-graph-d" / "experiment.json")["component_evidence"]
    return {
        "schema": "mao.w9.acceptance_manifest/1.0.0", "contract": "MAO-P2-W9D3@1.0.0",
        "baseline": "e653825035e5190fff950d3f82e276ac207753d5", "branch": "p2/w9-evallab",
        "verification": {"measured_at": measured_at, "L0": l0, "L2": l2,
                         "L1": "tests/evallab unit tests with mutation controls (tampered source, changed digest, "
                               "unfrozen set, weakened/red gate, decision recomputation) - part of the L2 run"},
        "gates": {
            "T_L90": {"commit": "de0b989", "evidence": "tests/evallab/test_core.py, test_identity.py"},
            "T_L9I": {"commit": "470c558", "evidence": "reports/w9/lab/import_manifest.json; tests/evallab/test_importers.py"},
            "T_L9A": {"commits": ["f3a93a2", "ce9ec8d"],
                      "l9a_arenas_present": f"{len(arenas['arenas'])} arenas (15 required + sufficiency); unassigned "
                                            f"{arenas['unassigned']}; invalid {len(arenas['invalid'])}",
                      "l9a_phase1_gate_not_weakened": "reports/w9/lab/regression/*.experiment.json (all RETAIN, suites "
                                                      "byte-identical to baseline); tests/evallab/test_arenas.py",
                      "l9a_surface_renders_every_required_view": "tests/evallab/test_surface.py (headless AppTest)"},
            "T_L9E": {"freeze_commit": "3c911ac", "evalset_sha256": cons["evalset_sha256"],
                      "accepted": cons["accepted"], "by_category_split": cons["by_category_split"],
                      "shortfalls": cons["shortfalls"], "construction": "reports/w9/evalset/CONSTRUCTION.md",
                      "w9_evalset_digest_committed_before_any_arm_scored":
                          "tests/evallab/test_w9_residuals.py::test_git_order_freeze_then_rules_then_measurement"},
            "T_L9R": {"rules_commit": "6eff252", "records_commit": "3fbdfe8", "residuals": records,
                      "rules_applied_as_declared": "tests/evallab/test_w9_residuals.py, test_w9_rules.py",
                      "uncertainty": "paired-bootstrap CIs on every held-out delta; Wilson on rates"},
            "T_L9D": {"decisions": "reports/w9/DECISIONS.md", "promotion_proposals": "none (no PROMOTE in W9; the "
                      "single candidate R_CHUNK/W4-A2-1 is HOLD pending the Join cost window)",
                      "package_unchanged": "tests/evallab/test_w9_package_unchanged.py",
                      "pessimism_register": "reports/w9/lab/pessimism_register.json",
                      "independent_review": "PENDING (recorded in reports/w9/independent_review.md)"},
        },
        "graph_component_evidence": graph,
        "budgets": {
            "L9E_successor_infra_retries": "1/2 (M3 classifier stop; owner ruling ESC-W9-1)",
            "L9E_replacement_round": "C-GPT once (owner decision)",
            "R_GRAPH": "1 rebuild / 0 repairs",
            "ordinary_repairs": ["L9I importer test fix (earlier session, counted conservatively)",
                                 "ed07c20 sharding double-count fix (before any verdict)",
                                 "f31d20e ESC-W9-2 decision-rationale cost note (owner-authorized)",
                                 "b78effe ESC-W9-3 W7-S1 import guard narrowed to exempt offline graph_w9 "
                                 "(owner-authorized)"],
            "blind_retries": 0, "material_replans": 0,
            "non_retry_interruptions": ["2 h background-wall stops of checkpointed scoring (resumed, missing pairs only)",
                                        "OAuth/session-authentication interruption 2026-10-04 (session infrastructure)"],
        },
        "escalations": {"ESC-W9-1": "resolved by owner ruling 2026-10-01 (successor annotation budget)",
                        "ESC-W9-2": "resolved: repair 3 authorized", "ESC-W9-3": "resolved: repair 4 authorized"},
        "join_owned": [
            "R_CHUNK/W4-A2-1 BM25 biomedical-stop k1=2.0 b=0.75: measure the sparse-leg serving cost in the serial "
            "window; only then build the mao-retrieval@1.1.0 candidate manifest and a PROMOTE-PROPOSED record "
            "(control-plane authorization; rollback mao-retrieval@1.0.0)",
            "RAGAS retirement proposal (remove sink registration, model, call sites together)",
            "Streamlit navigation wiring for app/evallab (app/streamlit_app.py)",
            "W8 feed into the Static Model/Router arena", "W10 RE-1 reader loads reports/w9/runs/*.jsonl unchanged",
        ],
        "residuals_with_destinations": {k: v["destination"] for k, v in records.items()},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--l0", required=True)
    p.add_argument("--l2", required=True)
    p.add_argument("--measured-at", required=True)
    a = p.parse_args(argv)
    write_canonical(W9 / "acceptance_manifest.json", build(a.l0, a.l2, a.measured_at))
    print("wrote", W9 / "acceptance_manifest.json")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
