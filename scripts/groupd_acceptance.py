"""Group-D Join: the acceptance manifest and residual register, derived from the committed Join records.

Criterion statuses are computed from a record or a live read-only check, except where marked as stated facts
(gd_request_path_clean cites its test; the L4/review inputs are passed in).
L4 and the independent review are passed in (``--l4`` compare JSON, ``--review`` file) once they exist.

``python -m scripts.groupd_acceptance run [--l4 PATH] [--review PATH --review-blocking N]``
    -> reports/groupd/GROUPD_JOIN_ACCEPTANCE_MANIFEST.json, reports/groupd/RESIDUAL_REGISTER.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")

G = _REPO_ROOT / "reports" / "groupd"


def _j(name: str) -> dict[str, Any]:
    return json.loads((G / name).read_text(encoding="utf-8"))


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def drift() -> dict[str, Any]:
    """gd_contracts_no_drift, live: frozen interfaces vs the baseline, package pins, alias, PROMOTED_POLICY."""
    from scripts.groupd_join import BASELINE, FROZEN, IDM1_PATH, _blob, _matches
    from scripts.w8_downstream import COMBINED_CHECKSUM, PACKAGE_DIGEST, package_state

    files = [p for p in _git("ls-files").splitlines() if any(_matches(p, pat) for pats in FROZEN.values() for pat in pats)]
    changed = sorted(p for p in files if _blob(BASELINE, p) != _blob("HEAD", p))
    state = package_state()
    return {"frozen_files": len(files), "changed": changed, "only_idm1": changed == [IDM1_PATH],
            "package_digest_ok": state["package_digest"] == PACKAGE_DIGEST,
            "combined_checksum_ok": state["combined_manifest_checksum"] == COMBINED_CHECKSUM,
            "alias_target": state["alias_target"], "alias_ok": state["alias_target"] == state["collection"],
            "promoted_policy_is_none": state["promoted_policy_is_none"]}


SUCCESSOR = {"id": "MAO-P2-GD-S1", "version": "1.0.0",
             "sha256": "4b1ede3bb468933543af413d01515cb7bc48f36e0fe2dd0bd3fc4ab6fb95db77",
             "path": "docs/ai-control/plans/GROUP_D_JOIN_S1_CONTRACT.yaml (local-only control document)",
             "predecessor": "MAO-P2-GD@1.0.0 sha256 17ef8079dcd3c975301130654e724417cdbe3eee376324eb69a61c5f6cf9a7a5"}


def _lab_w8_experiments() -> int:
    from mao.evallab.store import load_store

    return sum(1 for e in load_store().experiments if e.startswith("exp:static_router/w8-"))


def run(l4: Path | None, review: Path | None, review_blocking: int | None) -> int:
    head = _git("rev-parse", "HEAD")
    d = drift()
    compat = _j("re1_compat_validation.json")
    links = _j("lab_run_links.json")
    ident = _j("identity_table.json")
    trace = _j("end_to_end_trace.json")
    recompute = _j("w8_recompute.json")
    repro = _j("w8_reproduction.json")
    latency = _j("w8_latency.json")
    exc = _j("E_GD_2_exception.json")
    mypy = _j("mypy_record.json")
    l4_body = json.loads(l4.read_text(encoding="utf-8-sig")) if l4 else None
    w8_runs = [r for r in compat["runs"] if r["path"].startswith("reports/w8/")]
    fresh = {role: latency[role]["SLM_HOSTED_QWEN"]["agreement_with_w8_recorded_output"] for role in ("EVIDENCE", "ROUTE")}
    a_checks = {
        "w8_experiments_in_lab": _lab_w8_experiments() == 5,
        "deterministic_36_exact_with_identities": repro["all_identical"] and len(repro["results"]) == 36
        and all(r.get("identity_identical") for r in repro["results"]),
        "model_35_recompute_exact_identity_fingerprint": recompute["all_exact"]
        and len(recompute["model_arms_raw_recompute"]) == 35,
        "fresh_2_exact_244_of_244": fresh == {"EVIDENCE": 1.0, "ROUTE": 1.0},
        "escalations_downstream_selection_exact": all(e["exact"] for e in recompute["escalations_recomposed"])
        and recompute["downstream_rescored"]["exact"] and recompute["selection_reapplied"]["exact"],
        "remaining_33_marked_pending_not_pass": recompute["coverage_counts"] == {"VERIFIED": 2,
                                                                               "FRESH_REEXECUTION_PENDING": 33},
    }
    criteria = {
        "gd_w8_registered_reproducible (MAO-P2-GD@1.0.0)": {
            "status": "SUPERSEDED by MAO-P2-GD-S1@1.0.0 - NOT claimed satisfied"},
        "gd_s1_w8_reproducible_at_join": {"status": "MET" if all(a_checks.values()) else "NOT_MET", "checks": a_checks},
        "gd_w8_inspectable": {
            "status": "MET_UNDER_E-GD-1" if len(w8_runs) == 84 else "NOT_MET",
            "evidence": {"w8_runs_read": len(w8_runs),
                         "latency_not_measured": sum(r["latency_status"] == "NOT_MEASURED" for r in w8_runs)},
            "note": "W8 recorded no latency outside the S1 window: total latency is shown NOT_MEASURED (never 0)"},
        "gd_evallab_links_runs": {
            "status": "MET_WITH_GD-R2_RECORDS" if links["ok"] else "NOT_MET",
            "evidence": {k: links[k] for k in ("experiments", "run_refs_resolved", "unresolved",
                                               "runs_naming_an_experiment_resolved",
                                               "runs_resolved_through_gd_r2_records", "gd_r2_problems",
                                               "dangling_runs")}},
        "gd_identities_agree": {"status": "MET" if ident["ok"] else "NOT_MET",
                                "evidence": {k: ident[k] for k in ("identities", "conflicts", "floating",
                                                                   "package_is_promoted_digest",
                                                                   "same_version_label_different_content")}},
        "gd_contracts_no_drift": {"status": "MET" if (d["only_idm1"] and d["package_digest_ok"] and d["combined_checksum_ok"]
                                                       and d["alias_ok"] and d["promoted_policy_is_none"]) else "NOT_MET",
                                  "evidence": d},
        "gd_end_to_end_trace": {"status": "MET" if trace["ok"] and trace["clean"] else "NOT_MET",
                                "evidence": {"head": trace["head"], "clean_checkout": trace["clean"],
                                             "experiments": [t["experiment"] for t in trace["traces"]]}},
        "gd_request_path_clean": {"status": "MET (stated: tests/integration/test_groupd_wiring.py, in L4)"},
        "gd_L2": {"status": "MET" if l4_body and not l4_body["candidate_failures"] else "PENDING"},
        "gd_L4": {"status": ("MET" if l4_body and not l4_body["baseline_passed_now_not_passed"]
                             and not l4_body["candidate_failures"] and l4_body["removed_ids"] == DECLARED_REMOVALS
                             else "NOT_MET" if l4_body else "PENDING"),
                  "evidence": l4_body and {k: l4_body[k] for k in ("candidate_counts", "removed_ids",
                                                                   "baseline_passed_now_not_passed",
                                                                   "candidate_failures")},
                  "declared_removal": DECLARED_REMOVALS},
        "gd_review": {"status": ("MET" if review_blocking == 0 else "NOT_MET" if review_blocking else "PENDING"),
                      "evidence": review.as_posix() if review else None},
        "L0_mypy_zero_new": {"status": "MET" if mypy["ok"] else "NOT_MET",
                             "evidence": {k: mypy[k] for k in ("head", "summary_line", "new", "gone")},
                             "note": "owner ruling GD-R3: three narrow import-untyped ignores in W8 arms.py"},
    }
    blocking = sorted(k for k, v in criteria.items() if str(v["status"]).startswith("NOT_MET"))
    pending = sorted(k for k, v in criteria.items() if v["status"] == "PENDING")
    manifest = {
        "schema": "mao.groupd.acceptance_manifest/1.1.0", "contract": SUCCESSOR, "join_head": head,
        "baseline": "e653825035e5190fff950d3f82e276ac207753d5",
        "waves": {"W10": "49972ec175228cefa4dd46e476936d1771a5c83f", "W9": "6fcca8d9ffc55dcc524981a086939967b76f416b",
                  "W8": "1fcae8881992da2542077a86323d64fd5ea5f1e3"},
        "rulings": {"E-GD-1": "applied: RE-1 compatibility 1.0.0 (RE1_COMPAT_1.0.0.md)",
                    "E-GD-2": "partial reproduction recorded (E_GD_2_exception.json)",
                    "GD-R1": "successor contract MAO-P2-GD-S1@1.0.0; protocol 1.1.0 not ratified (text gaps), 1.2.1 PROPOSED",
                    "GD-R2": "Join provenance-repair link records (w9_link_successors.json)",
                    "GD-R3": "three import-untyped ignores; mypy back to the baseline"},
        "decisions": {
            "W8": "ROUTE retained; REWRITE retained (JC-1); EVIDENCE static choice SLM_HOSTED_QWEN (JC-2, not bound); "
                  "EXTRACT/VERIFY RULE not promoted; no production binding change",
            "W9": "BM25 biomedical-stop inside the fused hybrid REJECT (63 candidate top-10 unjudged: 42 W9 + 21 "
                  "W7-S1, which constrains interpretation); no mao-retrieval@1.1.0; PROMOTED_POLICY None; "
                  "GraphRAG/linking/reranking/passages/sufficiency off the request path; RAGAS retirement deferred",
            "W10": "RE-1 request runs, operator-only runs API and pages wired; overhead measured"},
        "criteria": criteria, "blocking": blocking, "pending": pending,
        "phase2_final_gate_prerequisites": [
            {"id": "P2-PREREQ-W8-REPRO", "obligation": "p2_prereq_w8_fresh_reexecution (MAO-P2-GD-S1)",
             "status": "OUTSTANDING", "pending_cells": exc["not_yet_verified_count"],
             "protocol": "W8_REPRODUCTION_PROTOCOL.md 1.2.1 PROPOSED - needs independent review + owner ratification "
                         "before any inference", "estimate": exc["estimated_cost_from_the_original_runs"]}],
        "verdict": ("NOT PASSED" if blocking or pending else "PASS WITH DEFERRED NON-BLOCKERS AND A MANDATORY "
                    "PHASE-2 PREREQUISITE"),
        "rollback": {"production_bindings": "unchanged (registry _DEFAULT_BINDINGS identical to e653825)",
                     "retrieval": "mao-retrieval@1.0.0 unchanged; alias unchanged; no 1.1.0 candidate",
                     "join": "phase/2-integration still at e653825; discard p2/groupd-join to roll back entirely"},
        "phase2_final_gate_handoff": "reports/groupd/GROUPD_JOIN_REPORT.md section 'Phase-2 final-gate handoff'",
    }
    (G / "GROUPD_JOIN_ACCEPTANCE_MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + NEWLINE,
                                                           encoding="utf-8", newline=NEWLINE)
    residuals = {"schema": "mao.groupd.residual_register/1.1.0", "join_head": head, "residuals": RESIDUALS}
    (G / "RESIDUAL_REGISTER.json").write_text(json.dumps(residuals, indent=1, sort_keys=True) + NEWLINE,
                                              encoding="utf-8", newline=NEWLINE)
    print(json.dumps({"verdict": manifest["verdict"], "blocking": blocking, "pending": pending}, indent=1))
    return 0


NEWLINE = "\n"
DECLARED_REMOVALS = ["tests.deploy.test_deployment_manifests::test_a_build_time_extra_is_named_by_exactly_one_module"
                     "[pyarrow-mao.corpus.source]"]

RESIDUALS = [
    {"id": "GD-R1", "class": "PHASE-2 FINAL-GATE PREREQUISITE (mandatory; MAO-P2-GD-S1)", "source": "E-GD-2 / GD-R1",
     "what": "33 W8 model cells FRESH_REEXECUTION_PENDING; protocol 1.2.1 PROPOSED (1.1.0 not ratified: text gaps)",
     "destination": "independent review + owner ratification of the protocol, then the run, a complete coverage "
                    "report and an independent assessment before Phase-2 final acceptance"},
    {"id": "GD-R2", "class": "RESOLVED (owner ruling GD-R2)", "source": "J4 gd_evallab_links_runs",
     "what": "4 W9 runs resolved by Join provenance-repair records from pinned W9 evidence; W9 files unchanged; the "
             "control/diagnostic record exp:retrieval/w9.control-lists@1 holds no metric, comparison or decision"},
    {"id": "GD-R3", "class": "RESOLVED (owner ruling GD-R3)", "source": "L0 mypy zero-new",
     "what": "three import-untyped ignores in W8 arms.py; mypy 60 = baseline, 0 new"},
    {"id": "GD-R4", "class": "ACCEPTED LIMITATION (residual ruling)", "source": "identity table",
     "what": "W8 reuses version 1.0.0 for fitted (M8A) and unfitted (downstream) EXTRACT RULE/CLF arms; the full "
             "identities (#digest) differ and collide with nothing; frozen identifiers not rewritten"},
    {"id": "GD-R5", "class": "DEFERRED -> P2-14 governed change", "source": "W9", "what": "RAGAS retirement"},
    {"id": "GD-R6", "class": "DEFERRED -> blind judging round if re-opened", "source": "BM25 fused",
     "what": "63 candidate top-10 documents unjudged (42 W9 held-out + 21 W7-S1; counted not relevant) - constrains "
             "interpretation of the REJECT; earlier Join text said 62 (corrected)"},
    {"id": "GD-R7", "class": "DEFERRED -> control-plane owner assignment", "source": "E-W10-1 / E-W10-2",
     "what": "dense.py replay guard and mirror_to_qdrant.py write guard (unowned paths)"},
    {"id": "GD-R8", "class": "DEFERRED -> P2-15 successor", "source": "W10-R1",
     "what": "alias re-check failure at TTL raises; graphrag_agent degrades to fallback"},
    {"id": "GD-R9", "class": "DEFERRED -> P2-15 successor", "source": "W10-R2",
     "what": "explorer listing O(n) (38.6 s at 5,000 runs); request-run sink on by default without retention"},
    {"id": "GD-R10", "class": "DEFERRED -> owner assignment", "source": "L3 N1",
     "what": "graphrag_agent thread pool does not copy the run recorder for multi-sub-query retrieval"},
    {"id": "GD-R11", "class": "NON_BLOCKING", "source": "L3 N3",
     "what": "JC-2 hosted p50 4.2-5.2 s includes 429 backoff: not a model-latency figure"},
    {"id": "GD-R12", "class": "NON_BLOCKING", "source": "L3 N8",
     "what": "w10_overhead.json calls the 1-qps amortisation an upper bound (it is not); emission benchmark smaller "
             "than real requests"},
    {"id": "GD-R13", "class": "NON_BLOCKING", "source": "L3 N7",
     "what": "refused/errored requests emit no run; trace_to_run records SUCCEEDED for every emitted request run"},
    {"id": "GD-R14", "class": "ACCEPTED AS QUALIFIED EVIDENCE (residual ruling)", "source": "L3 re-check",
     "what": "the two W8 latency runs record dirty=true at 1651fa9; code identity is established (the measuring "
             "script and all mao/benchmarks + mao/providers code are identical to the declaration fd5dd05); they are "
             "qualified JC-2 evidence, not clean-tree model-latency benchmarks"},
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("run",))
    parser.add_argument("--l4", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--review-blocking", type=int)
    args = parser.parse_args(argv)
    return run(args.l4, args.review, args.review_blocking)


if __name__ == "__main__":
    raise SystemExit(main())
