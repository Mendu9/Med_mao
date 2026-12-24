"""W9 / L9D: the pessimism-delta register (P2-1 D3 absorption) in the Privacy / Safety arenas.

Rule (W9 resolution ``pessimism_delta_register``): each item is registered with its current evidence; an item
that needs new measurement on REAL records - which this phase does not hold - is re-deferred with a
destination; no threshold is tuned one example at a time. Item wording and grouping come from the P2-1
carry-forward reconciliation (control-plane document, local-only: cited, never imported); the evidence is
pinned to repository files (path + sha256), so a later change to the code an item describes is visible.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from mao.evallab.canonical import pin_source, write_canonical  # noqa: E402

OUT = _REPO_ROOT / "reports" / "w9" / "lab" / "pessimism_register.json"
SOURCE = "docs/ai-control/reports/P2_1_CARRY_FORWARD_RECONCILIATION.md §3 MEASURE_IN_P2, §4 (local-only; cited)"
REAL = "re-measure on real (non-synthesised) clinical documents"
DEST_REAL = ("P2-14 successor: a real-record evaluation set under an approved data-handling route "
             "(control plane); this phase holds no real records")

ITEMS: tuple[dict[str, Any], ...] = (
    {"id": "AR19-2 / ADV19-4", "what": "the section O pessimism distribution", "arena": "privacy",
     "evidence": ["mao/trust/handoff/accounting.py", "tests/trust/test_handoff_coverage_is_measured.py"]},
    {"id": "ADV20-2", "what": "exact-match boundary not satisfiable by a caller (26/200 refused; mean coverage "
     "0.756 -> 0.583 for an informed reviewer)", "arena": "privacy",
     "evidence": ["mao/trust/handoff/effective.py", "tests/trust/test_the_account_measures_the_shipped_projection.py"]},
    {"id": "ADV20-3", "what": "a clinical line containing ';' produces a spurious INCOMPLETE (safe direction, false "
     "statement in the payload)", "arena": "privacy", "evidence": ["mao/trust/handoff/effective.py"]},
    {"id": "AR20-1", "what": "a paraphrasing caller is refused (150/250, 240/250)", "arena": "privacy",
     "evidence": ["tests/api/test_a_refused_handoff_reaches_the_caller.py"]},
    {"id": "MINIMUM_COVERAGE", "what": "threshold unchanged at 0.5 through five gates, deliberately", "arena": "privacy",
     "evidence": ["mao/trust/handoff/compiler.py", "tests/trust/test_handoff_coverage_is_measured.py"]},
    {"id": "ADV18-2", "what": "camouflage: a high benign-INCOMPLETE base rate", "arena": "privacy",
     "evidence": ["mao/trust/handoff/accounting.py"]},
    {"id": "AR20-5", "what": "empty / letterhead-only document reports 'Complete: all 0 segments'", "arena": "privacy",
     "evidence": ["mao/trust/handoff/accounting.py", "tests/trust/test_clinical_loss_is_accounted.py"]},
    {"id": "D-8 / AR19-1 / ADV19-3", "what": "_carries_meaning is isalnum(): alnum-free runs are STRUCTURAL "
     "(13/13 adversarial, 0/13 realistic)", "arena": "privacy",
     "evidence": ["mao/trust/handoff/accounting.py", "tests/trust/test_presentation_syntax_is_not_an_exclusion.py"],
     "dispute": "DISPUTE PRESERVED, UNRESOLVED (P2-1): W9 adds no evidence either way"},
    {"id": "ADV19-2", "what": "the contract oracle's 12-item PREFIX enumeration (shipped code clean; a future-"
     "regression detection gap)", "arena": "safety", "evidence": ["tests/trust/test_holdout_deidentification.py"]},
    {"id": "AR17-7a", "what": "TestEveryRefusalIsAnswerable's name vocabulary is implementer-chosen (generated, "
     "not hold-out)", "arena": "privacy", "evidence": ["tests/trust/test_holdout_deidentification.py",
                                                       "tests/trust/holdout.py"]},
    {"id": "refusal rate on real records", "what": "the refusal RATE on genuinely real records", "arena": "privacy",
     "evidence": ["reports/w9/lab/regression/phase1-privacy-corpus.experiment.json"]},
)


def _entry(item: dict[str, Any]) -> dict[str, Any]:
    pins = [pin_source(p).as_dict() for p in item["evidence"]]
    return {**{k: v for k, v in item.items() if k != "evidence"}, "evidence": pins,
            "needs": REAL, "status": "RE-DEFERRED", "destination": DEST_REAL,
            "current_evidence": "Phase-1 synthetic corpora only; the Phase-1 gate is green and unchanged "
                                "(reports/w9/lab/regression/*.experiment.json); no real-record number exists"}


def build() -> dict[str, Any]:
    items = [_entry(i) for i in ITEMS]
    items.append({"id": "D-3", "what": "the idempotence-contract wording: which input find_ambiguities evaluates",
                  "arena": "privacy", "evidence": [pin_source("mao/core/deident/ambiguity.py").as_dict()],
                  "needs": "a wording decision (not a measurement)", "status": "RE-DEFERRED",
                  "destination": "control plane / P2-3 contract owner: a contract-wording change is outside W9's "
                                 "scope (no shared contract changes in a wave)",
                  "current_evidence": "behaviour unchanged; wording only"})
    items.append({"id": "RAGAS keep-or-retire", "what": "mao/eval/ragas_evaluator.py stays off the request path; "
                  "keep or retire is an Evaluation Lab decision", "arena": "safety",
                  "evidence": [pin_source("mao/eval/ragas_evaluator.py").as_dict()],
                  "needs": "a Lab decision", "status": "DECIDED: RETIRE PROPOSED",
                  "destination": "removal is a code change applied at the Group-D Join with control-plane "
                                 "authorization; until then it stays off the request path",
                  "current_evidence": "the Evaluation Lab measures with mao.eval.benchmark_metrics / comparison and "
                                      "the W7-S1 hop metrics; no Lab metric, benchmark or EXP-1 record uses RAGAS. "
                                      "Non-Lab references remain (mao/trust/egress/sinks.py sink registration, "
                                      "mao/db/models.py, mao/core/web_search.py, comments in mao/api/main.py): a "
                                      "retirement must remove those registrations in the same change"})
    doc = {"schema": "mao.evallab.pessimism_register/1.0.0", "source": SOURCE,
           "rule": "registered with current evidence; real-record measurements re-deferred with destination; no "
                   "threshold tuned one example at a time", "items": items}
    write_canonical(OUT, doc)
    return {"items": len(items), "re_deferred": sum(i["status"] == "RE-DEFERRED" for i in items)}


if __name__ == "__main__":  # pragma: no cover
    print(build())
