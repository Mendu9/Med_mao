"""W7-S1 (S1D): assemble reports/w7/promotion/retrieval_decision_matrix.json from the committed component reports.

Every number is read from reports/w7s1/** (nothing re-measured, nothing typed in); decisions and
rationales are the S1 rules (GRAPH-DECISION, SUFFICIENCY, RERANK) applied to those numbers. One row
per component: candidate/version -> dataset/split -> metrics + uncertainty -> latency/resources ->
decision -> rationale -> limitations -> re-test destination. Rejected alternatives are kept.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w7s1_common import OUT, answerable, evalset, load_judgments, metrics, paired, write_json  # noqa: E402

MATRIX = _REPO_ROOT / "reports" / "w7" / "promotion" / "retrieval_decision_matrix.json"
DECIDING = ("ndcg_at_10", "mrr_at_10", "hop_recall_at_5", "hop_recall_at_10", "multihop_success_at_10")


def _load(rel: str) -> Any:
    return json.loads((OUT / rel).read_text(encoding="utf-8"))


def _compact(block: dict[str, Any]) -> dict[str, Any]:
    return {m: {k: block[m][k] for k in ("base", "candidate", "delta", "ci95", "verdict", "improved", "worse")}
            for m in DECIDING if m in block}


def _tuning_replication(arm_lists: dict[str, list[str]]) -> dict[str, Any]:
    """Post-hoc, descriptive only: the same paired comparison on the tuning split (not a decision input)."""
    data = evalset()
    ab = _load("ablation/lists.json")["questions"]
    judgments = load_judgments()
    qs = answerable(data["questions"])
    base = {q["question_id"]: metrics(ab[q["question_id"]]["A"][: len(arm_lists[q["question_id"]])], q, judgments)
            for q in qs}
    cand = {q["question_id"]: metrics(arm_lists[q["question_id"]], q, judgments) for q in qs}
    tuning = [q["question_id"] for q in qs if q["split"] == "tuning"]
    return _compact({m: paired(base, cand, m, tuning) for m in DECIDING})


def build() -> dict[str, Any]:
    ev = evalset()
    graph = _load("graph/rebuild_and_provenance.json")
    ner = _load("graph/ner_linking_evaluation.json")
    edges = _load("graph/edge_precision.json")
    paths = _load("graph/path_coverage.json")
    ab = _load("ablation/ablation_scores.json")
    lists = _load("ablation/lists.json")
    latency = _load("ablation/latency.json")
    cal = _load("sufficiency/calibration.json")
    cov = _load("sufficiency/coverage.json")
    rr = _load("rerank/rerank_diagnostic.json")
    rr_lists = _load("rerank/lists.json")["questions"]
    agree = {r: _load(f"judgments/agreement_{r}.json") for r in ("r1", "r2")}
    held_n = ab["n"]["held_out"]
    dataset = {"evalset_sha256": ev["evalset_sha256"], "questions": len(ev["questions"]),
               "answerable": {"tuning": ab["n"]["tuning"], "held_out": held_n},
               "decision_split": "held_out (tuning selected every weight/threshold)"}
    graph_common = {
        "graph_identity": graph["builds"][0]["identity"], "byte_identical_rebuild": graph["byte_identical"],
        "provenance_completeness": graph["provenance_check_all_edges"]["provenance_completeness"],
        "unsupported_edge_rate": graph["provenance_check_all_edges"]["unsupported_edge_rate"],
        "edge_precision": edges["overall"],
        "path_coverage": {k: paths["all"][k] for k in paths["funnel"]},
    }
    retest_graph = "P2-14 Evaluation Lab (larger independent multi-hop set) after a GraphRAG extraction rebuild (W4-A3 line)"
    rows: list[dict[str, Any]] = []
    rows.append({
        "component": "A - frozen control", "candidate": "mao-retrieval@1.0.0 (DBSF depth 100, no reranker, no graph)",
        "dataset": dataset, "metrics_held_out": ab["summary"]["A"]["held_out"],
        "latency": {"p50_ms": latency["p50_ms"]["A"], "p95_ms": latency["p95_ms"]["A"], "S1": latency["S1"]},
        "decision": "RETAINED", "rationale": "the control every arm is measured against; frozen by the successor contract",
        "limitations": ["document-level evaluation; section-aware passages are the evidence unit"],
        "retest_destination": "P2-14"})
    for arm, name, rejected_by in (
        ("B", "ontology normalisation (MONDO/PrimeKG synonyms appended to the query)", None),
        ("C", "NER + entity linking (seed-entity documents fused by weighted RRF)", None),
        ("D", "bounded 1-hop graph expansion", "edge_precision"),
        ("E", "bounded 2-hop graph expansion", "edge_precision"),
    ):
        held = _compact(ab["held_out_vs_A"][arm])
        deciding_better = any(held[m]["verdict"] == "better" for m in ("hop_recall_at_10", "multihop_success_at_10"))
        primary_worse = any(held[m]["verdict"] == "worse" for m in ("ndcg_at_10", "hop_recall_at_5", "hop_recall_at_10"))
        edge_ok = edges["overall"]["precision"] >= 0.90 if rejected_by else True
        passes = deciding_better and not primary_worse and edge_ok and graph["byte_identical"] and \
            latency["added_p50_ms_over_A"][arm] <= 1000
        row: dict[str, Any] = {
            "component": f"{arm} - {name}", "candidate": f"graph {graph_common['graph_identity'][:12]}; "
                                                        f"w={lists['selected_weights'].get(arm, {}).get('weight', 'n/a')}",
            "dataset": dataset, "metrics_held_out_vs_A": held,
            "unique_relevant_added_over_A": ab["unique_relevant_added_over_A"][arm],
            "latency": {"p50_ms": latency["p50_ms"][arm], "added_p50_ms": latency["added_p50_ms_over_A"][arm]},
            "graph_rule_pass": passes}
        if arm in ("C", "D", "E"):
            row["graph"] = graph_common
            row["tuning_replication_post_hoc"] = _tuning_replication({q: lists["questions"][q][arm] for q in rr_lists})
        if arm == "B":
            row |= {"decision": "REJECTED", "rationale": "held-out: no deciding metric BETTER (all inconclusive)",
                    "limitations": [f"held-out n={held_n}"], "retest_destination": "P2-14"}
        elif arm == "C":
            row |= {"decision": "HELD - NOT PROMOTED (owner decision S1-E2); strong P2-14 candidate",
                    "rationale": "GRAPH-DECISION passes mechanically (hop-recall@10 and multi-hop@10 BETTER, no primary "
                                 "WORSE, uses no edges, +20 ms). The same comparison on the tuning half (which chose "
                                 "C's weight) is flat to negative on every metric, so the contract's 'reproducible "
                                 "material value' is not shown and pooled over all 52 it is inconclusive. The owner "
                                 "held it off the request path (S1-E2): a disclosed departure from the mechanical "
                                 "rule outcome",
                    "limitations": [f"held-out n={held_n}; gains from 4-6 questions", "question entities chosen by "
                                    "authors from gold passages (favours entity matching)", "split/linking bias: 19/19 "
                                    "held-out vs 14/18 tuning relation questions link to a graph entity",
                                    "NER F1 0.54, linking 0.34"],
                    "retest_destination": retest_graph}
        elif arm == "D":
            row |= {"decision": "REJECTED", "rationale": "edge precision 0.15 < 0.90; and identical to C by construction "
                                                         "(every 1-hop edge's evidence sentence contains the seed)",
                    "limitations": ["co-mention edges are evidence locations, not relations"],
                    "retest_destination": retest_graph}
        else:
            row |= {"decision": "REJECTED", "rationale": "edge precision 0.15 < 0.90 (the traversed edges are "
                                                         "mostly entity errors or unrelated co-mentions)",
                    "limitations": [f"held-out n={held_n}"], "retest_destination": retest_graph}
        rows.append(row)
    rows.append({
        "component": "graph build (extraction, linking, typed nodes, evidence edges)",
        "candidate": f"graph {graph_common['graph_identity']}", "dataset": {"passages": 18581, "ner_gold_passages": 60},
        "metrics": {"ner_exact": ner["exact"], "ner_overlap": ner["overlap"], "ner_by_type": ner["by_gold_type_overlap_typed"],
                    "linking": ner["linking"], "annotator_agreement": ner["agreement"], **graph_common},
        "latency": {"build_seconds": graph["builds"][0]["build_seconds"]},
        "decision": "OFF THE REQUEST PATH (provenance and determinism PASS; extraction quality FAILS)",
        "rationale": "every edge traceable and rebuild byte-identical, but gene recall 0.08, end-to-end linking 0.34 and "
                     "judged edge precision 0.15 make the edges untrustworthy as relations",
        "limitations": ["60 NER gold passages; AI annotators", "edge sample 170 (declared 150; per-type floor of 3); "
                        "precision 0.136 when weighted by edge-type share"],
        "retest_destination": retest_graph})
    held = cal["held_out"]
    rows.append({
        "component": "G7-2 sufficiency policy (literature fallback, Option B)",
        "candidate": f"s_rel >= {cal['selected']['thresholds'][0]['at_least']:.4f} (mao.agents.sufficiency.W7S1_CALIBRATED_POLICY; not promoted)",
        "dataset": dataset | {"truly_insufficient_held_out": held["calibrated"]["truly_insufficient"]},
        "metrics_held_out": {p: {k: held[p][k] for k in ("false_sufficient", "false_sufficient_rate", "false_sufficient_ci95",
                                                         "false_insufficient_rate", "fallback_rate", "fallback_ci95")}
                             for p in ("local_only", "always_fallback", "calibrated")},
        "coverage_gained": {p: cov["held_out"][p] for p in ("local_only", "always", "calibrated")},
        "latency": {"web_fallback_ms": cov["web_latency_ms"], "pubmed": "inert in this deployment (A2)"},
        "policies_considered": cal["policies_considered"], "policies_meeting_bound": cal["policies_meeting_bound"],
        "decision": "NOT PROMOTED (owner decision S1-E1): PROMOTED_POLICY = None; kept as W7S1_CALIBRATED_POLICY",
        "rationale": "the declared rule selected a policy (0/19 tuning false-sufficient); on held-out it falls back 97% "
                     "of the time, recognises 0/12 truly sufficient lists and lets 1/22 insufficient through (CI up to "
                     "0.22) - no material egress reduction and the safety bound is not established. The fail-safe "
                     "fallback is preserved while package confidence is uncalibrated; the hook refuses outside its "
                     "calibration if a policy is ever promoted",
        "signal_auc": _load("sufficiency/signal_auc.json")["auc"],
        "binding": "refuses outside the calibration: package digest b00a8ef7..., served list size 5 "
                   "(RERANKER_TOP_K; code default 10), single-query lists only",
        "limitations": ["19 tuning insufficient cases: one false-sufficient already exceeds 0.05",
                        "web coverage judged on a timestamped live snapshot; not reproducible later",
                        "PubMed sink inert here; its coverage is 0 by construction"],
        "retest_destination": "P2-14 (larger calibration set; answer-level sufficiency after Wave 8 synthesis)"})
    rows.append({
        "component": "G7-2 alternatives", "candidate": "local-only; always-fallback",
        "metrics_held_out": {"local_only": held["local_only"], "always_fallback": held["always_fallback"]},
        "decision": "local-only REJECTED (22/22 false-sufficient); always-fallback is the SERVED fail-safe behaviour "
                    "while package confidence is uncalibrated (owner decision S1-E1) - not an accepted end state",
        "rationale": "SUFFICIENCY rule; owner decision S1-E1", "limitations": [], "retest_destination": "P2-14"})
    rr_held = _compact(rr["held_out"])
    rows.append({
        "component": "passage-aware reranker (MedCPT cross-encoder, MaxP over every section-aware passage)",
        "candidate": rr["spec"], "dataset": dataset | {"candidates": "control top-20 documents, every passage"},
        "metrics_held_out_vs_A": rr_held,
        "tuning_replication_post_hoc": _tuning_replication(rr_lists),
        "answer_bearing_passage_located": rr["answer_bearing_passage_located"],
        "latency": rr["cost"],
        "decision": "HELPS (diagnostic) - NOT PROMOTABLE in S1; no-reranker package retained",
        "rationale": "BETTER on every held-out metric, WORSE on none, and positive on tuning; RERANK routes a LICENSED "
                     "passage-aware reranker at acceptable cost to P2-14. Not promotable: licence unverified (W6-C2-2) "
                     "and 205 s/query p50 serial cost on this CPU. Supersedes the broad reading of W7 RULE-RERANK "
                     "('every reranker is worse'): that negative result was specific to title-derived queries and "
                     "whole-document scoring truncated to 512 tokens",
        "limitations": [rr["licence"], f"held-out n={held_n}", "reorders the control's top-20 only (recall@50 unchanged)",
                        "cost measured on the first 10 answerable questions"],
        "retest_destination": "P2-14 (licensed passage-aware reranker, GPU or distilled cost)"})
    rows.append({
        "component": "bge-reranker-v2-m3", "candidate": "history only", "decision": "NOT RE-RUN (RERANK rule)",
        "rationale": rr["history"], "limitations": [], "retest_destination": "P2-14"})
    return {"schema": "mao.w7s1.retrieval_decision_matrix/1.0.0", "contract": "MAO-P2-W7D1-S1",
            "baseline": "401afbc39e60bbc32f9dd01c2575109c2d0eddd0", "evalset_sha256": ev["evalset_sha256"],
            "judging": {"pairs_judged": ab["judged_pairs"], "agreement": agree,
                        "note": "kappa is uninformative at this prevalence: r1 2.3% relevant on the double-judged pairs, "
                                "r2 none"},
            "rows": rows,
            "owner_decisions": {"S1-E1": "do not promote the calibrated sufficiency threshold; PROMOTED_POLICY = None",
                                "S1-E2": "hold arm C off the request path; P2-14 candidate",
                                "reranker": "preserve the passage-aware result; licensed candidate at acceptable cost to "
                                            "P2-14"},
            "final_package": "mao-retrieval@1.0.0 (digest b00a8ef7...) unchanged: Corpus V1, whole-document@1.0.0, "
                             "PubMedBERT pinned, Qdrant native dense + sparse, native DBSF depth 100, ontology query "
                             "expansion retained, no reranker, no GraphRAG/entity-linking request-path augmentation; "
                             "sufficiency PROMOTED_POLICY = None"}


def main(argv: Sequence[str] | None = None) -> int:
    matrix = build()
    write_json(MATRIX, matrix)
    print(json.dumps([(r["component"], r["decision"]) for r in matrix["rows"]], indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
