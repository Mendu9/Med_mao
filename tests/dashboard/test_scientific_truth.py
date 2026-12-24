"""The dashboard states the accepted Phase-2 outcome and nothing stronger."""
from app.dashboard.model import DashboardModel
from app.dashboard.spec import METRICS
from tests.dashboard.conftest import show_json


def _composition(bundle):
    return {c["label"]: c["value"] for c in bundle["composition"]}


def test_the_promoted_composition_is_the_accepted_one(bundle):
    c = _composition(bundle)
    assert (c["package"], c["version"]) == ("mao-retrieval", "1.0.0")
    assert c["status"].startswith("promoted")
    assert c["chunking"] == "whole-document@1.0.0"
    assert c["dense model"] == "NeuML/pubmedbert-base-embeddings" and len(c["dense model revision"]) == 40
    assert (c["fusion method"], c["fusion depth"]) == ("native_dbsf", 100)
    assert c["sparse leg"].startswith("qdrant-native-sparse")
    assert c["query expansion"], "ontology query expansion is retained"
    assert c["reranker"] is None and c["graph augmentation"] is None


def test_phase2_status_lines_are_present(bundle):
    lines = " ".join(s["literal"] for s in bundle["statements"])
    for needle in ("ACCEPTED UNDER MAO-P2-FA@1.0.0", "P2-PREREQ-W8-REPRO: NOT MET", "ROUTE: HOLD",
                   "EVIDENCE = HOLD (unbound)", "DOES NOT AUTHORIZE CLINICAL DEPLOYMENT"):
        assert needle in lines


def test_nothing_but_the_package_is_shown_as_promoted(bundle):
    classes = {r.get("decision_class") for r in bundle["comparisons"] + bundle["decisions"]}
    assert not any(c and "PROMOT" in c and not c.startswith(("NOT PROMOTED", "HISTORICAL")) for c in classes)
    model = DashboardModel(bundle)
    assert "PROMOTED" not in model.decision_counts()


def test_w8_is_historical_qualified_and_fenced(bundle, build_commit):
    w8_rows = [d for d in bundle["decisions"] if d["id"].startswith("w8:")]
    assert len(w8_rows) == 5
    assert all(d["decision_class"] == "HISTORICAL PROPOSAL (not reproduced; fenced)" for d in w8_rows)
    assert all(d["proposal_only"] is True for d in w8_rows)
    quals = bundle["w8"]["qualifications"]
    fa3 = show_json(build_commit, "reports/groupd/phase2/FA3_QUALIFICATIONS.json")
    assert [(q["id"], q["kind"], q["subject"]) for q in quals] == [
        (e["id"], e["kind"], e["subject"]) for e in fa3["entries"]], "every FA-3 qualification, unchanged"
    route = next(q for q in quals if q["subject"] == "ROUTE decision")
    assert route["qualification"].startswith("HOLD")
    fenced = {x.get("model") or x.get("composition") for x in bundle["w8"]["fence"]["fenced"]}
    assert {"openai/gpt-oss-120b", "qwen/qwen3.8-27b"} <= fenced
    recovery = bundle["w8"]["recovery"]
    assert recovery["integration_state"] == "executor-owned"
    assert "separate from the historical W8 study" in recovery["statement"]
    assert not any(k in recovery for k in ("contract", "evidence_status", "result", "metrics"))
    assert not any("historical_primary" in q or "agreement" in q for q in quals), "no unlabelled FA-3 numbers"


def test_w9_decision_classes_agree_with_the_independent_summary(bundle, build_commit):
    summary = show_json(build_commit, "reports/w9/residuals/summary.json")
    by_exp = {v["experiment_id"]: v["decision"] for v in summary.values()}
    expected = {"REJECT": "REJECTED", "HOLD": "HELD", "NOT_MEASURABLE": "NOT MEASURABLE",
                "RETAIN_INCUMBENT": "INCUMBENT RETAINED"}
    w9 = [d for d in bundle["decisions"] if d["id"].startswith("w9:")]
    assert len(w9) == len(by_exp)
    for d in w9:
        assert d["decision_class"] == expected[by_exp[d["experiment_id"]]], d["id"]


def test_held_and_rejected_alternatives_keep_their_outcome(bundle):
    d = {x["id"]: x["decision_class"] for x in bundle["decisions"]}
    assert d["w9:r-chunk-bm25"] == "HELD"            # the original W9 sparse-leg outcome, kept as recorded
    assert d["groupd:bm25-fused"] == "REJECTED"      # the Join's fused decision is the final BM25 outcome
    assert d["w7s1:C NER + entity linking"] == "HELD"
    assert d["w9:r-armc"] == d["w9:r-graph-d"] == d["w9:r-graph-e"] == d["w9:r-rerank"] == "REJECTED"
    assert d["w7s1:passage-aware reranker"] == "NOT PROMOTED"
    assert d["w9:r-chunk-domain-scoping"] == "NOT MEASURABLE"


def test_superseded_outcomes_carry_their_later_decision(bundle):
    d = {x["id"]: x for x in bundle["decisions"]}
    expected = {"w9:r-chunk-bm25": "groupd:bm25-fused", "w7s1:C NER + entity linking": "w9:r-armc",
                "w7s1:D bounded 1-hop graph": "w9:r-graph-d", "w7s1:E bounded 2-hop graph": "w9:r-graph-e",
                "w7s1:passage-aware reranker": "w9:r-rerank", "w7s1:G7-2 sufficiency policy": "w9:r-suff"}
    for old, new in expected.items():
        assert d[old]["final_class"] == d[new]["decision_class"] == "REJECTED", old
        assert d[new]["label"] in d[old]["superseded_by"]
    for c in bundle["comparisons"]:
        if c["family"] in ("w9-sparse", "w7s1-rerank") or (c["family"] == "w7s1-graph" and c["candidate"][:1] in "CDE"):
            assert c["final_class"] == "REJECTED", c["id"]


def test_the_overview_counts_only_current_outcomes(bundle):
    model = DashboardModel(bundle)
    current = {d["id"] for d in model.current_decisions()}
    assert "groupd:bm25-fused" in current and "w9:r-chunk-bm25" not in current
    assert not current & {"w7s1:A frozen control", "w9:r-chunk-hard-negatives"}
    assert not any(i.startswith("w8:") for i in current)
    assert "HELD" not in model.decision_counts(), "every held alternative was later re-decided"


def test_w8_rows_show_the_current_disposition_beside_the_historical_proposal(bundle):
    disp = {d["id"]: d["disposition"]["text"] for d in bundle["decisions"] if "disposition" in d}
    assert disp["w8:route"].startswith("HOLD") and disp["w8:evidence"].startswith("HOLD, unbound")
    assert "not bound" in disp["w8:extract"] and "not bound" in disp["w8:verify"]
    assert "MARGINAL" in disp["w8:rewrite"]
    rows = DashboardModel(bundle).decisions()
    w8 = next(v for k, v in rows.items() if k.startswith("W8"))
    assert all("current Phase-2 disposition" in r and "historical W8 proposal (not current)" in r for r in w8)


def test_every_charted_metric_has_a_definition(bundle):
    assert {c["metric"] for c in bundle["comparisons"]} <= set(METRICS)


def test_a_supersession_states_what_was_and_was_not_re_tested(bundle):
    medcpt = next(d for d in bundle["decisions"] if d["id"] == "w7s1:passage-aware reranker")
    assert "MedCPT itself was not re-tested" in medcpt["superseded_note"]
    labels = [r["label"] for fv in DashboardModel(bundle).families("Embeddings, rerankers and models")
              for c in fv.charts for r in c.rows if r["candidate"].startswith("MedCPT cross-encoder, passage")]
    assert labels and all("not re-tested" in label for label in labels)
