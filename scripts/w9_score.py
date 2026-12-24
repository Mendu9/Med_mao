"""W9 / L9R: score every residual and record each as a native EXP-1 decision (rules applied mechanically).

Relevance is the W7-S1 METRICS rule: gold hop documents + blind-judged documents (W9:
judgments/w9.jsonl; W7-S1: its own judgments + judgments/w7s1.jsonl for pairs it never judged). Held-out
W9 deltas decide (seeded paired bootstrap); the W7-S1 set only confirms (all its answerable questions);
selections were fixed on W9 tuning with gold only (selection.json) before pooling. Each record stores its
``rule_inputs`` so the decision can be recomputed from the record alone (tests/evallab/test_w9_residuals.py).
Latency / cost criteria are never measured here (S1): they are named with the Join window as destination.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import w9_rules as rules  # noqa: E402
from scripts.w9_common import (  # noqa: E402
    CONTRACT_REF,
    OUT,
    answerable,
    hop_docs,
    load_judgments,
    metrics,
    paired,
    w7s1_judgments,
    w7s1_set,
    w9_set,
    write_json,
)
from scripts.w9_judging import arm_rankings  # noqa: E402

RULES_SHA = "6eff252371ef20a67b8e6c720f6e7a1e5561ff74"
RELATION = ("C-DPD", "C-MDC", "C-GPT", "C-BDI", "C-MH")
SPARSE_COST_NOTE = "serving cost of the changed sparse leg (re-derived native sparse vectors and query tokenizer)"
METRICS = ("ndcg_at_10", "mrr_at_10", "recall_at_10", "recall_at_50", "hop_recall_at_5", "hop_recall_at_10",
           "multihop_success_at_5", "multihop_success_at_10")


# --------------------------------------------------------------------------- evidence


class Evidence:
    def __init__(self) -> None:
        self.w9, self.w7 = w9_set(), w7s1_set()
        self.j9 = load_judgments(OUT / "judgments" / "w9.jsonl")
        self.j7 = {**load_judgments(OUT / "judgments" / "w7s1.jsonl"), **w7s1_judgments()}
        self.r9, self.r7 = arm_rankings("w9"), arm_rankings("w7s1")
        self.sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))

    def per_question(self, set_name: str, arm: str, questions: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
        ranks, judg = (self.r9, self.j9) if set_name == "w9" else (self.r7, self.j7)
        return {q["question_id"]: metrics(ranks[q["question_id"]][arm], q, judg) for q in questions}

    def compare(self, arm: str, base: str = "A", *, relation_only: bool = False) -> dict[str, Any]:
        def qs(data: Mapping[str, Any], split: str | None) -> list[Mapping[str, Any]]:
            out = [q for q in answerable(data["questions"]) if split is None or q["split"] == split]
            return [q for q in out if q["category"] in RELATION] if relation_only else out

        held, w7 = qs(self.w9, "held_out"), qs(self.w7, None)
        h_b, h_c = self.per_question("w9", base, held), self.per_question("w9", arm, held)
        w_b, w_c = self.per_question("w7s1", base, w7), self.per_question("w7s1", arm, w7)
        hids, wids = [q["question_id"] for q in held], [q["question_id"] for q in w7]
        return {"held_out": {m: paired(h_b, h_c, m, hids) for m in METRICS},
                "w7s1_confirmation": {m: paired(w_b, w_c, m, wids) for m in METRICS},
                "rows": {"held_out": (h_b, h_c), "w7s1_confirmation": (w_b, w_c)},
                "n": {"held_out": len(hids), "w7s1": len(wids)}}


def _summary_block(cmp: Mapping[str, Any], base: str, cand: str) -> dict[str, Any]:
    """Absolute means with their own bootstrap CIs, and the paired deltas (the decision intervals)."""
    from mao.evallab.metrics import summary

    out: dict[str, Any] = {base: {}, cand: {}, "delta_vs_incumbent": {}}
    for split in ("held_out", "w7s1_confirmation"):
        b_rows, c_rows = cmp["rows"][split]
        out[base][split] = {m: summary(m, [r[m] for r in b_rows.values()]) for m in METRICS}
        out[cand][split] = {m: summary(m, [r[m] for r in c_rows.values()]) for m in METRICS}
        out["delta_vs_incumbent"][split] = {m: {k: c[k] for k in ("delta", "ci95", "n", "verdict")}
                                            for m, c in cmp[split].items()}
    return out


# --------------------------------------------------------------------------- records


def _code() -> tuple[str, dict[str, Any]]:
    from mao.evallab.runner import git_head
    from mao.evallab.runs import environment

    return git_head()[0], environment()


def _component(kind: str, name: str, payload: Any) -> str:
    from mao.evallab.identity import ComponentIdentity, format_identity

    """A component identity whose digest is the sha256 of the canonical JSON of what defines it."""
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return format_identity(ComponentIdentity(kind, name, "1.0.0", digest[:12]))


def _dataset(split: str) -> str:
    from mao.evallab.identity import DatasetIdentity, format_identity

    return format_identity(DatasetIdentity("w9-evalset", "1.0.0", w9_set()["evalset_sha256"], split))


def _run(experiment_id: str, decision: str) -> str:
    from mao.evallab.runner import git_head
    from mao.evallab.runs import RunWriter, environment, new_run_id

    sha, dirty = git_head()
    run_id = new_run_id()
    writer = RunWriter(OUT.parent / "runs" / f"score__{experiment_id.split('/')[-1].replace('@', '_')}__{run_id}.jsonl",
                       kind="evaluation", workflow="w9_residual_scoring", git_sha=sha, dirty=dirty, run_id=run_id,
                       identities={"dataset": _dataset("held_out")}, environment_block=environment(),
                       contract_ref=CONTRACT_REF, experiment_id=experiment_id)
    writer.event("verification.completed", {"verifier_id": "w9_rules", "level": "L1", "passed": True,
                                            "decision": decision})
    return writer.complete("SUCCEEDED", 0.0)


def record(*, residual: str, arena: str, slug: str, question: str, candidate: str, metrics_block: Mapping[str, Any],
           outcome: Mapping[str, Any], rule_inputs: Mapping[str, Any], limitations: Sequence[str], destination: str,
           extra: Mapping[str, Any] | None = None, extra_runs: Sequence[str] = ()) -> dict[str, Any]:
    from mao.evallab.experiment import EXPERIMENT_SCHEMA, validate
    from mao.evallab.identity import PROMOTED_PACKAGE

    sha, env = _code()
    exp_id = f"exp:{arena}/w9.{slug}@1"
    rec = {
        "schema": EXPERIMENT_SCHEMA, "origin": "native", "experiment_id": exp_id, "arena": arena,
        "residual": residual, "question": question, "dataset": _dataset("held_out"),
        "candidates": [PROMOTED_PACKAGE, candidate],
        "manifests": {"package": PROMOTED_PACKAGE, "evalset": _dataset("held_out").rsplit("/", 1)[0]},
        "code_sha": sha, "environment": env, "metrics": dict(metrics_block),
        "latency_resources_cost": {"status": "NOT_MEASURED", "destination": rules.JOIN_WINDOW,
                                   "reason": "latency/resource/cost numbers only from the Join serial window (S1)"},
        "decision": outcome["decision"], "candidate_by_rule": bool(outcome.get("candidate")),
        "rationale": outcome["reason"], "rule_outcome": dict(outcome), "rule_inputs": dict(rule_inputs),
        "limitations": list(limitations), "residual_destination": destination,
        "run_refs": [*extra_runs, _run(exp_id, outcome["decision"])], "selection_rule_declared_at": RULES_SHA,
        **(extra or {}),
    }
    validate(rec)
    write_json(OUT / slug / "experiment.json", rec)
    return {"experiment_id": exp_id, "decision": rec["decision"], "candidate": rec["candidate_by_rule"],
            "reason": rec["rationale"]}


def _lists_runs(*arms: str) -> list[str]:
    base = json.loads((OUT / "lists" / "w9.json").read_text(encoding="utf-8"))["run_refs"]
    return [base[a] for a in arms if a in base]


COMMON_LIMITS = (
    "authors wrote questions from gold passages (favours entity/lexical matching) - the W7-S1 S1-E2 caveat persists",
    "relevance = gold + blind pooled judgments of the top-10 of A and the SELECTED arms; unpooled documents count "
    "as not relevant",
    "AI annotators and judges, not clinicians",
)


# --------------------------------------------------------------------------- residuals


def score_armc(ev: Evidence) -> dict[str, Any]:
    arm = f"C@{ev.sel['C']['weight']}"
    cmp = ev.compare(arm)
    held = {m: cmp["held_out"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    w7 = {m: cmp["w7s1_confirmation"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    outcome = rules.graph_arm_decision(held, w7, None)
    return record(residual="R_ARMC", arena="ontology", slug="r-armc", candidate=_component("graph", "arm-c-entity",
                  json.loads((OUT / "lists" / "w9.json").read_text("utf-8"))["graph_identity"]),
                  question="Does arm C (W7-S1 linker on QUESTION text, weighted RRF with A) improve held-out multi-hop "
                           "retrieval over the frozen control, and does it replicate on the W7-S1 set?",
                  metrics_block=_summary_block(cmp, "A", arm), outcome=outcome,
                  rule_inputs={"rule": "graph_arm_decision", "held_out": held, "w7s1": w7, "component": None,
                               "selection": ev.sel["C"]},
                  limitations=[*COMMON_LIMITS, f"weight selected on W9 tuning (gold only): {ev.sel['C']['weight']}"],
                  destination=("Join window: measure p50 added latency (<= 1.0 s); PROMOTE-PROPOSED only then, with "
                               "control-plane authorization (S1-E2 was an owner decision)") if outcome["candidate"] else
                              "recorded; arm C stays off the request path (re-test only with a new independent set)",
                  extra_runs=_lists_runs("A", "C"))


def traversed_types() -> list[str]:
    """Edge types arms D/E actually traverse on the W9 set: seed->hop1 and hop1->hop2 edges present in the graph."""
    from scripts.w9_graph import load_graph

    graph, _, _ = load_graph()
    lists = json.loads((OUT / "lists" / "w9_graph.json").read_text(encoding="utf-8"))["questions"]
    types: set[str] = set()

    def add(a: str, b: str) -> None:
        if tuple(sorted((a, b))) in graph.edges:
            types.add("~".join(sorted((graph.nodes[a]["type"], graph.nodes[b]["type"]))))

    for row in lists.values():
        hop1, hop2 = row["E_expansion"]["hop1"], row["E_expansion"]["hop2"]
        for s in row["seeds"]:
            for n in hop1:
                add(s, n)
        for n in hop1:
            for m in hop2:
                add(n, m)
    write_json(OUT / "graph" / "traversed_types.json", {"types": sorted(types)})
    return sorted(types)


def _edge_component() -> dict[str, Any]:
    prov = json.loads((OUT / "graph" / "provenance.json").read_text(encoding="utf-8"))
    rebuild = json.loads((OUT / "graph" / "rebuild.json").read_text(encoding="utf-8"))
    ep = json.loads((OUT / "graph" / "edge_precision.json").read_text(encoding="utf-8"))
    traversed = traversed_types()
    k = sum(ep["by_type"][t]["supported"] for t in traversed if t in ep["by_type"])
    n = sum(ep["by_type"][t]["n"] for t in traversed if t in ep["by_type"])
    return {"judged_edge_precision_traversed": round(k / n, 4) if n else 0.0, "traversed_judged": n,
            "judged_edge_precision_overall": ep["overall"]["precision"], "overall_ci95": ep["overall"]["ci95"],
            "provenance_completeness": prov["provenance_completeness"], "unsupported_edges": prov["unsupported_edges"],
            "rebuild_byte_identical": rebuild["byte_identical"]}


def score_graph(ev: Evidence, arm: str) -> dict[str, Any]:
    cmp = ev.compare(arm, relation_only=True)
    held = {m: cmp["held_out"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    w7 = {m: cmp["w7s1_confirmation"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    component = _edge_component()
    outcome = rules.graph_arm_decision(held, w7, component)
    gid = json.loads((OUT / "graph" / "manifest.json").read_text(encoding="utf-8"))["identity"]
    mode = {"D": "1-hop", "E": "bounded 2-hop"}[arm]
    return record(residual="R_GRAPH", arena="graph", slug=f"r-graph-{arm.lower()}",
                  candidate=_component("graph", f"graph-w9-{mode.replace(' ', '-')}", gid),
                  question=f"Does arm {arm} ({mode} expansion over the rebuilt graph_w9) improve held-out multi-hop "
                           "retrieval over the frozen control on the W9 relation questions, with a graph that meets the "
                           "component bars?",
                  metrics_block=_summary_block(cmp, "A", arm), outcome=outcome,
                  rule_inputs={"rule": "graph_arm_decision", "held_out": held, "w7s1": w7, "component": component,
                               "selection": ev.sel[arm]},
                  limitations=[*COMMON_LIMITS, "relation questions only (C-DPD/C-MDC/C-GPT/C-BDI/C-MH)",
                               "one rebuild iteration, no repair (budget)", "edge-precision sample judged by one blind "
                               "judge", "NER/linking measured on the 60-passage W7-S1 gold"],
                  destination="graph stays off the request path; destination: a further GraphRAG extraction line "
                              "(P2 backlog) only with a new blind edge sample" if not outcome["candidate"] else
                              "Join window: measure added latency; PROMOTE-PROPOSED only then",
                  extra={"graph_identity": gid, "component_evidence": component}, extra_runs=_lists_runs("A"))


def score_rerank(ev: Evidence) -> dict[str, Any]:
    cfg = ev.sel["rerank"]["config"]
    model = cfg.split("|")[0]
    lic = json.loads((OUT / "rerank" / "licence.json").read_text(encoding="utf-8"))
    cmp = ev.compare("rerank")
    held = {m: cmp["held_out"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    w7 = {m: cmp["w7s1_confirmation"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    outcome = rules.rerank_decision(held, w7, lic[model]["verified"])
    curve = {k: v["tuning_gold_ndcg_at_10"] for k, v in ev.sel["rerank"]["candidates"].items()}
    return record(residual="R_RERANK", arena="reranking", slug="r-rerank",
                  candidate=_component("reranker", model, lic[model]["weights_sha256"]),
                  question="Does licence-verified passage-aware MaxP reranking of A's top-20 improve held-out nDCG@10 or "
                           "hop-recall@10 over the frozen control, and does it replicate on the W7-S1 set?",
                  metrics_block=_summary_block(cmp, "A", cfg), outcome=outcome,
                  rule_inputs={"rule": "rerank_decision", "held_out": held, "w7s1": w7,
                               "licence_verified": lic[model]["verified"], "selection": cfg},
                  limitations=[*COMMON_LIMITS, "cost not measured (Join window); the cost-quality curve below is "
                               "quality only", f"MedCPT licence re-check: {lic['medcpt-cross-encoder']['card_license']} "
                               f"(verified={lic['medcpt-cross-encoder']['verified']})"],
                  destination=("Join window: measure p50/p95 added latency against 3.0 s / 6.0 s; PROMOTE-PROPOSED "
                               "only if met") if outcome["candidate"] else
                              "no reranker on the request path (mao-retrieval@1.0.0 unchanged)",
                  extra={"tuning_curve_ndcg_at_10_gold": curve, "licence": lic})


def score_chunk(ev: Evidence) -> list[dict[str, Any]]:
    out = []
    cmp = ev.compare("P")
    held = {m: cmp["held_out"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    w7 = {m: cmp["w7s1_confirmation"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    outcome = rules.chunk_decision(held, w7)
    out.append(record(residual="R_CHUNK/W7-R1", arena="chunking", slug="r-chunk-passage",
                      candidate=_component("chunker", "section-aware", "6d32d5e29f69ce82c2e91873becc316d56d9d20f"),
                      question="Does section-aware passage-level retrieval (dense+sparse DBSF, max passage per document) "
                               "beat whole-document A at document level on held-out W9, replicated on W7-S1?",
                      metrics_block=_summary_block(cmp, "A", "P"), outcome=outcome,
                      rule_inputs={"rule": "chunk_decision", "held_out": held, "w7s1": w7},
                      limitations=[*COMMON_LIMITS, "in-process local mode, not the served cluster",
                                   "passage-level metrics are reported for P only (A has no passages)"],
                      destination="a CANDIDATE would be mao-retrieval@1.1.0 (manifests/candidates/package.*.json), "
                                  "Join-authorized only" if outcome["candidate"] else
                                  "mao-retrieval@1.0.0 keeps whole-document chunking",
                      extra={"passage_level": passage_level(ev)}))
    bcmp = ev.compare("bm25_selected", base="bm25_incumbent")
    bheld = {m: bcmp["held_out"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    bw7 = {m: bcmp["w7s1_confirmation"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    boutcome = rules.chunk_decision(bheld, bw7, SPARSE_COST_NOTE)
    out.append(record(residual="R_CHUNK/W4-A2-1", arena="sparse", slug="r-chunk-bm25",
                      candidate=_component("sparse", "bm25-biomedical-stop", ev.sel["bm25"]["config"]),
                      question="Does tuned biomedical-stop BM25 beat the incumbent BM25 parameters as a sparse-only "
                               "ranking on held-out W9, replicated on W7-S1?",
                      metrics_block=_summary_block(bcmp, "bm25_incumbent", "bm25_selected"), outcome=boutcome,
                      rule_inputs={"rule": "chunk_decision", "held_out": bheld, "w7s1": bw7, "selection": ev.sel["bm25"]},
                      limitations=[*COMMON_LIMITS, ev.sel["bm25"]["multiplicity"] + " - multiplicity: a single held-out "
                                   "BETTER among many tuned configurations is weak evidence", "sparse leg alone, not the "
                                   "fused hybrid"],
                      destination="a sparse-leg change would be a new package version; Join-authorized only"
                      if boutcome["candidate"] else "the incumbent sparse parameters stay"))
    out.append(hard_negatives(ev))
    out.append(domain_scoping())
    return out


def passage_level(ev: Evidence) -> dict[str, Any]:
    from mao.evallab.metrics import rate

    plist = json.loads((OUT / "lists" / "w9_passage.json").read_text(encoding="utf-8"))["questions"]
    sup: dict[str, set[str]] = {}
    for line in (OUT / "judgments" / "w9.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            sup.setdefault(r["question_id"], set()).update(r.get("supporting_chunk_ids") or [])
    held = [q for q in answerable(ev.w9["questions"]) if q["split"] == "held_out"]
    hits = sum(bool(({g["chunk_id"] for h in q["hops"] for g in h["gold"]} | sup.get(q["question_id"], set()))
                    & set(plist[q["question_id"]]["passages"][:10])) for q in held)
    return {"held_out_passage_hit_at_10": rate(hits, len(held)),
            "rule": "a gold or judge-marked supporting passage among the top-10 passages of arm P"}


def hard_negatives(ev: Evidence) -> dict[str, Any]:
    """W6-C2-3 / W5-B1-1: judged-non-relevant pooled documents (same-topic hard negatives) in the top-10."""
    from mao.evallab.metrics import summary

    held = [q for q in answerable(ev.w9["questions"]) if q["split"] == "held_out"]
    negs = {(q, d) for (q, d), hops in ev.j9.items() if not hops}
    block: dict[str, Any] = {}
    for arm in ("A", "rerank", "P"):
        vals = [float(sum((q["question_id"], d) in negs for d in ev.r9[q["question_id"]][arm][:10])) for q in held]
        block[arm] = {"held_out": {"hard_negatives_in_top10": summary("hard_negatives_in_top10", vals)}}
    outcome = {"decision": "RETAIN_INCUMBENT", "candidate": False,
               "reason": "descriptive hard-negative subset (no decision rule of its own); the reranker and passage "
                         "decisions carry the promotion question"}
    return record(residual="R_CHUNK/W6-C2-3+W5-B1-1", arena="reranking", slug="r-chunk-hard-negatives",
                  candidate=_component("reranker", "hard-negative-report", ev.sel["rerank"]["config"]),
                  question="How many same-topic judged-non-relevant documents do A, the selected reranker and the passage "
                           "arm place in the top-10 on held-out W9?",
                  metrics_block=block, outcome=outcome, rule_inputs={"rule": "descriptive"},
                  limitations=[*COMMON_LIMITS, "hard negatives = pooled documents the blind judge found not relevant"],
                  destination="evidence for the reranker / chunking decisions; no separate change")


def domain_scoping() -> dict[str, Any]:
    outcome = {"decision": "NOT_MEASURABLE", "candidate": False,
               "reason": "W9 questions carry no domain label and none can be derived without a domain classifier "
                         "equivalent to the retired soft boost; the corpus manifest gives document-level acquisition "
                         "metadata only. Measuring scoping would first need labelled question domains."}
    return record(residual="R_CHUNK/W7-R3", arena="retrieval", slug="r-chunk-domain-scoping",
                  candidate=_component("policy", "domain-scoping", "W7-R3"),
                  question="Does domain scoping change retrieval quality (W7-R3)?",
                  metrics_block={"none": {"held_out": {}}}, outcome=outcome, rule_inputs={"rule": "not measurable"},
                  limitations=["no question-domain labels exist in w9-evalset@1.0.0"],
                  destination="backlog: a domain-labelled evaluation subset (control plane to prioritise)")


def score_suff(ev: Evidence) -> dict[str, Any]:
    from scripts.w7s1_sufficiency import _evaluate, _margin, _policies

    def rows(data: Mapping[str, Any], set_name: str) -> dict[str, dict[str, Any]]:
        lst = json.loads((OUT / "lists" / f"{set_name}.json").read_text(encoding="utf-8"))["questions"]
        judg = ev.j9 if set_name == "w9" else ev.j7
        out = {}
        for q in data["questions"]:
            served = set(lst[q["question_id"]]["served_docs"])
            ok = False if q["category"] == "OOC" else all(bool(h & served) for h in hop_docs(q, judg))
            out[q["question_id"]] = {"split": q["split"], "sufficient": ok, "signals": lst[q["question_id"]]["signals"]}
        return out

    w9r, w7r = rows(ev.w9, "w9"), rows(ev.w7, "w7s1")
    tuning = [r for r in w9r.values() if r["split"] == "tuning"]
    held = [r for r in w9r.values() if r["split"] == "held_out"]
    cands = []
    for policy in _policies([r["signals"] for r in tuning]):
        res = _evaluate(policy, tuning)
        if res["false_sufficient_rate"] <= rules.SUFF_TUNING_FS_MAX:
            cands.append((rules.suff_select_key(policy, res, _margin(policy, tuning)), policy, res))
    cands.sort(key=lambda c: c[0])
    chosen = cands[0] if cands else None
    sel = {"held_out": _evaluate(chosen[1], held), "w7s1": _evaluate(chosen[1], list(w7r.values()))} if chosen else None
    outcome = rules.suff_decision(sel)
    s1 = {"held_out": _evaluate(rules.S1_POLICY, held), "w7s1": _evaluate(rules.S1_POLICY, list(w7r.values()))}
    baselines = {"local_only": _evaluate([("s_top1", float("-inf"))], held), "always_fallback": _evaluate((), held)}
    policy_json = [{"signal": s, "at_least": t} for s, t in chosen[1]] if chosen else []
    return record(residual="R_SUFF", arena="sufficiency", slug="r-suff",
                  candidate=_component("policy", "sufficiency-w9", policy_json or "none"),
                  question="Is there a sufficiency policy over the SERVED top-5 that keeps held-out false-sufficient "
                           "<= 0.10 (Wilson upper) with fallback <= 0.75, replicated on W7-S1 (FS <= 0.05)?",
                  metrics_block={"selected": {"held_out": {k: {"value": v, "n": sel["held_out"]["n"],
                                                              "ci95": sel["held_out"].get(k.replace("_rate", "_ci95"))}
                                                          for k, v in sel["held_out"].items() if k.endswith("_rate")}}
                                 if sel else {"held_out": {}},
                                 "s1_policy_unchanged": {"held_out": {k: {"value": v, "n": s1["held_out"]["n"],
                                                                         "ci95": s1["held_out"].get(k.replace("_rate", "_ci95"))}
                                                                     for k, v in s1["held_out"].items() if k.endswith("_rate")}}},
                  outcome=outcome,
                  rule_inputs={"rule": "suff_decision", "selected": sel, "policy": policy_json,
                               "policies_meeting_tuning_bound": len(cands)},
                  limitations=[*COMMON_LIMITS, "label = served top-5 cover every hop (gold + judged); OOC always "
                               "insufficient", "PROMOTED_POLICY unchanged in W9 (owner decision S1-E1)"],
                  destination="control plane (owner decision class, S1-E1)" if outcome.get("escalation") else
                              "PROMOTED_POLICY stays None (always fallback)",
                  extra={"s1_policy_external_replication": s1, "held_out_baselines": baselines},
                  extra_runs=_lists_runs("served"))


def score_all() -> dict[str, Any]:
    ev = Evidence()
    out = {"R_SUFF": score_suff(ev), "R_ARMC": score_armc(ev), "R_GRAPH_D": score_graph(ev, "D"),
           "R_GRAPH_E": score_graph(ev, "E"), "R_RERANK": score_rerank(ev)}
    for i, r in enumerate(score_chunk(ev)):
        out[f"R_CHUNK_{i}"] = r
    write_json(OUT / "summary.json", out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("score",))
    parser.parse_args(argv)
    print(json.dumps(score_all(), indent=1, sort_keys=True, default=str)[:8000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
