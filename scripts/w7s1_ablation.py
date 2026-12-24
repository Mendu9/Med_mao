"""W7-S1 (S1A): graph ablation A-E against the frozen DBSF control.

``lists``    arms A (control) and B (ontology normalisation) through the served hybrid query; seeds
             linked with the graph candidate's own linker; C (entity), D (1-hop), E (bounded 2-hop)
             expansions fused with A by weighted RRF for every declared w; the graph weight per arm is
             selected on the TUNING split with GOLD relevance only (fixed before any pooled judgment).
             Writes ablation/lists.json (+ provenance of every graph-added document).
``pool``     the union of each arm's top 10 (selected w) minus gold, grouped per question, with the
             passages of each pooled document that best match the question (for the blind judge).
``score``    metrics per arm and question with gold + judged relevance; held-out paired comparisons vs A;
             per-category results; unique relevant documents added over A.
``latency``  serial S1 timing: control query, question linking, expansion and fusion, per arm.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w7s1_common import (  # noqa: E402
    DECIDING,
    OUT,
    PRIMARY,
    QuestionLinker,
    answerable,
    control_retriever,
    evalset,
    gold_hop_docs,
    load_judgments,
    mean,
    metrics,
    paired,
    write_json,
)

WEIGHTS = (0.25, 0.5, 1.0)
GRAPH_ARMS = {"C": "entity", "D": "hop1", "E": "hop2"}
DEPTH = 100
POOL_K = 10


def _graph_index() -> tuple[Any, dict[str, Any]]:
    from mao.rag.graph_w7s1.expand import GraphIndex
    from scripts.w7s1_graph import load_graph

    graph, _, manifest = load_graph()
    return GraphIndex(graph), manifest


def select_weight(arm: str, rows: Mapping[str, Mapping[str, Any]], questions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The arm's graph weight: max TUNING hop-recall@10 with gold relevance only; ties -> smaller w."""
    tuning = [q for q in answerable(questions) if q["split"] == "tuning"]
    scored = {w: mean({q["question_id"]: metrics(rows[q["question_id"]][f"{arm}@{w}"], q, {}) for q in tuning},
                      "hop_recall_at_10", [q["question_id"] for q in tuning]) for w in WEIGHTS}
    best = max(scored.values())
    return {"weight": min(w for w, v in scored.items() if v == best), "tuning_gold_hop_recall_at_10": scored,
            "rule": "max tuning hop-recall@10 (gold relevance only); ties -> smaller w"}


def lists() -> dict[str, Any]:
    from mao.rag.graph_w7s1.expand import expand, rrf_fuse

    data = evalset()
    questions = data["questions"]
    package, control = control_retriever()
    linker = QuestionLinker()
    index, manifest = _graph_index()
    rows: dict[str, Any] = {}
    for q in questions:
        a_docs, a_scores, _, _ = control(q["question"])
        seeds = linker.link(q["question"])
        terms = linker.normalisation_terms(q["question"], seeds)
        b_docs = control(q["question"], terms)[0] if terms else list(a_docs)
        row: dict[str, Any] = {"seeds": seeds, "normalisation_terms": terms, "A": a_docs[:DEPTH],
                               "A_scores": a_scores[:DEPTH], "B": b_docs[:DEPTH], "graph": {}}
        for arm, mode in GRAPH_ARMS.items():
            ex = expand(index, seeds, mode)
            row["graph"][arm] = {"documents": list(ex.documents), "hop1": list(ex.hop1), "hop2": list(ex.hop2),
                                 "provenance": {d: list(v)[:10] for d, v in ex.provenance.items()}}
            for w in WEIGHTS:
                row[f"{arm}@{w}"] = rrf_fuse(a_docs[:DEPTH], ex.documents, weight=w)[:DEPTH]
        rows[q["question_id"]] = row
    selected: dict[str, Any] = {}
    for arm in GRAPH_ARMS:
        selected[arm] = select_weight(arm, rows, questions)
        for q in questions:
            rows[q["question_id"]][arm] = rows[q["question_id"]][f"{arm}@{selected[arm]['weight']}"]
    payload = {"schema": "mao.w7s1.ablation_lists/1.0.0", "evalset_sha256": data["evalset_sha256"],
               "graph_identity": manifest["identity"], "package": package.label, "package_digest": package.digest,
               "selected_weights": selected, "questions": rows,
               "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "<unset>")}
    write_json(OUT / "ablation" / "lists.json", payload)
    return {"questions": len(rows), "selected_weights": selected,
            "questions_with_seeds": sum(1 for r in rows.values() if r["seeds"])}


def _passages_by_doc() -> dict[str, list[dict[str, Any]]]:
    cache = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1" / "passages.jsonl"
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in cache.read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        by_doc[p["doc_id"]].append(p)
    return by_doc


def pool(extra_lists: Path | None = None) -> dict[str, Any]:
    """Pooled (question, document) pairs for blind judgment, with each document's best-matching passages."""
    from mao.rag.retrieval.sparse import INCUMBENT_BM25, bm25_scores, build_bm25_index

    data = evalset()
    ab = json.loads((OUT / "ablation" / "lists.json").read_text(encoding="utf-8"))["questions"]
    extra = json.loads(extra_lists.read_text(encoding="utf-8"))["questions"] if extra_lists else {}
    existing = load_judgments()
    by_doc = _passages_by_doc()
    items: list[dict[str, Any]] = []
    for q in answerable(data["questions"]):
        qid = q["question_id"]
        gold = set().union(*gold_hop_docs(q))
        docs: list[str] = []
        for arm in ("A", "B", "C", "D", "E"):
            docs += ab[qid][arm][:POOL_K]
        docs += (extra.get(qid) or [])[:POOL_K]
        probe = " ".join([q["question"], *(h["claim"] for h in q["hops"])])
        for doc in sorted(dict.fromkeys(d for d in docs if d not in gold and (qid, d) not in existing)):
            passages = by_doc[doc]
            index = build_bm25_index([p["text"] for p in passages], INCUMBENT_BM25)
            scores = bm25_scores(index, probe, INCUMBENT_BM25)
            best = sorted(range(len(passages)), key=lambda i: (-float(scores[i]), i))[:3]
            items.append({"question_id": qid, "doc_id": doc, "question": q["question"],
                          "hops": [{"hop": h["hop"], "claim": h["claim"]} for h in q["hops"]],
                          "candidate_passages": [{"chunk_id": passages[i]["chunk_id"], "text": passages[i]["text"]}
                                                 for i in best]})
    write_json(OUT / "judgments" / ("pool.json" if extra_lists is None else "pool_round2.json"),
               {"items": items, "note": "arm identity withheld; order is by question then doc_id"})
    return {"pooled_pairs": len(items), "questions": len({i["question_id"] for i in items})}


def score() -> dict[str, Any]:
    data = evalset()
    ab = json.loads((OUT / "ablation" / "lists.json").read_text(encoding="utf-8"))
    judgments = load_judgments()
    questions = answerable(data["questions"])
    arms = ("A", "B", "C", "D", "E")
    per: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in arms}
    for q in questions:
        for arm in arms:
            per[arm][q["question_id"]] = metrics(ab["questions"][q["question_id"]][arm], q, judgments)
    held = [q["question_id"] for q in questions if q["split"] == "held_out"]
    tune = [q["question_id"] for q in questions if q["split"] == "tuning"]
    metric_names = sorted(next(iter(per["A"].values())).keys())
    summary = {arm: {split: {m: mean(per[arm], m, ids) for m in metric_names}
                     for split, ids in (("tuning", tune), ("held_out", held))} for arm in arms}
    comparisons = {arm: {m: paired(per["A"], per[arm], m, held) for m in metric_names} for arm in arms[1:]}
    categories = sorted({q["category"] for q in questions})
    by_category = {c: {arm: {m: mean(per[arm], m, [q["question_id"] for q in questions if q["category"] == c])
                              for m in ("hop_recall_at_10", "multihop_success_at_10", "ndcg_at_10")} for arm in arms}
                   for c in categories}
    unique: dict[str, Any] = {}
    for arm in arms[1:]:
        added = []
        for q in questions:
            relevant = {d for h in _hops(q, judgments) for d in h}
            top_a = set(ab["questions"][q["question_id"]]["A"][:10])
            added.append(len((set(ab["questions"][q["question_id"]][arm][:10]) - top_a) & relevant))
        unique[arm] = {"mean_unique_relevant_added_at_10": round(statistics.fmean(added), 4),
                       "questions_with_any_added": sum(1 for a in added if a)}
    seeds = [len(ab["questions"][q["question_id"]]["seeds"]) for q in questions]
    result = {"schema": "mao.w7s1.ablation_scores/1.0.0", "evalset_sha256": data["evalset_sha256"],
              "graph_identity": ab["graph_identity"], "selected_weights": ab["selected_weights"],
              "n": {"tuning": len(tune), "held_out": len(held)}, "summary": summary,
              "held_out_vs_A": comparisons, "by_category_all_splits": by_category,
              "unique_relevant_added_over_A": unique, "primary": list(PRIMARY), "deciding": list(DECIDING),
              "judged_pairs": len(judgments),
              "seed_linking": {"questions_without_seed": sum(1 for s in seeds if s == 0),
                               "mean_seeds": round(statistics.fmean(seeds), 3)}}
    write_json(OUT / "ablation" / "ablation_scores.json", result)
    return {arm: {m: (c["delta"], c["verdict"]) for m, c in comps.items() if m in PRIMARY + DECIDING}
            for arm, comps in comparisons.items()}


def _hops(q: Any, judgments: Any) -> list[set[str]]:
    from scripts.w7s1_common import hop_docs

    return hop_docs(q, judgments)


def latency(threads: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch

    torch.set_num_threads(threads)
    from mao.rag.graph_w7s1.expand import expand, rrf_fuse

    data = evalset()
    ab = json.loads((OUT / "ablation" / "lists.json").read_text(encoding="utf-8"))
    _, control = control_retriever()
    linker = QuestionLinker()
    index, _ = _graph_index()
    questions = data["questions"]
    control(questions[0]["question"])  # warm-up
    timing: dict[str, list[float]] = defaultdict(list)
    for q in questions:
        t0 = time.perf_counter()
        a_docs, _, _, _ = control(q["question"])
        t_a = time.perf_counter() - t0
        t1 = time.perf_counter()
        seeds = linker.link(q["question"])
        t_link = time.perf_counter() - t1
        timing["A"].append(t_a)
        t2 = time.perf_counter()
        terms = linker.normalisation_terms(q["question"], seeds)
        if terms:
            control(q["question"], terms)
        timing["B"].append(t_link + (time.perf_counter() - t2) + (0 if terms else t_a))
        for arm, mode in GRAPH_ARMS.items():
            w = ab["selected_weights"][arm]["weight"]
            t3 = time.perf_counter()
            rrf_fuse(a_docs, expand(index, seeds, mode).documents, weight=w)
            timing[arm].append(t_a + t_link + (time.perf_counter() - t3))
    def pct(v: Sequence[float], p: float) -> float:
        s = sorted(v)
        return round(1000 * s[min(len(s) - 1, int(p * (len(s) - 1)))], 1)
    result = {"S1": f"serial, alone, threads {threads}", "n": len(questions),
              "p50_ms": {a: pct(v, 0.5) for a, v in timing.items()},
              "p95_ms": {a: pct(v, 0.95) for a, v in timing.items()},
              "added_p50_ms_over_A": {a: round(pct(v, 0.5) - pct(timing["A"], 0.5), 1) for a, v in timing.items()},
              "note": "B re-queries the hybrid collection with the normalisation terms (second round trip when "
                      "any entity links); C-E add linking + in-memory expansion + fusion. The graph is held in "
                      "memory (load time and RSS reported by the graph manifest step)."}
    write_json(OUT / "ablation" / "latency.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("lists", "pool", "score", "latency"))
    parser.add_argument("--extra-lists", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.step == "lists":
        result = lists()
    elif args.step == "pool":
        result = pool(args.extra_lists)
    elif args.step == "score":
        result = score()
    else:
        result = latency(args.threads)
    print(json.dumps(result, indent=1, sort_keys=True, default=str)[:5000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
