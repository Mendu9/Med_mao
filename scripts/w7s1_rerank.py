"""W7-S1 (S1R): focused passage-aware reranker diagnostic (rule RERANK).

``score``   for every answerable question: the frozen control's top-20 documents; EVERY section-aware
            passage of each scored by MedCPT (pinned 71caf65d..., licence unverified -> diagnostic only)
            against the question; checkpointed per (question, chunk). No other reranker is run.
``lists``   document score = max passage score (MaxP); the top-20 reordered (ties keep control order);
            writes rerank/lists.json (the round-2 judging pool reads it).
``evaluate`` held-out paired comparison vs the control's order (nDCG@10, MRR@10, hop-recall@5/@10),
            answer-bearing passage located, and the serial cost measured on a 10-question subset.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w7s1_common import OUT, answerable, evalset, hop_docs, load_judgments, mean, metrics, paired, write_json  # noqa: E402

SPEC = "medcpt-cross-encoder"
TOP_N = 20
DIR = OUT / "rerank"
SCORES = DIR / "scores_medcpt.jsonl"


def _inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    from scripts.w7s1_ablation import _passages_by_doc

    data = evalset()
    ab = json.loads((OUT / "ablation" / "lists.json").read_text(encoding="utf-8"))["questions"]
    return data, ab, _passages_by_doc()


def score(threads: int, batch_size: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch

    torch.set_num_threads(threads)
    from scripts.rerank_encoders import load_reranker

    data, ab, by_doc = _inputs()
    done: set[tuple[str, str]] = set()
    if SCORES.exists():
        for line in SCORES.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["question_id"], row["chunk_id"]))
    reranker = load_reranker(SPEC)
    DIR.mkdir(parents=True, exist_ok=True)
    scored = 0
    with SCORES.open("a", encoding="utf-8", newline="\n") as out:
        for q in answerable(data["questions"]):
            qid = q["question_id"]
            todo = [p for d in ab[qid]["A"][:TOP_N] for p in by_doc[d] if (qid, p["chunk_id"]) not in done]
            if not todo:
                continue
            values = reranker.score(q["question"], [p["text"] for p in todo], batch_size=batch_size)
            for p, v in zip(todo, values, strict=True):
                out.write(json.dumps({"question_id": qid, "doc_id": p["doc_id"], "chunk_id": p["chunk_id"], "score": v}) + "\n")
            out.flush()
            scored += len(todo)
            print(f"  {qid}: {len(todo)} passages", flush=True)
    return {"scored_now": scored}


def _scores() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for line in SCORES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["question_id"]][row["chunk_id"]] = float(row["score"])
    return out


def lists() -> dict[str, Any]:
    data, ab, by_doc = _inputs()
    scores = _scores()
    rows: dict[str, list[str]] = {}
    best_passage: dict[str, dict[str, str]] = {}
    for q in answerable(data["questions"]):
        qid = q["question_id"]
        control = ab[qid]["A"][:TOP_N]
        doc_score = {}
        best_passage[qid] = {}
        for d in control:
            ps = [(scores[qid][p["chunk_id"]], p["chunk_id"]) for p in by_doc[d]]
            top = max(ps, key=lambda sp: (sp[0], sp[1]))
            doc_score[d], best_passage[qid][d] = top
        rows[qid] = sorted(control, key=lambda d: (-doc_score[d], control.index(d)))
    write_json(DIR / "lists.json", {"schema": "mao.w7s1.rerank_lists/1.0.0", "spec": SPEC, "top_n": TOP_N,
                                    "aggregation": "MaxP over every section-aware passage", "questions": rows,
                                    "best_passage": best_passage})
    return {"questions": len(rows)}


def evaluate(cost_questions: int, threads: int) -> dict[str, Any]:
    data, ab, by_doc = _inputs()
    rr = json.loads((DIR / "lists.json").read_text(encoding="utf-8"))
    judgments = load_judgments()
    judged_chunks: dict[str, set[str]] = defaultdict(set)
    path = OUT / "judgments" / "judgments.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            judged_chunks[row["question_id"]].update(row.get("supporting_chunk_ids") or [])
    questions = answerable(data["questions"])
    base = {q["question_id"]: metrics(ab[q["question_id"]]["A"][:TOP_N], q, judgments) for q in questions}
    cand = {q["question_id"]: metrics(rr["questions"][q["question_id"]], q, judgments) for q in questions}
    held = [q["question_id"] for q in questions if q["split"] == "held_out"]
    names = ("ndcg_at_10", "mrr_at_10", "hop_recall_at_5", "hop_recall_at_10", "multihop_success_at_10")
    located_hits = located_n = 0
    for q in questions:
        qid = q["question_id"]
        gold_chunks = {g["chunk_id"] for h in q["hops"] for g in h["gold"]} | judged_chunks[qid]
        relevant = set().union(*hop_docs(q, judgments))
        for d in rr["questions"][qid][:10]:
            if d in relevant:
                located_n += 1
                located_hits += rr["best_passage"][qid][d] in gold_chunks
    result = {
        "schema": "mao.w7s1.rerank_diagnostic/1.0.0", "spec": SPEC, "top_n": TOP_N,
        "held_out": {m: paired(base, cand, m, held) for m in names},
        "all_answerable_means": {m: {"control": mean(base, m, list(base)), "medcpt_maxp": mean(cand, m, list(cand))}
                                 for m in names},
        "answer_bearing_passage_located": {"relevant_docs_in_top10": located_n, "best_passage_is_supporting": located_hits,
                                           "rate": round(located_hits / located_n, 4) if located_n else None,
                                           "note": "supporting = gold passage or a passage the blind judge marked"},
        "history": "bge-reranker-v2-m3 not re-run (W6 S1: 51.5 s/query at top_n 20 truncated to 512 tokens; MaxP "
                   "over passages would cost ~20 min/query on this CPU)",
        "licence": "MedCPT cross-encoder licence unverified (W6-C2-2): diagnostic only, not promotable in S1",
    }
    result["cost"] = _cost(cost_questions, threads)
    write_json(DIR / "rerank_diagnostic.json", result)
    return {m: (v["delta"], v["verdict"]) for m, v in result["held_out"].items()} | {"cost": result["cost"]}


def _cost(n: int, threads: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch

    torch.set_num_threads(threads)
    from scripts.rerank_encoders import load_reranker

    data, ab, by_doc = _inputs()
    reranker = load_reranker(SPEC)
    questions = answerable(data["questions"])[:n]
    times, pairs = [], []
    for q in questions:
        texts = [p["text"] for d in ab[q["question_id"]]["A"][:TOP_N] for p in by_doc[d]]
        started = time.perf_counter()
        reranker.score(q["question"], texts, batch_size=32)
        times.append(time.perf_counter() - started)
        pairs.append(len(texts))
    times.sort()
    return {"S1": f"serial, alone, threads {threads}", "questions": n, "p50_s": round(times[len(times) // 2], 1),
            "max_s": round(times[-1], 1), "mean_pairs": round(sum(pairs) / len(pairs), 1)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("score", "lists", "evaluate"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cost-questions", type=int, default=10)
    args = parser.parse_args(argv)
    if args.step == "score":
        result = score(args.threads, args.batch_size)
    elif args.step == "lists":
        result = lists()
    else:
        result = evaluate(args.cost_questions, args.threads)
    print(json.dumps(result, indent=1, sort_keys=True, default=str)[:4000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
