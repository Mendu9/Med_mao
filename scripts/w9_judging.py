"""W9 / L9R: selection on tuning (gold only), the blind judging pool, sharding and merge (W7-S1 METRICS protocol).

``select``  every arm family's free parameter chosen on the W9 TUNING split with GOLD relevance only, by the
            declared keys in scripts.w9_rules (fixed before any pooled judgment, as in W7-S1):
            arm C/D/E graph weight; reranker (model, P, max length); BM25 biomedical-stop (k1, b).
            Writes reports/w9/residuals/selection.json.
``pool``    per answerable question of --set: the union of the top-10 of A, every SELECTED arm, the passage arm
            P, the BM25 arms and the served top-5, minus gold documents and pairs judged before; arm identity is
            withheld; each pooled document carries its 3 passages that best match the question + hop claims
            (INCUMBENT_BM25), as in W7-S1.
``shard``   pool -> N shards by question, a seeded 20% of each shard copied to the next for a second judge.
``merge``   the owning judge's verdict per pair appended to judgments/<set>.jsonl (never overwriting) and the
            inter-judge agreement on the double-judged pairs.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import w9_rules as rules  # noqa: E402
from scripts.w9_common import OUT, answerable, gold_hop_docs, mean, metrics, w7s1_set, w9_set, write_json  # noqa: E402

DIR = OUT / "judgments"
PASSAGES = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1" / "passages.jsonl"
POOL_K = 10
SERVED_K = 5
DOUBLE = 0.2
SEED = 20261003


def _lists(set_name: str, suffix: str = "") -> dict[str, Any]:
    path = OUT / "lists" / f"{set_name}{suffix}.json"
    return json.loads(path.read_text(encoding="utf-8"))["questions"] if path.exists() else {}


def _gold_mean(rankings: Mapping[str, Sequence[str]], questions: Sequence[Mapping[str, Any]], metric: str) -> float:
    rows = {q["question_id"]: metrics(rankings[q["question_id"]], q, {}) for q in questions}
    return mean(rows, metric, list(rows))


def select() -> dict[str, Any]:
    from scripts.w9_rerank import CANDIDATES

    data = w9_set()
    tuning = [q for q in answerable(data["questions"]) if q["split"] == "tuning"]
    base, graph = _lists("w9"), _lists("w9", "_graph")
    out: dict[str, Any] = {"evalset_sha256": data["evalset_sha256"], "split": "tuning", "relevance": "gold only",
                           "n_tuning_answerable": len(tuning)}
    for arm, src in (("C", base), ("D", graph), ("E", graph)):
        scored = {w: _gold_mean({q["question_id"]: src[q["question_id"]][f"{arm}@{w}"] for q in tuning}, tuning,
                                "hop_recall_at_10") for w in rules.ARMC_WEIGHTS}
        best = min(scored, key=lambda w: rules.weight_select_key(w, scored[w]))
        out[arm] = {"weight": best, "tuning_gold_hop_recall_at_10": scored, "rule": "w9_rules.weight_select_key"}
    rr = json.loads((OUT / "rerank" / "lists.json").read_text(encoding="utf-8"))
    cfgs = {}
    for key in rr["configs"]:
        model, p, length = key.split("|")
        cfg = {"model": model, "passages": int(p[1:]), "max_length": int(length[1:])}
        value = _gold_mean(rr["questions"][key], tuning, "ndcg_at_10")
        cfgs[key] = {**cfg, "tuning_gold_ndcg_at_10": value,
                     "_key": rules.rerank_select_key(cfg, value, CANDIDATES.index(model))}
    best_rr = min(cfgs, key=lambda k: cfgs[k]["_key"])
    out["rerank"] = {"config": best_rr, "candidates": {k: {x: v for x, v in c.items() if x != "_key"}
                                                       for k, c in cfgs.items()},
                     "rule": "w9_rules.rerank_select_key"}
    bm = _lists("w9", "_bm25")
    grid = {}
    for k1 in rules.BM25_K1:
        for b in rules.BM25_B:
            key = f"bstop|k1={k1}|b={b}"
            grid[key] = (k1, b, _gold_mean({q["question_id"]: bm[q["question_id"]][key] for q in tuning}, tuning,
                                           "ndcg_at_10"))
    best_bm = min(grid, key=lambda k: rules.bm25_select_key(*grid[k]))
    out["bm25"] = {"config": best_bm, "grid": {k: v[2] for k, v in grid.items()}, "rule": "w9_rules.bm25_select_key",
                   "multiplicity": f"{len(grid)} configurations searched on tuning"}
    write_json(OUT / "selection.json", out)
    return {k: (v.get("weight") or v.get("config")) for k, v in out.items() if isinstance(v, dict)}


def arm_rankings(set_name: str) -> dict[str, dict[str, list[str]]]:
    """question_id -> arm label -> ranking, for the SELECTED configurations (labels are internal only)."""
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    base, graph = _lists(set_name), _lists(set_name, "_graph")
    passage, bm = _lists(set_name, "_passage"), _lists(set_name, "_bm25")
    rr = json.loads((OUT / "rerank" / "lists.json").read_text(encoding="utf-8"))["questions"][sel["rerank"]["config"]]
    out: dict[str, dict[str, list[str]]] = {}
    for qid, row in base.items():
        arms = {"A": row["A"], "served": row["served_docs"], f"C@{sel['C']['weight']}": row[f"C@{sel['C']['weight']}"]}
        if qid in graph:
            arms["D"] = graph[qid][f"D@{sel['D']['weight']}"]
            arms["E"] = graph[qid][f"E@{sel['E']['weight']}"]
        if qid in rr:
            arms["rerank"] = rr[qid]
        if qid in passage:
            arms["P"] = passage[qid]["P"]
        if qid in bm:
            arms["bm25_incumbent"] = bm[qid]["incumbent"]
            arms["bm25_selected"] = bm[qid][sel["bm25"]["config"]]
        out[qid] = arms
    return out


def _existing(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(r["question_id"], r["doc_id"]) for r in map(json.loads, filter(None, path.read_text("utf-8").splitlines()))}


def pool(set_name: str, round_: str = "r1") -> dict[str, Any]:
    from mao.rag.retrieval.sparse import INCUMBENT_BM25, bm25_scores, build_bm25_index

    data = w9_set() if set_name == "w9" else w7s1_set()
    rankings = arm_rankings(set_name)
    prior = _existing(DIR / f"{set_name}.jsonl")
    if set_name == "w7s1":
        prior |= _existing(_REPO_ROOT / "reports" / "w7s1" / "judgments" / "judgments.jsonl")
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in PASSAGES.read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        by_doc[p["doc_id"]].append(p)
    items = []
    for q in answerable(data["questions"]):
        qid = q["question_id"]
        gold = set().union(*gold_hop_docs(q))
        docs: list[str] = []
        for arm, ranking in rankings[qid].items():
            docs += ranking[:SERVED_K if arm == "served" else POOL_K]
        probe = " ".join([q["question"], *(h["claim"] for h in q["hops"])])
        for doc in sorted(dict.fromkeys(d for d in docs if d not in gold and (qid, d) not in prior)):
            passages = by_doc[doc]
            index = build_bm25_index([p["text"] for p in passages], INCUMBENT_BM25)
            scores = bm25_scores(index, probe, INCUMBENT_BM25)
            best = sorted(range(len(passages)), key=lambda i: (-float(scores[i]), i))[:3]
            items.append({"question_id": qid, "doc_id": doc, "question": q["question"],
                          "hops": [{"hop": h["hop"], "claim": h["claim"]} for h in q["hops"]],
                          "candidate_passages": [{"chunk_id": passages[i]["chunk_id"], "text": passages[i]["text"]}
                                                 for i in best]})
    write_json(DIR / f"pool_{set_name}_{round_}.json", {"items": items, "note": "arm identity withheld; ordered by question "
                                                                       "then doc_id"})
    return {"set": set_name, "pairs": len(items), "questions": len({i["question_id"] for i in items})}


def shard(set_name: str, n: int, round_: str = "r1") -> dict[str, Any]:
    items = json.loads((DIR / f"pool_{set_name}_{round_}.json").read_text(encoding="utf-8"))["items"]
    questions = sorted({i["question_id"] for i in items})
    owner = {q: k % n for k, q in enumerate(questions)}
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for item in items:
        shards[owner[item["question_id"]]].append(item)
    rng = random.Random(f"{SEED}:{set_name}_{round_}")
    doubles = 0
    for k in range(n):
        own = [i for i in shards[k] if owner[i["question_id"]] == k]  # never re-double a copied item
        for item in rng.sample(own, round(DOUBLE * len(own))):
            shards[(k + 1) % n].append(item)
            doubles += 1
    for k, rows in enumerate(shards):
        rows.sort(key=lambda i: (i["question_id"], i["doc_id"]))
        write_json(DIR / "shards" / f"{set_name}_{round_}_{k}.json", {"shard": k, "items": rows})
    write_json(DIR / f"shards_{set_name}_{round_}.json", {"n": n, "owner": owner, "double_judged": doubles})
    return {"pairs": len(items), "shards": n, "double_judged": doubles, "sizes": [len(s) for s in shards]}


JUDGE_SANDBOX = Path.home() / ".cache" / "mao" / "artifacts" / "w9" / "judge_rel"
JUDGE_INSTRUCTIONS = """# Blind relevance judging (W7-S1 METRICS protocol)

Each item is a biomedical QUESTION, the CLAIM each hop of its answer requires, one DOCUMENT id, and up to
three passages of that document. You do not know where the document came from. Decide, from the passage
texts only, which hops (if any) the document SUPPORTS: a passage supports hop h if it states hop h's claim
(paraphrase is fine; a passage that only mentions the topic does not support it).

Write one JSON line per item to the verdicts file you are told to write:
{"question_id": "...", "doc_id": "...", "supports_hops": [1, 2] or [], "supporting_chunk_ids": ["c2_..."], "note": "..."}

supporting_chunk_ids lists the passages that state a supported hop's claim. Judge strictly from the texts; no
outside knowledge beyond knowing what words mean. Exactly one line per (question_id, doc_id) item.
"""


def sandbox(set_name: str, round_: str = "r1") -> dict[str, Any]:
    """Copy each shard to the isolated judge directory with the fixed instructions (no arm, no system detail)."""
    meta = json.loads((DIR / f"shards_{set_name}_{round_}.json").read_text(encoding="utf-8"))
    JUDGE_SANDBOX.mkdir(parents=True, exist_ok=True)
    (JUDGE_SANDBOX / "INSTRUCTIONS.md").write_text(JUDGE_INSTRUCTIONS, encoding="utf-8", newline="\n")
    for k in range(meta["n"]):
        shard_doc = json.loads((DIR / "shards" / f"{set_name}_{round_}_{k}.json").read_text(encoding="utf-8"))
        (JUDGE_SANDBOX / f"{set_name}_{round_}_{k}.json").write_text(json.dumps(shard_doc, ensure_ascii=False, indent=1),
                                                            encoding="utf-8", newline="\n")
    return {"set": set_name, "shards": meta["n"], "dir": str(JUDGE_SANDBOX)}


def collect(set_name: str, round_: str = "r1") -> dict[str, Any]:
    """Copy finished judge verdict files from the sandbox into the residual record (judge_<set>_<k>.jsonl)."""
    meta = json.loads((DIR / f"shards_{set_name}_{round_}.json").read_text(encoding="utf-8"))
    copied = []
    for k in range(meta["n"]):
        src = JUDGE_SANDBOX / f"verdicts_{set_name}_{round_}_{k}.jsonl"
        if src.exists():
            (DIR / f"judge_{set_name}_{round_}_{k}.jsonl").write_text(src.read_text(encoding="utf-8"), encoding="utf-8",
                                                              newline="\n")
            copied.append(k)
    return {"set": set_name, "copied": copied}


def _kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def merge(set_name: str, round_: str = "r1") -> dict[str, Any]:
    items = json.loads((DIR / f"pool_{set_name}_{round_}.json").read_text(encoding="utf-8"))["items"]
    meta = json.loads((DIR / f"shards_{set_name}_{round_}.json").read_text(encoding="utf-8"))
    owner = meta["owner"]
    hops = {(i["question_id"], i["doc_id"]): [h["hop"] for h in i["hops"]] for i in items}
    verdicts: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for k in range(meta["n"]):
        path = DIR / f"judge_{set_name}_{round_}_{k}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
            if line.strip():
                row = json.loads(line)
                verdicts.setdefault((row["question_id"], row["doc_id"]), {})[k] = row
    missing = [p for p in hops if owner[p[0]] not in verdicts.get(p, {})]
    if missing:
        raise SystemExit(f"{len(missing)} pooled pairs lack the owning judge's verdict, e.g. {missing[:3]}")
    path = DIR / f"{set_name}.jsonl"
    existing = _existing(path)
    added = 0
    with path.open("a", encoding="utf-8", newline="\n") as out:
        for pair in sorted(hops):
            if pair in existing:
                continue
            row = verdicts[pair][owner[pair[0]]]
            out.write(json.dumps({"question_id": pair[0], "doc_id": pair[1],
                                  "supports_hops": sorted(int(h) for h in row.get("supports_hops") or []),
                                  "supporting_chunk_ids": row.get("supporting_chunk_ids") or []}) + "\n")
            added += 1
    a_hop, b_hop, a_rel, b_rel = [], [], [], []
    for pair, by in sorted(verdicts.items()):
        if len(by) < 2:
            continue
        first, second = (by[k] for k in sorted(by, key=lambda k: k != owner[pair[0]])[:2])
        s1 = {int(h) for h in first.get("supports_hops") or []}
        s2 = {int(h) for h in second.get("supports_hops") or []}
        for h in hops[pair]:
            a_hop.append(h in s1)
            b_hop.append(h in s2)
        a_rel.append(bool(s1))
        b_rel.append(bool(s2))
    agreement = {"set": set_name, "double_judged_pairs": len(a_rel),
                 "pair_relevance_agreement": round(sum(x == y for x, y in zip(a_rel, b_rel, strict=True)) / len(a_rel), 4)
                 if a_rel else None, "pair_relevance_kappa": _kappa(a_rel, b_rel),
                 "hop_support_kappa": _kappa(a_hop, b_hop),
                 "owner_relevant_rate": round(sum(a_rel) / len(a_rel), 4) if a_rel else None,
                 "rule": "the owning shard's judge is authoritative; the second judge only measures agreement"}
    write_json(DIR / f"agreement_{set_name}_{round_}.json", agreement)
    return {"added": added, **agreement}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("select", "pool", "shard", "sandbox", "collect", "merge"))
    parser.add_argument("--set", choices=("w9", "w7s1"), default="w9")
    parser.add_argument("--shards", type=int, default=20)
    parser.add_argument("--round", dest="round_", default="r1")
    args = parser.parse_args(argv)
    steps = {"select": select, "pool": lambda: pool(args.set, args.round_), "shard": lambda: shard(args.set, args.shards, args.round_),
             "sandbox": lambda: sandbox(args.set, args.round_), "collect": lambda: collect(args.set, args.round_),
             "merge": lambda: merge(args.set, args.round_)}
    print(json.dumps(steps[args.step](), indent=1, sort_keys=True, default=str)[:4000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
