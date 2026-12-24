"""W7-S1: blind pooled relevance judging - sharding, double-judging and merge (METRICS rule).

``shard``  splits a pool (judgments/pool.json or pool_round2.json) into N shards by question (arm
           identity is already withheld); a seeded 20% of each shard's pairs is copied into the NEXT
           shard so a second, independent judge labels it (inter-judge agreement).
``merge``  reads judgments/judge_<round>_<k>.jsonl, keeps the OWNING shard's verdict per pair, appends
           them to judgments/judgments.jsonl (never overwriting an existing pair) and writes the
           agreement on the double-judged pairs (hop-level Cohen's kappa and exact agreement).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w7s1_common import OUT, SEED, write_json  # noqa: E402

DIR = OUT / "judgments"
DOUBLE = 0.2


def _pool(round_: str) -> list[dict[str, Any]]:
    name = "pool.json" if round_ == "r1" else "pool_round2.json"
    return json.loads((DIR / name).read_text(encoding="utf-8"))["items"]


def shard(round_: str, n: int) -> dict[str, Any]:
    items = _pool(round_)
    questions = sorted({i["question_id"] for i in items})
    owner = {q: k % n for k, q in enumerate(questions)}
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for item in items:
        shards[owner[item["question_id"]]].append({**item, "owner": owner[item["question_id"]]})
    rng = random.Random(f"{SEED}:{round_}")
    doubles = 0
    for k in range(n):
        own = [i for i in shards[k] if i["owner"] == k]
        for item in rng.sample(own, round(DOUBLE * len(own))):
            shards[(k + 1) % n].append(item)
            doubles += 1
    out = DIR / "shards"
    out.mkdir(parents=True, exist_ok=True)
    for k, rows in enumerate(shards):
        rows.sort(key=lambda i: (i["question_id"], i["doc_id"]))
        write_json(out / f"{round_}_{k}.json", {"shard": k, "items": [{x: v for x, v in i.items() if x != "owner"}
                                                                        for i in rows]})
    return {"pairs": len(items), "shards": n, "double_judged": doubles, "sizes": [len(s) for s in shards]}


def _kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None  # undefined when both judges use one label


def merge(round_: str, n: int) -> dict[str, Any]:
    items = _pool(round_)
    questions = sorted({i["question_id"] for i in items})
    owner = {q: k % n for k, q in enumerate(questions)}
    hops = {(i["question_id"], i["doc_id"]): [h["hop"] for h in i["hops"]] for i in items}
    verdicts: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for k in range(n):
        for line in (DIR / f"judge_{round_}_{k}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                verdicts.setdefault((row["question_id"], row["doc_id"]), {})[k] = row
    missing = [p for p in hops if owner[p[0]] not in verdicts.get(p, {})]
    if missing:
        raise SystemExit(f"{len(missing)} pooled pairs lack the owning judge's verdict, e.g. {missing[:3]}")
    path = DIR / "judgments.jsonl"
    existing = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing.add((row["question_id"], row["doc_id"]))
    added = 0
    with path.open("a", encoding="utf-8", newline="\n") as out:
        for pair in sorted(hops):
            if pair in existing:
                continue
            row = verdicts[pair][owner[pair[0]]]
            out.write(json.dumps({"question_id": pair[0], "doc_id": pair[1], "round": round_,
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
    agreement = {"round": round_, "double_judged_pairs": len(a_rel),
                 "pair_relevance_agreement": round(sum(x == y for x, y in zip(a_rel, b_rel, strict=True)) / len(a_rel), 4)
                 if a_rel else None,
                 "pair_relevance_kappa": _kappa(a_rel, b_rel), "hop_support_kappa": _kappa(a_hop, b_hop),
                 "owner_relevant_rate": round(sum(a_rel) / len(a_rel), 4) if a_rel else None,
                 "rule": "the owning shard's judge is authoritative; the second judge only measures agreement"}
    write_json(DIR / f"agreement_{round_}.json", agreement)
    return {"added": added, **agreement}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("shard", "merge"))
    parser.add_argument("--round", dest="round_", choices=("r1", "r2"), default="r1")
    parser.add_argument("--shards", type=int, default=7)
    args = parser.parse_args(argv)
    result = shard(args.round_, args.shards) if args.step == "shard" else merge(args.round_, args.shards)
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
