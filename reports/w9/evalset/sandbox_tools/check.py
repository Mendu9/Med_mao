"""Mechanical self-check of a drafts JSONL file (does not judge content).

usage: python check.py out/<file>.jsonl
Checks: JSON per line, required fields, each quote is an exact substring of the cited passage and the
passage belongs to the cited document, relation categories span >= 2 documents with no single
document gold for every hop, OOC has an absence_search and no hops.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RELATION = {"C-DPD", "C-GPT", "C-BDI", "C-MDC", "C-MH"}
CATS = {"C-DPD", "C-GPT", "C-BDI", "C-MDC", "C-SYN", "C-MH", "C-AB", "OOC"}


def main(path: str) -> int:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    needed = set()
    for q in rows:
        for h in q.get("hops") or []:
            for g in h.get("gold") or []:
                needed.add(g.get("chunk_id"))
    idx = {}
    with open(HERE / "passages.jsonl", encoding="utf-8") as fh:
        for line in fh:
            p = json.loads(line)
            if p["chunk_id"] in needed:
                idx[p["chunk_id"]] = p
    bad = 0
    for q in rows:
        probs = []
        cat = q.get("category")
        if cat not in CATS:
            probs.append(f"unknown category {cat}")
        for f in ("question_id", "question", "answer"):
            if not str(q.get(f) or "").strip():
                probs.append(f"missing {f}")
        hops = q.get("hops") or []
        if cat == "OOC":
            if hops:
                probs.append("OOC carries hops")
            if not q.get("absence_search"):
                probs.append("OOC without absence_search")
        else:
            if not hops:
                probs.append("no hops")
            hop_docs = []
            for h in hops:
                ds = set()
                if not h.get("gold"):
                    probs.append(f"hop {h.get('hop')} without gold")
                for g in h.get("gold") or []:
                    p = idx.get(g.get("chunk_id"))
                    if p is None:
                        probs.append(f"hop {h.get('hop')}: unknown chunk_id")
                        continue
                    if p["doc_id"] != g.get("doc_id"):
                        probs.append(f"hop {h.get('hop')}: chunk is in {p['doc_id']} not {g.get('doc_id')}")
                    if not g.get("quote") or g["quote"] not in p["text"]:
                        probs.append(f"hop {h.get('hop')}: quote not an exact substring of {g.get('chunk_id')[:18]}")
                    ds.add(p["doc_id"])
                hop_docs.append(ds)
            if cat in RELATION:
                if len(hops) < 2:
                    probs.append("relation category needs >= 2 hops")
                alld = set().union(*hop_docs) if hop_docs else set()
                if len(alld) < 2:
                    probs.append("needs >= 2 distinct documents")
                elif hop_docs and set.intersection(*hop_docs):
                    probs.append("one document is gold for every hop")
                if not str(q.get("bridge_entity") or "").strip():
                    probs.append("missing bridge_entity")
        if probs:
            bad += 1
            print(q.get("question_id"), "|", "; ".join(probs))
    print(f"== {len(rows)} rows, {bad} with problems")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
