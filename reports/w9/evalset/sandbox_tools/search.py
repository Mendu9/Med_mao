"""Neutral read-only text search over the passage export (passages.jsonl).

usage: python search.py "<python regex>" [--max N] [--doc DOC_ID] [--ctx CHARS] [--count]
Case-insensitive. Prints chunk_id, doc_id, section and the text around each match.
--count prints only the number of matching passages and documents.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--max", type=int, default=25)
    ap.add_argument("--doc", default=None)
    ap.add_argument("--ctx", type=int, default=160)
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    rx = re.compile(a.pattern, re.IGNORECASE)
    n = 0
    docs = set()
    with open(HERE / "passages.jsonl", encoding="utf-8") as fh:
        for line in fh:
            p = json.loads(line)
            if a.doc and p["doc_id"] != a.doc:
                continue
            m = rx.search(p["text"])
            if not m:
                continue
            n += 1
            docs.add(p["doc_id"])
            if a.count or n > a.max:
                continue
            s, e = max(0, m.start() - a.ctx), min(len(p["text"]), m.end() + a.ctx)
            sys.stdout.write(f"{p['chunk_id']}  {p['doc_id']}  [{p['section']}]\n   ...{p['text'][s:e]}...\n")
    sys.stdout.write(f"== {n} passages in {len(docs)} documents match\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
