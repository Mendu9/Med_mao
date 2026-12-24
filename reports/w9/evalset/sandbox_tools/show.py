"""Show passages of the export.

usage: python show.py <chunk_id> [<chunk_id> ...]      full text of each passage
       python show.py --doc <DOC_ID>                   list the passages of one document (id, section, first words)
       python show.py --slice <k>                      list the documents of seed slice k (0-7) with titles
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def passages():
    with open(HERE / "passages.jsonl", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "--doc":
        for p in passages():
            if p["doc_id"] == argv[1]:
                print(f"{p['chunk_id']}  [{p['section']}]  {p['text'][:140]}")
        return 0
    if argv[0] == "--slice":
        k = int(argv[1])
        for line in (HERE / "titles.tsv").read_text(encoding="utf-8").splitlines():
            doc, title = line.split("\t", 1)
            if int(hashlib.sha256(doc.encode()).hexdigest(), 16) % 8 == k:
                print(f"{doc}\t{title}")
        return 0
    wanted = set(argv)
    for p in passages():
        if p["chunk_id"] in wanted:
            print(f"== {p['chunk_id']}  {p['doc_id']}  [{p['section']}]\n{p['text']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
