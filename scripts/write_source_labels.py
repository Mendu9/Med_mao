"""Write ``mao/data/source_labels.json``: year, article type and PMID of every article the library serves (P11 2.2).

Reads the pinned corpus artifact's own NCBI metadata, ``provenance.json``, and its ``exclusions.json`` (the articles
left out of the served library). Both are gitignored build outputs; pass their directory. Nothing is fetched.

    python scripts/write_source_labels.py build/corpus_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mao.rag.source_labels import LABELS_PATH, SCHEMA  # noqa: E402


def labels(provenance: dict, exclusions: list) -> dict:
    """The label file's content for the served articles: provenance minus exclusions."""
    excluded = {str(row.get("pmcid")) for row in exclusions}
    articles = {}
    for pmcid, doc in sorted(provenance["documents"].items()):
        if pmcid in excluded:
            continue
        articles[pmcid] = {"year": str(doc.get("year") or ""), "type": str(doc.get("article_type") or ""),
                           "pmid": str(doc.get("pmid") or "")}
    return {"schema": SCHEMA,
            "source": "the corpus artifact's NCBI provenance.json, less exclusions.json (scripts/write_source_labels.py)",
            "articles": articles}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_dir", type=Path)
    parser.add_argument("--out", type=Path, default=LABELS_PATH)
    args = parser.parse_args(argv)
    provenance = json.loads((args.corpus_dir / "provenance.json").read_text(encoding="utf-8"))
    exclusions = json.loads((args.corpus_dir / "exclusions.json").read_text(encoding="utf-8"))
    data = labels(provenance, exclusions)
    args.out.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                        newline="\n")
    print(f"{len(data['articles'])} articles labelled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
