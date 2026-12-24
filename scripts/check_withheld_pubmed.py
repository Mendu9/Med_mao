"""Recheck the library against PubMed for retractions and Expressions of Concern (P11 2.1). Run by hand before each
release; it is never run by the app or the test suite.

It sends PubMed article ids (PMIDs) and nothing else, in batches, to NCBI E-utilities ``efetch``, paced to NCBI's three
requests a second. An article is flagged when its record carries ``RetractionIn`` or ``ExpressionOfConcernIn``, or the
publication type "Retracted Publication"; a PMID PubMed does not return is reported, never passed. Articles without a
PMID are listed for a check by hand. The withheld list is not edited: add what it reports to
``mao/data/withheld_articles.json`` with its reason, by hand.

    python scripts/check_withheld_pubmed.py            # prints a JSON report
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH = 200
_FLAGS = {"RetractionIn": "retraction", "ExpressionOfConcernIn": "expression of concern"}


def _efetch(pmids: Sequence[str]) -> bytes:
    """One efetch of *pmids*: the ids are the only thing sent."""
    query = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
    with urllib.request.urlopen(f"{EFETCH}?{query}", timeout=60) as response:  # noqa: S310 - fixed https host
        return response.read()


def flagged(pmids: Iterable[str], *, fetch: Callable[[Sequence[str]], bytes] = _efetch,
            batch: int = BATCH, pause: float = 0.0) -> dict[str, list[str]]:
    """PMID -> its flags, for every PMID that has one (or that PubMed did not return)."""
    ids = [str(p).strip() for p in pmids]
    if not all(p.isdigit() for p in ids):
        raise ValueError("only numeric PMIDs are sent")
    found: dict[str, list[str]] = {}
    for start in range(0, len(ids), batch):
        chunk = ids[start:start + batch]
        root = ET.fromstring(fetch(chunk))
        returned = set()
        for article in root.iter("PubmedArticle"):
            pmid = (article.findtext("MedlineCitation/PMID") or "").strip()
            returned.add(pmid)
            flags = sorted({_FLAGS[c.get("RefType", "")] for c in article.iter("CommentsCorrections")
                            if c.get("RefType") in _FLAGS})
            if any((t.text or "").strip() == "Retracted Publication" for t in article.iter("PublicationType")):
                flags = sorted(set(flags) | {"retraction"})
            if flags:
                found[pmid] = flags
        for pmid in chunk:
            if pmid not in returned:
                found[pmid] = ["not returned by PubMed"]
        if pause:
            time.sleep(pause)
    return found


def report(rows: Mapping[str, Mapping[str, str]], found: Mapping[str, list[str]],
           withheld_pmids: set[str]) -> dict[str, object]:
    by_pmid = {str(row.get("pmid")): pmcid for pmcid, row in rows.items() if row.get("pmid")}
    return {
        "checked": len(by_pmid),
        "new": {by_pmid[p]: flags for p, flags in sorted(found.items()) if p in by_pmid and p not in withheld_pmids},
        "already_withheld": sorted(by_pmid[p] for p in found if p in by_pmid and p in withheld_pmids),
        "no_pmid_check_by_hand": sorted(pmcid for pmcid, row in rows.items() if not row.get("pmid")),
    }


def main() -> int:
    from mao.rag import withheld
    from mao.rag.source_labels import LABELS_PATH

    rows = json.loads(LABELS_PATH.read_text(encoding="utf-8"))["articles"]
    pmids = sorted({str(row["pmid"]) for row in rows.values() if row.get("pmid")})
    found = flagged(pmids, pause=0.34)
    held = {entry.pmid for entry in withheld.entries().values() if entry.pmid}
    print(json.dumps(report(rows, found, held), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
