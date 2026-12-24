"""P11 2.2: a source's year and kind, shown beside it. Taken from data, never guessed.

* A library article (PMCID, or a PMID the library holds): ``mao/data/source_labels.json``, written by
  ``scripts/write_source_labels.py`` from the corpus artifact's own NCBI provenance (``article-type`` and year).
* A PubMed result: the year and publication types PubMed returned with it.

Kinds are ``trial``, ``review``, ``case report`` and ``conference abstract``. Anything else, or more than one of them,
is ``kind unknown``: the library's "research-article" covers trials and much else, so it is never called a trial.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from mao.rag.withheld import normalise

SCHEMA = "mao.rag.source_labels/1.0.0"
LABELS_PATH = Path(__file__).resolve().parents[1] / "data" / "source_labels.json"
UNKNOWN_YEAR = "year unknown"
UNKNOWN_KIND = "kind unknown"

#: The library's JATS ``article-type`` -> kind. Types not listed are ``kind unknown``.
LIBRARY_KINDS = {
    "review-article": "review",
    "systematic-review": "review",
    "case-report": "case report",
    "abstract": "conference abstract",   # in this library, the six ESOC 2026 congress abstracts
}

#: PubMed publication type -> kind.
_PUBMED_KINDS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\A(?:Randomized Controlled Trial|Controlled Clinical Trial|Pragmatic Clinical Trial|"
                r"Equivalence Trial|Adaptive Clinical Trial|Clinical Trial(?:, Phase [IV]+)?)\Z"), "trial"),
    (re.compile(r"\A(?:Review|Systematic Review|Meta-Analysis|Scoping Review)\Z"), "review"),
    (re.compile(r"\ACase Reports\Z"), "case report"),
    (re.compile(r"\A(?:Practice Guideline|Guideline)\Z"), "guideline"),
    (re.compile(r"\A(?:Congress|Meeting Abstract)\Z"), "conference abstract"),
)
_YEAR = re.compile(r"\A(?:19|20)\d\d\Z")


@lru_cache(maxsize=1)
def _library() -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """(PMCID -> row, PMID -> PMCID). A missing or foreign file labels nothing, so every source reads unknown."""
    try:
        data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, {}
    if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("articles"), dict):
        return {}, {}
    rows = {str(k): v for k, v in data["articles"].items() if isinstance(v, dict)}
    return rows, {str(v.get("pmid")): k for k, v in rows.items() if v.get("pmid")}


def _year(value: object) -> str:
    text = str(value).strip() if isinstance(value, (str, int)) and not isinstance(value, bool) else ""
    return text if _YEAR.match(text) else UNKNOWN_YEAR


#: When a record carries types of more than one kind, the most specific one names it: a guideline that is also a
#: systematic review is a guideline; a meta-analysis of trials is a review; a case report with a literature review
#: is a case report (P11 review LOW-2).
_PRECEDENCE = ("guideline", "case report", "review", "trial", "conference abstract")


def pubmed_kind(publication_types: Iterable[object]) -> str:
    """The kind for PubMed publication types: the most specific match, else ``kind unknown``."""
    kinds = {kind for value in publication_types or () for pattern, kind in _PUBMED_KINDS
             if pattern.match(str(value).strip())}
    return next((kind for kind in _PRECEDENCE if kind in kinds), UNKNOWN_KIND)


def source_label(article_id: object, *, year: object = None, publication_types: Iterable[object] | None = None) -> str:
    """``"<year> · <kind>"`` for a PMCID or PMID. Pass PubMed's year and types for a PubMed result."""
    rows, by_pmid = _library()
    article = normalise(article_id)
    if publication_types is not None:
        return f"{_year(year)} · {pubmed_kind(publication_types)}"
    row = rows.get(article) or rows.get(by_pmid.get(article, ""))
    if row is None:
        return f"{_year(year)} · {UNKNOWN_KIND}"
    return f"{_year(row.get('year'))} · {LIBRARY_KINDS.get(str(row.get('type')), UNKNOWN_KIND)}"


__all__ = ["LABELS_PATH", "LIBRARY_KINDS", "SCHEMA", "UNKNOWN_KIND", "UNKNOWN_YEAR", "pubmed_kind", "source_label"]
