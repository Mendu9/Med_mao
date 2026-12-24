"""P11 2.1: articles never used as evidence (``mao/data/withheld_articles.json``), each with its reason.

Library passages are filtered after retrieval, on whichever tier served (``mao.rag.retrieval.serving``); PubMed
results are checked by PMID with the same list (:func:`reason_for`, :func:`drop`). Each entry carries its reason,
where it was found and when. A list that cannot be read is an outage, never "nothing withheld": retrieval refuses
rather than serving unfiltered.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

SCHEMA = "mao.rag.withheld/1.0.0"
LIST_PATH = Path(__file__).resolve().parents[1] / "data" / "withheld_articles.json"
ARTICLE_ID = re.compile(r"PMC\d+")
#: Any PMCID in free text, any case, and a PMID written as ``pubmed:<n>`` or ``PMID <n>``.
_PMCID_IN = re.compile(r"PMC(\d+)", re.IGNORECASE)
_PMID_IN = re.compile(r"(?:pubmed|pmid)\s*:?\s*(\d{1,9})\b", re.IGNORECASE)
_PMCID = re.compile(r"\APMC(\d+)\Z", re.IGNORECASE)
_PMID = re.compile(r"\A(?:PMID:?\s*)?(\d{1,9})\Z", re.IGNORECASE)


class WithheldListError(ValueError):
    """The list is missing, malformed or of another schema."""


@dataclass(frozen=True)
class Entry:
    reason: str
    source: str
    checked: str
    pmid: str = ""


def normalise(article_id: object) -> str:
    """``PMC123`` for a PMCID, the bare digits for a PMID, ``""`` for anything else."""
    text = str(article_id or "").strip()
    if match := _PMCID.match(text):
        return f"PMC{match[1]}"
    if match := _PMID.match(text):
        return match[1]
    return ""


@lru_cache(maxsize=1)
def entries() -> dict[str, Entry]:
    """PMCID -> its entry. Raises :class:`WithheldListError` on any list it cannot trust."""
    try:
        data = json.loads(LIST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WithheldListError(f"the withheld list cannot be read ({type(exc).__name__})") from None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("articles"), list):
        raise WithheldListError("the withheld list is not of its declared schema")
    found: dict[str, Entry] = {}
    for item in data["articles"]:
        if not isinstance(item, dict):
            raise WithheldListError("a withheld entry is not an object")
        article = str(item.get("id") or "")
        fields = [str(item.get(name) or "").strip() for name in ("reason", "source", "checked")]
        pmid = str(item.get("pmid") or "").strip()
        if not ARTICLE_ID.fullmatch(article) or not all(fields) or (pmid and not pmid.isdigit()):
            raise WithheldListError("a withheld entry lacks its id, reason, source or date")
        found[article] = Entry(*fields, pmid=pmid)
    return found


@lru_cache(maxsize=1)
def _by_any_id() -> dict[str, Entry]:
    table = dict(entries())
    table.update({entry.pmid: entry for entry in entries().values() if entry.pmid})
    return table


def reason_for(article_id: object) -> str | None:
    """Why the article with this PMCID or PMID is withheld, or None if it is not."""
    entry = _by_any_id().get(normalise(article_id))
    return entry.reason if entry else None


def article_of(chunk: Any) -> str:
    """The article a result belongs to: its ``pmid``, else a PMCID in ``doc_id`` or ``source``; ``""`` if none."""
    item = chunk or {}
    pmid = normalise(item.get("pmid"))
    if pmid:
        return pmid
    for key in ("doc_id", "source"):
        match = ARTICLE_ID.search(str(item.get(key) or ""))
        if match:
            return match[0]
    return ""


def articles_of(chunk: Any) -> set[str]:
    """Every id a result carries: its ``pmid``, and any PMCID or written-out PMID in ``doc_id`` or ``source``."""
    item = chunk or {}
    ids = {normalise(item.get("pmid"))}
    for key in ("doc_id", "source"):
        text = str(item.get(key) or "")
        ids.update(f"PMC{number}" for number in _PMCID_IN.findall(text))
        ids.update(_PMID_IN.findall(text))
    return ids - {""}


def is_withheld(chunk: Any) -> bool:
    """Whether any id *chunk* carries (see :func:`articles_of`) is on the list. Raises `WithheldListError`."""
    return bool(articles_of(chunk) & _by_any_id().keys())


def drop(chunks: Iterable[Any]) -> list[Any]:
    """*chunks* (library passages or PubMed results) without any from a withheld article, order kept.

    A result is dropped if any id it carries is listed, so an entry known by one id still catches a
    result that also carries the other."""
    table = _by_any_id()
    return [chunk for chunk in chunks if not articles_of(chunk) & table.keys()]


def clear_cache() -> None:
    entries.cache_clear()
    _by_any_id.cache_clear()


__all__ = ["ARTICLE_ID", "Entry", "LIST_PATH", "SCHEMA", "WithheldListError", "article_of", "clear_cache", "drop",
           "articles_of", "entries", "is_withheld", "normalise", "reason_for"]
