"""The library section of the public demo: up to three passages, verbatim, that reach the closeness floor.

The passages are the ones `mao.rag.evidence_bundle.build_bundle` selects (local, lexical, sentence-aligned) from
what the promoted retrieval package returns. Closeness is the cosine similarity of the question and the passage under
the pinned local embedding model, the one the index was built with: retrieval's own fused score is relative to the
other candidates for the same question, so it cannot say how close a passage is. No model provider is called.

`CLOSENESS_FLOOR` was set on the development questions of P04F to P04I only, never on P11's release questions: see
`reports/P04_RELEASE/P04J_RECORD_2026-12-13.md` for the value's derivation.
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from mao.rag import withheld
from mao.rag.source_labels import UNKNOWN_KIND, source_label

logger = logging.getLogger(__name__)
_PMCID = re.compile(r"PMC(\d+)", re.IGNORECASE)

#: Set on the P04F-P04I development questions (P04J record): the 95th percentile of the closeness of a passage
#: selected for one of those questions to each of the other questions (0.4239 over 14,976 pairs; 64% of the passages
#: selected for their own question reach it).
CLOSENESS_FLOOR = 0.424
MAX_PASSAGES = 3


class LibraryUnavailable(Exception):
    """Retrieval could not serve this question. Carries no text."""


@dataclass(frozen=True)
class Passage:
    text: str
    source_line: str
    closeness: float


def passages(query: str, *, retrieve: Callable[[str], Sequence[Any]] | None = None,
             embed: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None) -> list[Passage]:
    """The passages to show for *query*, closest first. Raises `LibraryUnavailable`; `EgressRefused` propagates."""
    from mao.trust.egress.gateway import EgressRefused

    try:
        # P11 M-2: retrieval's seam drops withheld articles already; checked again on what is shown. An unreadable
        # list is a retrieval failure (the fixed line), never an unfiltered result.
        chunks = [c for c in (retrieve or _retrieve)(query) if not withheld.is_withheld(_ids(c))]
        candidates = _candidates(query, chunks)
        if not candidates:
            return []
        vectors = list((embed or _embed)([query, *(c.text for c in candidates)]))
    except EgressRefused:
        raise
    except Exception as exc:  # noqa: BLE001 - every retrieval failure is the one fixed line
        logger.error("public library search failed: %s", type(exc).__name__)
        raise LibraryUnavailable(type(exc).__name__) from None
    question = vectors[0]
    scored = [(closeness(question, v), c) for v, c in zip(vectors[1:], candidates)]
    kept = sorted((s for s in scored if s[0] >= CLOSENESS_FLOOR), key=lambda s: -s[0])[:MAX_PASSAGES]
    return [Passage(text=c.text, source_line=_line(c), closeness=round(score, 4)) for score, c in kept]


def closeness(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _candidates(query: str, chunks: Sequence[Any]) -> list[Any]:
    from mao.rag.evidence_bundle import CORPUS, build_bundle

    return [e for e in build_bundle(query, chunks) if e.trust_tier == CORPUS and e.text.strip()]


def _line(evidence: Any) -> str:
    """Year and kind, title, licence and link, from the source registry and code only (the quote path's source line)."""
    from mao.agents.quoted_answer import _source_line

    metadata = evidence.metadata or {}
    # The first PMCID in any of the ids, whatever form they take (a bare id, a chunk id or a PMC URL).
    found = (_PMCID.search(str(text or "")) for text in (evidence.source_id, metadata.get("doc_id"),
                                                           metadata.get("source")))
    article = next((f"PMC{m[1]}" for m in found if m), "")
    # P11 M-2: "<year> · <kind>" from the library's labels, the chunk's own year where the article is not listed.
    label = f"({shown_label(source_label(article, year=metadata.get('year')))})"
    return _source_line(label, evidence).strip()


def shown_label(label: str) -> str:
    """A "<year> · <kind>" label as a visitor reads it: a kind that is not known is left out (A33), the year stays."""
    return label.removesuffix(f" · {UNKNOWN_KIND}")


def _ids(chunk: Any) -> dict[str, Any]:
    """The ids a retrieved chunk carries, for the withheld check."""
    return dict(getattr(chunk, "metadata", None) or {})


def _retrieve(query: str) -> Sequence[Any]:
    from mao.rag.retrieval.pipeline import retrieve

    return retrieve(query)


def _embed(texts: Sequence[str]) -> Sequence[Sequence[float]]:
    from mao.rag.embedder import embed_texts

    return embed_texts(list(texts))
