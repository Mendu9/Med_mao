"""Studies from deeper in PubMed's list for a question with few (search 1.3, senior reviewer, 2026-12-26).

Two readers found that about two in three of them bear on the question, against more than four in five of those shown as
results; so they stand under their own heading (`display.RELATED_HEADING`), without their conclusions in the text. The
`READ` closest to the question in words are scored by the same model as the rest, and those at its high floor are shown.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from mao.public_search import pubmed, rerank

#: At most this many are shown.
MOST = 3
#: Texts scored: more found hardly any further study (over 31 questions: 15 studies with 8 or 20 texts, 18 with 40).
READ = 8
#: Words are compared by their first letters ("walking", "walk").
_STEM = 6
_SMALL = frozenset(w[:_STEM] for w in (
    "does the for and with what how are can you people have has than from that this get more much many any who when will "
    "there their they about into really actually good better best help work works study studies").split())


def _words(text: str) -> set[str]:
    return {w[:_STEM] for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def closest(question: str, studies: Sequence[pubmed.Study]) -> list[pubmed.Study]:
    """The `READ` studies whose title, then finding, holds most of the question's words; a shorter title first."""
    asked = _words(question) - _SMALL

    def close(study: pubmed.Study) -> float:
        title = _words(study.title)
        finding = _words(" ".join(text for _, text in study.conclusions or study.abstract))
        return 2 * len(asked & title) + len(asked & finding) - 0.02 * len(title)
    return sorted(studies, key=close, reverse=True)[:READ]


def chosen(question: str, studies: Sequence[pubmed.Study]) -> list[pubmed.Study]:
    """The related studies shown, best first. Raises as `rerank.chosen` does."""
    ranked = rerank.ranked(question, closest(question, studies))
    return [study for study, score in ranked if score >= rerank.HIGH_FLOOR][:MOST]
