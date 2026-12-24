"""W7-S1 graph candidate: deterministic mention extraction and linking over one passage.

Two extractors, united: scispaCy ``en_ner_bc5cdr_md`` (CHEMICAL, DISEASE) and a longest-match
dictionary matcher over the pinned lexicon. Overlaps keep the longer span (ties: dictionary before
NER, then earlier start). Linking: the lexicon's candidates for the surface as written (NER spans
are type-filtered: CHEMICAL -> drug, DISEASE -> disease/phenotype), resolved by
:meth:`Lexicon.resolve`; an ambiguous surface is kept as a mention and REFUSED a link. Sentences come
from the repository's ``regex-abbrev-v1`` splitter (``mao.rag.chunking.sentence_spans``).
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from mao.rag.chunking import sentence_spans
from mao.rag.graph_w7s1.lexicon import MAX_NGRAM, Lexicon

EXTRACTOR_VERSION = "mao.w7s1.extract/1.0.0"
NER_MODEL = "en_ner_bc5cdr_md"
NER_COMPATIBLE: dict[str, frozenset[str]] = {
    "CHEMICAL": frozenset({"drug"}),
    "DISEASE": frozenset({"disease", "phenotype"}),
}
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’]*")


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    surface: str
    source: str  # "dict" | "ner" | "dict+ner"
    ner_label: str | None
    canonical_id: str | None
    entity_type: str | None
    ambiguous: bool
    sentence: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dictionary_spans(text: str, lexicon: Lexicon) -> list[tuple[int, int, str | None]]:
    tokens = [(m.start(), m.end()) for m in _TOKEN.finditer(text)]
    found: list[tuple[int, int, str | None]] = []
    i = 0
    while i < len(tokens):
        if text[tokens[i][0]:tokens[i][1]].isdigit():
            i += 1
            continue
        for n in range(min(MAX_NGRAM, len(tokens) - i), 0, -1):
            start, end = tokens[i][0], tokens[i + n - 1][1]
            if lexicon.lookup(text[start:end]):
                found.append((start, end, None))
                i += n
                break
        else:
            i += 1
    return found


def _sentence_of(offset: int, spans: Sequence[tuple[int, int]]) -> int:
    for index, (left, right) in enumerate(spans):
        if left <= offset < right:
            return index
    return max(0, len(spans) - 1)


def _link(surface: str, lexicon: Lexicon, ner_label: str | None) -> tuple[str | None, str | None, bool]:
    candidates = lexicon.lookup(surface)
    if not candidates and surface.endswith("s") and len(surface) > 4:
        candidates = lexicon.lookup(surface[:-1])
    if ner_label is not None:
        candidates = [c for c in candidates if c.entity_type in NER_COMPATIBLE.get(ner_label, frozenset())]
    entry, ambiguous = lexicon.resolve(candidates)
    return (entry.canonical_id, entry.entity_type, False) if entry else (None, None, ambiguous)


def extract(text: str, lexicon: Lexicon, ner_spans: Iterable[tuple[int, int, str]]) -> list[Mention]:
    """Mentions in *text*. ``ner_spans`` are (start, end, label) from the NER model on this text."""
    sentences = sentence_spans(text)
    raw: list[tuple[int, int, str, str | None]] = [(s, e, "dict", None) for s, e, _ in _dictionary_spans(text, lexicon)]
    raw += [(s, e, "ner", label) for s, e, label in ner_spans if label in NER_COMPATIBLE]
    raw.sort(key=lambda r: (-(r[1] - r[0]), 0 if r[2] == "dict" else 1, r[0]))
    taken: list[tuple[int, int, str, str | None]] = []
    for span in raw:
        if all(span[1] <= t[0] or span[0] >= t[1] for t in taken):
            taken.append(span)
    labels = {(s, e): label for s, e, label in ner_spans}
    mentions: list[Mention] = []
    for start, end, source, ner_label in sorted(taken, key=lambda r: r[0]):
        ner_label = ner_label or labels.get((start, end))
        both = source == "dict" and (start, end) in labels
        surface = text[start:end]
        canonical, entity_type, ambiguous = _link(surface, lexicon, None if source == "dict" else ner_label)
        mentions.append(Mention(start, end, surface, "dict+ner" if both else source, ner_label, canonical,
                                entity_type, ambiguous, _sentence_of(start, sentences)))
    return mentions


def ner_model() -> Any:
    import spacy

    return spacy.load(NER_MODEL, exclude=["tagger", "parser", "lemmatizer", "attribute_ruler"])


def ner_spans_for(nlp: Any, texts: Sequence[str], batch_size: int = 32) -> list[list[tuple[int, int, str]]]:
    return [[(e.start_char, e.end_char, e.label_) for e in doc.ents] for doc in nlp.pipe(texts, batch_size=batch_size)]


__all__ = ["EXTRACTOR_VERSION", "Mention", "NER_MODEL", "extract", "ner_model", "ner_spans_for"]
