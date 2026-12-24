"""W9 mention extraction and linking, one DOCUMENT at a time (deterministic).

Spans: the W7-S1 union of scispaCy ``en_ner_bc5cdr_md`` and the longest-match dictionary matcher (same
overlap rule). Linking, in order:

1. **abbreviation**: a surface the document defines - ``long form (SF)`` in running text, or an entry of an
   ``Abbreviations:`` list - links ONLY through its long form; the surface's own lexicon entries are never
   used (``AIS`` defined as acute ischaemic stroke cannot become androgen insensitivity syndrome);
2. **undefined short acronym**: a surface of <= 3 characters the document does not define is refused;
3. **generic**: a declared generic surface (``lexicon.GENERIC_SURFACES``) is refused;
4. otherwise the lexicon's candidates (NER spans type-filtered as in W7-S1), resolved by
   :meth:`Lexicon.resolve`;
5. **context disambiguation**: an ambiguous mention resolves to the single candidate id that the same
   document links unambiguously elsewhere; otherwise it stays refused.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from mao.rag.chunking import sentence_spans
from mao.rag.graph_w7s1.extract import NER_COMPATIBLE, NER_MODEL, Mention, _dictionary_spans, ner_model, ner_spans_for
from mao.rag.graph_w7s1.lexicon import Entry, Lexicon, normalise
from mao.rag.graph_w9.lexicon import GENERIC_SURFACES

EXTRACTOR_VERSION = "mao.w9.extract/1.0.0"
SHORT_MAX = 3
_PAREN = re.compile(r"\(([A-Za-z][A-Za-z0-9\-]{1,9})\)")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-]*")
_ABBREV_LIST = re.compile(r"\bAbbreviations?\s*[:.]", re.I)
_LIST_ITEM = re.compile(r"^\s*([A-Za-z][A-Za-z0-9\-]{1,9})\s*(?:=|:|,)?\s+(.{3,120}?)\s*$")


def _letters(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _matches(short: str, long_form: str) -> bool:
    """Schwartz-Hearst style: same first letter, and the short form's letters occur in order in the long form."""
    s, words = _letters(short), long_form.split()
    if not s or not words or words[0][:1].lower() != s[0]:
        return False
    rest = iter(_letters(long_form))
    return all(ch in rest for ch in s)


def _long_form(before: str, short: str) -> str | None:
    words = _WORD.findall(before)
    limit = min(len(_letters(short)) + 5, 2 * len(_letters(short)), len(words))
    for k in range(1, limit + 1):
        candidate = " ".join(words[-k:])
        if len(words[-k:]) >= 1 and _matches(short, candidate):
            return candidate
    return None


def definitions(texts: Sequence[str]) -> dict[str, str]:
    """Short form -> long form for one document (first definition in document order wins)."""
    found: dict[str, str] = {}
    for text in texts:
        for m in _PAREN.finditer(text):
            short = m.group(1)
            if not any(ch.isupper() for ch in short) or short in found:
                continue
            long_form = _long_form(text[max(0, m.start() - 160):m.start()], short)
            if long_form:
                found[short] = long_form
        for hit in _ABBREV_LIST.finditer(text):
            for item in re.split(r"[;,]", text[hit.end():hit.end() + 2000]):
                lm = _LIST_ITEM.match(item)
                if lm and any(ch.isupper() for ch in lm.group(1)) and lm.group(1) not in found \
                        and _matches(lm.group(1), lm.group(2)):
                    found[lm.group(1)] = lm.group(2)
    return found


def _sentence_of(offset: int, spans: Sequence[tuple[int, int]]) -> int:
    for index, (left, right) in enumerate(spans):
        if left <= offset < right:
            return index
    return max(0, len(spans) - 1)


def _lookup(lexicon: Lexicon, surface: str) -> list[Entry]:
    found = lexicon.lookup(surface)
    if not found and surface.endswith("s") and len(surface) > 4:
        found = lexicon.lookup(surface[:-1])
    return found


def candidates_for(surface: str, defined: Mapping[str, str], lexicon: Lexicon, ner_label: str | None
                   ) -> tuple[list[Entry], str]:
    """(candidates, rule) for one mention, before resolution."""
    if surface in defined:
        return _lookup(lexicon, defined[surface]), "abbreviation"
    if len(surface) <= SHORT_MAX:
        return [], "short_undefined"
    if normalise(surface) in GENERIC_SURFACES:
        return [], "generic"
    cands = _lookup(lexicon, surface)
    if ner_label is not None:
        cands = [c for c in cands if c.entity_type in NER_COMPATIBLE.get(ner_label, frozenset())]
    return cands, "lexicon"


def extract_document(passages: Sequence[Mapping[str, Any]], lexicon: Lexicon,
                     ner_spans: Mapping[str, Sequence[tuple[int, int, str]]]) -> dict[str, list[Mention]]:
    """Mentions per chunk_id for the passages of ONE document (in document order)."""
    defined = definitions([p["text"] for p in passages])
    pending: list[tuple[str, int, int, str, str | None, list[Entry], int]] = []
    for p in passages:
        text, spans = p["text"], ner_spans.get(p["chunk_id"], ())
        sentences = sentence_spans(text)
        raw: list[tuple[int, int, str, str | None]] = [(s, e, "dict", None) for s, e, _ in
                                                       _dictionary_spans(text, lexicon)]
        raw += [(s, e, "ner", label) for s, e, label in spans if label in NER_COMPATIBLE]
        raw += [(m.start(), m.end(), "abbrev", None) for short in defined
                for m in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(short)}(?![A-Za-z0-9])", text)]
        raw.sort(key=lambda r: (-(r[1] - r[0]), {"dict": 0, "abbrev": 1, "ner": 2}[r[2]], r[0]))
        taken: list[tuple[int, int, str, str | None]] = []
        for span in raw:
            if all(span[1] <= t[0] or span[0] >= t[1] for t in taken):
                taken.append(span)
        labels = {(s, e): label for s, e, label in spans}
        for start, end, source, ner_label in sorted(taken, key=lambda r: r[0]):
            ner_label = ner_label or labels.get((start, end))
            surface = text[start:end]
            cands, _ = candidates_for(surface, defined, lexicon, None if source != "ner" else ner_label)
            both = source == "dict" and (start, end) in labels
            pending.append((p["chunk_id"], start, end, "dict+ner" if both else source, ner_label, cands,
                            _sentence_of(start, sentences)))
    resolved: list[tuple[Entry | None, bool]] = [lexicon.resolve(c[5]) for c in pending]
    doc_linked = {e.canonical_id for e, _ in resolved if e is not None}
    out: dict[str, list[Mention]] = {p["chunk_id"]: [] for p in passages}
    text_of = {p["chunk_id"]: p["text"] for p in passages}
    for (chunk, start, end, source, ner_label, cands, sentence), (entry, ambiguous) in zip(pending, resolved,
                                                                                           strict=True):
        if entry is None and ambiguous:
            in_doc = sorted({c.canonical_id for c in cands} & doc_linked)
            if len(in_doc) == 1:
                entry = next(c for c in cands if c.canonical_id == in_doc[0])
                ambiguous = False
        out[chunk].append(Mention(start, end, text_of[chunk][start:end], source, ner_label,
                                  entry.canonical_id if entry else None, entry.entity_type if entry else None,
                                  bool(ambiguous and entry is None), sentence))
    return out


__all__ = ["EXTRACTOR_VERSION", "NER_MODEL", "SHORT_MAX", "candidates_for", "definitions", "extract_document",
           "ner_model", "ner_spans_for"]
