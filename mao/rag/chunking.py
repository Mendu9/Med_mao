"""P2-4 candidate chunkers: C2 span chunkers over the canonical Corpus V1 text.

Every chunker here is a **candidate**. Nothing on the ingestion or retrieval
path imports this module: :mod:`mao.rag.chunker` stays the legacy ingestion
chunker, and ``whole-document@1.0.0`` (the span ``(0, char_count)`` minted by
:mod:`mao.rag.retrieval.sparse_corpus`) stays the shipped chunking. Promotion
of a candidate is P2-12, not Wave 4.

What a chunker here is
----------------------
A small frozen config with a :class:`~mao.rag.contracts.ChunkerId` and a
``chunk(document) -> tuple[Chunk, ...]``. A :class:`Chunk` carries its C2
:class:`~mao.rag.contracts.ChunkRef` — minted only through
:meth:`ChunkRef.create` with the document's own ``char_count`` — and, for the
section-aware chunker, the ``parent_span`` of the section that contains it.
Chunks never carry text: a span is a half-open char offset into the canonical
C1 ``CorpusDocument.text`` (no normalisation of any kind), and the text is
recovered with :meth:`Chunk.text_from`, which verifies the document hash first.

Every chunker guarantees, and ``tests/rag/test_chunking.py`` checks:

* spans are trimmed (never start or end on whitespace) and lie inside the text;
* every non-whitespace character of the document is covered by some chunk;
* chunks are emitted in document order and ids are deterministic;
* the ``ChunkerId`` declares every parameter that changes the output, including
  the names of the word tokenizer, the sentence splitter, the over-long-sentence
  policy and the section rules — so a rule change must take a new name, which
  renames every chunk it affects.

The declared rules
------------------
Words (``word_pattern=nonspace``)
    maximal runs of non-whitespace, regex ``\\S+``. The same unit the incumbent
    BM25 tokenizer (``str.split()``) counts.

Sentences (``sentence_splitter=regex-abbrev-v1``)
    Corpus V1 text is flattened JATS: no newlines, and citations appear as
    ``[ sentence. 1 , 2 ]``. A sentence ends after ``.``, ``!`` or ``?`` plus any
    closing quotes/parentheses and an optional trailing bracketed citation
    (``1 , 2 ]``, ``3 – 6 ]``), when the next non-space character is an
    uppercase ASCII letter, a digit, or an opening bracket/quote followed by one.
    No boundary is taken when the token before the terminator is a listed
    abbreviation (:data:`_ABBREVIATIONS`: ``e.g.``, ``et al.``, ``Fig.``, ``vs.`` …)
    or a section number (``1.``, ``2.1.``; a leading zero, as in ``0.05.``, is
    not a section number). A number such as ``aged 65. The`` therefore does not
    end a sentence — a known, declared miss. The document end is always a
    boundary.

Over-long sentences (``long_sentence=word-split``)
    A sentence longer than ``max_words`` is cut into consecutive non-overlapping
    word windows of ``max_words``; each piece is packed as a unit on its own.

Sections (``section_rules=imrad-dotted-v1``)
    Headings are inline in this corpus (``1. Introduction The prevalence …``),
    so a heading is recognised only at the document start or right after a
    sentence terminator (``.!?]`` + whitespace), and only in two forms:

    1. a canonical IMRaD heading from :data:`_CANONICAL_HEADINGS`, in Title or
       UPPER case, optionally numbered (``1``, ``2.``, ``3.1``), followed by an
       uppercase letter, digit or opening bracket — label = the heading,
       lower-cased and hyphenated (``materials-and-methods``);
    2. a dotted section number (``2.``, ``2.1``, ``3.2.4.2``; first component
       1-99, no leading zero, at least one dot) followed by a Capitalised word —
       label ``sec-<number>``.

    A bare integer after a sentence (``… decline. 3 Third, …``) is a citation in
    this corpus, never a heading. Text before the first heading is the
    ``preamble`` section; a document with no heading is one ``body`` section.
    A section with fewer than ``min_section_words`` words (a heading stub such as
    ``2. Methods`` directly followed by ``2.1. …``) merges forward into the next
    section and keeps its own label; a short final section merges backward.
    Inside a section the text is sentence-packed; no child crosses its parent.

Deferred: semantic / embedding-similarity chunking is not built in Wave 4 — it
needs an embedding model at chunk time (model cost, S3), and Wave 5 (B1) embeds
chunk versions. It is recorded as deferred in the chunking benchmark report.

Standard library only: no nltk, no tokenizer model.
"""
from __future__ import annotations

import hashlib
import re
from itertools import pairwise
from dataclasses import dataclass, field
from typing import Protocol

from mao.rag.contracts import ChunkerId, ChunkRef

__all__ = [
    "DEFAULT_CHUNKERS",
    "DEFAULT_LONG_SENTENCE",
    "DEFAULT_SECTION_RULES",
    "DEFAULT_SENTENCE_SPLITTER",
    "DEFAULT_WORD_PATTERN",
    "Chunk",
    "Chunker",
    "ChunkableDocument",
    "ChunkingError",
    "FixedWordsChunker",
    "Section",
    "SectionAwareChunker",
    "SentencePackChunker",
    "SourceDocument",
    "WholeDocumentChunker",
    "section_spans",
    "sentence_boundaries",
    "sentence_spans",
    "word_spans",
]

DEFAULT_WORD_PATTERN = "nonspace"
DEFAULT_SENTENCE_SPLITTER = "regex-abbrev-v1"
DEFAULT_LONG_SENTENCE = "word-split"
DEFAULT_SECTION_RULES = "imrad-dotted-v1"

_VERSION = "1.0.0"


class ChunkingError(ValueError):
    """A chunker was misconfigured, or given a document it cannot address."""


# ---------------------------------------------------------------------------
# documents
# ---------------------------------------------------------------------------


class ChunkableDocument(Protocol):
    """The four C1 fields a chunker reads. ``CorpusDocument`` satisfies it."""

    @property
    def pmcid(self) -> str: ...

    @property
    def text(self) -> str: ...

    @property
    def sha256(self) -> str: ...

    @property
    def char_count(self) -> int: ...


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SourceDocument:
    """A minimal C1-shaped document for fixtures: hash and length derived."""

    pmcid: str
    text: str
    sha256: str = ""
    char_count: int = -1

    def __post_init__(self) -> None:
        if not self.sha256:
            object.__setattr__(self, "sha256", _sha256(self.text))
        if self.char_count < 0:
            object.__setattr__(self, "char_count", len(self.text))


def _verified_text(document: ChunkableDocument) -> str:
    """The canonical text, after checking it is the text C1 hashed."""
    text = document.text
    if document.char_count != len(text):
        raise ChunkingError(
            f"{document.pmcid}: char_count {document.char_count} is not the length of its "
            f"text ({len(text)}); spans would be checked against the wrong length"
        )
    actual = _sha256(text)
    if actual != document.sha256:
        raise ChunkingError(
            f"{document.pmcid}: text does not hash to its sha256 {document.sha256!r} "
            f"(got {actual!r}); a span into it would not address the C1 document"
        )
    return text


# ---------------------------------------------------------------------------
# chunks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    """One C2 chunk plus, for section-aware chunking, its parent section span."""

    ref: ChunkRef
    parent_span: tuple[int, int] | None = None

    @property
    def chunk_id(self) -> str:
        return self.ref.chunk_id

    @property
    def doc_id(self) -> str:
        return self.ref.doc_id

    @property
    def span(self) -> tuple[int, int]:
        return self.ref.span

    def text_from(self, document_text: str) -> str:
        """The chunk's text, cut from the verified canonical document text."""
        return self.ref.text_from(document_text)


class Chunker(Protocol):
    @property
    def chunker_id(self) -> ChunkerId: ...

    def chunk(self, document: ChunkableDocument) -> tuple[Chunk, ...]: ...


def _mint(
    document: ChunkableDocument,
    chunker_id: ChunkerId,
    span: tuple[int, int],
    *,
    section: str | None = None,
    parent_span: tuple[int, int] | None = None,
) -> Chunk:
    ref = ChunkRef.create(
        doc_id=document.pmcid,
        doc_sha256=document.sha256,
        span=span,
        chunker_id=chunker_id,
        doc_char_count=document.char_count,
        section=section,
    )
    return Chunk(ref=ref, parent_span=parent_span)


# ---------------------------------------------------------------------------
# words
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"\S+")


def word_spans(text: str, start: int = 0, end: int | None = None) -> tuple[tuple[int, int], ...]:
    """``(start, end)`` of every ``\\S+`` run in ``text[start:end]``, absolute offsets."""
    stop = len(text) if end is None else end
    return tuple((m.start(), m.end()) for m in _WORD_RE.finditer(text, start, stop))


def _trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    """The span with surrounding whitespace removed, or None if nothing is left."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


# ---------------------------------------------------------------------------
# sentences — regex-abbrev-v1
# ---------------------------------------------------------------------------

#: A terminator, closing quotes/parens, an optional trailing bracketed citation
#: (``1 , 2 ]``, ``3 – 6 ]``), then — as lookahead — whitespace and the start of
#: a new sentence.
_SENTENCE_END_RE = re.compile(
    r"[.!?][\"'”’)]*"
    r"(?:\s+\d{1,3}(?:\s*[,–-]\s*\d{1,3})*\s*\])?"
    r"(?=\s+[\[(\"“‘]?\s*[A-Z0-9])"
)

#: Tokens (lower-cased, without the final '.') after which '.' does not end a
#: sentence.
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "al", "approx", "ca", "cf", "dr", "e.g", "eg", "eq", "etc", "fig", "figs",
        "i.e", "ie", "mr", "mrs", "ms", "no", "nos", "prof", "ref", "refs", "resp",
        "sect", "st", "suppl", "tab", "vol", "vs",
    }
)

#: ``1``, ``12``, ``2.1``, ``3.2.4`` — a section number, never a sentence end.
_SECTION_NUMBER_TOKEN_RE = re.compile(r"\A[1-9]\d?(?:\.[1-9]\d?)*\Z")


def _is_non_terminal(text: str, dot: int, floor: int) -> bool:
    """Is the terminator at ``dot`` part of an abbreviation or section number?"""
    if text[dot] != ".":
        return False
    begin = dot
    while begin > floor and not text[begin - 1].isspace():
        begin -= 1
    token = text[begin:dot].lstrip("([\"“‘").lower()
    return token in _ABBREVIATIONS or bool(_SECTION_NUMBER_TOKEN_RE.match(token))


def _sentence_cuts(text: str, start: int, end: int) -> list[int]:
    cuts: list[int] = []
    for match in _SENTENCE_END_RE.finditer(text, start, end):
        if _is_non_terminal(text, match.start(), start):
            continue
        cuts.append(match.end())
    return cuts


def sentence_spans(
    text: str, start: int = 0, end: int | None = None
) -> tuple[tuple[int, int], ...]:
    """Trimmed sentence spans tiling the non-whitespace of ``text[start:end]``.

    Sentences are the regions between consecutive declared boundaries, so every
    non-whitespace character belongs to exactly one sentence.
    """
    stop = len(text) if end is None else end
    bounds = [start, *_sentence_cuts(text, start, stop), stop]
    spans: list[tuple[int, int]] = []
    for left, right in pairwise(bounds):
        trimmed = _trim(text, left, right)
        if trimmed is not None:
            spans.append(trimmed)
    return tuple(spans)


def sentence_boundaries(text: str) -> frozenset[int]:
    """Offsets at which a declared sentence ends, including the document end."""
    return frozenset(end for _, end in sentence_spans(text)) | {len(text)}


# ---------------------------------------------------------------------------
# sections — imrad-dotted-v1
# ---------------------------------------------------------------------------

_CANONICAL_HEADINGS: tuple[str, ...] = (
    "materials and methods",
    "methods and materials",
    "material and methods",
    "patients and methods",
    "subjects and methods",
    "results and discussion",
    "case presentation",
    "case description",
    "case report",
    "introduction",
    "background",
    "methodology",
    "methods",
    "results",
    "discussion",
    "conclusions",
    "conclusion",
    "limitations",
    "abstract",
)

_AFTER_TERMINATOR = r"(?:(?<=\A)|(?<=[.!?\]]\s))"
_CANONICAL_RE = re.compile(
    _AFTER_TERMINATOR
    + r"(?:[1-9]\d?(?:\.[1-9]\d?)*\.?\s+)?"
    # case-insensitive for the heading name only: the lookahead must still see
    # an uppercase letter, or "Results were mixed." would open a section
    + r"(?P<name>(?i:"
    + "|".join(re.escape(h).replace(r"\ ", r"\s+") for h in _CANONICAL_HEADINGS)
    + r"))(?=\s+[\[(\"“]?[A-Z0-9])",
)
_DOTTED_RE = re.compile(
    _AFTER_TERMINATOR
    + r"(?P<num>[1-9]\d?(?:\.[1-9]\d?){1,3}\.?|[1-9]\d?\.)"
    + r"(?=\s+[A-Z][a-z])"
)


@dataclass(frozen=True)
class Section:
    """A trimmed section span and its label."""

    label: str
    span: tuple[int, int]


def _heading_case_ok(name: str) -> bool:
    """Title or UPPER case: ``Results`` / ``RESULTS``, never ``results``."""
    return name[0].isupper()


def _heading_starts(text: str) -> list[tuple[int, str]]:
    found: dict[int, str] = {}
    for match in _DOTTED_RE.finditer(text):
        found[match.start()] = f"sec-{match.group('num').rstrip('.')}"
    for match in _CANONICAL_RE.finditer(text):
        name = match.group("name")
        if _heading_case_ok(name):
            # a canonical name wins over the bare number that precedes it
            found[match.start()] = "-".join(name.lower().split())
    return sorted(found.items())


def section_spans(text: str, *, min_section_words: int) -> tuple[Section, ...]:
    """The document's sections under ``imrad-dotted-v1``, tiling its non-whitespace."""
    if min_section_words < 0:
        raise ChunkingError(f"min_section_words must be >= 0, got {min_section_words}")
    starts = _heading_starts(text)
    raw: list[tuple[str, int, int]] = []
    if not starts:
        raw.append(("body", 0, len(text)))
    else:
        if starts[0][0] > 0:
            raw.append(("preamble", 0, starts[0][0]))
        for index, (offset, label) in enumerate(starts):
            end = starts[index + 1][0] if index + 1 < len(starts) else len(text)
            raw.append((label, offset, end))

    sections: list[tuple[str, int, int]] = [
        (label, s, e) for label, s, e in raw if _trim(text, s, e) is not None
    ]
    merged = _merge_short_sections(text, sections, min_section_words)
    result: list[Section] = []
    for label, start, end in merged:
        trimmed = _trim(text, start, end)
        if trimmed is not None:
            result.append(Section(label=label, span=trimmed))
    return tuple(result)


def _merge_short_sections(
    text: str, sections: list[tuple[str, int, int]], min_words: int
) -> list[tuple[str, int, int]]:
    """Merge sections under ``min_words`` forward (keeping their label); the last backward."""
    out: list[tuple[str, int, int]] = []
    pending: tuple[str, int] | None = None  # label and start of a stub awaiting its successor
    for label, start, end in sections:
        if pending is not None:
            label, start = pending
            pending = None
        if len(word_spans(text, start, end)) < min_words:
            pending = (label, start)
            continue
        out.append((label, start, end))
    if pending is not None:
        stub_label, stub_start = pending
        if out:
            prev_label, prev_start, _ = out.pop()
            out.append((prev_label, prev_start, len(text)))
        else:
            out.append((stub_label, stub_start, len(text)))
    return out


# ---------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Unit:
    start: int
    end: int
    words: int


def _units(text: str, start: int, end: int, max_words: int) -> list[_Unit]:
    """Sentences of ``text[start:end]``, with over-long ones cut into word pieces."""
    units: list[_Unit] = []
    for s_start, s_end in sentence_spans(text, start, end):
        words = word_spans(text, s_start, s_end)
        if len(words) <= max_words:
            units.append(_Unit(s_start, s_end, len(words)))
            continue
        for offset in range(0, len(words), max_words):
            piece = words[offset: offset + max_words]
            units.append(_Unit(piece[0][0], piece[-1][1], len(piece)))
    return units


def _pack(units: list[_Unit], max_words: int, overlap: int) -> list[tuple[int, int]]:
    """Greedy packing up to ``max_words``; the next pack restarts ``overlap`` units back."""
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(units)
    while i < n:
        j = i
        total = 0
        while j < n and (j == i or total + units[j].words <= max_words):
            total += units[j].words
            j += 1
        spans.append((units[i].start, units[j - 1].end))
        if j >= n:
            break
        i = max(i + 1, j - overlap)
    return spans


def _check_splitter(name: str) -> None:
    if name != DEFAULT_SENTENCE_SPLITTER:
        raise ChunkingError(
            f"sentence splitter {name!r} is not declared; the only one is "
            f"{DEFAULT_SENTENCE_SPLITTER!r} (a new rule needs a new name)"
        )


def _check_pack_params(max_words: int, overlap_sentences: int) -> None:
    if max_words < 1:
        raise ChunkingError(f"max_words must be >= 1, got {max_words}")
    if overlap_sentences < 0:
        raise ChunkingError(f"overlap_sentences must be >= 0, got {overlap_sentences}")


# ---------------------------------------------------------------------------
# the chunkers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WholeDocumentChunker:
    """The incumbent reference: one chunk spanning the whole document."""

    chunker_id: ChunkerId = field(init=False, default=ChunkerId.of("whole-document", _VERSION))

    def chunk(self, document: ChunkableDocument) -> tuple[Chunk, ...]:
        text = _verified_text(document)
        if not text.strip():
            return ()
        # Deliberately untrimmed: the incumbent span is (0, char_count), and this
        # reference must reproduce the shipped chunk ids exactly.
        return (_mint(document, self.chunker_id, (0, document.char_count)),)


@dataclass(frozen=True)
class FixedWordsChunker:
    """Fixed windows of ``window_words`` words, consecutive windows sharing ``overlap_words``."""

    window_words: int = 256
    overlap_words: int = 32

    def __post_init__(self) -> None:
        if self.window_words < 1:
            raise ChunkingError(f"window_words must be >= 1, got {self.window_words}")
        if not 0 <= self.overlap_words < self.window_words:
            raise ChunkingError(
                f"overlap_words must be in [0, window_words), got {self.overlap_words}"
            )

    @property
    def chunker_id(self) -> ChunkerId:
        return ChunkerId.of(
            "fixed-words",
            _VERSION,
            window_words=self.window_words,
            overlap_words=self.overlap_words,
            word_pattern=DEFAULT_WORD_PATTERN,
        )

    def chunk(self, document: ChunkableDocument) -> tuple[Chunk, ...]:
        text = _verified_text(document)
        words = word_spans(text)
        if not words:
            return ()
        chunker_id = self.chunker_id
        step = self.window_words - self.overlap_words
        chunks: list[Chunk] = []
        first = 0
        while True:
            last = min(first + self.window_words, len(words)) - 1
            chunks.append(_mint(document, chunker_id, (words[first][0], words[last][1])))
            if last == len(words) - 1:
                break
            first += step
        return tuple(chunks)


@dataclass(frozen=True)
class SentencePackChunker:
    """Whole sentences packed up to ``max_words``, overlapping by ``overlap_sentences``."""

    max_words: int = 256
    overlap_sentences: int = 1
    sentence_splitter: str = DEFAULT_SENTENCE_SPLITTER

    def __post_init__(self) -> None:
        _check_pack_params(self.max_words, self.overlap_sentences)
        _check_splitter(self.sentence_splitter)

    @property
    def chunker_id(self) -> ChunkerId:
        return ChunkerId.of(
            "sentence-pack",
            _VERSION,
            max_words=self.max_words,
            overlap_sentences=self.overlap_sentences,
            sentence_splitter=self.sentence_splitter,
            long_sentence=DEFAULT_LONG_SENTENCE,
            word_pattern=DEFAULT_WORD_PATTERN,
        )

    def chunk(self, document: ChunkableDocument) -> tuple[Chunk, ...]:
        text = _verified_text(document)
        units = _units(text, 0, len(text), self.max_words)
        chunker_id = self.chunker_id
        return tuple(
            _mint(document, chunker_id, span)
            for span in _pack(units, self.max_words, self.overlap_sentences)
        )


@dataclass(frozen=True)
class SectionAwareChunker:
    """Declared sections, sentence-packed inside each; children record their parent."""

    max_words: int = 256
    overlap_sentences: int = 1
    min_section_words: int = 20
    sentence_splitter: str = DEFAULT_SENTENCE_SPLITTER
    section_rules: str = DEFAULT_SECTION_RULES

    def __post_init__(self) -> None:
        _check_pack_params(self.max_words, self.overlap_sentences)
        _check_splitter(self.sentence_splitter)
        if self.section_rules != DEFAULT_SECTION_RULES:
            raise ChunkingError(
                f"section rules {self.section_rules!r} are not declared; the only rules are "
                f"{DEFAULT_SECTION_RULES!r} (a new rule needs a new name)"
            )
        if self.min_section_words < 0:
            raise ChunkingError(f"min_section_words must be >= 0, got {self.min_section_words}")

    @property
    def chunker_id(self) -> ChunkerId:
        return ChunkerId.of(
            "section-aware",
            _VERSION,
            max_words=self.max_words,
            overlap_sentences=self.overlap_sentences,
            min_section_words=self.min_section_words,
            sentence_splitter=self.sentence_splitter,
            section_rules=self.section_rules,
            long_sentence=DEFAULT_LONG_SENTENCE,
            word_pattern=DEFAULT_WORD_PATTERN,
        )

    def chunk(self, document: ChunkableDocument) -> tuple[Chunk, ...]:
        text = _verified_text(document)
        chunker_id = self.chunker_id
        chunks: list[Chunk] = []
        for section in section_spans(text, min_section_words=self.min_section_words):
            start, end = section.span
            units = _units(text, start, end, self.max_words)
            for span in _pack(units, self.max_words, self.overlap_sentences):
                chunks.append(
                    _mint(
                        document,
                        chunker_id,
                        span,
                        section=section.label,
                        parent_span=section.span,
                    )
                )
        return tuple(chunks)


#: The reference plus the three candidates at their declared defaults.
#:
#: Why these defaults: 256 words is roughly 330-350 WordPiece tokens on this
#: biomedical text, so every candidate chunk fits a 512-token embedding or
#: cross-encoder window (Wave 5 B1 embeds these versions; Wave 6 reranks them)
#: with headroom for a title prefix, while staying long enough for BM25 term
#: statistics to be meaningful. Overlap is kept small — 32 words (1/8 of a
#: window) or one sentence — because overlap buys boundary recall at the price
#: of index size and duplicate hits, and the benchmark records that redundancy.
#: ``min_section_words=20`` folds heading stubs (``2. Methods``) and numbered
#: list items into their neighbour without swallowing real one-paragraph
#: sections. None of these was tuned on the benchmark.
DEFAULT_CHUNKERS: tuple[
    WholeDocumentChunker | FixedWordsChunker | SentencePackChunker | SectionAwareChunker, ...
] = (
    WholeDocumentChunker(),
    FixedWordsChunker(window_words=256, overlap_words=32),
    SentencePackChunker(max_words=256, overlap_sentences=1),
    SectionAwareChunker(max_words=256, overlap_sentences=1, min_section_words=20),
)
