"""P2-4 candidate chunkers: C2 span chunkers over the canonical C1 text.

Every chunker here is a CANDIDATE. None of them is read by ingestion or by the
retrieval path; ``mao/rag/chunker.py`` stays the legacy ingestion chunker and
``whole-document@1.0.0`` stays the shipped chunking.
"""
from __future__ import annotations

import dataclasses
import re
from itertools import pairwise

import pytest

from mao.artifacts.index_manifest import digest_of_items, shipped_index_manifest
from mao.rag.chunking import (
    DEFAULT_CHUNKERS,
    DEFAULT_SECTION_RULES,
    DEFAULT_SENTENCE_SPLITTER,
    Chunk,
    ChunkingError,
    FixedWordsChunker,
    SectionAwareChunker,
    SentencePackChunker,
    SourceDocument,
    WholeDocumentChunker,
    section_spans,
    sentence_boundaries,
    sentence_spans,
    word_spans,
)
from mao.rag.contracts import ChunkerId, ChunkRef, is_chunk_id
from mao.rag.retrieval.sparse_corpus import SPARSE_CHUNKER_ID

INCUMBENT_DIGEST = "95b9e6193dd253f457fd21ae39cc43884bcb974f7b0454f61929149301804d88"


def _refuse_fetch(**kwargs: object) -> None:
    raise RuntimeError(f"a chunking test attempted a corpus download: {kwargs}")


@pytest.fixture(scope="session")
def corpus_documents():
    """The real Corpus V1, from the verified local cache only. Never fetched."""
    pytest.importorskip("pyarrow")
    from mao.corpus.source import load_corpus_documents

    try:
        return load_corpus_documents(fetch=_refuse_fetch)
    except Exception as exc:  # noqa: BLE001 - absent cache on a fresh clone
        if "attempted a corpus download" in str(exc) or "attempted a corpus download" in str(
            exc.__cause__
        ):
            pytest.skip("Corpus V1 is not in the local artifact cache")
        raise


ARTICLE = (
    "1. Introduction Stroke is a leading cause of disability worldwide. It affects "
    "millions of people each year, e.g. in Europe and Asia. [ Recent trials changed "
    "practice. 1 , 2 ] [ Thrombectomy is now standard. 3 ] "
    "2. Methods "
    "2.1. Study design We enrolled 120 patients at three centres (Fig. 1 shows the "
    "flow). Inclusion required an NIHSS score above 5. Exclusion criteria were "
    "listed a priori. "
    "2.2. Statistical analysis Values are mean and SD. A p value below 0.05 was "
    "significant. "
    "3. Results Seventy patients received the intervention. Outcomes improved at "
    "90 days. "
    "4. Discussion Our findings agree with earlier work by Smith et al. and others. "
    "Conclusions Early treatment helps."
)


def _doc(text: str, pmcid: str = "PMC0000001") -> SourceDocument:
    return SourceDocument(pmcid=pmcid, text=text)


def _small_chunkers() -> tuple:
    return (
        WholeDocumentChunker(),
        FixedWordsChunker(window_words=12, overlap_words=3),
        SentencePackChunker(max_words=20, overlap_sentences=1),
        SectionAwareChunker(max_words=20, overlap_sentences=1, min_section_words=4),
    )


ALL = pytest.mark.parametrize("chunker", _small_chunkers(), ids=lambda c: c.chunker_id.name)


# ---------------------------------------------------------------------------
# the incumbent reference
# ---------------------------------------------------------------------------


def test_whole_document_is_the_incumbent_chunker_id() -> None:
    assert WholeDocumentChunker().chunker_id == SPARSE_CHUNKER_ID
    assert WholeDocumentChunker().chunker_id.encode() == shipped_index_manifest("chunk").chunker_id


def test_whole_document_mints_the_incumbent_span() -> None:
    doc = _doc(ARTICLE)
    (chunk,) = WholeDocumentChunker().chunk(doc)
    assert chunk.span == (0, len(ARTICLE))
    assert chunk.parent_span is None


def test_whole_document_reproduces_the_shipped_chunk_digest(corpus_documents) -> None:
    """The reference must mint exactly the ids ``manifests/chunk.manifest.json`` pins."""
    chunker = WholeDocumentChunker()
    ids = [c.chunk_id for doc in corpus_documents for c in chunker.chunk(doc)]
    assert len(ids) == shipped_index_manifest("chunk").output.item_count
    assert digest_of_items(ids) == INCUMBENT_DIGEST


# ---------------------------------------------------------------------------
# C2 properties every chunker must hold
# ---------------------------------------------------------------------------


@ALL
def test_ids_are_deterministic(chunker) -> None:
    doc = _doc(ARTICLE)
    first = [c.ref for c in chunker.chunk(doc)]
    second = [c.ref for c in chunker.chunk(_doc(ARTICLE))]
    assert first == second
    assert all(is_chunk_id(ref.chunk_id) for ref in first)


@ALL
def test_spans_lie_inside_the_text_and_round_trip(chunker) -> None:
    doc = _doc(ARTICLE)
    chunks = chunker.chunk(doc)
    assert chunks
    for chunk in chunks:
        assert isinstance(chunk, Chunk) and isinstance(chunk.ref, ChunkRef)
        start, end = chunk.span
        assert 0 <= start < end <= len(ARTICLE)
        assert chunk.ref.text_from(ARTICLE) == ARTICLE[start:end]
        assert chunk.text_from(ARTICLE) == ARTICLE[start:end]
        assert chunk.ref.chunker_id == chunker.chunker_id.encode()
        assert chunk.ref.doc_sha256 == doc.sha256
        # spans are trimmed: a chunk never starts or ends on whitespace
        assert not ARTICLE[start].isspace() and not ARTICLE[end - 1].isspace()


@ALL
def test_every_non_whitespace_character_is_covered(chunker) -> None:
    chunks = chunker.chunk(_doc(ARTICLE))
    covered = [False] * len(ARTICLE)
    for chunk in chunks:
        for i in range(*chunk.span):
            covered[i] = True
    missing = [i for i, ch in enumerate(ARTICLE) if not ch.isspace() and not covered[i]]
    assert missing == []


@ALL
def test_chunks_are_in_document_order(chunker) -> None:
    spans = [c.span for c in chunker.chunk(_doc(ARTICLE))]
    assert spans == sorted(spans)


@ALL
def test_whitespace_only_and_empty_documents_give_no_chunks(chunker) -> None:
    assert chunker.chunk(_doc("   \n\t  ")) == ()
    assert chunker.chunk(_doc("")) == ()


@ALL
def test_unicode_text_round_trips(chunker) -> None:
    text = (
        "Alzheimer’s disease (AD) affects élderly patients. Café-au-lait spots — "
        "rare. 阿尔茨海默病 is the Chinese term. Emoji 🧠 appear too. Naïve models "
        "fail at β-amyloid. Ω-3 fatty acids help."
    )
    doc = _doc(text)
    chunks = chunker.chunk(doc)
    assert chunks
    for chunk in chunks:
        assert chunk.ref.text_from(text) == text[chunk.span[0]:chunk.span[1]]
    covered = set()
    for chunk in chunks:
        covered.update(range(*chunk.span))
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())


@ALL
def test_a_document_whose_hash_disagrees_is_refused(chunker) -> None:
    doc = dataclasses.replace(_doc(ARTICLE), sha256="0" * 64)
    with pytest.raises(ChunkingError, match="sha256"):
        chunker.chunk(doc)


@ALL
def test_the_chunker_id_parses_back_to_itself(chunker) -> None:
    encoded = chunker.chunker_id.encode()
    assert ChunkerId.parse(encoded) == chunker.chunker_id


# ---------------------------------------------------------------------------
# chunker_id carries every output-changing parameter
# ---------------------------------------------------------------------------

PARAM_VARIANTS = [
    (FixedWordsChunker(window_words=12, overlap_words=3), {"window_words": 13}),
    (FixedWordsChunker(window_words=12, overlap_words=3), {"overlap_words": 4}),
    (SentencePackChunker(max_words=20, overlap_sentences=1), {"max_words": 21}),
    (SentencePackChunker(max_words=20, overlap_sentences=1), {"overlap_sentences": 0}),
    (
        SectionAwareChunker(max_words=20, overlap_sentences=1, min_section_words=4),
        {"max_words": 25},
    ),
    (
        SectionAwareChunker(max_words=20, overlap_sentences=1, min_section_words=4),
        {"overlap_sentences": 0},
    ),
    (
        SectionAwareChunker(max_words=20, overlap_sentences=1, min_section_words=4),
        {"min_section_words": 30},
    ),
]


@pytest.mark.parametrize("base,change", PARAM_VARIANTS)
def test_changing_a_parameter_changes_the_chunker_id_and_the_ids(base, change) -> None:
    variant = dataclasses.replace(base, **change)
    assert variant.chunker_id != base.chunker_id
    base_ids = {c.chunk_id for c in base.chunk(_doc(ARTICLE))}
    variant_ids = {c.chunk_id for c in variant.chunk(_doc(ARTICLE))}
    assert base_ids.isdisjoint(variant_ids)


@pytest.mark.parametrize(
    "chunker,expected",
    [
        (
            FixedWordsChunker(window_words=12, overlap_words=3),
            {"window_words", "overlap_words", "word_pattern"},
        ),
        (
            SentencePackChunker(max_words=20, overlap_sentences=1),
            {"max_words", "overlap_sentences", "sentence_splitter", "long_sentence",
             "word_pattern"},
        ),
        (
            SectionAwareChunker(max_words=20, overlap_sentences=1, min_section_words=4),
            {"max_words", "overlap_sentences", "sentence_splitter", "long_sentence",
             "word_pattern", "section_rules", "min_section_words"},
        ),
    ],
    ids=lambda v: getattr(getattr(v, "chunker_id", None), "name", "params"),
)
def test_the_chunker_id_declares_every_parameter(chunker, expected) -> None:
    assert {key for key, _ in chunker.chunker_id.params} == expected


def test_unknown_splitter_or_section_rules_are_refused() -> None:
    with pytest.raises(ChunkingError, match="splitter"):
        SentencePackChunker(max_words=20, overlap_sentences=1, sentence_splitter="nltk-punkt")
    with pytest.raises(ChunkingError, match="section"):
        SectionAwareChunker(section_rules="markdown-headings")


@pytest.mark.parametrize(
    "factory",
    [
        lambda: FixedWordsChunker(window_words=0, overlap_words=0),
        lambda: FixedWordsChunker(window_words=10, overlap_words=10),
        lambda: FixedWordsChunker(window_words=10, overlap_words=-1),
        lambda: SentencePackChunker(max_words=0, overlap_sentences=0),
        lambda: SentencePackChunker(max_words=10, overlap_sentences=-1),
        lambda: SectionAwareChunker(min_section_words=-1),
    ],
)
def test_nonsense_parameters_are_refused(factory) -> None:
    with pytest.raises(ChunkingError):
        factory()


# ---------------------------------------------------------------------------
# overlap as declared
# ---------------------------------------------------------------------------


def test_fixed_words_windows_overlap_by_exactly_the_declared_words() -> None:
    text = " ".join(f"w{i}" for i in range(50))
    chunker = FixedWordsChunker(window_words=12, overlap_words=3)
    chunks = chunker.chunk(_doc(text))
    words = [text[s:e] for s, e in word_spans(text)]
    windows = [text[slice(*c.span)].split() for c in chunks]
    assert all(len(w) == 12 for w in windows[:-1])
    for left, right in pairwise(windows):
        assert left[-3:] == right[:3]
    assert windows[-1][-1] == words[-1]


def test_a_short_document_is_one_fixed_window() -> None:
    (chunk,) = FixedWordsChunker(window_words=12, overlap_words=3).chunk(_doc("one two three"))
    assert chunk.span == (0, len("one two three"))


def test_sentence_pack_overlaps_by_the_declared_sentences_and_respects_max_words() -> None:
    text = " ".join(f"Sentence number {i} has five words." for i in range(12))
    chunker = SentencePackChunker(max_words=17, overlap_sentences=1)
    chunks = chunker.chunk(_doc(text))
    sentences = [text[s:e] for s, e in sentence_spans(text)]
    assert len(sentences) == 12
    packs = [text[slice(*c.span)] for c in chunks]
    for pack in packs:
        assert len(pack.split()) <= 17
    for left, right in pairwise(packs):
        last_sentence = next(s for s in sentences if left.endswith(s))
        assert right.startswith(last_sentence)


def test_sentence_pack_with_zero_overlap_partitions_the_sentences() -> None:
    text = " ".join(f"Sentence number {i} has five words." for i in range(12))
    chunks = SentencePackChunker(max_words=17, overlap_sentences=0).chunk(_doc(text))
    for left, right in pairwise(chunks):
        assert left.span[1] < right.span[0]


def test_one_giant_sentence_is_split_by_words() -> None:
    text = "Start " + " ".join(f"token{i}" for i in range(95)) + " end."
    chunker = SentencePackChunker(max_words=20, overlap_sentences=1)
    chunks = chunker.chunk(_doc(text))
    assert len(sentence_spans(text)) == 1
    assert len(chunks) == 5  # 97 words in pieces of at most 20
    assert all(len(text[slice(*c.span)].split()) <= 20 for c in chunks)
    for left, right in pairwise(chunks):
        assert left.span[1] < right.span[0]  # pieces of one sentence do not overlap


# ---------------------------------------------------------------------------
# the declared sentence splitter
# ---------------------------------------------------------------------------


def test_the_splitter_does_not_break_on_abbreviations_decimals_or_section_numbers() -> None:
    text = (
        "1. Introduction Values rose, e.g. in cohort A. The p value was 0.05. "
        "Smith et al. (2019) reported it. See Fig. 2 for details. Dr. Jones agreed."
    )
    got = [text[s:e] for s, e in sentence_spans(text)]
    assert got == [
        "1. Introduction Values rose, e.g. in cohort A.",
        "The p value was 0.05.",
        "Smith et al. (2019) reported it.",
        "See Fig. 2 for details.",
        "Dr. Jones agreed.",
    ]


def test_a_trailing_bracketed_citation_stays_with_its_sentence() -> None:
    text = "[ Trials changed practice. 1 , 2 ] [ Thrombectomy is standard. 3 ] Next one."
    got = [text[s:e] for s, e in sentence_spans(text)]
    assert got == [
        "[ Trials changed practice. 1 , 2 ]",
        "[ Thrombectomy is standard. 3 ]",
        "Next one.",
    ]


def test_sentence_boundaries_include_the_document_end() -> None:
    text = "One sentence here. Another one"
    assert sentence_boundaries(text) == frozenset({len("One sentence here."), len(text)})


def test_the_declared_defaults_name_the_rules() -> None:
    assert DEFAULT_SENTENCE_SPLITTER == "regex-abbrev-v1"
    assert DEFAULT_SECTION_RULES == "imrad-dotted-v1"


# ---------------------------------------------------------------------------
# sections and the parent-child mapping
# ---------------------------------------------------------------------------


def test_sections_follow_the_declared_heading_rules() -> None:
    sections = section_spans(ARTICLE, min_section_words=4)
    labels = [s.label for s in sections]
    # "2. Methods" is a two-word stub and merges forward into 2.1.
    assert labels == ["introduction", "methods", "sec-2.2", "results", "discussion", "conclusions"]
    starts = [ARTICLE[s.span[0]:s.span[0] + 15] for s in sections]
    assert starts[1].startswith("2. Methods")
    assert starts[2].startswith("2.2. Statistica")
    # sections tile the non-whitespace text: contiguous, in order, no gaps
    for left, right in pairwise(sections):
        assert ARTICLE[left.span[1]:right.span[0]].strip() == ""


def test_a_bare_number_after_a_sentence_is_a_citation_not_a_heading() -> None:
    text = "Plasma NfL rose. 3 Third, it was associated with decline. More text follows here."
    assert [s.label for s in section_spans(text, min_section_words=1)] == ["body"]


def test_lowercase_or_mid_sentence_heading_words_are_not_headings() -> None:
    text = "We report results. Results were mixed. The discussion Follows below. Done now."
    assert [s.label for s in section_spans(text, min_section_words=1)] == ["body"]


def test_text_before_the_first_heading_is_a_preamble_section() -> None:
    text = "Key points summarise the paper here. 1. Introduction The disease is common."
    assert [s.label for s in section_spans(text, min_section_words=1)] == [
        "preamble",
        "introduction",
    ]


def test_every_section_aware_child_lies_inside_its_parent_section() -> None:
    chunker = SectionAwareChunker(max_words=20, overlap_sentences=1, min_section_words=4)
    chunks = chunker.chunk(_doc(ARTICLE))
    sections = {s.span: s.label for s in section_spans(ARTICLE, min_section_words=4)}
    assert chunks
    for chunk in chunks:
        assert chunk.parent_span is not None
        assert chunk.parent_span in sections
        assert chunk.parent_span[0] <= chunk.span[0] and chunk.span[1] <= chunk.parent_span[1]
        assert chunk.ref.section == sections[chunk.parent_span]
    # no child crosses a section boundary
    assert {c.parent_span for c in chunks} == set(sections)


def test_chunkers_without_sections_record_no_parent() -> None:
    for chunker in _small_chunkers()[:3]:
        assert all(c.parent_span is None for c in chunker.chunk(_doc(ARTICLE)))


def test_a_document_with_no_headings_is_one_body_section() -> None:
    text = "Plain text with no structure. Just sentences here. Nothing else."
    chunks = SectionAwareChunker(max_words=50, min_section_words=4).chunk(_doc(text))
    assert len(chunks) == 1
    assert chunks[0].ref.section == "body"
    assert chunks[0].parent_span == chunks[0].span


# ---------------------------------------------------------------------------
# defaults
# ---------------------------------------------------------------------------


def test_the_default_set_is_the_reference_plus_three_candidates() -> None:
    names = [c.chunker_id.name for c in DEFAULT_CHUNKERS]
    assert names == ["whole-document", "fixed-words", "sentence-pack", "section-aware"]
    for chunker in DEFAULT_CHUNKERS:
        assert re.fullmatch(r"\d+\.\d+\.\d+", chunker.chunker_id.version)
        assert chunker.chunker_id.version == "1.0.0"
