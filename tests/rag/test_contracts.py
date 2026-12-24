"""The C2 chunk contract and the C3 retrieval-result contract, held to their promises.

These are the two contracts the P2-2 audit classified BLOCKING (§4). Everything
Waves 4-11 compare depends on them, so this file is deliberately adversarial:
it tries to make a chunk_id collide, tries to smuggle a pre-C2 id past the
validator, and tries to compare two scores that do not share a scale.

The fingerprint test at the bottom is the freeze. If anything the contract
actually enforces changes — a field name or type, a compiled pattern, the span
or rank constants, the score-scale vocabulary, or the numeric bounds enforced
against a score — that test goes red before anything downstream silently
reinterprets stored data.
"""
from __future__ import annotations

import __future__

import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

from mao.rag.contracts import (
    BM25_OKAPI,
    CHUNK_ID_NAMESPACE,
    CONTRACT_VERSION,
    COSINE,
    CROSS_ENCODER,
    DOC_LENGTH_UNVERIFIED,
    RANK_BASE,
    RRF,
    SCORE_SCALE_NAMES,
    UNCALIBRATED,
    ChunkerId,
    ChunkRef,
    ContractError,
    RetrievalResult,
    ScoreScaleSpec,
    chunk_id_for,
    contract_fingerprint,
    contract_lines,
    is_chunk_id,
    is_legacy_chunk_id,
    require_chunk_id,
    require_comparable_scores,
    scores_are_comparable,
    validate_span,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

DOC_SHA = "a" * 64
OTHER_DOC_SHA = "b" * 64
CHUNKER = "adaptive_biomedical@1.0.0/max_words=500,overlap_sentences=2"
#: Long enough to contain every span these tests use.
DOC_CHARS = 10_000


def _cid(
    doc_sha256: str = DOC_SHA,
    chunker_id: str | ChunkerId = CHUNKER,
    span: tuple[int, int] = (0, 120),
) -> str:
    """`chunk_id_for` with the document length supplied, which it now requires."""
    return chunk_id_for(doc_sha256, chunker_id, span, doc_char_count=DOC_CHARS)


def _ref(**overrides: object) -> ChunkRef:
    """A valid ChunkRef, with named fields overridden."""
    kwargs: dict[str, object] = {
        "doc_id": "PMC1234567",
        "doc_sha256": DOC_SHA,
        "span": (0, 120),
        "chunker_id": CHUNKER,
        "section": "Methods",
        "doc_char_count": DOC_CHARS,
    }
    kwargs.update(overrides)
    return ChunkRef.create(**kwargs)  # type: ignore[arg-type]


def _result(**overrides: object) -> RetrievalResult:
    kwargs: dict[str, object] = {
        "chunk_id": _ref().chunk_id,
        "doc_id": "PMC1234567",
        "score": 0.42,
        "score_scale": COSINE,
        "retriever_id": "dense",
        "rank": 1,
    }
    kwargs.update(overrides)
    return RetrievalResult(**kwargs)  # type: ignore[arg-type]


class TestAChunkIdIsDerivedFromContentNotPosition:
    """B1/R2: the incumbent id is md5(source + index), so re-chunking invalidates
    every id and no two chunking runs are comparable. A C2 id is a function of
    the document bytes, the chunker, and the span — nothing positional."""

    def test_the_same_inputs_give_the_same_id(self) -> None:
        assert _cid(DOC_SHA, CHUNKER, (0, 120)) == _cid(DOC_SHA, CHUNKER, (0, 120))

    def test_the_id_is_stable_across_processes_and_hash_seeds(self) -> None:
        """No `PYTHONHASHSEED` dependence and no builtin `hash()`: an index built
        today must resolve against qrels built in another process tomorrow."""
        first = _chunk_id_in_subprocess("0")
        second = _chunk_id_in_subprocess("1")
        assert first == second
        assert first == _cid(DOC_SHA, CHUNKER, (0, 120))

    def test_changing_only_the_span_changes_the_id(self) -> None:
        assert _cid(DOC_SHA, CHUNKER, (0, 120)) != _cid(DOC_SHA, CHUNKER, (0, 121))
        assert _cid(DOC_SHA, CHUNKER, (0, 120)) != _cid(DOC_SHA, CHUNKER, (1, 120))

    def test_changing_only_the_chunker_changes_the_id(self) -> None:
        other = "adaptive_biomedical@1.0.0/max_words=400,overlap_sentences=2"
        assert _cid(DOC_SHA, CHUNKER, (0, 120)) != _cid(DOC_SHA, other, (0, 120))

    def test_changing_only_the_document_changes_the_id(self) -> None:
        assert _cid(DOC_SHA, CHUNKER, (0, 120)) != _cid(
            OTHER_DOC_SHA, CHUNKER, (0, 120)
        )

    def test_a_c2_id_carries_the_contract_namespace(self) -> None:
        assert _cid(DOC_SHA, CHUNKER, (0, 120)).startswith(CHUNK_ID_NAMESPACE)

    def test_a_chunker_id_object_and_its_encoding_agree(self) -> None:
        parsed = ChunkerId.parse(CHUNKER)
        assert _cid(DOC_SHA, parsed, (0, 120)) == _cid(DOC_SHA, CHUNKER, (0, 120))

    def test_a_malformed_doc_sha_is_refused(self) -> None:
        with pytest.raises(ContractError):
            _cid("not-a-sha", CHUNKER, (0, 120))

    def test_an_uppercase_doc_sha_is_refused_rather_than_silently_lowered(self) -> None:
        """Two spellings of one hash would otherwise be two ids for one chunk."""
        with pytest.raises(ContractError):
            _cid(DOC_SHA.upper(), CHUNKER, (0, 120))


def _chunk_id_in_subprocess(seed: str) -> str:
    snippet = (
        "from mao.rag.contracts import chunk_id_for;"
        f"print(chunk_id_for({DOC_SHA!r}, {CHUNKER!r}, (0, 120), doc_char_count={DOC_CHARS}))"
    )
    env = dict(os.environ, PYTHONHASHSEED=seed)
    completed = subprocess.run(
        [sys.executable, "-c", snippet],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    return completed.stdout.strip()


class TestConcatenationCannotBeConfused:
    """`sha256(doc_sha || chunker || start || end)` is only safe if the boundaries
    between the operands are recoverable. Plain concatenation is not: two distinct
    inputs can produce one byte string, and therefore one id for two chunks."""

    def test_two_inputs_that_collide_under_naive_concatenation_do_not_collide_here(self) -> None:
        # Naive `chunker + str(start) + str(end)` gives "…/n=1" + "12" + "345"
        # for the first and "…/n=1" + "1" + "2345" for the second — the same
        # 16 characters, and under a naive scheme the same digest.
        chunker = "fixed@1.0.0/n=1"
        left = _cid(DOC_SHA, chunker, (12, 345))
        right = _cid(DOC_SHA, chunker, (1, 2345))
        assert left != right

    def test_a_span_digit_cannot_migrate_into_the_chunker_parameter(self) -> None:
        # Naive concatenation of "fixed@1.0.0/n=12" + "3" + "40" and
        # "fixed@1.0.0/n=1" + "23" + "40" is the same string.
        left = _cid(DOC_SHA, "fixed@1.0.0/n=12", (3, 40))
        right = _cid(DOC_SHA, "fixed@1.0.0/n=1", (23, 40))
        assert left != right

    def test_every_pair_in_a_confusable_family_is_distinct(self) -> None:
        family = [
            (DOC_SHA, "fixed@1.0.0/n=1", (12, 345)),
            (DOC_SHA, "fixed@1.0.0/n=1", (1, 2345)),
            (DOC_SHA, "fixed@1.0.0/n=11", (2, 345)),
            (DOC_SHA, "fixed@1.0.0/n=112", (3, 45)),
            (DOC_SHA, "fixed@1.0.0/n=1123", (4, 5)),
        ]
        ids = {_cid(sha, chunker, span) for sha, chunker, span in family}
        assert len(ids) == len(family)


class TestEveryPreC2ChunkIdIsInvalidByDesign:
    """R2, stated as a rule rather than discovered as a surprise. Anything that
    was minted before this contract has no namespace and does not validate."""

    def test_the_incumbent_chunker_id_is_rejected(self) -> None:
        # mao/rag/chunker.py: md5(f"{doc_id}:{chunk_index}:{chunk_text[:50]}").hexdigest()
        legacy = "d41d8cd98f00b204e9800998ecf8427e"
        assert is_chunk_id(legacy) is False
        with pytest.raises(ContractError):
            require_chunk_id(legacy)

    def test_the_incumbent_ingestion_id_is_rejected(self) -> None:
        # mao/data/ingest_*.py: md5(f"{source}_{idx}").hexdigest()[:12]
        legacy = "d41d8cd98f00"
        assert is_chunk_id(legacy) is False
        with pytest.raises(ContractError):
            require_chunk_id(legacy)

    def test_the_legacy_squad_id_is_rejected(self) -> None:
        assert is_chunk_id("squad_1a2b3c4d") is False

    def test_a_legacy_id_is_named_as_legacy_not_merely_malformed(self) -> None:
        """The error has to say why, or the next reader re-derives R2 from scratch."""
        assert is_legacy_chunk_id("d41d8cd98f00b204e9800998ecf8427e") is True
        assert is_legacy_chunk_id("d41d8cd98f00") is True
        assert is_legacy_chunk_id(_cid(DOC_SHA, CHUNKER, (0, 120))) is False
        with pytest.raises(ContractError, match="pre-C2"):
            require_chunk_id("d41d8cd98f00b204e9800998ecf8427e")

    def test_a_bare_sha256_is_not_a_chunk_id(self) -> None:
        """A document hash must not be usable where a chunk id is expected."""
        assert is_chunk_id(DOC_SHA) is False

    def test_the_namespace_alone_is_not_enough(self) -> None:
        assert is_chunk_id(CHUNK_ID_NAMESPACE + "z" * 64) is False
        assert is_chunk_id(CHUNK_ID_NAMESPACE + "a" * 63) is False

    def test_a_real_c2_id_validates(self) -> None:
        minted = _cid(DOC_SHA, CHUNKER, (0, 120))
        assert is_chunk_id(minted) is True
        assert require_chunk_id(minted) == minted

    def test_a_non_string_is_rejected_rather_than_coerced(self) -> None:
        assert is_chunk_id(None) is False
        assert is_chunk_id(12345) is False


class TestIdenticalTextMeansIdenticalIdsAcrossDocuments:
    """Pinned deliberately, because a later wave will otherwise read it as a
    collision bug and "fix" it by putting doc_id into the digest — which would
    make the id positional again in everything but name, and would stop a
    content-addressed store from deduplicating anything.

    The digest is over `doc_sha256`, not `doc_id`. Two PMCIDs whose canonical
    text is byte-identical therefore share every chunk id, by construction."""

    def test_two_pmcids_with_identical_text_share_a_chunk_id(self) -> None:
        import hashlib

        text = "Amyloid beta plaques accumulate in the hippocampus. " * 5
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        first = ChunkRef.create(
            doc_id="PMC111111",
            doc_sha256=sha,
            span=(0, 52),
            chunker_id=CHUNKER,
            doc_char_count=len(text),
        )
        second = ChunkRef.create(
            doc_id="PMC222222",
            doc_sha256=sha,
            span=(0, 52),
            chunker_id=CHUNKER,
            doc_char_count=len(text),
        )
        assert first.chunk_id == second.chunk_id

    def test_but_the_two_refs_are_not_equal(self) -> None:
        """A chunk_id alone does not identify a document; (chunk_id, doc_id) does."""
        shared = _cid(DOC_SHA, CHUNKER, (0, 120))
        left = _ref(doc_id="PMC111111")
        right = _ref(doc_id="PMC222222")
        assert left.chunk_id == right.chunk_id == shared
        assert left != right
        assert len({left, right}) == 2

    def test_a_single_differing_character_separates_them(self) -> None:
        """The sharing is a property of identical bytes, not of similar documents."""
        import hashlib

        text = "Amyloid beta plaques accumulate in the hippocampus."
        other = text[:-1] + "!"
        left = _cid(hashlib.sha256(text.encode("utf-8")).hexdigest(), CHUNKER, (0, 51))
        right = _cid(hashlib.sha256(other.encode("utf-8")).hexdigest(), CHUNKER, (0, 51))
        assert left != right

    def test_grouping_by_document_must_use_doc_id(self) -> None:
        """The practical consequence, stated as an assertion so it is not folklore:
        a benchmark counting documents cannot count distinct chunk_ids."""
        refs = [_ref(doc_id="PMC111111"), _ref(doc_id="PMC222222")]
        assert len({r.chunk_id for r in refs}) == 1
        assert len({r.doc_id for r in refs}) == 2


class TestTwoChunkingsOfOneDocumentCoexist:
    """The bake-off requirement: the same document chunked two ways must produce
    two disjoint id sets, in one store, with no collision and no overwrite."""

    def test_the_same_span_under_two_chunkers_yields_two_ids(self) -> None:
        semantic = _ref(chunker_id="adaptive_biomedical@1.0.0/max_words=500")
        fixed = _ref(chunker_id="fixed_window@1.0.0/max_words=500")
        assert semantic.chunk_id != fixed.chunk_id
        assert semantic.doc_id == fixed.doc_id

    def test_a_version_bump_alone_separates_two_chunkings(self) -> None:
        old = _cid(DOC_SHA, "adaptive@1.0.0/max_words=500", (0, 120))
        new = _cid(DOC_SHA, "adaptive@1.1.0/max_words=500", (0, 120))
        assert old != new

    def test_two_full_chunkings_share_no_ids(self) -> None:
        spans = [(0, 100), (80, 200), (180, 300)]
        first = {_cid(DOC_SHA, "adaptive@1.0.0/max_words=500", s) for s in spans}
        second = {_cid(DOC_SHA, "adaptive@1.0.0/max_words=250", s) for s in spans}
        assert len(first) == len(spans)
        assert first.isdisjoint(second)


class TestAChunkerIdRoundTrips:
    def test_encode_then_parse_is_the_identity(self) -> None:
        original = ChunkerId.of("adaptive_biomedical", "1.0.0", max_words=500, overlap_sentences=2)
        assert ChunkerId.parse(original.encode()) == original

    def test_parameter_order_does_not_change_the_encoding(self) -> None:
        """Otherwise one chunking would mint two id sets depending on kwarg order."""
        left = ChunkerId.of("adaptive", "1.0.0", max_words=500, min_words=60)
        right = ChunkerId.of("adaptive", "1.0.0", min_words=60, max_words=500)
        assert left.encode() == right.encode()
        assert left == right

    def test_the_encoding_is_a_plain_json_serialisable_string(self) -> None:
        """Task 7's index/sparse/graph manifests pin `chunker_id` as a JSON value."""
        import json

        encoded = ChunkerId.of("adaptive", "1.0.0", max_words=500).encode()
        assert isinstance(encoded, str)
        assert json.loads(json.dumps({"chunker_id": encoded}))["chunker_id"] == encoded

    def test_parameters_that_change_output_are_visible_in_the_id(self) -> None:
        encoded = ChunkerId.of("adaptive", "1.0.0", max_words=500, overlap_sentences=2).encode()
        assert encoded == "adaptive@1.0.0/max_words=500,overlap_sentences=2"

    def test_a_parameterless_chunker_encodes_to_name_and_version(self) -> None:
        assert ChunkerId.of("whole_document", "1.0.0").encode() == "whole_document@1.0.0"

    def test_floats_and_bools_round_trip_through_canonical_text(self) -> None:
        original = ChunkerId.of("adaptive", "1.0.0", similarity_threshold=0.8, use_sections=True)
        assert original.encode() == "adaptive@1.0.0/similarity_threshold=0.8,use_sections=true"
        assert ChunkerId.parse(original.encode()) == original

    def test_a_separator_cannot_be_smuggled_into_a_name_or_value(self) -> None:
        for bad in ("adaptive@evil", "adaptive/evil", "adaptive,evil", "adaptive=evil"):
            with pytest.raises(ContractError):
                ChunkerId.of(bad, "1.0.0")
        with pytest.raises(ContractError):
            ChunkerId.of("adaptive", "1.0.0", note="a,b=c")

    def test_a_version_must_be_a_real_version(self) -> None:
        for bad in ("", "1", "1.0", "v1.0.0", "latest"):
            with pytest.raises(ContractError):
                ChunkerId.of("adaptive", bad)

    def test_a_non_finite_parameter_is_refused(self) -> None:
        with pytest.raises(ContractError):
            ChunkerId.of("adaptive", "1.0.0", threshold=float("nan"))

    def test_a_malformed_encoding_does_not_parse(self) -> None:
        for bad in ("adaptive", "adaptive@1.0.0/", "adaptive@1.0.0/n", "@1.0.0", "Adaptive@1.0.0"):
            with pytest.raises(ContractError):
                ChunkerId.parse(bad)

    def test_a_duplicate_parameter_key_is_refused(self) -> None:
        with pytest.raises(ContractError):
            ChunkerId.parse("adaptive@1.0.0/n=1,n=2")


class TestASpanPointsIntoTheCanonicalDocumentText:
    def test_a_reversed_span_is_refused(self) -> None:
        with pytest.raises(ContractError):
            validate_span((120, 0))

    def test_an_empty_span_is_refused(self) -> None:
        """A zero-length chunk has no content to be content-addressed by."""
        with pytest.raises(ContractError):
            validate_span((7, 7))

    def test_a_negative_offset_is_refused(self) -> None:
        with pytest.raises(ContractError):
            validate_span((-1, 120))
        with pytest.raises(ContractError):
            validate_span((-5, -1))

    def test_a_span_past_the_end_of_the_document_is_refused(self) -> None:
        with pytest.raises(ContractError):
            validate_span((0, 121), doc_char_count=120)

    def test_a_span_ending_exactly_at_the_end_is_accepted(self) -> None:
        assert validate_span((0, 120), doc_char_count=120) == (0, 120)

    def test_a_non_integer_span_is_refused(self) -> None:
        for bad in ((0.5, 10), ("0", "10"), (0,), (0, 10, 20), None, True):
            with pytest.raises(ContractError):
                validate_span(bad)  # type: ignore[arg-type]

    def test_a_boolean_offset_is_refused(self) -> None:
        """`True` is an int in Python; it is not an offset."""
        with pytest.raises(ContractError):
            validate_span((False, True))

    def test_a_chunk_ref_refuses_a_bad_span(self) -> None:
        with pytest.raises(ContractError):
            _ref(span=(120, 0))

    def test_a_chunk_ref_checks_the_span_against_the_document_length(self) -> None:
        with pytest.raises(ContractError):
            ChunkRef.create(
                doc_id="PMC1",
                doc_sha256=DOC_SHA,
                span=(0, 500),
                chunker_id=CHUNKER,
                doc_char_count=400,
            )

    def test_the_document_length_cannot_be_skipped_by_omission(self) -> None:
        """Task 5 computes containment from `span` alone, so a span that may run
        past the end of its document is not a check a caller gets to forget."""
        with pytest.raises(TypeError):
            ChunkRef.create(  # type: ignore[call-arg]
                doc_id="PMC1", doc_sha256=DOC_SHA, span=(0, 500), chunker_id=CHUNKER
            )
        with pytest.raises(TypeError):
            chunk_id_for(DOC_SHA, CHUNKER, (0, 500))  # type: ignore[call-arg]

    def test_skipping_the_check_requires_naming_the_sentinel(self) -> None:
        """The opt-out exists — re-hydration is real — but it is spelled out."""
        ref = ChunkRef.create(
            doc_id="PMC1",
            doc_sha256=DOC_SHA,
            span=(0, 500),
            chunker_id=CHUNKER,
            doc_char_count=DOC_LENGTH_UNVERIFIED,
        )
        assert ref.span == (0, 500)
        assert repr(DOC_LENGTH_UNVERIFIED) == "DOC_LENGTH_UNVERIFIED"

    def test_the_sentinel_does_not_change_the_id(self) -> None:
        """Declining the check must not fork the id space."""
        checked = chunk_id_for(DOC_SHA, CHUNKER, (0, 120), doc_char_count=DOC_CHARS)
        unchecked = chunk_id_for(
            DOC_SHA, CHUNKER, (0, 120), doc_char_count=DOC_LENGTH_UNVERIFIED
        )
        assert checked == unchecked

    def test_a_nonsense_document_length_is_refused(self) -> None:
        for bad in ("400", 4.0, True):
            with pytest.raises(ContractError):
                validate_span((0, 120), doc_char_count=bad)  # type: ignore[arg-type]


class TestAChunkRefAnswersContainmentFromTheSpanAlone:
    """Task 5 derives chunk-level metrics from document-level qrels by asking
    which chunks contain a passage. That question must be answerable without
    loading any text."""

    def test_the_span_is_half_open(self) -> None:
        ref = _ref(span=(10, 20))
        assert ref.contains_offset(10) is True
        assert ref.contains_offset(19) is True
        assert ref.contains_offset(20) is False
        assert ref.contains_offset(9) is False

    def test_containment_of_a_whole_span(self) -> None:
        ref = _ref(span=(10, 40))
        assert ref.contains_span((10, 40)) is True
        assert ref.contains_span((15, 30)) is True
        assert ref.contains_span((5, 30)) is False
        assert ref.contains_span((30, 50)) is False

    def test_overlap_is_weaker_than_containment(self) -> None:
        ref = _ref(span=(10, 40))
        assert ref.overlaps_span((30, 50)) is True
        assert ref.overlaps_span((0, 11)) is True
        assert ref.overlaps_span((40, 50)) is False
        assert ref.overlaps_span((0, 10)) is False

    def test_length_is_the_span_width(self) -> None:
        assert _ref(span=(10, 40)).length == 30

    def test_the_text_comes_from_the_canonical_document(self) -> None:
        import hashlib

        text = "0123456789" * 20
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        ref = ChunkRef.create(
            doc_id="PMC1", doc_sha256=sha, span=(10, 20), chunker_id=CHUNKER, doc_char_count=len(text)
        )
        assert ref.text_from(text) == "0123456789"

    def test_the_wrong_document_cannot_supply_the_text(self) -> None:
        """The span means nothing against a differently normalised string."""
        ref = _ref(span=(0, 10))
        with pytest.raises(ContractError):
            ref.text_from("a different canonical text entirely")


class TestAChunkRefIsFrozenAndSelfConsistent:
    def test_it_is_immutable(self) -> None:
        ref = _ref()
        with pytest.raises(Exception):  # noqa: B017 - FrozenInstanceError is a dataclass detail
            ref.chunk_id = "c2_" + "0" * 64  # type: ignore[misc]

    def test_a_hand_written_chunk_id_is_refused(self) -> None:
        """`chunk_id_for` is the only way to mint an id; direct construction with
        any other value does not build."""
        with pytest.raises(ContractError):
            ChunkRef(
                chunk_id=CHUNK_ID_NAMESPACE + "0" * 64,
                doc_id="PMC1",
                doc_sha256=DOC_SHA,
                span=(0, 120),
                section=None,
                chunker_id=CHUNKER,
            )

    def test_a_correctly_derived_id_builds(self) -> None:
        derived = _cid(DOC_SHA, CHUNKER, (0, 120))
        ref = ChunkRef(
            chunk_id=derived,
            doc_id="PMC1",
            doc_sha256=DOC_SHA,
            span=(0, 120),
            section=None,
            chunker_id=CHUNKER,
        )
        assert ref.chunk_id == derived

    def test_the_doc_id_is_the_join_key_back_to_c1(self) -> None:
        assert _ref(doc_id="PMC1234567").doc_id == "PMC1234567"

    def test_an_empty_or_whitespace_doc_id_is_refused(self) -> None:
        for bad in ("", "   ", "PMC 123", "PMC\n123"):
            with pytest.raises(ContractError):
                _ref(doc_id=bad)

    def test_an_empty_section_is_none_not_an_empty_string(self) -> None:
        assert _ref(section=None).section is None
        with pytest.raises(ContractError):
            _ref(section="")

    def test_identity_comes_from_content_not_from_the_object(self) -> None:
        """Rewritten after review: the previous version asserted only that two
        equal dataclasses are equal and hashable, which `@dataclass(frozen=True)`
        gives for free and which passed with the content-derived id removed.

        This version pins the three claims that are actually load-bearing:
        two INDEPENDENT construction paths agree; `section` is metadata and is
        deliberately outside the identity; and a one-character span difference is
        inside it."""
        minted = _ref(section="Methods")
        rehydrated = ChunkRef(
            chunk_id=_cid(DOC_SHA, CHUNKER, (0, 120)),
            doc_id="PMC1234567",
            doc_sha256=DOC_SHA,
            span=(0, 120),
            section="Methods",
            chunker_id=CHUNKER,
        )
        assert minted == rehydrated
        assert len({minted, rehydrated}) == 1

        relabelled = _ref(section="Results")
        assert relabelled.chunk_id == minted.chunk_id, "section must not rename a chunk"
        assert relabelled != minted, "but it is still a different reference"

        moved = _ref(span=(0, 121))
        assert moved.chunk_id != minted.chunk_id
        assert len({minted, relabelled, moved}) == 3


class TestAScoreMustDeclareItsScale:
    """C3. The audit: RRF scores, cosine and cross-encoder scores are mixed into
    one "score" key and compared. The scale is the field that stops that."""

    def test_score_scale_has_no_default(self) -> None:
        with pytest.raises(TypeError):
            RetrievalResult(  # type: ignore[call-arg]
                chunk_id=_ref().chunk_id,
                doc_id="PMC1",
                score=0.5,
                retriever_id="dense",
                rank=1,
            )

    def test_an_unknown_scale_is_refused(self) -> None:
        with pytest.raises(ContractError):
            _result(score_scale="vibes")

    def test_the_vocabulary_covers_every_scale_that_ships_today(self) -> None:
        assert {COSINE, BM25_OKAPI, RRF, CROSS_ENCODER, UNCALIBRATED} <= SCORE_SCALE_NAMES

    def test_the_two_existing_values_are_unchanged(self) -> None:
        """Re-declared here rather than imported so the contract stays dependency
        free; this test is what keeps the two declarations identical, so nothing
        already persisted changes meaning."""
        from mao.rag import reranker

        assert CROSS_ENCODER == reranker.CROSS_ENCODER == "cross_encoder"
        assert UNCALIBRATED == reranker.UNCALIBRATED == "uncalibrated"

    def test_a_score_outside_its_declared_scale_is_refused(self) -> None:
        """27.17 was the real number that cleared a 0.10 threshold. Claiming it is
        a cosine or a cross-encoder probability must not build."""
        with pytest.raises(ContractError):
            _result(score=27.17, score_scale=COSINE)
        with pytest.raises(ContractError):
            _result(score=27.17, score_scale=CROSS_ENCODER)

    def test_the_same_number_is_fine_when_the_scale_admits_it(self) -> None:
        assert _result(score=27.17, score_scale=BM25_OKAPI).score == pytest.approx(27.17)
        assert _result(score=27.17, score_scale=UNCALIBRATED).score == pytest.approx(27.17)

    def test_a_non_finite_score_is_refused(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ContractError):
                _result(score=bad, score_scale=UNCALIBRATED)

    def test_an_integer_score_is_stored_as_a_float(self) -> None:
        assert isinstance(_result(score=1, score_scale=UNCALIBRATED).score, float)

    def test_a_boolean_is_not_a_score(self) -> None:
        with pytest.raises(ContractError):
            _result(score=True, score_scale=UNCALIBRATED)


class TestRankIsOneBased:
    def test_the_best_result_is_rank_one(self) -> None:
        assert RANK_BASE == 1, "the docstrings, the manifests and Wave 6 all assume 1"
        assert _result(rank=RANK_BASE).rank == 1

    def test_rank_zero_is_refused(self) -> None:
        """Zero is refused so a missing or defaulted rank cannot pass as the top hit."""
        with pytest.raises(ContractError):
            _result(rank=RANK_BASE - 1)

    def test_a_negative_rank_is_refused(self) -> None:
        with pytest.raises(ContractError):
            _result(rank=-1)

    def test_a_non_integer_rank_is_refused(self) -> None:
        for bad in (1.5, "1", None, True):
            with pytest.raises(ContractError):
                _result(rank=bad)

    def test_a_retriever_id_is_required_and_shaped(self) -> None:
        for bad in ("", "   ", "dense leg", "dense\tleg"):
            with pytest.raises(ContractError):
                _result(retriever_id=bad)
        assert _result(retriever_id="fusion.rrf").retriever_id == "fusion.rrf"


class TestTwoScoresOnDifferentScalesAreNotComparable:
    """Without this rule Waves 6-9 compare them anyway — which is exactly how a
    BM25 27.17 came to clear a threshold of 0.10."""

    def test_one_scale_is_comparable(self) -> None:
        left = _result(score=0.9, score_scale=COSINE, rank=1)
        right = _result(score=0.4, score_scale=COSINE, rank=2)
        assert scores_are_comparable(left, right) is True

    def test_cosine_against_bm25_is_refused(self) -> None:
        cosine = _result(score=0.9, score_scale=COSINE, retriever_id="dense")
        bm25 = _result(score=27.17, score_scale=BM25_OKAPI, retriever_id="sparse")
        assert scores_are_comparable(cosine, bm25) is False

    def test_cross_encoder_against_rrf_is_refused(self) -> None:
        ce = _result(score=0.85, score_scale=CROSS_ENCODER, retriever_id="reranker")
        rrf = _result(score=0.0163, score_scale=RRF, retriever_id="fusion.rrf")
        assert scores_are_comparable(ce, rrf) is False

    def test_two_uncalibrated_scores_from_different_retrievers_are_refused(self) -> None:
        """"Unknown" is not a scale two legs can be assumed to share — that
        assumption is the original defect, one list carrying both an unbounded
        BM25 score and a 0-1 cosine, all of it marked uncalibrated."""
        left = _result(score=27.17, score_scale=UNCALIBRATED, retriever_id="sparse")
        right = _result(score=0.42, score_scale=UNCALIBRATED, retriever_id="dense")
        assert scores_are_comparable(left, right) is False

    def test_two_uncalibrated_scores_from_one_retriever_are_ordinally_comparable(self) -> None:
        """One code path emits one scale even when that scale has no name, so a
        single leg's own output may still be sorted."""
        left = _result(score=27.17, score_scale=UNCALIBRATED, retriever_id="sparse", rank=1)
        right = _result(score=25.52, score_scale=UNCALIBRATED, retriever_id="sparse", rank=2)
        assert scores_are_comparable(left, right) is True

    def test_a_mixed_list_is_refused_wholesale(self) -> None:
        mixed = [
            _result(score=0.9, score_scale=COSINE, retriever_id="dense", rank=1),
            _result(score=27.17, score_scale=BM25_OKAPI, retriever_id="sparse", rank=2),
        ]
        with pytest.raises(ContractError, match="score_scale"):
            require_comparable_scores(mixed)

    def test_a_uniform_list_passes(self) -> None:
        uniform = [
            _result(score=0.9, score_scale=COSINE, retriever_id="dense", rank=1),
            _result(score=0.4, score_scale=COSINE, retriever_id="dense", rank=2),
        ]
        require_comparable_scores(uniform)

    def test_an_empty_or_single_list_passes(self) -> None:
        require_comparable_scores([])
        require_comparable_scores([_result()])


class TestTheIncumbentChunkDictAdaptsWithoutABehaviourChange:
    """Task 2 decomposes `retriever.py` into modules that still return
    `list[dict[str, Any]]`. The adapter is how those dicts become C3 without
    anyone rewriting a retrieval leg."""

    def test_a_vector_leg_dict_adapts(self) -> None:
        chunk = {
            "text": "amyloid beta plaques",
            "source": "PMC1234567",
            "chunk_id": "d41d8cd98f00b204e9800998ecf8427e",
            "score": 0.83,
            "retrieval_method": "vector",
        }
        result = RetrievalResult.from_chunk_dict(
            chunk, score_scale=COSINE, retriever_id="dense.chroma", rank=1
        )
        assert result.chunk_id == "d41d8cd98f00b204e9800998ecf8427e"
        assert result.doc_id == "PMC1234567"
        assert result.score == pytest.approx(0.83)
        assert result.score_scale == COSINE
        assert result.rank == 1

    def test_an_explicit_doc_id_key_wins_over_source(self) -> None:
        chunk = {"chunk_id": "abc123", "doc_id": "PMC9", "source": "file.txt", "score": 1.0}
        result = RetrievalResult.from_chunk_dict(
            chunk, score_scale=BM25_OKAPI, retriever_id="sparse", rank=3
        )
        assert result.doc_id == "PMC9"

    def test_the_scale_is_never_inferred_from_retrieval_method(self) -> None:
        """Guessing the scale from a method name is the same class of mistake as
        the comment that read "sort by existing cosine score"."""
        chunk = {"chunk_id": "abc123", "source": "PMC1", "score": 27.17, "retrieval_method": "bm25"}
        with pytest.raises(TypeError):
            RetrievalResult.from_chunk_dict(  # type: ignore[call-arg]
                chunk, retriever_id="sparse", rank=1
            )

    def test_a_dict_with_no_identity_is_refused(self) -> None:
        with pytest.raises(ContractError):
            RetrievalResult.from_chunk_dict(
                {"text": "t", "source": "PMC1", "score": 0.5},
                score_scale=COSINE,
                retriever_id="dense",
                rank=1,
            )

    def test_a_dict_with_no_document_is_refused(self) -> None:
        with pytest.raises(ContractError):
            RetrievalResult.from_chunk_dict(
                {"chunk_id": "abc", "score": 0.5}, score_scale=COSINE, retriever_id="dense", rank=1
            )

    def test_a_present_but_empty_doc_id_is_an_error_not_a_fallback(self) -> None:
        """An empty value is a malformed row, not a request to try 'source'.
        Falling through would attribute the hit to a document the row did not
        name, which is the opposite of what a join key is for."""
        for empty in ("", "   "):
            with pytest.raises(ContractError, match="present but empty"):
                RetrievalResult.from_chunk_dict(
                    {"chunk_id": "abc", "doc_id": empty, "source": "PMC9", "score": 0.5},
                    score_scale=COSINE,
                    retriever_id="dense",
                    rank=1,
                )

    def test_an_absent_doc_id_still_falls_back_to_source(self) -> None:
        """Absent stays absent: different legs really do name the field differently."""
        result = RetrievalResult.from_chunk_dict(
            {"chunk_id": "abc", "source": "PMC9", "score": 0.5},
            score_scale=COSINE,
            retriever_id="dense",
            rank=1,
        )
        assert result.doc_id == "PMC9"

    def test_a_present_but_empty_source_is_also_an_error(self) -> None:
        with pytest.raises(ContractError, match="present but empty"):
            RetrievalResult.from_chunk_dict(
                {"chunk_id": "abc", "source": "", "score": 0.5},
                score_scale=COSINE,
                retriever_id="dense",
                rank=1,
            )

    def test_an_empty_explicit_doc_id_argument_is_an_error(self) -> None:
        with pytest.raises(ContractError, match="present but empty"):
            RetrievalResult.from_chunk_dict(
                {"chunk_id": "abc", "source": "PMC9", "score": 0.5},
                score_scale=COSINE,
                retriever_id="dense",
                rank=1,
                doc_id="",
            )

    def test_a_missing_score_is_refused_rather_than_defaulted_to_zero(self) -> None:
        """A default would mint a score the leg never produced."""
        with pytest.raises(ContractError):
            RetrievalResult.from_chunk_dict(
                {"chunk_id": "abc", "source": "PMC1"},
                score_scale=COSINE,
                retriever_id="dense",
                rank=1,
            )

    def test_a_legacy_id_adapts_but_does_not_claim_to_be_c2(self) -> None:
        """The transition is explicit: a C3 result can carry a pre-C2 id, and says
        so, so a benchmark can refuse the ones that are not joinable."""
        legacy = RetrievalResult.from_chunk_dict(
            {"chunk_id": "d41d8cd98f00", "source": "PMC1", "score": 0.5},
            score_scale=COSINE,
            retriever_id="dense",
            rank=1,
        )
        assert legacy.has_c2_chunk_id is False
        assert _result().has_c2_chunk_id is True

    def test_a_chunk_ref_converts_to_a_result_directly(self) -> None:
        ref = _ref()
        result = RetrievalResult.for_chunk(ref, score=0.5, score_scale=COSINE, retriever_id="dense", rank=2)
        assert result.chunk_id == ref.chunk_id
        assert result.doc_id == ref.doc_id
        assert result.has_c2_chunk_id is True

    def test_a_result_is_frozen(self) -> None:
        result = _result()
        with pytest.raises(Exception):  # noqa: B017 - FrozenInstanceError is a dataclass detail
            result.score = 9.0  # type: ignore[misc]


class TestTheContractIsFrozenAndVersioned:
    """The Wave-3 exit gate wants C2 and C3 "frozen and documented". The pinned
    fingerprint is the freeze: a silent field or vocabulary change is a red build
    here rather than a surprise in Wave 6."""

    #: Update this literal ONLY together with CONTRACT_VERSION, and only when the
    #: change to the contract is deliberate and recorded.
    #:
    #: 1.0.0 -> 1.1.0: the digest was widened from the score-scale NAMES to the
    #: whole enforced surface, after review proved a range change (COSINE to
    #: [0, 1], RRF's lower bound dropped) left the old pin matching; and
    #: `doc_char_count` became a required argument on the minting path.
    PINNED_FINGERPRINT = "8064724c0bdb8ba91e1ab7d0a6489c72d91cadf1e4d1f6effb808c085d38b9a8"

    def test_the_fingerprint_matches_its_pin(self) -> None:
        assert contract_fingerprint() == self.PINNED_FINGERPRINT, (
            "Something the contract ENFORCES changed — a field, a pattern, the span "
            "or rank constants, the score-scale vocabulary, or a score range. That "
            "is allowed, but it must be deliberate: bump CONTRACT_VERSION and this "
            "pin together, and say so in the Wave-3 record."
        )

    def test_the_fingerprint_is_the_digest_of_the_lines_it_claims(self) -> None:
        """Rewritten after review: the previous version compared
        `contract_fingerprint()` with itself, which passes for any function at
        all — including one that returns a constant. This recomputes the digest
        independently, so a stubbed or disconnected fingerprint fails."""
        expected = hashlib.sha256("\n".join(contract_lines()).encode("utf-8")).hexdigest()
        assert contract_fingerprint() == expected
        assert len(contract_lines()) > 20, "the digest must cover the enforced surface"

    def test_the_fingerprint_is_stable_across_processes(self) -> None:
        """The exit gate records this value from one process and a later wave
        checks it from another."""
        snippet = (
            "from mao.rag.contracts import contract_fingerprint;"
            "print(contract_fingerprint())"
        )
        out = subprocess.run(
            [sys.executable, "-c", snippet],
            check=True,
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONHASHSEED="7"),
            cwd=str(REPO_ROOT),
        )
        assert out.stdout.strip() == contract_fingerprint()

    def test_the_contract_version_participates_in_the_fingerprint(self) -> None:
        """Rewritten after review: the previous version restated the literal, and
        passed whether or not the version was connected to anything. A version
        that does not move the fingerprint cannot be used to signal a change."""
        from mao.rag import contracts

        assert isinstance(CONTRACT_VERSION, str)
        json.dumps({"contract_version": CONTRACT_VERSION})  # manifests must carry it

        before = contract_fingerprint()
        original = contracts.CONTRACT_VERSION
        try:
            contracts.CONTRACT_VERSION = "mao.rag.contracts/9.9.9"
            assert contract_fingerprint() != before
        finally:
            contracts.CONTRACT_VERSION = original
        assert contract_fingerprint() == before

    def test_the_fingerprint_covers_the_score_scale_vocabulary(self) -> None:
        """A sixth scale added without a version bump must not slip through."""
        from mao.rag import contracts

        before = contract_fingerprint()
        original = contracts.SCORE_SCALE_NAMES
        try:
            contracts.SCORE_SCALE_NAMES = frozenset(original | {"invented"})  # type: ignore[misc]
            assert contract_fingerprint() != before
        finally:
            contracts.SCORE_SCALE_NAMES = original  # type: ignore[misc]
        assert contract_fingerprint() == before

    def test_the_fingerprint_covers_the_enforced_score_ranges(self) -> None:
        """Added after review, which proved on scratch copies that narrowing
        COSINE to [0, 1] or dropping RRF's lower bound left the pin MATCHING and
        all tests green. A range IS the enforcement — a fingerprint that misses a
        range change is evidence the exit gate would be wrong to trust."""
        from mao.rag import contracts

        before = contract_fingerprint()
        original = contracts.SCORE_SCALES
        for mutated in (
            {**original, COSINE: ScoreScaleSpec(COSINE, 0.0, 1.0, "narrowed")},
            {**original, RRF: ScoreScaleSpec(RRF, None, None, "unbounded below")},
            {**original, CROSS_ENCODER: ScoreScaleSpec(CROSS_ENCODER, 0.0, 100.0, "widened")},
        ):
            try:
                contracts.SCORE_SCALES = MappingProxyType(mutated)  # type: ignore[misc]
                assert contract_fingerprint() != before, (
                    "a change to an enforced score range did not move the fingerprint"
                )
            finally:
                contracts.SCORE_SCALES = original  # type: ignore[misc]
        assert contract_fingerprint() == before

    def test_the_fingerprint_covers_the_span_and_rank_constants(self) -> None:
        from mao.rag import contracts

        before = contract_fingerprint()
        original = contracts.RANK_BASE
        try:
            contracts.RANK_BASE = 0
            assert contract_fingerprint() != before, "flipping to 0-based ranks must be loud"
        finally:
            contracts.RANK_BASE = original
        assert contract_fingerprint() == before

    def test_the_fingerprint_covers_the_enforced_patterns(self) -> None:
        """Loosening the chunk-id pattern is a contract change, not a refactor."""
        from mao.rag import contracts

        before = contract_fingerprint()
        original = contracts._CHUNK_ID_RE
        try:
            contracts._CHUNK_ID_RE = re.compile(r"\Ac2_[0-9a-f]{12}\Z")
            assert contract_fingerprint() != before
        finally:
            contracts._CHUNK_ID_RE = original
        assert contract_fingerprint() == before

    def test_prose_is_deliberately_outside_the_fingerprint(self) -> None:
        """A documentation edit must not invalidate a pin, or the pin becomes
        noise that reviewers learn to re-baseline without reading."""
        from mao.rag import contracts

        before = contract_fingerprint()
        original = contracts.SCORE_SCALES
        spec = original[COSINE]
        try:
            contracts.SCORE_SCALES = MappingProxyType(  # type: ignore[misc]
                {**original, COSINE: ScoreScaleSpec(COSINE, spec.lower, spec.upper, "reworded")}
            )
            assert contract_fingerprint() == before
        finally:
            contracts.SCORE_SCALES = original  # type: ignore[misc]

    def test_the_fingerprint_assumes_string_annotations(self) -> None:
        """`contract_lines()` reads `dataclasses.Field.type` as source text, which
        is true only while `from __future__ import annotations` is in effect in
        contracts.py. Without it every field type becomes a type object, every
        field line changes, and the fingerprint moves for a reason no message
        would explain. Pinned rather than handled: the failure is louder and the
        fix is one line."""
        from mao.rag import contracts

        assert contracts.annotations is __future__.annotations, (
            "mao/rag/contracts.py must keep `from __future__ import annotations`; "
            "the contract fingerprint depends on annotations staying strings"
        )
        observed = {
            type(field.type)
            for contract in (ChunkerId, ChunkRef, RetrievalResult)
            for field in dataclasses.fields(contract)
        }
        assert observed == {str}, f"expected string annotations, got {observed}"


class TestTheContractModuleStaysCheap:
    """It is imported by every retrieval module; it must not drag a model in."""

    def test_it_imports_nothing_heavy(self) -> None:
        snippet = (
            "import sys; import mao.rag.contracts; "
            "banned = {'torch', 'sentence_transformers', 'chromadb', 'qdrant_client', "
            "'FlagEmbedding', 'mao.rag.retriever', 'mao.rag.reranker', 'mao.core.config'}; "
            "leaked = sorted(banned & set(sys.modules)); "
            "print(','.join(leaked))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", snippet],
            check=True,
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert completed.stdout.strip() == ""
