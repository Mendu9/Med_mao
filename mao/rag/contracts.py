"""The frozen Phase-2 chunk (C2) and retrieval-result (C3) contracts.

The P2-2 retrieval-stack audit (§4) classified both of these BLOCKING: every
Wave 4-11 group reads or writes one of them, so they are the join points that
make parallel worktrees safe. They live here, together, in a module with no
dependencies beyond the standard library — no vector-store client, no
``torch``, no ``sentence_transformers``, no ``mao.rag.retriever`` — because a
contract that is expensive to import gets copied instead of imported.

C2 — the chunk contract (:class:`ChunkRef`)
-------------------------------------------

A chunk id is **content-derived**::

    chunk_id = "c2_" + sha256(domain || doc_sha256 || chunker_id || start || end)

and :func:`chunk_id_for` is the only way to produce one: :class:`ChunkRef`
recomputes the digest in ``__post_init__`` and refuses any other value, so a
hand-written or migrated id cannot enter the type.

**Every pre-C2 chunk_id is invalid by design.** This is R2 stated as a rule
rather than discovered as a surprise. The incumbent ids are positional —
``md5(f"{doc_id}:{chunk_index}:{chunk_text[:50]}")`` in :mod:`mao.rag.chunker`
and ``md5(f"{source}_{idx}")[:12]`` in the ``mao.data.ingest_*`` scripts — so
re-chunking a document silently renames every chunk in it and no two chunking
runs are comparable. Those ids carry no namespace and :func:`is_chunk_id`
rejects them; :func:`require_chunk_id` names them as pre-C2 rather than merely
malformed, so the next reader does not have to re-derive why.

The digest takes the full 64-hex SHA-256 with no truncation, so there is no
collision budget to defend against a corpus of 584 documents today or the
~10,000 the corpus scaling contract targets for V4.

Because the digest is over ``doc_sha256`` and not over ``doc_id``, **two
documents whose canonical text is byte-identical share every chunk id.** That is
the definition of content-derived, not a collision, but it has consequences a
later wave must not rediscover as a bug: a ``chunk_id`` alone does not identify a
document, ``(chunk_id, doc_id)`` does, and a benchmark counting documents must
group on ``doc_id``. :func:`chunk_id_for` states it in full and a test pins it.

``doc_id`` is the pmcid and is the join key back to C1
(``documents.parquet``). ``span`` is a half-open ``(start, end)`` pair of char
offsets **into the canonical document text** whose SHA-256 is ``doc_sha256``,
which is what lets containment be answered from the span alone, with no text
loaded — :meth:`ChunkRef.contains_span` and :meth:`ChunkRef.overlaps_span`.

C3 — the retrieval-result contract (:class:`RetrievalResult`)
-------------------------------------------------------------

``chunk_id · doc_id · score · score_scale · retriever_id · rank``.

``score_scale`` has **no default**. RRF scores, cosine similarities and
cross-encoder probabilities are mixed under one ``"score"`` key today and
compared; ``tests/rag/test_score_scale_is_consistent.py`` records what that
cost. ``CROSS_ENCODER`` and ``UNCALIBRATED`` keep the exact string values
:mod:`mao.rag.reranker` already ships so nothing already persisted changes
meaning — they are re-declared rather than imported to keep this module free of
:mod:`mao.core.config`, and a test asserts the two declarations are identical.

:func:`scores_are_comparable` is the declared rule. Two different scales are
never comparable, and two ``UNCALIBRATED`` scores are comparable only within one
``retriever_id``: "unknown" is not a scale that two legs can be assumed to
share, which is precisely how one list came to carry an unbounded BM25 score
beside a 0-1 cosine.

Versioning
----------

:data:`CONTRACT_VERSION` names the contract and :func:`contract_fingerprint`
digests the whole enforced surface — frozen field names and annotations, every
compiled pattern, the span and rank constants, and every score scale *together
with the bounds enforced against it*. ``tests/rag/test_contracts.py`` pins that
fingerprint to a literal, so a silent change is a red build rather than a
reinterpretation of stored data in Wave 6. Narrowing what the digest covers
would be worse than having no digest, because the exit gate records it as
evidence the contract is frozen: see :func:`contract_lines` for exactly what is
in and what is deliberately out.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

#: Bump this together with the pinned fingerprint in ``tests/rag/test_contracts.py``
#: whenever a frozen field or the score-scale vocabulary changes.
CONTRACT_VERSION = "mao.rag.contracts/1.1.0"


class ContractError(ValueError):
    """A value does not satisfy C2 or C3. Contracts fail closed."""


# --------------------------------------------------------------------------
# chunker_id — name, version and the parameters that change the output
# --------------------------------------------------------------------------

#: Lowercase by construction: two spellings of one chunker would otherwise mint
#: two disjoint id sets for one chunking.
_CHUNKER_NAME_RE = re.compile(r"\A[a-z0-9][a-z0-9_.-]*\Z")
_CHUNKER_VERSION_RE = re.compile(r"\A[0-9]+\.[0-9]+\.[0-9]+\Z")
_PARAM_KEY_RE = re.compile(r"\A[a-z][a-z0-9_]*\Z")
#: Deliberately excludes ``@``, ``/``, ``,`` and ``=`` — the four separators —
#: so an encoded chunker_id parses back to exactly one triple.
_PARAM_VALUE_RE = re.compile(r"\A[A-Za-z0-9._+-]+\Z")

_NAME_VERSION_SEP = "@"
_PARAM_SEP = "/"
_PARAM_DELIM = ","
_PARAM_ASSIGN = "="


def _canonical_param_value(key: str, value: object) -> str:
    """One canonical spelling per value, so equal parameters give equal ids."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(
                f"chunker parameter {key!r} must be a finite number, got {value!r}"
            )
        return repr(value)
    if isinstance(value, str):
        text = value
    else:
        raise ContractError(
            f"chunker parameter {key!r} must be a str, int, float or bool, "
            f"got {type(value).__name__}"
        )
    if not _PARAM_VALUE_RE.match(text):
        raise ContractError(
            f"chunker parameter {key!r} has value {text!r}, which is not "
            f"[A-Za-z0-9._+-]+; separators may not appear inside a value"
        )
    return text


@dataclass(frozen=True)
class ChunkerId:
    """Which chunker produced a chunk, precisely enough that two coexist.

    Encodes as ``name@version`` plus, when there are parameters,
    ``/key=value,key=value`` with the keys sorted — a plain JSON-serialisable
    string, which is the form the Wave-3 index, sparse and graph manifests pin.

    The parameters are the ones that change the output. For the incumbent
    adaptive biomedical chunker that is at least ``max_words``, ``min_words``,
    ``overlap_sentences`` and ``similarity_threshold``; a chunker that omits a
    parameter which changes its output has broken the contract in a way this
    type cannot detect, so the adopting chunker owns that completeness.
    """

    name: str
    version: str
    params: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _CHUNKER_NAME_RE.match(self.name):
            raise ContractError(
                f"chunker name {self.name!r} must be lowercase [a-z0-9][a-z0-9_.-]*"
            )
        if not isinstance(self.version, str) or not _CHUNKER_VERSION_RE.match(self.version):
            raise ContractError(
                f"chunker version {self.version!r} must be MAJOR.MINOR.PATCH; a "
                "floating version cannot separate two chunkings"
            )
        cleaned: list[tuple[str, str]] = []
        seen: set[str] = set()
        for entry in self.params:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ContractError(f"chunker parameter {entry!r} must be a (key, value) pair")
            key, value = entry
            if not isinstance(key, str) or not _PARAM_KEY_RE.match(key):
                raise ContractError(f"chunker parameter key {key!r} must be [a-z][a-z0-9_]*")
            if key in seen:
                raise ContractError(f"chunker parameter {key!r} is declared twice")
            seen.add(key)
            if not isinstance(value, str) or not _PARAM_VALUE_RE.match(value):
                raise ContractError(
                    f"chunker parameter {key!r} has value {value!r}, which is not "
                    "[A-Za-z0-9._+-]+"
                )
            cleaned.append((key, value))
        # Canonical order, so kwarg order cannot change a chunk_id.
        object.__setattr__(self, "params", tuple(sorted(cleaned)))

    @classmethod
    def of(cls, name: str, version: str, **params: object) -> ChunkerId:
        """Build from native parameter values, canonicalising each one."""
        return cls(
            name=name,
            version=version,
            params=tuple(
                (key, _canonical_param_value(key, value)) for key, value in sorted(params.items())
            ),
        )

    @classmethod
    def parse(cls, text: str) -> ChunkerId:
        """Recover a :class:`ChunkerId` from its encoding."""
        if not isinstance(text, str) or not text:
            raise ContractError(f"chunker_id must be a non-empty string, got {text!r}")
        head, sep, tail = text.partition(_PARAM_SEP)
        if sep and not tail:
            raise ContractError(f"chunker_id {text!r} ends with '{_PARAM_SEP}' and no parameters")
        name, name_sep, version = head.partition(_NAME_VERSION_SEP)
        if not name_sep:
            raise ContractError(
                f"chunker_id {text!r} must be 'name{_NAME_VERSION_SEP}version' "
                f"optionally followed by '{_PARAM_SEP}key{_PARAM_ASSIGN}value'"
            )
        params: list[tuple[str, str]] = []
        if sep:
            for item in tail.split(_PARAM_DELIM):
                key, assign, value = item.partition(_PARAM_ASSIGN)
                if not assign:
                    raise ContractError(
                        f"chunker_id {text!r} has parameter {item!r} with no "
                        f"'{_PARAM_ASSIGN}'"
                    )
                params.append((key, value))
        return cls(name=name, version=version, params=tuple(params))

    def encode(self) -> str:
        """The canonical string form. Round-trips through :meth:`parse`."""
        encoded = f"{self.name}{_NAME_VERSION_SEP}{self.version}"
        if self.params:
            joined = _PARAM_DELIM.join(
                f"{key}{_PARAM_ASSIGN}{value}" for key, value in self.params
            )
            encoded = f"{encoded}{_PARAM_SEP}{joined}"
        return encoded

    def __str__(self) -> str:
        return self.encode()


def require_chunker_id(value: str | ChunkerId) -> str:
    """Normalise to the canonical encoded form, or raise :class:`ContractError`."""
    if isinstance(value, ChunkerId):
        return value.encode()
    return ChunkerId.parse(value).encode()


# --------------------------------------------------------------------------
# spans — half-open char offsets into the canonical document text
# --------------------------------------------------------------------------

#: Offsets are 0-based into the canonical document text, and a chunk must have
#: at least one character. Both are enforced below and both are fingerprinted.
_SPAN_MIN_START = 0
_SPAN_MIN_LENGTH = 1


class _UnverifiedDocLength:
    """The type of :data:`DOC_LENGTH_UNVERIFIED`. Never instantiate a second one."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "DOC_LENGTH_UNVERIFIED"


#: The only way to mint a chunk id without checking ``end <= len(document_text)``.
#:
#: Naming this at a call site is a declaration that the span was **not** verified
#: against the document it claims to cut. That matters beyond tidiness: the
#: benchmark derives chunk-level judgements from document-level qrels by
#: containment, computed from ``span`` alone, and a span that may run past the
#: end of its document makes that arithmetic unsound. The sentinel exists for
#: the two honest cases — re-deriving an id for a ref that was already validated
#: at mint time, and re-hydrating a stored ref whose row does not carry the
#: document length — and it cannot be reached by forgetting an argument.
DOC_LENGTH_UNVERIFIED = _UnverifiedDocLength()


def validate_span(
    span: Sequence[int],
    *,
    doc_char_count: int | _UnverifiedDocLength = DOC_LENGTH_UNVERIFIED,
) -> tuple[int, int]:
    """Return a validated ``(start, end)``, or raise :class:`ContractError`.

    Half-open and non-empty: ``0 <= start < end``, and ``end <= doc_char_count``
    unless the caller names :data:`DOC_LENGTH_UNVERIFIED`. A zero-length chunk is
    refused because it has no content for a content-derived id to address.
    """
    if isinstance(span, (str, bytes)) or not isinstance(span, Sequence):
        raise ContractError(f"span must be a (start, end) pair of ints, got {span!r}")
    if len(span) != 2:
        raise ContractError(f"span must have exactly two offsets, got {span!r}")
    start, end = span[0], span[1]
    for label, offset in (("start", start), ("end", end)):
        # bool is an int in Python; it is not a char offset.
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise ContractError(f"span {label} must be an int, got {offset!r}")
    if start < _SPAN_MIN_START:
        raise ContractError(f"span start must not be negative, got {start}")
    if end - start < _SPAN_MIN_LENGTH:
        raise ContractError(
            f"span must be half-open and non-empty, got start={start} end={end}"
        )
    if isinstance(doc_char_count, _UnverifiedDocLength):
        return (start, end)
    if isinstance(doc_char_count, bool) or not isinstance(doc_char_count, int):
        raise ContractError(
            f"doc_char_count must be an int or DOC_LENGTH_UNVERIFIED, got {doc_char_count!r}"
        )
    if end > doc_char_count:
        raise ContractError(
            f"span end {end} is past the end of the canonical document "
            f"({doc_char_count} chars)"
        )
    return (start, end)


# --------------------------------------------------------------------------
# chunk_id — content-derived, namespaced, and the only minting route
# --------------------------------------------------------------------------

#: Every C2 id carries this prefix, which is what makes a pre-C2 id detectably
#: not a C2 id rather than merely a string that happens not to match.
CHUNK_ID_NAMESPACE = "c2_"

#: Mixed into the digest so a C2 chunk_id can never equal some other SHA-256 in
#: this repository taken over the same operands.
_CHUNK_ID_DOMAIN = "mao.c2.chunk_id/1"

_CHUNK_ID_RE = re.compile(r"\Ac2_[0-9a-f]{64}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")

#: The two pre-C2 shapes actually minted in this repository: the full md5 hex
#: from ``mao.rag.chunker`` and the 12-char prefix from the ingestion scripts.
_LEGACY_ID_RE = re.compile(r"\A(?:[0-9a-f]{32}|[0-9a-f]{12})\Z")

#: No whitespace and no control characters: a doc_id is a join key into
#: ``documents.parquet`` and a component of cache and index keys.
_DOC_ID_RE = re.compile(r"\A[^\s\x00-\x1f]+\Z")


def _length_prefixed(part: str) -> bytes:
    """Netstring-style framing: ``<byte length>:<utf-8 bytes>``.

    Plain concatenation is ambiguous — ``chunker + "12" + "345"`` and
    ``chunker + "1" + "2345"`` are one byte string, so two distinct chunks would
    share an id. A decimal length terminated by ``':'`` is unambiguous because
    ``':'`` is not a digit, so the operand boundaries are always recoverable and
    no operand can borrow a character from its neighbour.
    """
    raw = part.encode("utf-8")
    return f"{len(raw)}:".encode("ascii") + raw


def chunk_id_for(
    doc_sha256: str,
    chunker_id: str | ChunkerId,
    span: Sequence[int],
    *,
    doc_char_count: int | _UnverifiedDocLength,
) -> str:
    """The C2 chunk id for one span of one document under one chunker.

    ``sha256(domain || doc_sha256 || chunker_id || start || end)``, each operand
    length-prefixed, rendered as the full 64-hex digest behind
    :data:`CHUNK_ID_NAMESPACE`. Deterministic across processes and machines: no
    builtin ``hash()``, no ``PYTHONHASHSEED`` dependence, no positional input.

    ``doc_char_count`` is required, not optional. It does not enter the digest —
    an id must not depend on the length of the document beyond its own span —
    but this is the only route to a valid ``chunk_id``, so requiring it here is
    what makes every mint state whether the span was checked against the document
    it claims to cut. Pass :data:`DOC_LENGTH_UNVERIFIED` to decline that check;
    the name is the point.

    **Two documents with byte-identical canonical text get the same chunk_id.**
    This is not a collision, it is what content-derived means: the digest is over
    ``doc_sha256``, not over ``doc_id``, so PMC111111 and PMC222222 with identical
    text produce identical ids for the same span under the same chunker. The
    consequences are worth stating because a later wave will otherwise read this
    as a bug:

    - A ``chunk_id`` alone does **not** identify a document. ``(chunk_id, doc_id)``
      does, and :class:`ChunkRef` carries both.
    - De-duplicating an index on ``chunk_id`` merges exact-duplicate text across
      documents, which is usually what a retriever wants and is always what a
      content-addressed store does.
    - A benchmark that counts *documents* retrieved must therefore group on
      ``doc_id``, not on ``chunk_id``.
    """
    if not isinstance(doc_sha256, str) or not _SHA256_RE.match(doc_sha256):
        raise ContractError(
            f"doc_sha256 must be a lowercase 64-character hex SHA-256, got {doc_sha256!r}. "
            "This is C1's content hash of the canonical document text."
        )
    chunker = require_chunker_id(chunker_id)
    start, end = validate_span(span, doc_char_count=doc_char_count)
    payload = b"".join(
        _length_prefixed(part)
        for part in (_CHUNK_ID_DOMAIN, doc_sha256, chunker, str(start), str(end))
    )
    return CHUNK_ID_NAMESPACE + hashlib.sha256(payload).hexdigest()


def is_chunk_id(value: object) -> bool:
    """True only for a well-formed C2 id."""
    return isinstance(value, str) and bool(_CHUNK_ID_RE.match(value))


def is_legacy_chunk_id(value: object) -> bool:
    """True for a pre-C2 positional id, which is invalid under C2 by design."""
    return isinstance(value, str) and bool(_LEGACY_ID_RE.match(value))


def require_chunk_id(value: object) -> str:
    """Return *value* if it is a C2 id, else raise :class:`ContractError`."""
    if is_chunk_id(value):
        return str(value)
    if is_legacy_chunk_id(value):
        raise ContractError(
            f"{value!r} is a pre-C2 positional chunk_id (md5 over source and chunk "
            "index). Every pre-C2 chunk_id is invalid by design: it renames itself "
            "whenever the document is re-chunked, so it cannot join a benchmark "
            "across runs. Re-derive it with chunk_id_for()."
        )
    raise ContractError(
        f"{value!r} is not a C2 chunk_id; expected {CHUNK_ID_NAMESPACE!r} followed "
        "by a 64-character hex SHA-256 from chunk_id_for()."
    )


def _require_doc_id(value: object) -> str:
    if not isinstance(value, str) or not _DOC_ID_RE.match(value):
        raise ContractError(
            f"doc_id must be a non-empty identifier with no whitespace, got {value!r}. "
            "It is the pmcid, and it joins back to C1's documents.parquet."
        )
    return value


@dataclass(frozen=True)
class ChunkRef:
    """C2: the identity and location of one chunk. Frozen.

    Named ``ChunkRef`` rather than ``Chunk`` because it deliberately does not
    carry the chunk text — the text is recoverable from ``doc_sha256`` plus
    ``span``, and a contract that duplicated it would let the copy drift from
    the document it claims to cut. It sits beside :class:`mao.rag.reranker.RankedChunk`
    without either implying it replaces the other: ``RankedChunk`` is a payload
    (text plus a score), ``ChunkRef`` is a pointer (identity plus provenance).

    ``chunk_id`` is recomputed and checked on construction, so
    :func:`chunk_id_for` is the only route to a valid instance. Constructing
    ``ChunkRef(...)`` directly is the **re-hydration** path — rebuilding a ref
    whose id was already minted and whose span was already checked against the
    document. :meth:`create` is the **minting** path and requires
    ``doc_char_count``. Both agree on the digest, because direct construction
    cannot supply a ``chunk_id`` that :func:`chunk_id_for` did not produce.

    Two documents with byte-identical canonical text share a ``chunk_id`` — see
    :func:`chunk_id_for`. They do not share a ``ChunkRef``: ``doc_id`` differs,
    so the refs compare unequal. ``section`` is metadata and is deliberately
    **not** part of the identity, so re-labelling a section does not rename the
    chunk.
    """

    chunk_id: str
    doc_id: str
    doc_sha256: str
    span: tuple[int, int]
    section: str | None
    chunker_id: str

    def __post_init__(self) -> None:
        _require_doc_id(self.doc_id)
        object.__setattr__(self, "span", validate_span(self.span))
        object.__setattr__(self, "chunker_id", require_chunker_id(self.chunker_id))
        if self.section is not None:
            if not isinstance(self.section, str) or not self.section.strip():
                raise ContractError(
                    f"section must be None or a non-empty label, got {self.section!r}"
                )
        # Re-derivation only: the span was checked against the document at mint
        # time, in create(), and nothing here carries the document length.
        expected = chunk_id_for(
            self.doc_sha256,
            self.chunker_id,
            self.span,
            doc_char_count=DOC_LENGTH_UNVERIFIED,
        )
        if self.chunk_id != expected:
            raise ContractError(
                f"chunk_id {self.chunk_id!r} is not the C2 id for this "
                f"(doc_sha256, chunker_id, span); expected {expected!r}. "
                "Use ChunkRef.create() or chunk_id_for() — a chunk_id is derived, "
                "never assigned."
            )

    @classmethod
    def create(
        cls,
        *,
        doc_id: str,
        doc_sha256: str,
        span: Sequence[int],
        chunker_id: str | ChunkerId,
        doc_char_count: int | _UnverifiedDocLength,
        section: str | None = None,
    ) -> ChunkRef:
        """Derive the id and build the reference in one step. The minting path.

        ``doc_char_count`` is a required keyword. The audit requires ``span`` to
        be char offsets into the canonical document text, and a span that may run
        past the end of that text makes the benchmark's containment arithmetic
        unsound — so the check is not something a caller can skip by omission.
        Naming :data:`DOC_LENGTH_UNVERIFIED` skips it deliberately and says so at
        the call site.
        """
        chunker = require_chunker_id(chunker_id)
        validated = validate_span(span, doc_char_count=doc_char_count)
        return cls(
            chunk_id=chunk_id_for(
                doc_sha256, chunker, validated, doc_char_count=doc_char_count
            ),
            doc_id=doc_id,
            doc_sha256=doc_sha256,
            span=validated,
            section=section,
            chunker_id=chunker,
        )

    @property
    def start(self) -> int:
        return self.span[0]

    @property
    def end(self) -> int:
        return self.span[1]

    @property
    def length(self) -> int:
        """Width of the span in characters."""
        return self.span[1] - self.span[0]

    def contains_offset(self, position: int) -> bool:
        """Is *position* inside this half-open span?"""
        return self.span[0] <= position < self.span[1]

    def contains_span(self, other: Sequence[int]) -> bool:
        """Does this chunk fully cover *other*?

        The containment predicate the benchmark uses to turn document-level
        qrels into chunk-level judgements, answerable with no text loaded.
        """
        start, end = validate_span(other)
        return self.span[0] <= start and end <= self.span[1]

    def overlaps_span(self, other: Sequence[int]) -> bool:
        """Does this chunk share at least one character with *other*?"""
        start, end = validate_span(other)
        return start < self.span[1] and self.span[0] < end

    def text_from(self, document_text: str) -> str:
        """Cut this chunk out of the canonical document text.

        Verifies the text against ``doc_sha256`` first: a span is meaningless
        against a differently normalised string, and silently returning the
        wrong characters is the failure mode this contract exists to remove.
        """
        actual = hashlib.sha256(document_text.encode("utf-8")).hexdigest()
        if actual != self.doc_sha256:
            raise ContractError(
                f"text does not hash to doc_sha256 {self.doc_sha256!r} (got {actual!r}); "
                "spans address the canonical document text only."
            )
        if self.span[1] > len(document_text):
            raise ContractError(
                f"span end {self.span[1]} is past the end of a {len(document_text)}-char document"
            )
        return document_text[self.span[0] : self.span[1]]


# --------------------------------------------------------------------------
# C3 — the retrieval result, and what its score means
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreScaleSpec:
    """What a score on one scale may be, so a wrong claim does not build."""

    name: str
    lower: float | None
    upper: float | None
    summary: str


#: Cosine similarity from the dense leg. Chroma returns ``1.0 - distance``,
#: which can fall below zero, so the range is the full [-1, 1].
COSINE = "cosine"
#: Raw Okapi BM25. Unbounded, routinely 20-30 on this corpus, and negative under
#: a plain IDF when a term is in more than half the documents — so no bound is
#: declared, deliberately.
BM25_OKAPI = "bm25_okapi"
#: Reciprocal Rank Fusion: ``sum(1 / (k + rank))``. A rank-fusion score, not a
#: similarity — it says nothing about absolute relevance and must never be
#: compared against a threshold calibrated on one.
RRF = "rrf"
#: Identical to ``mao.rag.reranker.CROSS_ENCODER``. bge-reranker, normalize=True.
CROSS_ENCODER = "cross_encoder"
#: Identical to ``mao.rag.reranker.UNCALIBRATED``. The upstream retrieval score,
#: scale unknown. Safe to record, never safe to compare across retrievers.
UNCALIBRATED = "uncalibrated"

SCORE_SCALES: Mapping[str, ScoreScaleSpec] = MappingProxyType(
    {
        COSINE: ScoreScaleSpec(COSINE, -1.0, 1.0, "cosine similarity from the dense leg"),
        BM25_OKAPI: ScoreScaleSpec(BM25_OKAPI, None, None, "raw Okapi BM25, unbounded"),
        RRF: ScoreScaleSpec(RRF, 0.0, None, "reciprocal rank fusion, not a similarity"),
        CROSS_ENCODER: ScoreScaleSpec(
            CROSS_ENCODER, 0.0, 1.0, "cross-encoder probability, normalize=True"
        ),
        UNCALIBRATED: ScoreScaleSpec(UNCALIBRATED, None, None, "upstream score, scale unknown"),
    }
)

SCORE_SCALE_NAMES: frozenset[str] = frozenset(SCORE_SCALES)

#: A retriever id names one leg — "dense.qdrant", "sparse.bm25", "fusion.rrf".
#: No whitespace, because it is a grouping key in traces and manifests.
_RETRIEVER_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._@:+-]*\Z")

#: Ranks are 1-based: the best result of a list is rank 1. Enforced below and
#: fingerprinted, so flipping to 0-based cannot happen quietly.
RANK_BASE = 1


@dataclass(frozen=True)
class RetrievalResult:
    """C3: one scored hit, carrying the scale its score is on. Frozen.

    ``rank`` is **1-based**: the best result of a list is rank 1. Zero is
    refused so that a missing or defaulted rank cannot pass as the top hit.

    ``score_scale`` has no default. :class:`mao.rag.reranker.RankedChunk`
    defaults its ``scorer`` to ``UNCALIBRATED`` because it must also describe
    objects rebuilt from caches written before the field existed; nothing
    constructs a ``RetrievalResult`` yet, so the stricter option is available
    and is taken.

    ``chunk_id`` is a non-empty opaque string, not necessarily a C2 id: during
    the transition the incumbent indexes still hold pre-C2 ids and
    :meth:`from_chunk_dict` must be able to describe what they returned.
    :attr:`has_c2_chunk_id` is how a consumer that needs a joinable id — the
    benchmark, from Wave 5 on — tells the two apart.
    """

    chunk_id: str
    doc_id: str
    score: float
    score_scale: str
    retriever_id: str
    rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ContractError(f"chunk_id must be a non-empty string, got {self.chunk_id!r}")
        _require_doc_id(self.doc_id)
        if self.score_scale not in SCORE_SCALE_NAMES:
            raise ContractError(
                f"score_scale {self.score_scale!r} is not declared; expected one of "
                f"{sorted(SCORE_SCALE_NAMES)}. A score whose scale is genuinely "
                f"unknown is {UNCALIBRATED!r}, not an invented name."
            )
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise ContractError(f"score must be a real number, got {self.score!r}")
        score = float(self.score)
        if not math.isfinite(score):
            raise ContractError(f"score must be finite, got {self.score!r}")
        spec = SCORE_SCALES[self.score_scale]
        if spec.lower is not None and score < spec.lower:
            raise ContractError(
                f"score {score!r} is below the {self.score_scale!r} range "
                f"[{spec.lower}, {spec.upper}] — {spec.summary}"
            )
        if spec.upper is not None and score > spec.upper:
            raise ContractError(
                f"score {score!r} is above the {self.score_scale!r} range "
                f"[{spec.lower}, {spec.upper}] — {spec.summary}. A number outside "
                "its declared scale means the scale is wrong, not the number."
            )
        object.__setattr__(self, "score", score)
        if not isinstance(self.retriever_id, str) or not _RETRIEVER_ID_RE.match(self.retriever_id):
            raise ContractError(
                f"retriever_id {self.retriever_id!r} must be a non-empty identifier "
                "with no whitespace; it names the leg that produced this score"
            )
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise ContractError(f"rank must be an int, got {self.rank!r}")
        if self.rank < RANK_BASE:
            raise ContractError(
                f"rank is {RANK_BASE}-based; the best result is rank {RANK_BASE}, "
                f"got {self.rank}"
            )

    @property
    def has_c2_chunk_id(self) -> bool:
        """Is this result joinable to a C2 chunk, or is it a transitional id?"""
        return is_chunk_id(self.chunk_id)

    @property
    def score_spec(self) -> ScoreScaleSpec:
        return SCORE_SCALES[self.score_scale]

    @classmethod
    def for_chunk(
        cls,
        chunk: ChunkRef,
        *,
        score: float,
        score_scale: str,
        retriever_id: str,
        rank: int,
    ) -> RetrievalResult:
        """Score a C2 chunk."""
        return cls(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            score=score,
            score_scale=score_scale,
            retriever_id=retriever_id,
            rank=rank,
        )

    @classmethod
    def from_chunk_dict(
        cls,
        chunk: Mapping[str, Any],
        *,
        score_scale: str,
        retriever_id: str,
        rank: int,
        doc_id: str | None = None,
    ) -> RetrievalResult:
        """Adapt the incumbent chunk dict without changing what a leg returns.

        The shape every retrieval leg emits today is
        ``{"text", "source", "chunk_id", "score", "retrieval_method", ...}``.
        ``doc_id`` is taken from an explicit argument, then a ``"doc_id"`` key,
        then ``"source"``, which is where the chunker puts it. A key that is
        **present but empty** is an error, not a reason to try the next one: the
        fallback chain exists because different legs name the field differently,
        not because an empty value means "look elsewhere". Falling through would
        contradict this method's own no-defaults position, and would turn a
        malformed row into a silently mis-attributed one.

        ``score_scale`` is a required keyword and is never inferred from
        ``retrieval_method``. Guessing the scale from a method name is the same
        class of mistake as the comment that read "sort by existing cosine
        score" while the BM25 leg was feeding the list.

        A missing id, document or score raises rather than defaulting: a
        defaulted score of 0.0 is a score the leg never produced, and an id that
        falls back to a text prefix cannot be joined to anything.
        """
        raw_id = chunk.get("chunk_id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ContractError(
                "chunk dict has no usable 'chunk_id'; a result with no identity "
                "cannot be joined to a qrel or deduplicated"
            )
        if doc_id is not None:
            resolved, origin = doc_id, "the doc_id argument"
        elif "doc_id" in chunk:
            resolved, origin = chunk["doc_id"], "chunk['doc_id']"
        elif "source" in chunk:
            resolved, origin = chunk["source"], "chunk['source']"
        else:
            raise ContractError(
                "chunk dict has no 'doc_id' or 'source'; C3 needs the C1 join key"
            )
        if not isinstance(resolved, str) or not resolved.strip():
            raise ContractError(
                f"{origin} is present but empty ({resolved!r}); C3 needs the C1 join "
                "key, and an empty value is a malformed row, not a request to fall "
                "back to another key"
            )
        if "score" not in chunk:
            raise ContractError(
                "chunk dict has no 'score'; defaulting it would mint a score the "
                "retriever never produced"
            )
        raw_score = chunk["score"]
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise ContractError(f"chunk 'score' must be a real number, got {raw_score!r}")
        return cls(
            chunk_id=raw_id,
            doc_id=resolved,
            score=float(raw_score),
            score_scale=score_scale,
            retriever_id=retriever_id,
            rank=rank,
        )


def scores_are_comparable(left: RetrievalResult, right: RetrievalResult) -> bool:
    """May these two scores be compared?

    Only on one scale. ``UNCALIBRATED`` additionally requires one
    ``retriever_id``: "unknown" is not a scale two legs can be assumed to share,
    and assuming it is how one list came to carry an unbounded BM25 score beside
    a 0-1 cosine with every entry marked uncalibrated. A single leg's own output
    is ordinally comparable with itself, because one code path emits one scale
    even when that scale has no name.
    """
    if left.score_scale != right.score_scale:
        return False
    if left.score_scale == UNCALIBRATED:
        return left.retriever_id == right.retriever_id
    return True


def require_comparable_scores(results: Sequence[RetrievalResult]) -> None:
    """Raise unless every result in *results* may be compared with every other.

    The check fusion and threshold code should make before ranking, merging or
    gating on a mixed list.
    """
    if len(results) < 2:
        return
    first = results[0]
    for other in results[1:]:
        if not scores_are_comparable(first, other):
            raise ContractError(
                "cannot compare these scores: "
                f"{first.retriever_id!r} reports score_scale {first.score_scale!r} and "
                f"{other.retriever_id!r} reports {other.score_scale!r}. Rescaling is not "
                "the fix — min-max over a result set maps the best chunk to 1.0 "
                "however bad it is. Compare within a scale, or re-score."
            )


# --------------------------------------------------------------------------
# the freeze
# --------------------------------------------------------------------------

#: Annotated ``Any`` so the heterogeneous tuple keeps a usable static type.
_FROZEN_CONTRACTS: tuple[Any, ...] = (ChunkerId, ChunkRef, RetrievalResult)


def contract_lines() -> tuple[str, ...]:
    """The canonical description the fingerprint digests.

    It covers the whole **enforced** surface, not a summary of it, because a
    fingerprint that moves for some enforced changes and not others is worse
    than none: it is evidence the exit gate would be entitled to trust.
    Specifically:

    - the contract version;
    - the chunk-id namespace, hash domain and accepted pattern;
    - the patterns enforced on ``doc_sha256``, ``doc_id``, ``retriever_id`` and
      every component of a ``chunker_id``, plus the four separators;
    - the span rule constants and the rank base;
    - every frozen field name with its annotation, in declaration order;
    - every score scale **with the bounds enforced against it**.

    Each line is read from the constant or compiled pattern that does the
    enforcing, so the description cannot drift from the behaviour. Prose —
    ``ScoreScaleSpec.summary``, docstrings — is deliberately excluded: wording
    is not enforcement, and a documentation edit must not invalidate a pin.
    """
    lines = [
        f"contract_version={CONTRACT_VERSION}",
        f"chunk_id_namespace={CHUNK_ID_NAMESPACE}",
        f"chunk_id_domain={_CHUNK_ID_DOMAIN}",
        f"chunk_id_pattern={_CHUNK_ID_RE.pattern}",
        f"legacy_chunk_id_pattern={_LEGACY_ID_RE.pattern}",
        f"doc_sha256_pattern={_SHA256_RE.pattern}",
        f"doc_id_pattern={_DOC_ID_RE.pattern}",
        f"chunker_name_pattern={_CHUNKER_NAME_RE.pattern}",
        f"chunker_version_pattern={_CHUNKER_VERSION_RE.pattern}",
        f"chunker_param_key_pattern={_PARAM_KEY_RE.pattern}",
        f"chunker_param_value_pattern={_PARAM_VALUE_RE.pattern}",
        "chunker_separators="
        f"{_NAME_VERSION_SEP}{_PARAM_SEP}{_PARAM_DELIM}{_PARAM_ASSIGN}",
        f"span_min_start={_SPAN_MIN_START}",
        f"span_min_length={_SPAN_MIN_LENGTH}",
        f"retriever_id_pattern={_RETRIEVER_ID_RE.pattern}",
        f"rank_base={RANK_BASE}",
    ]
    for contract in _FROZEN_CONTRACTS:
        for field in dataclasses.fields(contract):
            lines.append(f"{contract.__name__}.{field.name}:{str(field.type).strip()}")
    # Both structures are load-bearing and both are digested: SCORE_SCALE_NAMES
    # decides membership, SCORE_SCALES decides the bounds enforced against a
    # score. Emitting them separately also makes a divergence between the two
    # visible in the fingerprint.
    lines.append("score_scale_names=" + ",".join(sorted(SCORE_SCALE_NAMES)))
    for name in sorted(SCORE_SCALES):
        spec = SCORE_SCALES[name]
        lines.append(f"score_scale={spec.name}:lower={spec.lower!r},upper={spec.upper!r}")
    return tuple(lines)


def contract_fingerprint() -> str:
    """A deterministic SHA-256 over :func:`contract_lines`.

    Pinned to a literal in ``tests/rag/test_contracts.py``. That pin is what
    turns a silent field change into a red build instead of a reinterpretation
    of already-written index and benchmark data.
    """
    return hashlib.sha256("\n".join(contract_lines()).encode("utf-8")).hexdigest()
