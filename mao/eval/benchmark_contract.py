"""C5 — the frozen retrieval-benchmark contract.

The P2-2 audit classified B3 BLOCKING: there were 20 queries, no relevance
judgments at all, and ``compute_retrieval_metrics`` returned 0.0 for every
metric when the judgments were empty. A bake-off run on that would rank every
configuration identically at zero and report it as a result. This module is the
type that makes "no ground truth" impossible to represent silently.

What C5 is
----------

``query_id · query · qrels[(doc_id, graded 0-3)] · domain``, plus the split
label. Judgments are **graded, not binary**, so nDCG is computable from the
grades rather than from a binarisation that throws the grading away, and they
are against **document ids** so they survive re-chunking (audit §5.2). Chunk
level metrics are derived from these by containment — see
:mod:`mao.eval.benchmark_metrics` — which is why nothing here mentions a chunk.

Why it is not in :mod:`mao.rag.contracts`
-----------------------------------------

Two reasons, both load-bearing rather than stylistic:

* ``mao.rag.contracts`` is frozen by a pinned fingerprint that the Wave-3 exit
  gate records. Appending C5 to it would move that fingerprint and destroy the
  evidence that C2 and C3 did not change.
* Standing ruling R-18 forbids anything reachable from ``retrieve()`` from
  reaching a network, and the guard tests assert over the retrieval pipeline's
  whole import closure. A benchmark contract has no business in that closure.

So C5 lives beside the code that reads it, with **its own** version and its own
fingerprint, and ``tests/eval/test_benchmark_contract.py`` pins both. The one
rule the two modules must agree on — what a ``doc_id`` may look like, because it
is the join key between a qrel and a C2 chunk — is asserted identical by a test
rather than shared by import, so this module keeps a standard-library-only
import list.

What it refuses
---------------

Fails closed, in the house style of C2/C3 — validation that refuses rather than
defaults:

* a grade outside 0-3, or a non-integer grade;
* a query with **no judgments at all**, or one whose every judgment is grade 0.
  That is the B3 condition stated as a type error: a query with no relevant
  document cannot be scored, and a benchmark that can hold one will eventually
  report a zero as a measurement;
* the same ``doc_id`` judged twice in one query;
* a split label that is not one of the two declared ones;
* a set whose ``provenance_branch`` is the derived branch and whose
  ``known_bias`` is empty. A benchmark derived from the corpus's own structure
  carries a validity threat that a later wave must be able to see, and the
  contract is where "state it where a reader cannot miss it" stops being a
  promise and becomes a constructor argument.

Versioning
----------

:data:`CONTRACT_VERSION` names the contract and :func:`contract_fingerprint`
digests the whole enforced surface. Separately, :meth:`BenchmarkSet.fingerprint`
digests the *content* of one generated set — that is the number the generation
procedure records, and :func:`load_benchmark` re-derives it on every read, so a
benchmark file edited after generation is refused rather than scored.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

logger = logging.getLogger(__name__)

#: Bump this together with the pinned fingerprint in
#: ``tests/eval/test_benchmark_contract.py`` whenever a frozen field, a
#: constant or a validated pattern changes.
CONTRACT_VERSION = "mao.eval.benchmark/1.0.0"


class BenchmarkError(ValueError):
    """A value does not satisfy C5. Contracts fail closed."""


class MissingGroundTruthError(BenchmarkError):
    """A metric was asked for where there is no ground truth to measure against.

    This is B3's failure mode given a name. It is raised, never swallowed into a
    0.0, because a zero is a measurement and "we never judged this" is not.
    """


# --------------------------------------------------------------------------
# grades — graded 0-3, so nDCG can use the grades themselves
# --------------------------------------------------------------------------

#: Grades are 0-3 inclusive. Both bounds are enforced and both are fingerprinted.
MIN_GRADE = 0
MAX_GRADE = 3

#: What each grade is taken to mean. Prose, so it is deliberately NOT in the
#: fingerprint — but the *keys* are, via :data:`MIN_GRADE`/:data:`MAX_GRADE`.
GRADE_MEANINGS: Mapping[int, str] = MappingProxyType(
    {
        0: "not relevant — judged and rejected, not merely unjudged",
        1: "marginally relevant — shares the query's topic",
        2: "relevant — substantially about what the query asks",
        3: "the target document — the query was derived from or judged against it",
    }
)


# --------------------------------------------------------------------------
# splits — assigned by hash, never by a shuffle with an unrecorded seed
# --------------------------------------------------------------------------

SPLIT_TUNING = "tuning"
SPLIT_HELD_OUT = "held_out"
SPLIT_NAMES: frozenset[str] = frozenset({SPLIT_TUNING, SPLIT_HELD_OUT})

#: Share of queries routed to the held-out split. A quarter of ~580 queries is
#: ~145, which is enough to report separately without starving the tuning half.
HELD_OUT_PERCENT = 25

#: Mixed into the split digest so the bucket of a query_id cannot collide with
#: any other SHA-256 taken over the same string in this repository.
_SPLIT_DOMAIN = "mao.c5.split/1"

#: Mixed into a query id for the same reason.
_QUERY_ID_DOMAIN = "mao.c5.query_id/1"

#: Every C5 query id carries this prefix, so an id from some other source is
#: detectably not a C5 id rather than merely a string that happens not to match.
QUERY_ID_NAMESPACE = "c5_"

_QUERY_ID_RE = re.compile(r"\Ac5_[0-9a-f]{64}\Z")

#: Deliberately character-for-character the pattern ``mao.rag.contracts``
#: enforces on a ``doc_id``. It is re-declared rather than imported to keep this
#: module free of the retrieval package — R-18 — and
#: ``tests/eval/test_benchmark_contract.py`` asserts the two are identical, so
#: the copy cannot drift from the original.
_DOC_ID_RE = re.compile(r"\A[^\s\x00-\x1f]+\Z")

#: A domain label is a lowercase identifier: it is a grouping key in reports and
#: a column in the run record, and two spellings would split one domain in two.
_DOMAIN_RE = re.compile(r"\A[a-z][a-z0-9_]*\Z")

#: How a benchmark's queries were obtained. Recorded on the set itself because
#: the audit's provenance ruling is about the set, not about one query.
PROVENANCE_PUBLIC_IR_SET = "public_ir_set"
PROVENANCE_CORPUS_DERIVATION = "declared_corpus_derivation"
PROVENANCE_BRANCHES: frozenset[str] = frozenset(
    {PROVENANCE_PUBLIC_IR_SET, PROVENANCE_CORPUS_DERIVATION}
)

#: The audit's floor. 20 queries cannot separate two configurations; at n=20 a
#: five-point nDCG difference is inside the noise (§5.2).
MIN_BENCHMARK_QUERIES = 200


def _length_prefixed(part: str) -> bytes:
    """Netstring-style framing: ``<byte length>:<utf-8 bytes>``.

    The same construction :func:`mao.rag.contracts.chunk_id_for` uses, and for
    the same reason: plain concatenation lets one operand borrow a character
    from its neighbour, so two distinct inputs could share a digest.
    """
    raw = part.encode("utf-8")
    return f"{len(raw)}:".encode("ascii") + raw


def _digest(*parts: str) -> str:
    return hashlib.sha256(b"".join(_length_prefixed(part) for part in parts)).hexdigest()


def query_id_for(generator_version: str, seed: str) -> str:
    """The C5 query id for one generated query.

    ``sha256(domain || generator_version || seed)`` behind
    :data:`QUERY_ID_NAMESPACE`. Deterministic across processes and machines: no
    builtin ``hash()``, no ``PYTHONHASHSEED`` dependence, and no dependence on
    the position of the query in the generated list — so adding a query to the
    set cannot rename any other query, and the held-out split therefore cannot
    move underneath a query that was already reported on.
    """
    if not isinstance(generator_version, str) or not generator_version.strip():
        raise BenchmarkError(
            f"generator_version must be a non-empty string, got {generator_version!r}"
        )
    if not isinstance(seed, str) or not seed.strip():
        raise BenchmarkError(f"query id seed must be a non-empty string, got {seed!r}")
    return QUERY_ID_NAMESPACE + _digest(_QUERY_ID_DOMAIN, generator_version, seed)


def is_query_id(value: object) -> bool:
    """True only for a well-formed C5 query id."""
    return isinstance(value, str) and bool(_QUERY_ID_RE.match(value))


def require_query_id(value: object) -> str:
    """Return *value* if it is a C5 query id, else raise :class:`BenchmarkError`."""
    if is_query_id(value):
        return str(value)
    raise BenchmarkError(
        f"{value!r} is not a C5 query_id; expected {QUERY_ID_NAMESPACE!r} followed by "
        "a 64-character hex SHA-256 from query_id_for()."
    )


def assign_split(query_id: str, *, held_out_percent: int = HELD_OUT_PERCENT) -> str:
    """Which split this query belongs to, decided by the id alone.

    ``sha256(domain || query_id)``, first 32 bits, modulo 100. A *hash of the
    query_id*, not a shuffle with a seed nobody wrote down: the audit's split
    requirement is that the held-out set is never used for tuning, and that only
    holds if a query's membership is recomputable from the query itself, on any
    machine, in any order, forever.
    """
    require_query_id(query_id)
    if isinstance(held_out_percent, bool) or not isinstance(held_out_percent, int):
        raise BenchmarkError(f"held_out_percent must be an int, got {held_out_percent!r}")
    if not 0 < held_out_percent < 100:
        raise BenchmarkError(
            f"held_out_percent must be strictly between 0 and 100, got {held_out_percent}. "
            "A split that is empty on either side is not a split."
        )
    bucket = int(_digest(_SPLIT_DOMAIN, query_id)[:8], 16) % 100
    return SPLIT_HELD_OUT if bucket < held_out_percent else SPLIT_TUNING


def _require_doc_id(value: object) -> str:
    if not isinstance(value, str) or not _DOC_ID_RE.match(value):
        raise BenchmarkError(
            f"doc_id must be a non-empty identifier with no whitespace, got {value!r}. "
            "It is the pmcid, and it joins a judgment to C1's documents.parquet and "
            "to a C2 chunk's doc_id."
        )
    return value


# --------------------------------------------------------------------------
# C5 — the judgment, the query, the set
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Judgement:
    """One graded relevance judgment: this document, this grade. Frozen.

    Against a **document** id, never a chunk id. Chunking is a retrieval-side
    decision and re-chunking must not invalidate ground truth (§5.2); chunk
    level judgments are derived from these by containment instead.
    """

    doc_id: str
    grade: int

    def __post_init__(self) -> None:
        _require_doc_id(self.doc_id)
        # bool is an int in Python; it is not a graded relevance judgment, and
        # accepting True as grade 1 is exactly how a binarisation sneaks back in.
        if isinstance(self.grade, bool) or not isinstance(self.grade, int):
            raise BenchmarkError(
                f"grade must be an int in {MIN_GRADE}..{MAX_GRADE}, got {self.grade!r}"
            )
        if not MIN_GRADE <= self.grade <= MAX_GRADE:
            raise BenchmarkError(
                f"grade {self.grade} is outside the declared {MIN_GRADE}-{MAX_GRADE} "
                "range. C5 is graded, not binary: nDCG reads the grade itself."
            )

    @property
    def is_relevant(self) -> bool:
        """Any positive grade. The binarisation, named, for the metrics that need one."""
        return self.grade > MIN_GRADE


@dataclass(frozen=True)
class BenchmarkQuery:
    """C5: one benchmark query and its graded document-level judgments. Frozen.

    ``qrels`` is held in a canonical order — grade descending, then ``doc_id``
    ascending — so two sets built from the same judgments serialize to the same
    bytes and therefore to the same fingerprint, whatever order the generator
    happened to emit them in.
    """

    query_id: str
    query: str
    qrels: tuple[Judgement, ...]
    domain: str
    split: str

    def __post_init__(self) -> None:
        require_query_id(self.query_id)
        if not isinstance(self.query, str) or not self.query.strip():
            raise BenchmarkError(
                f"query must be a non-empty string, got {self.query!r} "
                f"(query_id {self.query_id})"
            )
        if not isinstance(self.domain, str) or not _DOMAIN_RE.match(self.domain):
            raise BenchmarkError(
                f"domain {self.domain!r} must be a lowercase identifier [a-z][a-z0-9_]*"
            )
        if self.split not in SPLIT_NAMES:
            raise BenchmarkError(
                f"split {self.split!r} is not declared; expected one of "
                f"{sorted(SPLIT_NAMES)}"
            )
        if not isinstance(self.qrels, tuple):
            raise BenchmarkError(f"qrels must be a tuple of Judgement, got {type(self.qrels).__name__}")
        if not self.qrels:
            raise BenchmarkError(
                f"query {self.query_id} has no judgments at all. This is B3 stated as a "
                "type error: a query with no ground truth cannot be scored, and a "
                "benchmark that can hold one will eventually report a zero as a result."
            )
        seen: set[str] = set()
        for judgement in self.qrels:
            if not isinstance(judgement, Judgement):
                raise BenchmarkError(f"qrels entry {judgement!r} is not a Judgement")
            if judgement.doc_id in seen:
                raise BenchmarkError(
                    f"query {self.query_id} judges {judgement.doc_id!r} twice; one "
                    "document has one grade per query"
                )
            seen.add(judgement.doc_id)
        if not any(judgement.is_relevant for judgement in self.qrels):
            raise BenchmarkError(
                f"query {self.query_id} has judgments but none above grade {MIN_GRADE}. "
                "Every metric over it is identically zero however good the retriever "
                "is, which is precisely the silent-zero failure C5 exists to stop."
            )
        object.__setattr__(
            self,
            "qrels",
            tuple(sorted(self.qrels, key=lambda j: (-j.grade, j.doc_id))),
        )

    @classmethod
    def create(
        cls,
        *,
        query_id: str,
        query: str,
        qrels: Iterable[Judgement] | Mapping[str, int],
        domain: str,
        split: str | None = None,
    ) -> BenchmarkQuery:
        """Build a query, deriving the split from the id when it is not given."""
        if isinstance(qrels, Mapping):
            judgements = tuple(Judgement(doc_id, grade) for doc_id, grade in qrels.items())
        else:
            judgements = tuple(qrels)
        return cls(
            query_id=query_id,
            query=query,
            qrels=judgements,
            domain=domain,
            split=assign_split(query_id) if split is None else split,
        )

    @property
    def is_held_out(self) -> bool:
        return self.split == SPLIT_HELD_OUT

    @property
    def max_grade(self) -> int:
        return max(judgement.grade for judgement in self.qrels)

    def grade_of(self, doc_id: str) -> int:
        """The grade of *doc_id*, or 0 for an unjudged document.

        Unjudged is scored as not-relevant, which is the standard pooled-IR
        assumption. It is safe here only because the judgments are derived over
        the whole 584-document corpus rather than over a retrieved pool, so
        "unjudged" really does mean "considered and not graded".
        """
        for judgement in self.qrels:
            if judgement.doc_id == doc_id:
                return judgement.grade
        return MIN_GRADE

    def grades(self) -> Mapping[str, int]:
        """The judgments as a ``doc_id -> grade`` mapping, read-only."""
        return MappingProxyType({j.doc_id: j.grade for j in self.qrels})

    def relevant_doc_ids(self, *, min_grade: int = 1) -> frozenset[str]:
        """Documents at or above *min_grade*. The binarisation, made explicit.

        Recall and precision need a relevant/not-relevant cut; nDCG does not and
        must not be given one. Naming the threshold at the call site is what
        keeps a graded set from quietly becoming a binary one.
        """
        if isinstance(min_grade, bool) or not isinstance(min_grade, int):
            raise BenchmarkError(f"min_grade must be an int, got {min_grade!r}")
        if not MIN_GRADE < min_grade <= MAX_GRADE:
            raise BenchmarkError(
                f"min_grade must be in {MIN_GRADE + 1}..{MAX_GRADE}, got {min_grade}. "
                f"A threshold of {MIN_GRADE} would make every document in the corpus "
                "relevant."
            )
        return frozenset(j.doc_id for j in self.qrels if j.grade >= min_grade)


@dataclass(frozen=True)
class BenchmarkSet:
    """C5: a whole benchmark, with the provenance that makes it admissible. Frozen.

    ``provenance_branch`` records which branch of the audit's provenance ruling
    produced it, and ``known_bias`` is **required** on the derived branch. A
    benchmark whose queries come from the corpus's own structure carries a
    validity threat — queries derived from a document's own words share
    vocabulary with it, which systematically favours lexical retrieval over
    dense retrieval — and every later bake-off inherits it. Making the
    constructor refuse an empty ``known_bias`` is how that statement is kept
    attached to the data instead of to a report nobody re-reads.
    """

    benchmark_id: str
    generator_version: str
    corpus_revision: str
    provenance_branch: str
    known_bias: str
    queries: tuple[BenchmarkQuery, ...]

    def __post_init__(self) -> None:
        for name in ("benchmark_id", "generator_version", "corpus_revision"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise BenchmarkError(f"{name} must be a non-empty string, got {value!r}")
        if self.provenance_branch not in PROVENANCE_BRANCHES:
            raise BenchmarkError(
                f"provenance_branch {self.provenance_branch!r} is not declared; expected "
                f"one of {sorted(PROVENANCE_BRANCHES)}"
            )
        if not isinstance(self.known_bias, str):
            raise BenchmarkError(f"known_bias must be a string, got {self.known_bias!r}")
        if self.provenance_branch == PROVENANCE_CORPUS_DERIVATION and not self.known_bias.strip():
            raise BenchmarkError(
                "a benchmark on the "
                f"{PROVENANCE_CORPUS_DERIVATION!r} branch must state known_bias. Its "
                "queries are derived from the corpus's own text, so they share "
                "vocabulary with the documents they are judged against and favour "
                "lexical retrieval over dense retrieval. That threatens the validity "
                "of every bake-off built on it and a later wave has to be able to see "
                "it without reading the generator."
            )
        if not isinstance(self.queries, tuple):
            raise BenchmarkError(
                f"queries must be a tuple of BenchmarkQuery, got {type(self.queries).__name__}"
            )
        if not self.queries:
            raise BenchmarkError("a benchmark with no queries measures nothing")
        seen: set[str] = set()
        for query in self.queries:
            if not isinstance(query, BenchmarkQuery):
                raise BenchmarkError(f"queries entry {query!r} is not a BenchmarkQuery")
            if query.query_id in seen:
                raise BenchmarkError(f"query_id {query.query_id} appears twice")
            seen.add(query.query_id)
        object.__setattr__(self, "queries", tuple(sorted(self.queries, key=lambda q: q.query_id)))

    def split(self, name: str) -> tuple[BenchmarkQuery, ...]:
        """The queries in one split. Reported separately, never pooled."""
        if name not in SPLIT_NAMES:
            raise BenchmarkError(f"split {name!r} is not declared; expected {sorted(SPLIT_NAMES)}")
        return tuple(query for query in self.queries if query.split == name)

    @property
    def tuning(self) -> tuple[BenchmarkQuery, ...]:
        return self.split(SPLIT_TUNING)

    @property
    def held_out(self) -> tuple[BenchmarkQuery, ...]:
        return self.split(SPLIT_HELD_OUT)

    def grade_distribution(self) -> Mapping[int, int]:
        """How many judgments carry each grade. Read-only, and dense over 0..3."""
        counts = dict.fromkeys(range(MIN_GRADE, MAX_GRADE + 1), 0)
        for query in self.queries:
            for judgement in query.qrels:
                counts[judgement.grade] += 1
        return MappingProxyType(counts)

    def domain_distribution(self) -> Mapping[str, int]:
        counts: dict[str, int] = {}
        for query in self.queries:
            counts[query.domain] = counts.get(query.domain, 0) + 1
        return MappingProxyType(dict(sorted(counts.items())))

    def content_lines(self) -> tuple[str, ...]:
        """The canonical description :meth:`fingerprint` digests.

        Every field that decides what is measured: the identity of the set, the
        provenance branch it was produced on, and for every query — in id order
        — the id, the exact query text, the domain, the split, and every
        judgment with its grade. Nothing summarised, nothing rounded.
        ``known_bias`` is prose and is deliberately excluded, so fixing a typo in
        the warning does not invalidate a recorded measurement, while changing
        which documents are judged does.
        """
        lines = [
            f"contract_version={CONTRACT_VERSION}",
            f"benchmark_id={self.benchmark_id}",
            f"generator_version={self.generator_version}",
            f"corpus_revision={self.corpus_revision}",
            f"provenance_branch={self.provenance_branch}",
            f"queries={len(self.queries)}",
        ]
        for query in self.queries:
            judged = ",".join(f"{j.doc_id}:{j.grade}" for j in query.qrels)
            lines.append(
                f"{query.query_id}\t{query.domain}\t{query.split}\t{query.query}\t{judged}"
            )
        return tuple(lines)

    def fingerprint(self) -> str:
        """A deterministic SHA-256 over :meth:`content_lines`.

        This is the generation procedure's **output** fingerprint: re-running the
        generator against the same pinned corpus reproduces this value, and
        :func:`load_benchmark` refuses a file whose recorded value disagrees with
        its own content.
        """
        return hashlib.sha256("\n".join(self.content_lines()).encode("utf-8")).hexdigest()

    def to_json_obj(self) -> dict[str, Any]:
        """The on-disk shape, with the content fingerprint recorded in it."""
        return {
            "schema": CONTRACT_VERSION,
            "benchmark_id": self.benchmark_id,
            "generator_version": self.generator_version,
            "corpus_revision": self.corpus_revision,
            "provenance_branch": self.provenance_branch,
            "known_bias": self.known_bias,
            "fingerprint": self.fingerprint(),
            "grade_distribution": {str(k): v for k, v in self.grade_distribution().items()},
            "split_sizes": {name: len(self.split(name)) for name in sorted(SPLIT_NAMES)},
            "queries": [
                {
                    "query_id": query.query_id,
                    "query": query.query,
                    "domain": query.domain,
                    "split": query.split,
                    "qrels": [[j.doc_id, j.grade] for j in query.qrels],
                }
                for query in self.queries
            ],
        }


def from_json_obj(payload: Mapping[str, Any]) -> BenchmarkSet:
    """Rebuild a :class:`BenchmarkSet` and re-derive its fingerprint.

    A recorded fingerprint that does not match the content is refused. Editing a
    grade by hand after generation is exactly the move this stops: the whole
    point of fingerprinting the output is that the file cannot be quietly
    improved into agreeing with a result.
    """
    if not isinstance(payload, Mapping):
        raise BenchmarkError(f"benchmark payload must be a mapping, got {type(payload).__name__}")
    schema = payload.get("schema")
    if schema != CONTRACT_VERSION:
        raise BenchmarkError(
            f"benchmark declares schema {schema!r}, but this build enforces "
            f"{CONTRACT_VERSION!r}. Regenerate it rather than reinterpreting it."
        )
    raw_queries = payload.get("queries")
    if not isinstance(raw_queries, Sequence) or isinstance(raw_queries, (str, bytes)):
        raise BenchmarkError("benchmark payload has no 'queries' list")
    queries: list[BenchmarkQuery] = []
    for index, row in enumerate(raw_queries):
        if not isinstance(row, Mapping):
            raise BenchmarkError(f"query {index} is not an object")
        raw_qrels = row.get("qrels")
        if not isinstance(raw_qrels, Sequence) or isinstance(raw_qrels, (str, bytes)):
            raise BenchmarkError(f"query {index} has no 'qrels' list")
        judgements: list[Judgement] = []
        for entry in raw_qrels:
            if not isinstance(entry, Sequence) or isinstance(entry, (str, bytes)) or len(entry) != 2:
                raise BenchmarkError(
                    f"query {index} has qrel {entry!r}; expected a [doc_id, grade] pair"
                )
            judgements.append(Judgement(doc_id=entry[0], grade=entry[1]))
        queries.append(
            BenchmarkQuery(
                query_id=row.get("query_id", ""),
                query=row.get("query", ""),
                qrels=tuple(judgements),
                domain=row.get("domain", ""),
                split=row.get("split", ""),
            )
        )
    benchmark = BenchmarkSet(
        benchmark_id=payload.get("benchmark_id", ""),
        generator_version=payload.get("generator_version", ""),
        corpus_revision=payload.get("corpus_revision", ""),
        provenance_branch=payload.get("provenance_branch", ""),
        known_bias=payload.get("known_bias", ""),
        queries=tuple(queries),
    )
    recorded = payload.get("fingerprint")
    actual = benchmark.fingerprint()
    if recorded != actual:
        raise BenchmarkError(
            f"benchmark fingerprint {recorded!r} does not match its content ({actual!r}). "
            "The file has been edited since it was generated; regenerate it with "
            "scripts/generate_benchmark.py rather than trusting it."
        )
    return benchmark


def write_benchmark(path: str | Path, benchmark: BenchmarkSet) -> Path:
    """Write the set as UTF-8 JSON with a trailing newline. Returns the path."""
    location = Path(path)
    location.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(benchmark.to_json_obj(), indent=2, ensure_ascii=False, sort_keys=False)
    location.write_text(text + "\n", encoding="utf-8")
    return location


def warn_known_bias(benchmark: BenchmarkSet, log: logging.Logger | None = None) -> bool:
    """Emit a derived set's validity warning. Returns whether it warned.

    The constructor guarantees a derived benchmark *carries* its ``known_bias``;
    this is what makes the warning reach the person the bias could mislead.
    Those are not the same thing, and the difference is the whole point:

    The bias was originally stated in the benchmark file, in the contract's
    refusal message, in the generator's log and in the run record — four places,
    all of them **build time**. A Wave-4-to-6 worker running a BM25-versus-dense
    bake-off never runs the generator; they call :func:`load_benchmark` and
    :func:`~mao.eval.benchmark_metrics.evaluate_benchmark`, and both of those
    were silent. So the one caveat that most threatens their conclusion sat
    everywhere except the path they take. Both now call this.

    A ``WARNING``, not an ``INFO``: the queries in this set are their own
    documents' titles, so a lexical retriever is flattered by construction and a
    conclusion drawn without knowing that is wrong rather than imprecise.
    """
    if benchmark.provenance_branch != PROVENANCE_CORPUS_DERIVATION:
        return False
    if not benchmark.known_bias.strip():  # pragma: no cover - the constructor refuses this
        return False
    (log or logger).warning(
        "benchmark %s is on the %r branch and carries a KNOWN BIAS that affects how "
        "its results may be read: %s",
        benchmark.benchmark_id,
        benchmark.provenance_branch,
        benchmark.known_bias,
    )
    return True


def load_benchmark(path: str | Path) -> BenchmarkSet:
    """Read a benchmark file, validating it and re-deriving its fingerprint.

    Warns about a derived set's known bias — see :func:`warn_known_bias`. This is
    the first line of every consumer's code path, which is exactly why the
    warning belongs here and not only in the build script.
    """
    location = Path(path)
    try:
        payload = json.loads(location.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BenchmarkError(
            f"no benchmark at {location}. Generate it with "
            "`python -m scripts.generate_benchmark`; there is no default, because a "
            "missing benchmark must not degrade into an unjudged one."
        ) from exc
    except json.JSONDecodeError as exc:
        raise BenchmarkError(f"{location} is not valid JSON: {exc}") from exc
    benchmark = from_json_obj(payload)
    warn_known_bias(benchmark)
    return benchmark


# --------------------------------------------------------------------------
# the freeze
# --------------------------------------------------------------------------

#: Annotated ``Any`` so the heterogeneous tuple keeps a usable static type.
_FROZEN_CONTRACTS: tuple[Any, ...] = (Judgement, BenchmarkQuery, BenchmarkSet)


def contract_lines() -> tuple[str, ...]:
    """The canonical description :func:`contract_fingerprint` digests.

    The whole **enforced** surface, read from the constants and compiled
    patterns that do the enforcing, so the description cannot drift from the
    behaviour: the contract version, the grade bounds, the split vocabulary and
    the held-out share, the id namespace and every validated pattern, the
    provenance vocabulary, the minimum benchmark size, and every frozen field
    name with its annotation in declaration order.

    Prose is excluded — :data:`GRADE_MEANINGS`, docstrings, a set's
    ``known_bias`` — because wording is not enforcement and a documentation edit
    must not invalidate a pin.
    """
    lines = [
        f"contract_version={CONTRACT_VERSION}",
        f"min_grade={MIN_GRADE}",
        f"max_grade={MAX_GRADE}",
        "split_names=" + ",".join(sorted(SPLIT_NAMES)),
        f"held_out_percent={HELD_OUT_PERCENT}",
        f"split_domain={_SPLIT_DOMAIN}",
        f"query_id_namespace={QUERY_ID_NAMESPACE}",
        f"query_id_domain={_QUERY_ID_DOMAIN}",
        f"query_id_pattern={_QUERY_ID_RE.pattern}",
        f"doc_id_pattern={_DOC_ID_RE.pattern}",
        f"domain_pattern={_DOMAIN_RE.pattern}",
        "provenance_branches=" + ",".join(sorted(PROVENANCE_BRANCHES)),
        f"min_benchmark_queries={MIN_BENCHMARK_QUERIES}",
    ]
    for contract in _FROZEN_CONTRACTS:
        for field in dataclasses.fields(contract):
            lines.append(f"{contract.__name__}.{field.name}:{str(field.type).strip()}")
    return tuple(lines)


def contract_fingerprint() -> str:
    """A deterministic SHA-256 over :func:`contract_lines`.

    Pinned to a literal in ``tests/eval/test_benchmark_contract.py``. That pin is
    what turns a silent change to what C5 enforces into a red build rather than a
    reinterpretation of already-recorded benchmark results.
    """
    return hashlib.sha256("\n".join(contract_lines()).encode("utf-8")).hexdigest()
