"""The declared, deterministic derivation that produces the C5 benchmark set.

Audit §5.2 forbids the obvious thing: *"queries must NOT be written by the
implementer choosing the words. That is the 'implementer-chooses-the-words'
failure recorded against AR17-7a and ADV19-2."* Standing ruling R-6 then sets
the order of attempts — try a public IR set first, measure the overlap, and only
then fall back to a derivation from the corpus's own structure.

The public branch was attempted and failed on measured overlap
---------------------------------------------------------------

Every source below was fetched and intersected against Corpus V1 (revision
``5a74767a457d2c07fdb116d0070f3ffe65d84338``, 584 documents, 578 carrying a
PMID). The numbers are the reason this module exists:

===============================  ========  ==========================  ==========
source                           queries   join                        surviving
===============================  ========  ==========================  ==========
BioASQ 11b (training11b.json)      4,719   PMID, 40,221 gold docs               0
RAGGED ``jenhsia/ragged`` bioasq   3,837   PMID, 28,123 gold docs               0
BeIR/nfcorpus (test + train)       2,913   normalised title                     0
BeIR/trec-covid                       50   normalised title                     0
===============================  ========  ==========================  ==========

Zero in all four, and the cause is **base rate, not vintage**. This matters for
anyone re-measuring later, so it is stated precisely rather than plausibly:

* **Base rate is the whole story for the PMID sources.** BioASQ's gold pool is
  ~40k documents drawn from a PubMed of ~35M; Corpus V1 is 578. The expected
  size of the intersection, if the pools were independent, is
  ``28,123 x 578 / 35,000,000 = 0.46`` documents for RAGGED and ``0.66`` for
  BioASQ 11b. **Observing 0 is the expected outcome, not a surprise**, and it
  would stay the expected outcome even with a perfect topic and date match.
* **Vintage is a contributing factor, not the cause, and it is smaller than it
  looks.** The RAGGED gold pool spans PMID 11,906-36,473,030, and **264 of the
  578 corpus PMIDs (46%) fall inside that window** — so nearly half the corpus
  was eligible on date alone. An earlier draft of this docstring led with
  vintage; that was measured and found overstated.
* NFCorpus is nutrition and shares no document with this corpus by title.
* TREC-COVID has 50 queries in total, so it could not reach the §5.2 floor of
  200 even at perfect overlap.

**The practical consequence, for whoever re-measures when the corpus grows:**
a topic or date filter will not fix this. Overlap scales with corpus size, so
reaching even ~10 surviving queries against a BioASQ-sized gold pool needs a
corpus on the order of 10^4 documents — the V4 tier — not a better-aligned
selection of 3,000. Re-measure at V4, not at V2.

Branch (a) is therefore unavailable today, and this is branch (b).

The derivation
--------------

Reproducible from the pinned corpus alone. Every word in every query is corpus
text; the implementer chose thresholds, not words.

1. **Seed selection.** A document seeds exactly one query when its title has at
   least :data:`MIN_TITLE_TERMS` content terms, its text is at least
   :data:`MIN_DOC_CHARS` characters, and it matches at least one category of the
   committed acquisition policy. No sampling and no cap: "every eligible
   document" needs no seed and cannot be re-rolled.
2. **Query text** is the document's title, verbatim, with whitespace collapsed.
3. **query_id** is ``query_id_for(GENERATOR_VERSION, pmcid)`` — content-derived,
   so it does not move when the corpus grows.
4. **Graded judgments.** Terms are weighted by inverse document frequency over
   the corpus's own titles, so "stroke" (153 of 584 titles) carries a fraction of
   the weight of a term that appears once. For a query ``q`` and another document
   ``d``, ``coverage(d)`` is the share of ``q``'s IDF mass whose terms appear in
   ``d``'s title. Then:

   * the seed document is **grade 3**;
   * ``coverage >= GRADE_2_MIN_COVERAGE`` is **grade 2**, capped at
     :data:`MAX_GRADE_2_PER_QUERY` by coverage then pmcid;
   * ``GRADE_1_MIN_COVERAGE <= coverage`` is **grade 1**, capped at
     :data:`MAX_GRADE_1_PER_QUERY` the same way;
   * everything else is unjudged and scores as 0.

5. **Domain** is the acquisition policy's own category — ``stroke``,
   ``alzheimers``, ``general_health`` — chosen by how many of that category's
   committed search phrases occur in the document, ties broken by the policy's
   declared category order. The label vocabulary comes from
   ``mao/corpus/acquisition_policy.json``, which predates this task.
6. **Split** is :func:`~mao.eval.benchmark_contract.assign_split`: a hash of the
   query_id, not a shuffle with an unrecorded seed.

The weakness, stated where it cannot be missed
----------------------------------------------

:data:`KNOWN_BIAS` is carried on the generated set itself, and C5 refuses to
construct a derived benchmark without it. **A query taken from a document's own
title shares vocabulary with that document, which systematically favours lexical
retrieval (BM25) over dense retrieval.** The grade-2 and grade-1 judgments are
likewise found by title-term overlap, so they inherit the same bias. Two
measurements bound it rather than excuse it: the title appears verbatim in the
body text of only 3 of 584 documents, so the task is not exact-phrase lookup;
and the grading is computed over *titles* while retrieval scores *body text*.
It remains a real threat to the validity of every bake-off built on this set,
and a later wave replacing branch (b) with clinician-supplied or public-set
queries is the fix.

**R-18.** Nothing here fetches. :func:`derive_benchmark` is a pure function of
records the caller already has; ``scripts/generate_benchmark.py`` is the
explicit build-time entry point that obtains them through the corpus pin.
:class:`~mao.corpus.build.CorpusDocument` is imported under ``TYPE_CHECKING``
only, so this module never pulls the fetch-capable package into an import
closure.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mao.eval.benchmark_contract import (
    MAX_GRADE,
    PROVENANCE_CORPUS_DERIVATION,
    BenchmarkError,
    BenchmarkQuery,
    BenchmarkSet,
    Judgement,
    query_id_for,
)

if TYPE_CHECKING:  # build-time only; nothing here may import mao.corpus at runtime
    from mao.corpus.build import CorpusDocument

logger = logging.getLogger(__name__)

#: Bump together with the pinned output fingerprint whenever any constant or
#: rule below changes. It is mixed into every ``query_id``, so a bump renames
#: every query — which is correct: a query generated by different rules is a
#: different query, and must not silently inherit a previous run's split.
GENERATOR_VERSION = "mao.eval.benchmark_generation/1.0.0"

#: The identity of the set this generator produces.
BENCHMARK_ID = "mao-retrieval-benchmark-v1"

#: Where ``scripts/generate_benchmark.py`` writes it and every reader looks.
BENCHMARK_PATH: Path = Path(__file__).resolve().parents[1] / "data" / "benchmark_v1.json"

#: Carried on the set itself. C5 refuses a derived benchmark without it.
KNOWN_BIAS = (
    "DERIVED BENCHMARK — READ BEFORE TRUSTING A BAKE-OFF RUN ON IT. Every query "
    "is the verbatim title of the corpus document it is judged grade-3 against, "
    "because no public IR set overlapped Corpus V1: BioASQ 11b (4,719 queries, "
    "40,221 gold PMIDs), RAGGED/BioASQ (3,837 queries, 28,123 gold PMIDs), "
    "BeIR/nfcorpus (2,913 queries) and BeIR/trec-covid (50 queries) each yielded "
    "0 queries retaining an in-corpus relevant document. A title query shares "
    "vocabulary with its own document, so this set SYSTEMATICALLY FAVOURS LEXICAL "
    "RETRIEVAL (BM25) OVER DENSE RETRIEVAL, and the grade-2/grade-1 judgments, "
    "found by title-term overlap, inherit the same bias. Two facts bound it: the "
    "title occurs verbatim in the body text of only 3 of 584 documents, and the "
    "grading reads titles while retrieval scores body text. Treat a BM25-versus-"
    "dense comparison on this set as indicative only, and replace branch (b) with "
    "clinician-supplied or public-set queries before treating one as settled."
)

# --------------------------------------------------------------------------
# the declared constants — thresholds, never words
# --------------------------------------------------------------------------

#: A token is a maximal run of ASCII letters and digits, lowercased. Terms
#: shorter than this are dropped: they are overwhelmingly function words, and a
#: numeric length rule needs no hand-written stopword list, which would be the
#: implementer choosing words through the back door.
_TOKEN_RE = re.compile(r"[a-z0-9]+")
MIN_TERM_LENGTH = 3

#: A title with fewer content terms than this cannot carry a specific query.
MIN_TITLE_TERMS = 4

#: A document shorter than this is a stub; judging retrieval against it measures
#: the stub, not the retriever.
MIN_DOC_CHARS = 2000

#: Share of the query's IDF mass that a candidate document's title must cover.
GRADE_2_MIN_COVERAGE = 0.30
GRADE_1_MIN_COVERAGE = 0.15

#: Pool depth per grade. Bounded so one broad query cannot dominate the qrels,
#: and deterministic because ties break on pmcid.
MAX_GRADE_2_PER_QUERY = 10
MAX_GRADE_1_PER_QUERY = 20

#: The uppercase Boolean operators of the PMC search syntax. Removed from the
#: policy lexicons as *syntax*, not as vocabulary — they are stripped before
#: lowercasing, so a document term spelled "and" is unaffected.
_QUERY_LANGUAGE_OPERATORS = frozenset({"AND", "OR", "NOT"})

_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_POLICY_TOKEN_RE = re.compile(r"[A-Za-z0-9-]+")

#: Where the committed acquisition policy lives. Its categories are the domain
#: vocabulary, and its query strings are the category lexicons.
ACQUISITION_POLICY_PATH: Path = (
    Path(__file__).resolve().parents[1] / "corpus" / "acquisition_policy.json"
)


def _content_terms(text: str) -> set[str]:
    return {
        token
        for token in _TOKEN_RE.findall((text or "").lower())
        if len(token) >= MIN_TERM_LENGTH
    }


def load_acquisition_policy(path: str | Path | None = None) -> Mapping[str, Any]:
    """Read the committed acquisition policy. Local file, never a network call."""
    location = Path(ACQUISITION_POLICY_PATH if path is None else path)
    try:
        payload = json.loads(location.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BenchmarkError(
            f"no acquisition policy at {location}; it is the source of the domain "
            "vocabulary and the benchmark cannot be derived without it"
        ) from exc
    if not isinstance(payload, Mapping) or not isinstance(payload.get("categories"), Mapping):
        raise BenchmarkError(f"{location} has no 'categories' object")
    return payload


def domain_lexicons(policy: Mapping[str, Any]) -> Mapping[str, tuple[str, ...]]:
    """One phrase set per acquisition-policy category, in the policy's order.

    Built from the committed PMC search expressions: every quoted phrase, plus
    every bare token outside the quotes that is not a Boolean operator. These
    are the corpus builder's words, recorded before this task existed, which is
    precisely why they are usable as a domain vocabulary here.
    """
    categories = policy["categories"]
    lexicons: dict[str, tuple[str, ...]] = {}
    for name, body in categories.items():
        queries = body.get("queries") if isinstance(body, Mapping) else None
        if not isinstance(queries, Sequence) or isinstance(queries, (str, bytes)):
            raise BenchmarkError(f"acquisition policy category {name!r} has no 'queries' list")
        phrases: set[str] = set()
        for expression in queries:
            for quoted in _QUOTED_PHRASE_RE.findall(expression):
                phrase = " ".join(quoted.split()).lower()
                if len(phrase) >= MIN_TERM_LENGTH:
                    phrases.add(phrase)
            outside = _QUOTED_PHRASE_RE.sub(" ", expression)
            for raw in _POLICY_TOKEN_RE.findall(outside):
                if raw in _QUERY_LANGUAGE_OPERATORS:
                    continue
                token = raw.lower()
                if len(token) >= MIN_TERM_LENGTH:
                    phrases.add(token)
        if not phrases:
            raise BenchmarkError(f"acquisition policy category {name!r} yielded no lexicon")
        lexicons[name] = tuple(sorted(phrases))
    if not lexicons:
        raise BenchmarkError("acquisition policy declares no categories")
    return lexicons


def domain_for(
    document: "CorpusDocument", lexicons: Mapping[str, tuple[str, ...]]
) -> str | None:
    """The policy category this document best matches, or ``None`` for no match.

    Scored by how many distinct phrases of a category occur in the document's
    title and text, ties broken by the policy's own category order — so the
    answer does not depend on dictionary iteration order or on the order the
    documents arrived in.
    """
    haystack = f"{document.title}\n{document.text}".lower()
    order = list(lexicons)
    best_name: str | None = None
    best_key: tuple[int, int] | None = None
    for name in order:
        score = sum(1 for phrase in lexicons[name] if phrase in haystack)
        if score == 0:
            continue
        key = (score, -order.index(name))
        if best_key is None or key > best_key:
            best_key, best_name = key, name
    return best_name


def _title_idf(title_terms: Mapping[str, set[str]]) -> dict[str, float]:
    """Inverse document frequency of each term over the corpus's own titles.

    A corpus-internal statistic, which is what lets "stroke" — in 153 of 584
    titles — weigh a fraction of what a term appearing once weighs, with no
    stopword list anywhere.
    """
    total = len(title_terms)
    frequency: dict[str, int] = {}
    for terms in title_terms.values():
        for term in terms:
            frequency[term] = frequency.get(term, 0) + 1
    return {term: math.log(total / count) for term, count in frequency.items()}


def _idf_mass(terms: Iterable[str], idf: Mapping[str, float]) -> float:
    """Total IDF weight of *terms*, summed in a deterministic order.

    ``sorted`` is not cosmetic here. Floating-point addition is not associative,
    and iterating a ``set`` of strings visits them in an order that depends on
    ``PYTHONHASHSEED`` — so summing straight from the set gives sums that differ
    in their last bits between processes, which flips documents across the
    coverage thresholds and gives the same corpus two different benchmarks. The
    generator's ``--verify`` pass caught exactly that.
    """
    return math.fsum(idf[term] for term in sorted(terms) if term in idf)


def _graded_neighbours(
    seed_terms: set[str],
    idf: Mapping[str, float],
    title_terms: Mapping[str, set[str]],
    seed_id: str,
) -> tuple[list[Judgement], dict[str, float]]:
    """Grade every other document by IDF-weighted title coverage of the query."""
    mass = _idf_mass(seed_terms, idf)
    if mass <= 0.0:
        return [], {}
    coverage: dict[str, float] = {}
    for doc_id, terms in title_terms.items():
        if doc_id == seed_id:
            continue
        shared = seed_terms & terms
        if not shared:
            continue
        value = _idf_mass(shared, idf) / mass
        if value >= GRADE_1_MIN_COVERAGE:
            coverage[doc_id] = value
    ranked = sorted(coverage.items(), key=lambda item: (-item[1], item[0]))
    grade_2 = [doc for doc, value in ranked if value >= GRADE_2_MIN_COVERAGE][
        :MAX_GRADE_2_PER_QUERY
    ]
    grade_1 = [doc for doc, value in ranked if value < GRADE_2_MIN_COVERAGE][
        :MAX_GRADE_1_PER_QUERY
    ]
    judgements = [Judgement(doc_id=doc, grade=2) for doc in grade_2]
    judgements += [Judgement(doc_id=doc, grade=1) for doc in grade_1]
    return judgements, coverage


def derive_benchmark(
    documents: Sequence["CorpusDocument"],
    *,
    corpus_revision: str,
    policy: Mapping[str, Any] | None = None,
) -> BenchmarkSet:
    """Derive the C5 benchmark from verified corpus records. Pure and total.

    Same documents in, same benchmark out — including the same query ids, the
    same grades and the same held-out split — on any machine, in any order.
    Nothing is sampled, nothing is shuffled, and no ``random`` is imported.
    """
    if not documents:
        raise BenchmarkError(
            "cannot derive a benchmark from zero documents. An empty corpus that "
            "looks like a working one is how a benchmark measures nothing and "
            "reports it as a result."
        )
    lexicons = domain_lexicons(policy if policy is not None else load_acquisition_policy())

    title_terms: dict[str, set[str]] = {}
    for document in documents:
        if document.pmcid in title_terms:
            raise BenchmarkError(
                f"document {document.pmcid} appears twice; a doc_id is the join key "
                "and a duplicate would make one judgment ambiguous"
            )
        title_terms[document.pmcid] = _content_terms(document.title)
    idf = _title_idf(title_terms)

    queries: list[BenchmarkQuery] = []
    skipped_short_title = skipped_short_text = skipped_no_domain = 0
    for document in documents:
        seed_terms = title_terms[document.pmcid]
        if len(seed_terms) < MIN_TITLE_TERMS:
            skipped_short_title += 1
            continue
        if document.char_count < MIN_DOC_CHARS:
            skipped_short_text += 1
            continue
        domain = domain_for(document, lexicons)
        if domain is None:
            skipped_no_domain += 1
            continue
        text = " ".join(document.title.split())
        judgements, _ = _graded_neighbours(seed_terms, idf, title_terms, document.pmcid)
        judgements.append(Judgement(doc_id=document.pmcid, grade=MAX_GRADE))
        queries.append(
            BenchmarkQuery.create(
                query_id=query_id_for(GENERATOR_VERSION, document.pmcid),
                query=text,
                qrels=judgements,
                domain=domain,
            )
        )

    logger.info(
        "derived %d queries from %d documents (skipped: title=%d text=%d domain=%d)",
        len(queries),
        len(documents),
        skipped_short_title,
        skipped_short_text,
        skipped_no_domain,
    )
    return BenchmarkSet(
        benchmark_id=BENCHMARK_ID,
        generator_version=GENERATOR_VERSION,
        corpus_revision=corpus_revision,
        provenance_branch=PROVENANCE_CORPUS_DERIVATION,
        known_bias=KNOWN_BIAS,
        queries=tuple(queries),
    )
