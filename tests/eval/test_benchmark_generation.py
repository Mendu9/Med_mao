"""The declared derivation that produces the C5 benchmark — branch (b) of R-6.

Two jobs here.

The first is the derivation itself, exercised on a **small committed fixture**
corpus built in this file. No download, no pinned artifact, no network: audit
`00_RULES.md` is explicit that a unit test does not pull a production-size
dataset, and the real corpus arrives through ``scripts/generate_benchmark.py``,
which is the only thing allowed to fetch it.

The second is the generated set that ships — ``mao/data/benchmark_v1.json``.
That file is read as data: its size, its grade distribution, the disjointness of
its splits and its pinned output fingerprint. It is committed rather than
derived on demand precisely so these can be asserted on a machine that has never
materialised Corpus V1.

One test here is worth its own note.
``test_the_derivation_does_not_depend_on_the_hash_seed`` exists because the
first working version of the generator *was* seed-dependent: it summed IDF
weights straight out of a ``set``, and float addition is not associative, so two
processes disagreed in the last bits and documents flipped across the coverage
thresholds. The generator's own ``--verify`` pass caught it. The fix was to sum
in sorted order; this test is what stops it coming back.
"""
from __future__ import annotations

import ast
import functools
import inspect
import operator
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mao.corpus.build import CorpusDocument, content_hash
from mao.eval.benchmark_contract import (
    MAX_GRADE,
    MIN_BENCHMARK_QUERIES,
    PROVENANCE_CORPUS_DERIVATION,
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
    BenchmarkError,
    load_benchmark,
)
from mao.eval import benchmark_generation
from mao.eval.benchmark_generation import (
    BENCHMARK_PATH,
    GENERATOR_VERSION,
    GRADE_1_MIN_COVERAGE,
    GRADE_2_MIN_COVERAGE,
    KNOWN_BIAS,
    MIN_DOC_CHARS,
    MIN_TITLE_TERMS,
    derive_benchmark,
    domain_for,
    domain_lexicons,
    load_acquisition_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

REVISION = "5a74767a457d2c07fdb116d0070f3ffe65d84338"

# Padding that puts each fixture document over MIN_DOC_CHARS and carries the
# acquisition policy's own phrases, so `domain_for` has something to match. The
# words are the policy's, not this test's.
_STROKE_BODY = (
    "acute ischemic stroke thrombectomy mechanical thrombectomy reperfusion "
    "CT perfusion large vessel occlusion modified Rankin Scale functional outcome "
) * 40
_HEALTH_BODY = (
    "preventive care lifestyle intervention Mediterranean diet physical activity "
    "cardiovascular risk primary care health promotion screening adherence "
) * 40


def a_document(pmcid: str, title: str, body: str = _STROKE_BODY) -> CorpusDocument:
    text = f"{body}"
    assert len(text) >= MIN_DOC_CHARS, "fixture must clear the eligibility floor"
    return CorpusDocument(
        pmcid=pmcid,
        title=title,
        journal="Test Journal",
        year="2025",
        doi=f"10.0000/{pmcid}",
        pmid=pmcid.replace("PMC", ""),
        authors=("A. Author",),
        article_type="research-article",
        license_id="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        copyright_statement="(c) the authors",
        pmc_url=f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/",
        text=text,
        sha256=content_hash(text),
        word_count=len(text.split()),
        char_count=len(text),
    )


# A seed, a near-twin of its title, a loosely related title, and an unrelated
# one. Deliberately small; the grading ladder is what is under test, not scale.
SEED = a_document(
    "PMC0001", "Thrombectomy outcomes in anterior circulation occlusion cohorts"
)
TWIN = a_document(
    "PMC0002", "Thrombectomy outcomes in anterior circulation occlusion registries"
)
LOOSE = a_document("PMC0003", "Anterior circulation occlusion imaging protocols review")
UNRELATED = a_document(
    "PMC0004", "Mediterranean diet adherence and cardiovascular prevention", _HEALTH_BODY
)

FIXTURE = (SEED, TWIN, LOOSE, UNRELATED)


def derive(documents=FIXTURE):
    return derive_benchmark(documents, corpus_revision=REVISION)


def query_for(benchmark, pmcid: str):
    for query in benchmark.queries:
        if query.grade_of(pmcid) == MAX_GRADE:
            return query
    raise AssertionError(f"no query seeded by {pmcid}")


class TestTheQueriesAreCorpusText:
    def test_the_query_is_the_document_title_verbatim(self) -> None:
        """R-6's hard line: the implementer does not write query strings. Every
        word of every query is a word the corpus already carried."""
        benchmark = derive()
        titles = {" ".join(document.title.split()) for document in FIXTURE}
        assert {query.query for query in benchmark.queries} <= titles

    def test_every_eligible_document_seeds_exactly_one_query(self) -> None:
        benchmark = derive()
        assert len(benchmark.queries) == len(FIXTURE)
        seeded = {
            judgement.doc_id
            for query in benchmark.queries
            for judgement in query.qrels
            if judgement.grade == MAX_GRADE
        }
        assert seeded == {document.pmcid for document in FIXTURE}

    def test_a_title_with_too_few_content_terms_seeds_nothing(self) -> None:
        stub = a_document("PMC0009", "Editorial note")
        benchmark = derive((*FIXTURE, stub))
        assert len(benchmark.queries) == len(FIXTURE)
        assert MIN_TITLE_TERMS > len({"editorial", "note"})

    def test_a_document_shorter_than_the_floor_seeds_nothing(self) -> None:
        short = CorpusDocument(
            **{
                **{
                    field: getattr(SEED, field)
                    for field in (
                        "journal",
                        "year",
                        "doi",
                        "authors",
                        "article_type",
                        "license_id",
                        "license_url",
                        "copyright_statement",
                        "pmc_url",
                    )
                },
                "pmcid": "PMC0010",
                "pmid": "10",
                "title": "Short note on thrombectomy reperfusion outcomes",
                "text": "acute ischemic stroke",
                "sha256": content_hash("acute ischemic stroke"),
                "word_count": 3,
                "char_count": len("acute ischemic stroke"),
            }
        )
        benchmark = derive((*FIXTURE, short))
        assert len(benchmark.queries) == len(FIXTURE)
        # Eligibility governs *seeding*, not judging: the collection a retriever
        # searches is the whole corpus, so a stub still gets a grade when one of
        # its terms is covered. What it must never do is become a query whose
        # grade-3 target is 21 characters long.
        assert all(query.grade_of("PMC0010") < MAX_GRADE for query in benchmark.queries)

    def test_a_duplicate_doc_id_is_refused(self) -> None:
        """Matched on the *generator's* message, not just on "twice".

        Found weak by mutation: with the generator's own duplicate check removed,
        the duplicate still produced two identical query ids and C5's
        "query_id ... appears twice" fired, so a looser match passed for the
        wrong reason and the generator's check was untested.
        """
        with pytest.raises(BenchmarkError, match="twice; a doc_id is the join key"):
            derive((*FIXTURE, SEED))

    def test_an_empty_corpus_is_refused_not_degraded(self) -> None:
        with pytest.raises(BenchmarkError, match="zero documents"):
            derive(())


class TestTheGradingLadder:
    def test_the_seed_document_is_grade_three(self) -> None:
        assert query_for(derive(), "PMC0001").grade_of("PMC0001") == MAX_GRADE

    def test_a_near_twin_title_outranks_a_loosely_related_one(self) -> None:
        """The ladder has to be a ladder: if grade 2 and grade 1 did not separate
        these two, the set would be graded in name only and nDCG would have
        nothing to read."""
        query = query_for(derive(), "PMC0001")
        assert query.grade_of("PMC0002") > query.grade_of("PMC0003") > 0

    def test_an_unrelated_document_is_left_unjudged(self) -> None:
        assert query_for(derive(), "PMC0001").grade_of("PMC0004") == 0

    def test_the_thresholds_are_ordered(self) -> None:
        assert 0.0 < GRADE_1_MIN_COVERAGE < GRADE_2_MIN_COVERAGE < 1.0

    def test_a_term_in_every_title_carries_almost_no_weight(self) -> None:
        """IDF over the corpus's own titles is what removes the need for a
        hand-written stopword list — which would be the implementer choosing
        words through the back door."""
        shared = tuple(
            a_document(f"PMC01{n:02d}", f"Thrombectomy study number {n} of the series")
            for n in range(20)
        )
        benchmark = derive((SEED, TWIN, LOOSE, UNRELATED, *shared))
        query = query_for(benchmark, "PMC0001")
        # "thrombectomy" is now in 22 of 24 titles; sharing only it must not buy
        # a judgment.
        assert all(query.grade_of(document.pmcid) == 0 for document in shared)


class TestTheDomainComesFromTheAcquisitionPolicy:
    def test_the_domains_are_the_policy_categories(self) -> None:
        policy = load_acquisition_policy()
        benchmark = derive()
        assert set(benchmark.domain_distribution()) <= set(policy["categories"])

    def test_the_lexicon_is_built_from_the_committed_search_expressions(self) -> None:
        lexicons = domain_lexicons(load_acquisition_policy())
        assert "acute ischemic stroke" in lexicons["stroke"]
        assert "alzheimer disease" in lexicons["alzheimers"]

    def test_boolean_operators_are_stripped_as_syntax_not_as_vocabulary(self) -> None:
        """AND/OR/NOT are the PMC query language, not words about medicine. They
        are removed before lowercasing, so a document term spelled "and" is
        untouched."""
        lexicons = domain_lexicons(load_acquisition_policy())
        for name, phrases in lexicons.items():
            assert "and" not in phrases, name
            assert "not" not in phrases, name

    def test_a_document_matching_no_category_seeds_nothing(self) -> None:
        off_topic = a_document(
            "PMC0011",
            "Sediment transport dynamics in braided alluvial channels",
            "sediment transport braided channel alluvial discharge gravel bar " * 40,
        )
        assert domain_for(off_topic, domain_lexicons(load_acquisition_policy())) is None
        benchmark = derive((*FIXTURE, off_topic))
        assert all(query.grade_of("PMC0011") == 0 for query in benchmark.queries)

    def test_a_policy_with_no_categories_is_refused(self) -> None:
        with pytest.raises(BenchmarkError, match="categories"):
            domain_lexicons({"categories": {}})


class TestTheDerivationIsReproducible:
    def test_the_same_documents_give_the_same_fingerprint(self) -> None:
        assert derive().fingerprint() == derive().fingerprint()

    def test_the_document_order_does_not_change_the_result(self) -> None:
        assert derive(tuple(reversed(FIXTURE))).fingerprint() == derive().fingerprint()

    def test_the_idf_mass_does_not_depend_on_the_order_the_terms_arrive_in(self) -> None:
        """The regression, tested at the line that caused it.

        Found weak by mutation: the end-to-end hash-seed test below could not
        detect a plain `sum` over a `set`, because four fixture documents do not
        produce a coverage value close enough to a threshold for the last-bit
        difference to flip a grade. This asserts the property directly, with
        weights chosen so that a naive left-to-right sum gives two different
        answers for two orderings of the same terms:

            1.0 + 1e-16 + 1e-16  ==  1.0
            1e-16 + 1e-16 + 1.0  ==  1.0000000000000002
        """
        idf = {"alpha": 1.0, "beta": 1e-16, "gamma": 1e-16}
        forward = benchmark_generation._idf_mass(["alpha", "beta", "gamma"], idf)
        backward = benchmark_generation._idf_mass(["beta", "gamma", "alpha"], idf)
        assert forward == backward
        # The premise: a naive left-to-right sum really does disagree over these
        # two orders. Folded explicitly, not with `sum()`: from Python 3.12
        # `sum()` of floats is compensated, so it agrees over both orders and the
        # premise read false in the lock-exact 3.12 container (A26).
        def left_to_right(terms: list[str]) -> float:
            return functools.reduce(operator.add, (idf[t] for t in terms), 0.0)

        assert left_to_right(["alpha", "beta", "gamma"]) != left_to_right(["beta", "gamma", "alpha"])

    def test_the_derivation_does_not_depend_on_the_hash_seed(self) -> None:
        """The regression this file's docstring describes. Summing IDF weights
        straight out of a set made the benchmark PYTHONHASHSEED-dependent: the
        grades, and therefore the fingerprint, differed between two processes
        running identical code over identical data."""
        snippet = (
            "import tests.eval.test_benchmark_generation as t;"
            "print(t.derive().fingerprint())"
        )
        seen = set()
        for seed in ("0", "1", "424242"):
            out = subprocess.run(
                [sys.executable, "-c", snippet],
                check=True,
                capture_output=True,
                text=True,
                env=dict(os.environ, PYTHONHASHSEED=seed),
                cwd=str(REPO_ROOT),
            )
            seen.add(out.stdout.strip())
        assert seen == {derive().fingerprint()}, seen

    def test_nothing_random_is_imported(self) -> None:
        """A shuffle with an unrecorded seed is exactly what §5.2 forbids for the
        split, and the same argument applies to every other choice here."""
        tree = ast.parse(inspect.getsource(benchmark_generation))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        assert "random" not in imported
        assert "secrets" not in imported

    def test_the_generator_does_not_import_the_corpus_resolver_at_runtime(self) -> None:
        """R-18 in the shape this module has to satisfy: the fetch-capable
        package is a TYPE_CHECKING import only, so nothing that imports the
        generator pulls the resolver into its closure."""
        source = inspect.getsource(benchmark_generation)
        runtime = [
            line
            for line in source.splitlines()
            if line.startswith(("import ", "from ")) and "mao.corpus" in line
        ]
        assert runtime == [], runtime


class TestTheGeneratedSetThatShips:
    """Read as data. No corpus, no network — the file is committed."""

    @pytest.fixture(scope="class")
    def benchmark(self):
        if not BENCHMARK_PATH.is_file():
            pytest.fail(
                f"{BENCHMARK_PATH} is missing. It is committed; regenerate it with "
                "`python -m scripts.generate_benchmark`."
            )
        return load_benchmark(BENCHMARK_PATH)

    PINNED_OUTPUT_FINGERPRINT = (
        "06356b9a123863304f53c8d7dfc017d299011ff4c9e214c34665bf8a14b32094"
    )

    def test_the_output_fingerprint_matches_its_pin(self, benchmark) -> None:
        assert benchmark.fingerprint() == self.PINNED_OUTPUT_FINGERPRINT, (
            "The shipped benchmark changed. Re-running the generator against the "
            "pinned corpus must reproduce it exactly; if the derivation was changed "
            "on purpose, bump GENERATOR_VERSION and this pin together."
        )

    def test_it_clears_the_audit_size_floor(self, benchmark) -> None:
        """§5.2: 20 queries cannot separate two configurations."""
        assert len(benchmark.queries) >= MIN_BENCHMARK_QUERIES

    def test_it_is_pinned_to_the_corpus_revision_it_was_derived_from(self, benchmark) -> None:
        assert benchmark.corpus_revision == REVISION
        assert benchmark.generator_version == GENERATOR_VERSION

    def test_the_splits_partition_the_set_and_never_overlap(self, benchmark) -> None:
        tuning = {query.query_id for query in benchmark.split(SPLIT_TUNING)}
        held_out = {query.query_id for query in benchmark.split(SPLIT_HELD_OUT)}
        assert tuning & held_out == set()
        assert tuning | held_out == {query.query_id for query in benchmark.queries}
        assert len(held_out) >= 100, "the held-out half must be reportable on its own"

    def test_the_split_is_recomputable_from_the_query_id(self, benchmark) -> None:
        """If this ever failed, "the held-out set was never tuned on" would be an
        assertion nobody could check."""
        from mao.eval.benchmark_contract import assign_split

        assert all(assign_split(query.query_id) == query.split for query in benchmark.queries)

    def test_every_query_has_a_relevant_document(self, benchmark) -> None:
        assert all(query.max_grade > 0 for query in benchmark.queries)

    def test_the_grades_span_the_ladder(self, benchmark) -> None:
        distribution = benchmark.grade_distribution()
        assert distribution[3] == len(benchmark.queries)
        assert distribution[2] > 0
        assert distribution[1] > distribution[2]

    def test_it_is_on_the_derived_branch_and_says_so(self, benchmark) -> None:
        assert benchmark.provenance_branch == PROVENANCE_CORPUS_DERIVATION

    def test_the_weakness_is_stated_in_the_file_itself(self, benchmark) -> None:
        """R-6: "state it where a reader of the benchmark cannot miss it." Not in
        a report — in the artifact, in the words a reader of the JSON sees."""
        bias = benchmark.known_bias
        assert bias == KNOWN_BIAS
        lowered = bias.lower()
        assert "favours lexical retrieval" in lowered
        assert "bm25" in lowered
        assert "dense" in lowered
        for source in ("bioasq", "nfcorpus", "trec-covid"):
            assert source in lowered, source
        raw = BENCHMARK_PATH.read_text(encoding="utf-8")
        assert "SYSTEMATICALLY FAVOURS LEXICAL RETRIEVAL" in raw
