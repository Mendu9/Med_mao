"""C5 — the retrieval-benchmark contract, held to its promises.

Audit B3 was BLOCKING for one reason: the system could represent "we measured
this and got zero" and "we never judged this" with the same bytes. Most of this
file is about the places C5 refuses to let that happen — an empty qrels list, a
qrels list where every grade is 0, a grade smuggled in as ``True``.

The fingerprint test at the bottom is the freeze, in the same shape
``tests/rag/test_contracts.py`` uses for C2/C3: if anything C5 *enforces*
changes, that test goes red before a later wave silently reinterprets a recorded
benchmark result.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from mao.eval.benchmark_contract import (
    CONTRACT_VERSION,
    HELD_OUT_PERCENT,
    MAX_GRADE,
    MIN_BENCHMARK_QUERIES,
    MIN_GRADE,
    PROVENANCE_CORPUS_DERIVATION,
    PROVENANCE_PUBLIC_IR_SET,
    QUERY_ID_NAMESPACE,
    SPLIT_HELD_OUT,
    SPLIT_NAMES,
    SPLIT_TUNING,
    BenchmarkError,
    BenchmarkQuery,
    BenchmarkSet,
    Judgement,
    MissingGroundTruthError,
    assign_split,
    contract_fingerprint,
    contract_lines,
    from_json_obj,
    is_query_id,
    load_benchmark,
    query_id_for,
    require_query_id,
    warn_known_bias,
    write_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

GEN = "test.generator/1.0.0"


def a_query(seed: str = "PMC1", *, grades: dict[str, int] | None = None) -> BenchmarkQuery:
    return BenchmarkQuery.create(
        query_id=query_id_for(GEN, seed),
        query="does statin use change stroke outcome",
        qrels=grades if grades is not None else {"PMC1": 3, "PMC2": 1},
        domain="stroke",
    )


def a_set(queries: tuple[BenchmarkQuery, ...] | None = None) -> BenchmarkSet:
    return BenchmarkSet(
        benchmark_id="test-benchmark",
        generator_version=GEN,
        corpus_revision="5a74767a457d2c07fdb116d0070f3ffe65d84338",
        provenance_branch=PROVENANCE_CORPUS_DERIVATION,
        known_bias="queries are document titles and favour lexical retrieval",
        queries=queries if queries is not None else (a_query("PMC1"), a_query("PMC2")),
    )


def a_public_set() -> BenchmarkSet:
    """A branch-(a) set that nonetheless documents a caveat.

    Non-empty on purpose: the warning must key on the PROVENANCE BRANCH, not on
    whether the string happens to be filled in.
    """
    return BenchmarkSet(
        benchmark_id="public",
        generator_version=GEN,
        corpus_revision="abc",
        provenance_branch=PROVENANCE_PUBLIC_IR_SET,
        known_bias="pooled judgments; unjudged documents are assumed not relevant",
        queries=(a_query(),),
    )


class TestGradesAreGraded:
    def test_a_grade_outside_zero_to_three_is_refused(self) -> None:
        for bad in (-1, 4, 99):
            with pytest.raises(BenchmarkError, match="outside the declared"):
                Judgement(doc_id="PMC1", grade=bad)

    def test_every_declared_grade_is_accepted(self) -> None:
        """Literals, not `range(MIN_GRADE, MAX_GRADE + 1)`.

        Found weak by mutation: written against the constants, the loop moved
        with them, so raising MIN_GRADE to 1 simply stopped the test trying
        grade 0 and it went on passing. The audit names 0-3; the test says 0-3.
        """
        for grade in (0, 1, 2, 3):
            assert Judgement(doc_id="PMC1", grade=grade).grade == grade
        assert (MIN_GRADE, MAX_GRADE) == (0, 3)

    def test_a_bool_is_not_a_grade(self) -> None:
        """`True` is an int in Python. Accepting it is a binarisation sneaking
        back into a contract that exists to be graded."""
        with pytest.raises(BenchmarkError, match="must be an int"):
            Judgement(doc_id="PMC1", grade=True)

    def test_a_float_grade_is_refused(self) -> None:
        with pytest.raises(BenchmarkError, match="must be an int"):
            Judgement(doc_id="PMC1", grade=2.0)

    def test_only_a_positive_grade_is_relevant(self) -> None:
        assert Judgement("PMC1", 0).is_relevant is False
        assert Judgement("PMC1", 1).is_relevant is True

    def test_a_doc_id_with_whitespace_is_refused(self) -> None:
        with pytest.raises(BenchmarkError, match="doc_id"):
            Judgement(doc_id="PMC 1", grade=2)


class TestAQueryCannotBeUnjudged:
    def test_an_empty_qrels_list_is_refused(self) -> None:
        """B3 as a type error: this is the shape that scored zero for every
        configuration and reported the tie as a result."""
        with pytest.raises(BenchmarkError, match="no judgments at all"):
            BenchmarkQuery.create(
                query_id=query_id_for(GEN, "PMC1"), query="q", qrels={}, domain="stroke"
            )

    def test_qrels_that_are_all_grade_zero_are_refused(self) -> None:
        """The same silent zero wearing a different shape: judgments exist, but
        no ranking can score above zero against them."""
        with pytest.raises(BenchmarkError, match="none above grade"):
            BenchmarkQuery.create(
                query_id=query_id_for(GEN, "PMC1"),
                query="q",
                qrels={"PMC1": 0, "PMC2": 0},
                domain="stroke",
            )

    def test_one_document_may_not_be_judged_twice(self) -> None:
        with pytest.raises(BenchmarkError, match="twice"):
            BenchmarkQuery(
                query_id=query_id_for(GEN, "PMC1"),
                query="q",
                qrels=(Judgement("PMC1", 3), Judgement("PMC1", 1)),
                domain="stroke",
                split=SPLIT_TUNING,
            )

    def test_an_empty_query_string_is_refused(self) -> None:
        with pytest.raises(BenchmarkError, match="non-empty"):
            BenchmarkQuery.create(
                query_id=query_id_for(GEN, "PMC1"), query="   ", qrels={"PMC1": 3}, domain="stroke"
            )

    def test_an_undeclared_split_is_refused(self) -> None:
        with pytest.raises(BenchmarkError, match="not declared"):
            BenchmarkQuery(
                query_id=query_id_for(GEN, "PMC1"),
                query="q",
                qrels=(Judgement("PMC1", 3),),
                domain="stroke",
                split="validation",
            )

    def test_a_domain_that_is_not_a_lowercase_identifier_is_refused(self) -> None:
        for bad in ("Stroke", "general health", ""):
            with pytest.raises(BenchmarkError, match="domain"):
                BenchmarkQuery.create(
                    query_id=query_id_for(GEN, "PMC1"),
                    query="q",
                    qrels={"PMC1": 3},
                    domain=bad,
                )

    def test_qrels_are_held_in_canonical_order(self) -> None:
        """Two sets built from the same judgments must serialize identically, so
        the order the generator happened to emit them in cannot move a
        fingerprint."""
        query = BenchmarkQuery.create(
            query_id=query_id_for(GEN, "PMC1"),
            query="q",
            qrels=(Judgement("PMC9", 1), Judgement("PMC3", 3), Judgement("PMC2", 3)),
            domain="stroke",
        )
        assert [(j.doc_id, j.grade) for j in query.qrels] == [
            ("PMC2", 3),
            ("PMC3", 3),
            ("PMC9", 1),
        ]

    def test_relevant_doc_ids_names_its_threshold(self) -> None:
        query = a_query(grades={"PMC1": 3, "PMC2": 2, "PMC3": 1, "PMC4": 0})
        assert query.relevant_doc_ids(min_grade=1) == frozenset({"PMC1", "PMC2", "PMC3"})
        assert query.relevant_doc_ids(min_grade=2) == frozenset({"PMC1", "PMC2"})
        assert query.relevant_doc_ids(min_grade=3) == frozenset({"PMC1"})

    def test_a_min_grade_of_zero_is_refused(self) -> None:
        """It would make every document in the corpus relevant, which is not a
        threshold, it is the absence of one."""
        with pytest.raises(BenchmarkError, match="min_grade"):
            a_query().relevant_doc_ids(min_grade=0)

    def test_an_unjudged_document_grades_zero(self) -> None:
        assert a_query().grade_of("PMC_NEVER_SEEN") == 0


class TestTheSplitIsAHashNotAShuffle:
    def test_the_split_is_a_function_of_the_query_id_alone(self) -> None:
        query_id = query_id_for(GEN, "PMC12345")
        assert assign_split(query_id) == assign_split(query_id)

    def test_the_split_does_not_depend_on_the_process(self) -> None:
        """A shuffle with an unrecorded seed cannot survive this. §5.2 requires a
        held-out set that was never tuned on, and that only holds if membership
        is recomputable on any machine, forever."""
        query_id = query_id_for(GEN, "PMC12345")
        snippet = (
            "from mao.eval.benchmark_contract import assign_split;"
            f"print(assign_split({query_id!r}))"
        )
        out = subprocess.run(
            [sys.executable, "-c", snippet],
            check=True,
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONHASHSEED="3"),
            cwd=str(REPO_ROOT),
        )
        assert out.stdout.strip() == assign_split(query_id)

    def test_both_splits_are_actually_used(self) -> None:
        seen = {assign_split(query_id_for(GEN, f"PMC{n}")) for n in range(400)}
        assert seen == SPLIT_NAMES

    def test_the_held_out_share_is_near_the_declared_percentage(self) -> None:
        counts = Counter(assign_split(query_id_for(GEN, f"PMC{n}")) for n in range(4000))
        share = 100 * counts[SPLIT_HELD_OUT] / 4000
        assert abs(share - HELD_OUT_PERCENT) < 3.0, counts

    def test_a_degenerate_percentage_is_refused(self) -> None:
        for bad in (0, 100, -5):
            with pytest.raises(BenchmarkError, match="strictly between"):
                assign_split(query_id_for(GEN, "PMC1"), held_out_percent=bad)


class TestQueryIds:
    def test_a_query_id_is_content_derived_and_namespaced(self) -> None:
        query_id = query_id_for(GEN, "PMC777")
        assert query_id.startswith(QUERY_ID_NAMESPACE)
        assert is_query_id(query_id)
        assert query_id == query_id_for(GEN, "PMC777")

    def test_a_different_generator_version_mints_a_different_id(self) -> None:
        """A query generated by different rules is a different query and must not
        inherit the previous run's split."""
        assert query_id_for(GEN, "PMC1") != query_id_for("test.generator/2.0.0", "PMC1")

    def test_a_hand_written_id_is_refused(self) -> None:
        for bad in ("PMC1", "c5_" + "z" * 64, "c5_abc", ""):
            with pytest.raises(BenchmarkError, match="not a C5 query_id"):
                require_query_id(bad)


class TestTheSetCarriesItsProvenance:
    def test_a_derived_benchmark_must_state_its_known_bias(self) -> None:
        """"State it where a reader of the benchmark cannot miss it" is enforced
        by the constructor, not left to a report nobody re-reads."""
        with pytest.raises(BenchmarkError, match="known_bias"):
            BenchmarkSet(
                benchmark_id="test-benchmark",
                generator_version=GEN,
                corpus_revision="abc",
                provenance_branch=PROVENANCE_CORPUS_DERIVATION,
                known_bias="   ",
                queries=(a_query(),),
            )

    def test_a_public_set_branch_need_not_declare_a_bias(self) -> None:
        """Branch (a) does not carry the derived branch's vocabulary-overlap
        threat, so the requirement is attached to the branch, not to every set."""
        benchmark = BenchmarkSet(
            benchmark_id="test-benchmark",
            generator_version=GEN,
            corpus_revision="abc",
            provenance_branch=PROVENANCE_PUBLIC_IR_SET,
            known_bias="",
            queries=(a_query(),),
        )
        assert benchmark.provenance_branch == PROVENANCE_PUBLIC_IR_SET

    def test_an_undeclared_provenance_branch_is_refused(self) -> None:
        with pytest.raises(BenchmarkError, match="provenance_branch"):
            BenchmarkSet(
                benchmark_id="b",
                generator_version=GEN,
                corpus_revision="abc",
                provenance_branch="vibes",
                known_bias="x",
                queries=(a_query(),),
            )

    def test_a_duplicate_query_id_is_refused(self) -> None:
        with pytest.raises(BenchmarkError, match="twice"):
            a_set((a_query("PMC1"), a_query("PMC1")))

    def test_an_empty_benchmark_is_refused(self) -> None:
        with pytest.raises(BenchmarkError, match="measures nothing"):
            a_set(())

    def test_grade_distribution_is_dense_over_the_declared_range(self) -> None:
        distribution = a_set().grade_distribution()
        assert sorted(distribution) == list(range(MIN_GRADE, MAX_GRADE + 1))


class TestTheOutputFingerprint:
    def test_the_fingerprint_moves_when_a_grade_moves(self) -> None:
        before = a_set((a_query("PMC1", grades={"PMC1": 3, "PMC2": 1}),)).fingerprint()
        after = a_set((a_query("PMC1", grades={"PMC1": 3, "PMC2": 2}),)).fingerprint()
        assert before != after

    def test_the_fingerprint_does_not_move_when_only_the_bias_prose_changes(self) -> None:
        """Fixing a typo in the warning must not invalidate a recorded
        measurement; changing which documents are judged must."""
        first = a_set()
        second = BenchmarkSet(
            benchmark_id=first.benchmark_id,
            generator_version=first.generator_version,
            corpus_revision=first.corpus_revision,
            provenance_branch=first.provenance_branch,
            known_bias=first.known_bias + " (typo fixed)",
            queries=first.queries,
        )
        assert first.fingerprint() == second.fingerprint()

    def test_the_fingerprint_is_the_digest_of_the_lines_it_claims(self) -> None:
        benchmark = a_set()
        expected = hashlib.sha256(
            "\n".join(benchmark.content_lines()).encode("utf-8")
        ).hexdigest()
        assert benchmark.fingerprint() == expected

    def test_a_round_trip_through_json_preserves_the_set(self, tmp_path: Path) -> None:
        benchmark = a_set()
        path = write_benchmark(tmp_path / "b.json", benchmark)
        reloaded = load_benchmark(path)
        assert reloaded.fingerprint() == benchmark.fingerprint()
        assert reloaded.queries == benchmark.queries

    def test_a_benchmark_edited_after_generation_is_refused(self, tmp_path: Path) -> None:
        """The point of fingerprinting the output is that the file cannot be
        quietly improved into agreeing with a result."""
        path = write_benchmark(tmp_path / "b.json", a_set())
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["queries"][0]["qrels"][0][1] = 1
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(BenchmarkError, match="does not match its content"):
            load_benchmark(path)

    def test_a_missing_benchmark_is_refused_not_defaulted(self, tmp_path: Path) -> None:
        with pytest.raises(BenchmarkError, match="no benchmark at"):
            load_benchmark(tmp_path / "absent.json")

    def test_a_foreign_schema_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "b.json"
        path.write_text(json.dumps({"schema": "something/9.9.9", "queries": []}), encoding="utf-8")
        with pytest.raises(BenchmarkError, match="schema"):
            load_benchmark(path)

    def test_from_json_obj_rejects_a_malformed_qrel(self) -> None:
        payload = a_set().to_json_obj()
        payload["queries"][0]["qrels"] = [["PMC1", 3, "extra"]]
        with pytest.raises(BenchmarkError, match="doc_id, grade"):
            from_json_obj(payload)


class TestTheBiasWarningReachesTheConsumer:
    """Review finding F1.

    The bias was stated in four places and all four were build-time: the
    benchmark file, the contract's refusal message, the generator's log and the
    run record. A Wave-4-to-6 worker running a bake-off never runs the
    generator — they call `load_benchmark` and `evaluate_benchmark`, and both
    were silent. Carrying `known_bias` as a field is not the same as telling the
    person it could mislead.
    """

    def test_loading_a_derived_benchmark_warns(self, tmp_path: Path, caplog) -> None:
        path = write_benchmark(tmp_path / "b.json", a_set())
        with caplog.at_level(logging.WARNING, logger="mao.eval.benchmark_contract"):
            load_benchmark(path)
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_the_warning_carries_the_bias_text_itself(self, tmp_path: Path, caplog) -> None:
        """Not a pointer to documentation — the sentence itself, so it is in the
        log a bake-off leaves behind."""
        path = write_benchmark(tmp_path / "b.json", a_set())
        with caplog.at_level(logging.WARNING, logger="mao.eval.benchmark_contract"):
            load_benchmark(path)
        assert "favour lexical retrieval" in caplog.text

    def test_a_public_set_benchmark_does_not_warn(self, tmp_path: Path, caplog) -> None:
        """Branch (a) does not carry the derived branch's threat. A warning that
        fires on every benchmark is a warning nobody reads.

        The fixture deliberately carries a NON-EMPTY known_bias, which branch (a)
        is allowed to do. Found weak by mutation: with an empty one, deleting the
        branch check still produced no warning — the emptiness guard caught it —
        so the test passed without testing that the warning keys on the branch.
        """
        path = write_benchmark(tmp_path / "p.json", a_public_set())
        with caplog.at_level(logging.WARNING, logger="mao.eval.benchmark_contract"):
            load_benchmark(path)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_warn_known_bias_reports_whether_it_warned(self) -> None:
        assert warn_known_bias(a_set()) is True
        assert warn_known_bias(a_public_set()) is False


class TestMissingGroundTruthIsItsOwnError:
    def test_it_is_a_benchmark_error_so_one_except_clause_catches_both(self) -> None:
        assert issubclass(MissingGroundTruthError, BenchmarkError)

    def test_it_is_a_value_error_so_it_is_not_caught_as_a_system_failure(self) -> None:
        assert issubclass(MissingGroundTruthError, ValueError)


class TestTheFreeze:
    """C5's fingerprint, pinned. Bump CONTRACT_VERSION and this literal together.

    The regenerated benchmark set is NOT affected by this pin — that has its own
    fingerprint — but every recorded measurement is interpreted through what the
    contract enforces, so a silent change here has to be a red build.
    """

    PINNED_FINGERPRINT = "5911099c5294e5a5b3187e282fdb77f08db119f00a5b1bc7134b1ee017f0b21f"

    def test_the_fingerprint_matches_its_pin(self) -> None:
        assert contract_fingerprint() == self.PINNED_FINGERPRINT, (
            "Something C5 ENFORCES changed — a grade bound, the split vocabulary or "
            "share, a validated pattern, the provenance vocabulary, the size floor, "
            "or a frozen field. That is allowed, but it must be deliberate: bump "
            "CONTRACT_VERSION and this pin together, and say so in the Wave-3 record."
        )

    def test_the_fingerprint_is_the_digest_of_the_lines_it_claims(self) -> None:
        expected = hashlib.sha256("\n".join(contract_lines()).encode("utf-8")).hexdigest()
        assert contract_fingerprint() == expected
        assert len(contract_lines()) > 20, "the digest must cover the enforced surface"

    def test_the_fingerprint_is_stable_across_processes(self) -> None:
        snippet = (
            "from mao.eval.benchmark_contract import contract_fingerprint;"
            "print(contract_fingerprint())"
        )
        out = subprocess.run(
            [sys.executable, "-c", snippet],
            check=True,
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONHASHSEED="11"),
            cwd=str(REPO_ROOT),
        )
        assert out.stdout.strip() == contract_fingerprint()

    def test_the_contract_version_participates_in_the_fingerprint(self) -> None:
        from mao.eval import benchmark_contract

        assert isinstance(CONTRACT_VERSION, str)
        json.dumps({"contract_version": CONTRACT_VERSION})

        before = contract_fingerprint()
        original = benchmark_contract.CONTRACT_VERSION
        try:
            benchmark_contract.CONTRACT_VERSION = "mao.eval.benchmark/9.9.9"
            assert contract_fingerprint() != before
        finally:
            benchmark_contract.CONTRACT_VERSION = original
        assert contract_fingerprint() == before

    def test_the_fingerprint_covers_the_grade_range(self) -> None:
        """Widening 0-3 to 0-4 without a version bump must not slip through."""
        from mao.eval import benchmark_contract

        before = contract_fingerprint()
        original = benchmark_contract.MAX_GRADE
        try:
            benchmark_contract.MAX_GRADE = 4
            assert contract_fingerprint() != before
        finally:
            benchmark_contract.MAX_GRADE = original
        assert contract_fingerprint() == before

    def test_the_fingerprint_covers_the_held_out_share(self) -> None:
        from mao.eval import benchmark_contract

        before = contract_fingerprint()
        original = benchmark_contract.HELD_OUT_PERCENT
        try:
            benchmark_contract.HELD_OUT_PERCENT = 10
            assert contract_fingerprint() != before
        finally:
            benchmark_contract.HELD_OUT_PERCENT = original
        assert contract_fingerprint() == before

    def test_the_doc_id_rule_is_character_for_character_c2s(self) -> None:
        """C5 re-declares C2's doc_id pattern rather than importing it, to keep
        this module out of the retrieval import closure (R-18). The copy must not
        be allowed to drift: a qrel's doc_id and a chunk's doc_id are the same
        join key or the benchmark joins to nothing."""
        from mao.eval import benchmark_contract
        from mao.rag import contracts

        assert benchmark_contract._DOC_ID_RE.pattern == contracts._DOC_ID_RE.pattern

    def test_the_size_floor_is_the_one_the_audit_set(self) -> None:
        assert MIN_BENCHMARK_QUERIES == 200
