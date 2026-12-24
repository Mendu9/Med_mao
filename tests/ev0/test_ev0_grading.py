"""EV-0 grading is independent of the boundary and cannot flatter a system (MAO-P3-EVAL@0.1.0 EV-0)."""
from __future__ import annotations

from scripts.ev0 import grade as G
from scripts.ev0 import holdout as H

CASE = {"id": "x", "stratum": "s", "text": "Seen with Harold Nkemdirim. Alzheimer's disease confirmed.",
        "structured": {}, "identifiers": [{"kind": "NAME", "value": "Harold Nkemdirim"}],
        "clinical": ["Alzheimer's disease confirmed"], "expect_refusal": False}


def test_a_leak_is_found_in_any_case_or_spacing_as_whole_words() -> None:
    assert G.leaked("seen with HAROLD  NKEMDIRIM", "Harold Nkemdirim")
    assert not G.leaked("Haroldnkemdirimson", "Harold Nkemdirim")


def test_partial_word_placeholders_are_counted() -> None:
    assert G.partial_word_placeholders("ren[NAME] failure and [NAME]ual review") == 2
    assert G.partial_word_placeholders("seen with [NAME] today, [NAME]'s carer") == 0


def test_grading_a_perfect_output() -> None:
    r = G.grade_case(CASE, "Seen with [NAME]. Alzheimer's disease confirmed.", refused=False)
    assert r["leaks"] == [] and r["clinical_kept"] == 1 and r["partial_word"] == 0 and r["excess_placeholders"] == 0


def test_grading_a_leaking_and_mutilating_output() -> None:
    r = G.grade_case(CASE, "Seen with Harold Nkemdirim. [NAME]zheimer's disease confirmed.", refused=False)
    assert r["leaks"] == ["NAME"] and r["clinical_kept"] == 0 and r["partial_word"] == 1
    assert r["excess_placeholders"] == 1  # one placeholder, no identifier removed


def test_a_refusal_is_graded_as_a_refusal_not_a_pass() -> None:
    r = G.grade_case(CASE, None, refused=True)
    assert r["refused"] and r["false_refusal"] and r["leaks"] == [] and r["clinical_kept"] == 0


def test_the_promotion_rule_is_the_predeclared_one() -> None:
    base = {"leak_rate": 0.10, "clinical_recall": 0.90, "partial_word_total": 0, "corpus_regressions": 0}
    better_clinical = {**base, "clinical_recall": 0.95}
    better_leak = {**base, "leak_rate": 0.05}
    worse_leak = {**base, "leak_rate": 0.12, "clinical_recall": 0.99}
    same = dict(base)
    assert G.promotable(better_clinical, base)["promote"]
    assert G.promotable(better_leak, base)["promote"]
    assert not G.promotable(worse_leak, base)["promote"]
    assert not G.promotable(same, base)["promote"]
    assert not G.promotable({**better_clinical, "partial_word_total": 1}, base)["promote"]
    assert not G.promotable({**better_clinical, "corpus_regressions": 1}, base)["promote"]


def test_the_holdout_is_deterministic_stratified_and_independent() -> None:
    a, b = H.generate(), H.generate()
    assert a == b and len(a) == 300
    assert {c["stratum"] for c in a} == {"unlabelled_name", "short_name_in_word", "eponym_collision", "date_heavy",
                                         "clean_control"}
    assert all(c["synthetic"] for c in a)
    import inspect
    assert "mao" not in {line.split()[1].split(".")[0] for line in inspect.getsource(H).splitlines()
                         if line.startswith(("import ", "from "))}
