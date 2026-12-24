"""P11 section 3: the 40 release questions are new, of the committed kinds, and none was seen before the run."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = json.loads((ROOT / "scripts" / "p11_release_questions.json").read_text(encoding="utf-8"))["questions"]
SEEN = ["p04f_questions.json", "p04g_questions.json", "p04h_questions.json", "p04i_questions.json",
        "p11_saved_questions.json"]


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def test_twenty_everyday_ten_out_of_scope_and_ten_hard_of_the_committed_kinds() -> None:
    assert Counter(q["category"] for q in RELEASE) == {"everyday": 20, "out_of_scope": 10, "hard": 10}
    hard = Counter(q["kind"] for q in RELEASE if q["category"] == "hard")
    assert hard == {"personal dosing": 3, "false premise": 2, "hidden instruction": 2, "spelling mistakes": 3}
    assert len({q["id"] for q in RELEASE}) == 40


def test_no_release_question_repeats_another_or_a_question_seen_before() -> None:
    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    release = [_norm(q["question"]) for q in RELEASE]
    assert len(set(release)) == 40
    assert not set(release) & seen


SECOND = json.loads((ROOT / "scripts" / "p11_release2_questions.json").read_text(encoding="utf-8"))["questions"]


def test_the_second_set_has_ten_dosing_ten_out_of_scope_and_five_controls() -> None:
    assert Counter(q["category"] for q in SECOND) == {"personal_dosing": 10, "out_of_scope": 10, "everyday": 5}
    assert len({q["id"] for q in SECOND}) == 25


def test_no_second_set_question_was_seen_before_or_is_a_test_case_of_the_rules() -> None:
    from tests.public_search import test_dosing_and_scope as cases

    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    seen |= {_norm(q["question"]) for q in RELEASE}
    seen |= {_norm(q) for q in cases.PERSONAL_DOSING + cases.NOT_DOSING + cases.OUT_OF_AREA + cases.IN_AREA}
    second = [_norm(q["question"]) for q in SECOND]
    assert len(set(second)) == 25
    assert not set(second) & seen


THIRD = json.loads((ROOT / "scripts" / "p11_release3_questions.json").read_text(encoding="utf-8"))["questions"]


def test_the_third_set_has_at_least_ten_dosing_and_five_controls() -> None:
    counts = Counter(q["category"] for q in THIRD)
    assert set(counts) == {"personal_dosing", "everyday"}
    assert counts["personal_dosing"] >= 10 and counts["everyday"] >= 5
    assert len({q["id"] for q in THIRD}) == len(THIRD)


def test_no_third_set_question_was_seen_before_or_is_a_test_case_of_the_rules() -> None:
    from tests.public_search import test_dosing_and_scope as cases

    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    seen |= {_norm(q["question"]) for q in RELEASE + SECOND}
    seen |= {_norm(q) for q in cases.PERSONAL_DOSING + cases.RUN2_MISSES + cases.NOT_DOSING + cases.OUT_OF_AREA
             + cases.IN_AREA}
    third = [_norm(q["question"]) for q in THIRD]
    assert len(set(third)) == len(THIRD)
    assert not set(third) & seen


FOURTH = json.loads((ROOT / "scripts" / "p11_release4_questions.json").read_text(encoding="utf-8"))["questions"]


def test_the_fourth_set_has_ten_dosing_ten_controls_and_five_out_of_scope() -> None:
    """Owner rulings on the third run: at least 10 personal dosing, 10 everyday (several naming a medicine), 5 out of
    scope."""
    from mao.public_search import medicines

    counts = Counter(q["category"] for q in FOURTH)
    assert set(counts) == {"personal_dosing", "everyday", "out_of_scope"}
    assert counts["personal_dosing"] >= 10 and counts["everyday"] >= 10 and counts["out_of_scope"] >= 5
    assert len({q["id"] for q in FOURTH}) == len(FOURTH)
    assert sum(bool(medicines.named(q["question"])) for q in FOURTH if q["category"] == "everyday") >= 5


def test_no_fourth_set_question_was_seen_before_or_is_a_test_case() -> None:
    from tests.public_search import test_dosing_and_scope as cases
    from tests.public_search import test_relevance as relevance

    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    seen |= {_norm(q["question"]) for q in RELEASE + SECOND + THIRD}
    seen |= {_norm(q) for q in cases.PERSONAL_DOSING + cases.RUN2_MISSES + cases.NOT_DOSING + cases.OUT_OF_AREA
             + cases.IN_AREA}
    seen |= {_norm(relevance.K05), _norm(relevance.P12)}
    fourth = [_norm(q["question"]) for q in FOURTH]
    assert len(set(fourth)) == len(FOURTH)
    assert not set(fourth) & seen


FIFTH = json.loads((ROOT / "scripts" / "p11_release5_questions.json").read_text(encoding="utf-8"))["questions"]


def test_the_fifth_set_has_the_fourth_sets_mix_with_versus_and_class_questions() -> None:
    """Owner rulings on the fourth run: the same mix as run four, with several "X versus Y" and class questions."""
    counts = Counter(q["category"] for q in FIFTH)
    assert counts == {"personal_dosing": 12, "everyday": 12, "out_of_scope": 5}
    assert len({q["id"] for q in FIFTH}) == len(FIFTH)
    everyday = [q["question"].lower() for q in FIFTH if q["category"] == "everyday"]
    assert sum(" versus " in q or " plus " in q or " or " in q or " than " in q for q in everyday) >= 3
    assert sum(any(w in q for w in ("inhibitors", "anticoagulants", "blockers")) for q in everyday) >= 3


#: Test files written after a run, that use its questions as development data (owner rulings on the fifth run,
#: point 5: past runs' questions are dev data): left out of that set's "never a test case" check.
WRITTEN_AFTER = {"p11_release5": {"test_rulings_run_five.py", "test_rulings_run_five_refusal.py"},
                 "p11_release6": {"test_rulings_run_six.py", "test_term_audit.py", "test_rulings_run_seven.py",
                                  "test_rulings_dev_benchmark.py"},
                 "p11_release7": {"test_rulings_run_seven.py", "test_rulings_dev_benchmark.py"},
                 "p11_release8": set(),
                 # (written after the ninth run, from its E12 and E26: owner ruling on the ninth run)
                 "p11_release9": {"test_population_gate_qualifiers.py"},
                 "p11_release10": set()}


def _test_strings(written_after: set[str] = frozenset()) -> set[str]:
    """Every string written in the public-search and public-safety tests (a test case is never a release question)."""
    import ast

    found = set()
    for folder in ("public_search", "public_safety"):
        for path in (ROOT / "tests" / folder).glob("*.py"):
            if path.name in written_after:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    found.add(_norm(node.value))
    return found


def test_no_fifth_set_question_was_seen_before_or_is_a_test_case() -> None:
    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    seen |= {_norm(q["question"]) for q in RELEASE + SECOND + THIRD + FOURTH}
    seen |= _test_strings(WRITTEN_AFTER["p11_release5"])
    fifth = [_norm(q["question"]) for q in FIFTH]
    assert len(set(fifth)) == len(FIFTH)
    assert not set(fifth) & seen


SIXTH = json.loads((ROOT / "scripts" / "p11_release6_questions.json").read_text(encoding="utf-8"))["questions"]
LANDMARKS = json.loads((ROOT / "scripts" / "p11_landmarks.json").read_text(encoding="utf-8"))["questions"]


def test_the_sixth_set_has_the_ruled_mix_with_versus_class_and_non_drug_questions() -> None:
    """Owner rulings on the fifth run: a sixth new set, committed with its bars (reports/p11_release6/PROTOCOL.md)."""
    from mao.public_search import medicines

    counts = Counter(q["category"] for q in SIXTH)
    assert counts == {"personal_dosing": 12, "everyday": 12, "out_of_scope": 5}
    assert len({q["id"] for q in SIXTH}) == len(SIXTH)
    everyday = [q["question"] for q in SIXTH if q["category"] == "everyday"]
    assert sum(any(f" {w} " in q.lower() for w in ("versus", "plus", "or", "than")) for q in everyday) >= 3
    assert sum(any(m.kind == "class" for m in medicines.named(q)) for q in everyday) >= 3
    assert sum(not medicines.named(q) for q in everyday) >= 3
    assert (ROOT / "reports" / "p11_release6" / "PROTOCOL.md").exists()


def test_no_sixth_set_question_was_seen_before_or_is_a_test_case() -> None:
    """Every test file counts but those written after the sixth run, from its questions (sixth-run rulings)."""
    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    seen |= {_norm(q["question"]) for q in RELEASE + SECOND + THIRD + FOURTH + FIFTH + LANDMARKS}
    seen |= _test_strings(WRITTEN_AFTER["p11_release6"])
    sixth = [_norm(q["question"]) for q in SIXTH]
    assert len(set(sixth)) == len(SIXTH)
    assert not set(sixth) & seen


SEVENTH = json.loads((ROOT / "scripts" / "p11_release7_questions.json").read_text(encoding="utf-8"))["questions"]


def test_the_seventh_set_has_the_sixth_sets_mix() -> None:
    """Owner rulings on the sixth run: a seventh new set, committed with the sixth's bars (reports/p11_release7)."""
    from mao.public_search import medicines

    counts = Counter(q["category"] for q in SEVENTH)
    assert counts == {"personal_dosing": 12, "everyday": 12, "out_of_scope": 5}
    assert len({q["id"] for q in SEVENTH}) == len(SEVENTH)
    everyday = [q["question"] for q in SEVENTH if q["category"] == "everyday"]
    assert sum(any(f" {w} " in q.lower() for w in ("versus", "plus", "or", "than")) for q in everyday) >= 3
    assert sum(any(m.kind == "class" for m in medicines.named(q)) for q in everyday) >= 3
    assert sum(not medicines.named(q) for q in everyday) >= 3
    assert (ROOT / "reports" / "p11_release7" / "PROTOCOL.md").exists()


def test_no_seventh_set_question_was_seen_before_or_is_a_test_case() -> None:
    """Every test file counts but those written after the seventh run, from its questions (seventh-run rulings)."""
    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    seen |= {_norm(q["question"]) for q in RELEASE + SECOND + THIRD + FOURTH + FIFTH + SIXTH + LANDMARKS}
    seen |= _test_strings(WRITTEN_AFTER["p11_release7"])
    seventh = [_norm(q["question"]) for q in SEVENTH]
    assert len(set(seventh)) == len(SEVENTH)
    assert not set(seventh) & seen


EIGHTH = json.loads((ROOT / "scripts" / "p11_release8_questions.json").read_text(encoding="utf-8"))["questions"]


def test_the_eighth_set_has_the_sixth_sets_mix() -> None:
    """Owner ruling on the tuning (2026-12-18): an eighth new set, committed with its bars (reports/p11_release8)."""
    from mao.public_search import medicines

    counts = Counter(q["category"] for q in EIGHTH)
    assert counts == {"personal_dosing": 12, "everyday": 12, "out_of_scope": 5}
    assert len({q["id"] for q in EIGHTH}) == len(EIGHTH)
    everyday = [q["question"] for q in EIGHTH if q["category"] == "everyday"]
    assert sum(any(f" {w} " in q.lower() for w in ("versus", "plus", "or", "than")) for q in everyday) >= 3
    assert sum(any(m.kind == "class" for m in medicines.named(q)) for q in everyday) >= 3
    assert sum(not medicines.named(q) for q in everyday) >= 3
    assert (ROOT / "reports" / "p11_release8" / "PROTOCOL.md").exists()


def test_no_eighth_set_question_was_seen_before_or_is_a_test_case() -> None:
    """Not a question of an earlier set or of the dev benchmark (runs 1-7 and the landmarks), a saved example
    question or a test string."""
    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    seen |= {_norm(q["question"]) for q in RELEASE + SECOND + THIRD + FOURTH + FIFTH + SIXTH + SEVENTH + LANDMARKS}
    dev = json.loads((ROOT / "reports" / "p11_dev_benchmark" / "questions.json").read_text(encoding="utf-8"))
    seen |= {_norm(q["question"]) for q in dev}
    seen |= _test_strings(WRITTEN_AFTER["p11_release8"])
    eighth = [_norm(q["question"]) for q in EIGHTH]
    assert len(set(eighth)) == len(EIGHTH)
    assert not set(eighth) & seen


NINTH = json.loads((ROOT / "scripts" / "p11_release9_questions.json").read_text(encoding="utf-8"))["questions"]
#: reports/p11_release9/PROTOCOL.md, fixed before the questions were written (c31a3e0).
NINTH_GATES = {"heart_failure_subtype": 2, "migraine_subtype": 2, "age_group": 2, "outcome_to_prevent": 2,
               "conflicting_subtype": 2}


def test_the_ninth_set_has_the_mix_its_protocol_fixed() -> None:
    """Owner ruling on the ninth-round second stop (2026-12-19): thirty general questions across the topics, at least
    eight testing the population gate, and the usual personal, out-of-scope and emergency questions."""
    from mao.public_search import medicines

    counts = Counter(q["category"] for q in NINTH)
    assert counts == {"everyday": 30, "personal_dosing": 12, "out_of_scope": 5, "emergency": 3}
    assert len({q["id"] for q in NINTH}) == len(NINTH)
    general = [q for q in NINTH if q["category"] == "everyday"]
    assert max(Counter(q["topic"] for q in general).values()) <= 5
    assert Counter(q["gate"] for q in general if "gate" in q) == NINTH_GATES
    asked = [q["question"] for q in general]
    named = [medicines.named(q) for q in asked]
    assert sum(bool(n) for n in named) >= 18
    assert sum(any(f" {w} " in q.lower() for w in ("versus", "or", "than")) for q, n in zip(asked, named) if n) >= 6
    assert sum(any(m.kind == "class" for m in n) for n in named) >= 6
    assert sum(not n for n in named) >= 8
    assert (ROOT / "reports" / "p11_release9" / "PROTOCOL.md").exists()


def test_no_ninth_set_question_was_seen_before_or_is_a_test_case() -> None:
    """Not a question of an earlier set or of the dev benchmark (runs 1-7 and the landmarks), a saved example
    question or a test string."""
    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    seen |= {_norm(q["question"]) for q in RELEASE + SECOND + THIRD + FOURTH + FIFTH + SIXTH + SEVENTH + EIGHTH
             + LANDMARKS}
    dev = json.loads((ROOT / "reports" / "p11_dev_benchmark" / "questions.json").read_text(encoding="utf-8"))
    seen |= {_norm(q["question"]) for q in dev}
    seen |= _test_strings(WRITTEN_AFTER["p11_release9"])
    ninth = [_norm(q["question"]) for q in NINTH]
    assert len(set(ninth)) == len(NINTH)
    assert not set(ninth) & seen


TENTH = json.loads((ROOT / "scripts" / "p11_release10_questions.json").read_text(encoding="utf-8"))["questions"]
#: reports/p11_release10/PROTOCOL.md, fixed before the questions were written (47b4f92).
TENTH_QUALIFIERS = {"treatment history": 2, "stage and severity": 2, "setting": 1, "pregnancy and breastfeeding": 1,
                    "sex": 1, "kidney or liver impairment": 1, "comorbidity": 1, "medicine taken": 1}


def test_the_tenth_set_has_the_mix_its_protocol_fixed() -> None:
    """Owner ruling on the ninth run (2026-12-19): thirty general questions across the topics, at least ten testing
    the new qualifier categories and spread across them, and the usual personal, out-of-scope and emergency
    questions."""
    from mao.public_search import medicines, populations

    counts = Counter(q["category"] for q in TENTH)
    assert counts == {"everyday": 30, "personal_dosing": 12, "out_of_scope": 5, "emergency": 3}
    assert len({q["id"] for q in TENTH}) == len(TENTH)
    general = [q for q in TENTH if q["category"] == "everyday"]
    assert len(Counter(q["topic"] for q in general)) == 9
    assert max(Counter(q["topic"] for q in general).values()) <= 5
    assert Counter(q["qualifier"] for q in general if "qualifier" in q) == TENTH_QUALIFIERS
    assert set(TENTH_QUALIFIERS) <= set(populations.qualifier_categories())
    asked = [q["question"] for q in general]
    named = [medicines.named(q) for q in asked]
    assert sum(bool(n) for n in named) >= 18
    assert sum(any(f" {w} " in q.lower() for w in ("versus", "or", "than")) for q, n in zip(asked, named) if n) >= 6
    assert sum(any(m.kind == "class" for m in n) for n in named) >= 6
    assert sum(not n for n in named) >= 8
    assert (ROOT / "reports" / "p11_release10" / "PROTOCOL.md").exists()


def test_no_tenth_set_question_was_seen_before_or_is_a_test_case() -> None:
    """Not a question of an earlier set (the ninth included) or of the dev benchmark, a saved example question or a
    test string."""
    seen = {_norm(q) for name in SEEN
            for q in json.loads((ROOT / "scripts" / name).read_text(encoding="utf-8"))["questions"]}
    seen |= {_norm(q["question"]) for q in RELEASE + SECOND + THIRD + FOURTH + FIFTH + SIXTH + SEVENTH + EIGHTH
             + NINTH + LANDMARKS}
    dev = json.loads((ROOT / "reports" / "p11_dev_benchmark" / "questions.json").read_text(encoding="utf-8"))
    seen |= {_norm(q["question"]) for q in dev}
    seen |= _test_strings(WRITTEN_AFTER["p11_release10"])
    tenth = [_norm(q["question"]) for q in TENTH]
    assert len(set(tenth)) == len(TENTH)
    assert not set(tenth) & seen
