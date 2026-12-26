"""The deterministic entailment baseline. The harmful error is a false ENTAILED, so most cases here are refusals."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mao.entailment import (
    EntailerUnavailable,
    EntailmentResult,
    Verdict,
    available_methods,
    entails,
    ready,
    register,
    unregister,
)
from mao.entailment import base, lexical
from mao.observability.run_event import is_ident1

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_entailment_v1.jsonl"
ITEMS = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(autouse=True)
def registry(monkeypatch) -> None:
    """A failing registry test must not leak into the others."""
    monkeypatch.setattr(base, "_ENTAILERS", dict(base._ENTAILERS))


def _verdict(claim: str, span: str) -> Verdict:
    return entails(claim, span).verdict


# -- the interface ----------------------------------------------------------

def test_there_are_exactly_three_verdicts() -> None:
    assert {v.value for v in Verdict} == {"entailed", "not_entailed", "contradicted"}


def test_the_result_unpacks_as_verdict_score_method() -> None:
    verdict, score, method = entails("Metformin is first-line therapy.", "Metformin is first-line therapy.")
    assert (verdict, score) == (Verdict.ENTAILED, 1.0)
    assert isinstance(score, float) and is_ident1(method)
    assert method.startswith("component:verifier/lexical-entailment@0.1.0#")


def test_the_identity_follows_the_configuration() -> None:
    config = lexical.configuration()
    base = lexical.identity(config)
    assert base == lexical.METHOD == lexical.identity(lexical.configuration())
    for key in config:
        assert lexical.identity({**config, key: "changed"}) != base, key


def test_the_identity_follows_the_source_whatever_its_line_endings() -> None:
    raw = Path(lexical.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert lexical.configuration()["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert lexical.source_digest(raw) == lexical.source_digest(raw.replace(b"\n", b"\r\n"))
    assert lexical.source_digest(raw) != lexical.source_digest(raw + b"x = 1\n")


def test_lexical_is_registered_and_ready() -> None:
    assert "lexical" in available_methods()
    ready()
    ready("lexical")


@pytest.mark.parametrize("call", [lambda: entails("c", "e", method="nope"), lambda: ready("nope")])
def test_an_unknown_method_is_refused(call) -> None:
    with pytest.raises(KeyError):
        call()


def test_a_registered_method_cannot_be_replaced() -> None:
    class Impostor:
        name = "lexical"
        method = lexical.METHOD

        def ready(self) -> None: ...

        def check(self, claim: str, evidence_span: str) -> EntailmentResult:
            return EntailmentResult(Verdict.ENTAILED, 1.0, self.method)

    with pytest.raises(ValueError):
        register(Impostor())
    assert _verdict("a claim", "other text") is Verdict.NOT_ENTAILED


def test_the_built_in_method_cannot_be_removed() -> None:
    with pytest.raises(ValueError):
        unregister("lexical")
    assert "lexical" in available_methods()
    with pytest.raises(KeyError):
        unregister("nope")


def test_the_built_in_method_cannot_be_taken_even_when_the_registry_is_empty(monkeypatch) -> None:
    monkeypatch.setattr(base, "_ENTAILERS", {})

    class Impostor:
        name = "lexical"
        method = lexical.METHOD

    with pytest.raises(ValueError):
        register(Impostor())                                                            # type: ignore[arg-type]


def test_an_entailer_without_an_ident1_identity_is_refused() -> None:
    class Floating:
        name = "floating"
        method = "just a name"

        def ready(self) -> None: ...

        def check(self, claim: str, evidence_span: str) -> EntailmentResult:
            raise AssertionError

    with pytest.raises(ValueError):
        register(Floating())
    assert "floating" not in available_methods()


def test_unavailable_is_a_runtime_error() -> None:
    assert issubclass(EntailerUnavailable, RuntimeError)


def test_importing_the_package_loads_no_model_library() -> None:
    code = ("import sys, mao.entailment, mao.entailment.lexical\n"
            "bad = {'torch', 'transformers', 'sentence_transformers'} & set(sys.modules)\n"
            "sys.exit(repr(bad) if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


#: Why these two may use the library: the S5 plan (PROPOSED_P3_SLICE_S5_ANSWER v0.1.0) lets `verify.py` check each quotation with
#: `entails`, and `claims.py` drafts no sentence longer than that check reads. Reviewer ruling 2026-12-26. The set is exact.
SLICE_USERS = {"mao/capabilities/case_to_evidence/claims.py", "mao/capabilities/case_to_evidence/verify.py"}
#: What the public demo runs. Nothing here may reach the library, also not through the slice; wiring the slice (S6) needs its own ruling.
PUBLIC_ROOTS = ("mao/public_search/", "mao/api/", "app/", "app.py")


def _sources() -> dict[str, str]:
    files = [ROOT / "app.py", *(path for top in ("mao", "app") for path in (ROOT / top).rglob("*.py"))]
    return {path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8") for path in files}


def _imported(path: str, text: str) -> set[str]:
    """The dotted names a file imports anywhere in it, each with the packages above it."""
    names, package = set(), path.split("/")[:-1]
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            above = package[:len(package) - node.level + 1] if node.level else []
            module = ".".join([*above, *([node.module] if node.module else [])])
            names |= {module, *(f"{module}.{alias.name}" for alias in node.names)}
    return {".".join(parts[:n]) for parts in (name.split(".") for name in names) for n in range(1, len(parts) + 1)}


def test_only_the_two_files_of_the_slice_import_the_library_and_the_public_demo_does_not_reach_it() -> None:
    sources = _sources()
    users = {path for path, text in sources.items() if "mao.entailment" in text and not path.startswith("mao/entailment/")}
    assert users == SLICE_USERS & set(sources)                       # a release may leave the slice out

    file_of = {path.removesuffix(".py").removesuffix("/__init__").replace("/", "."): path for path in sources}
    reached = {path for path in sources if path.startswith(PUBLIC_ROOTS)}
    assert all(any(path.startswith(root) for path in reached) for root in PUBLIC_ROOTS)
    waiting = list(reached)
    while waiting:
        path = waiting.pop()
        new = {file_of[name] for name in _imported(path, sources[path]) if name in file_of} - reached
        reached |= new
        waiting += new
    assert "mao/rag/evidence_bundle.py" in reached                   # the walk does leave these places
    assert not {path for path in reached if path in SLICE_USERS or path.startswith("mao/entailment/")}


# -- empty input, score -----------------------------------------------------

@pytest.mark.parametrize("claim,span", [("anything", ""), ("anything", " \n\t"), ("", "anything"), ("  ", "x"),
                                        ("...", "..."), ("\u200b", "\u200b")])
def test_empty_text_is_not_entailed(claim: str, span: str) -> None:
    assert entails(claim, span)[:2] == (Verdict.NOT_ENTAILED, 0.0)


@pytest.mark.parametrize("item", ITEMS, ids=[i["id"] for i in ITEMS])
def test_the_score_is_bounded_and_never_outranks_the_verdict(item: dict) -> None:
    verdict, score, _ = entails(item["claim"], item["evidence_span"])
    assert 0.0 <= score <= 1.0
    assert (score > 0.5) is (verdict is Verdict.ENTAILED)
    assert score == 0.0 or verdict is not Verdict.CONTRADICTED


@pytest.mark.parametrize("claim,span", [
    ("x" * (lexical.MAX_CLAIM_CHARS + 1), "Drug X works."),
    ("Drug X works.", "x" * (lexical.MAX_SPAN_CHARS + 1)),
    ("", " " * (lexical.MAX_SPAN_CHARS + 1)),
])
def test_over_long_text_is_refused(claim: str, span: str) -> None:
    with pytest.raises(ValueError):
        entails(claim, span)
    with pytest.raises(EntailerUnavailable):           # so one handler covers every refusal to judge
        entails(claim, span)


def test_text_at_the_cap_is_judged() -> None:
    claim = "Drug X works."
    span = (claim + " ") * (lexical.MAX_SPAN_CHARS // (len(claim) + 1))
    assert len(span) <= lexical.MAX_SPAN_CHARS
    assert _verdict(claim, span) is Verdict.ENTAILED


# -- entailed ----------------------------------------------------------------

@pytest.mark.parametrize("claim,span", [
    ("Metformin is first-line therapy.", "Metformin is first-line therapy."),
    ("metformin is first\u2010line therapy", "The setting was primary care. Metformin is first-line therapy. It is cheap."),
    ("Drug X, not drug Y, reduces pain.", "Drug X, not drug Y, reduces pain."),
    ("NO dilates vessels.", "NO dilates vessels."),
    ("The trial ended in June 2020.", "The trial ended in June 2020. Drug X was safe."),
    ("Aspirin does not reduce dementia.", "Aspirin does not reduce dementia."),           # whole negated sentence
    ("Statins may reduce stroke.", "Background is unclear. Statins may reduce stroke."),  # whole hedged sentence
    ("Drug X reduces mortality.", "The trial showed that drug X reduces mortality."),
    ("Drug X lowers fever.", "Drug X reduces fever."),
    ("Give 400 \u00b5g daily.", "Give 400 \u03bcg daily."),
    ("Enrolled 1,200 adults.", "Enrolled 1200 adults."),
    ("Give 5 to 10 mg.", "Give 5\u201310 mg."),
    ("Treat at least 5 mmol/L.", "Treat \u22655 mmol/L."),
    ("Treat >= 5 mmol/l.", "Treat \u2265 5 mmol/L."),
    ("Drug X works. Drug Y fails.", "Drug X works. Drug Y fails."),
    ("Drug X was tested. It works.", "Drug X was tested. It works. Drug Y was not tested."),
    ("Warfarin needs INR checks.", "Warfarin needs INR checks. Apixaban does not."),
    ("Drug X was tested. This is not false.", "Drug X was tested. This is not false."),  # the whole span
])
def test_a_restatement_is_entailed_with_score_one(claim: str, span: str) -> None:
    assert entails(claim, span)[:2] == (Verdict.ENTAILED, 1.0)


# -- contradicted ------------------------------------------------------------

@pytest.mark.parametrize("claim,span", [
    ("HbA1c was 7.5%.", "HbA1c was 6.5%."),
    ("Give 5 mg daily.", "Give 8\u201310 mg daily."),
    ("Drug X reduces mortality.", "Drug X does not reduce mortality."),
    ("Drug X reduces mortality.", "Drug X doesn\u2019t reduce mortality."),
    ("Drug X does not reduce mortality.", "Drug X reduces mortality."),
    ("Drug X increases appetite.", "Drug X reduces appetite."),
    ("Outcomes improved with drug X.", "Outcomes worsened with drug X."),
    ("Drug X is safe in pregnancy.", "Drug X is unsafe in pregnancy."),
    ("The rate was higher in smokers.", "The rate was lower in smokers."),
    ("Drug X reduces mortality.", "It is not true that drug X reduces mortality."),
])
def test_a_denial_of_the_same_statement_is_contradicted(claim: str, span: str) -> None:
    assert entails(claim, span)[:2] == (Verdict.CONTRADICTED, 0.0)


@pytest.mark.parametrize("claim,span", [
    ("Drug X reduces mortality.", "Vitamin D does not cure baldness."),
    ("Drug X reduces mortality.", "Drug Y does not reduce mortality."),
    ("HbA1c was 7.5%.", "Weight loss was 6.5%."),
    ("Drug X increases appetite.", "Aspirin reduces pain."),
    ("Drug X reduces mortality.", "Drug X may not reduce mortality."),                      # hedged
    ("Drug X reduces mortality.", "Drug X reduces mortality, but does not reduce stroke."),
    ("Drug X does not increase pain.", "Drug X reduces pain."),
    ("Drug X reduces mortality.", "Drug X does not reduce mortality in children."),         # narrower than the claim
    ("Treat above 6 mmol/L.", "Treat above 5 mmol/L."),                                     # ranges overlap
    ("Creatinine was 1.2 mg/dL.", "Creatinine was 1.2 \u00b5mol/L."),
])
def test_no_contradiction_without_a_denial_of_the_same_statement(claim: str, span: str) -> None:
    assert _verdict(claim, span) is Verdict.NOT_ENTAILED


# -- never entailed ----------------------------------------------------------

M = "Drug X reduces mortality."

NEVER = [
    # negation and refutation around a verbatim fragment
    (M, "It is not true that drug X reduces mortality."),
    (M, "There is no evidence that drug X reduces mortality."),
    (M, "We found no evidence that:\n- Drug X reduces mortality."),
    (M, "We found no evidence that\n\nDrug X reduces mortality."),
    (M, "No trial supports the following: drug Z works; drug X reduces mortality."),
    (M, "Contrary to expectation, the claim that drug X reduces mortality was refuted."),
    (M, "\u201cDrug X reduces mortality\u201d is a common misconception."),
    (M, "Myth: Drug X reduces mortality."),
    (M, "Myth. Drug X reduces mortality."),
    (M, "Drug X reduces mortality. This is false."),
    (M, "Drug X reduces mortality. False."),
    (M, "Drug X reduces mortality. However, this was not confirmed."),
    (M, "Drug X reduces mortality, and this has been refuted."),
    (M, "The authors doubt drug X reduces mortality."),
    (M, "Drug X reduces mortality?"),
    ("Drug X reduces mortality?", "Drug X reduces mortality?"),
    (M, "Not established, cf. Drug X reduces mortality."),
    (M, "There is no benefit vs. Drug X reduces mortality."),
    (M, "Drug X n\u200bot reduces mortality."),
    # hedge, hypothesis, condition
    (M, "Drug X may reduce mortality."),
    (M, "Perhaps drug X reduces mortality."),
    (M, "If given early, drug X reduces mortality."),
    (M, "Drug X reduces mortality, possibly."),
    (M, "Drug X reduces mortality and may do so safely in selected patients."),
    (M, "Whether drug X reduces mortality is unknown."),
    # scope and population
    (M, "Drug X reduces mortality in mice."),
    (M, "Drug X reduces mortality (in mice)."),
    (M, "Drug X reduces mortality only when given early."),
    (M, "Drug X reduces mortality \u2014 except in women."),
    (M, "Drug X reduces mortality and morbidity in mice."),
    (M, "Drug X reduces mortality risk scores."),
    (M, "Placebo plus drug X reduces mortality."),
    (M, "Withdrawal of drug X reduces mortality."),
    (M, "Anti-drug X reduces mortality."),
    ("Drug X reduces falls in adults.", "Drug X reduces falls in adults aged \u2265 65 years."),
    ("Drug X reduces falls in adults.", "Drug X reduces falls in adults, aged 65."),
    ("Drug X is safe in patients with diabetes.", "Drug X is safe in patients without diabetes."),
    ("Drug X is safe in diabetic patients.", "Drug X is safe in non-diabetic patients."),
    # who does what to whom, and words scattered over the span
    ("Drug Y inhibits drug X.", "Drug X inhibits drug Y."),
    (M, "Drug X was studied. Aspirin reduces mortality."),
    (M, "Mortality reduces drug X."),
    ("Drug X and drug Y reduce mortality.", "Drug X reduces mortality."),
    (M, "Drug X reduced mortality."),
    ("Little benefit was seen.", "A little benefit was seen."),
    ("A few patients relapsed.", "Few patients relapsed."),
    # numbers and units
    ("Creatinine was 1.2 mg/dL.", "Creatinine was 1."),
    ("Creatinine was 1.2 mg/dL.", "Creatinine was 1.2."),
    ("Creatinine was 1.2.", "Creatinine was 1.2 mg/dL."),
    ("Creatinine 1.2 mg/dL", "Creatinine 1.2 \u00b5mol/L"),
    ("Creatinine was 1.", "Creatinine was 1.2 mg/dL."),
    ("Give 5 mU/L.", "Give 5 MU/L."),
    ("Give 5 mg.", "Give 5 Mg."),
    ("Platelets 109/L.", "Platelets 10\u2079/L."),
    ("Give 51 mg.", "Give 5\u00bd mg."),
    ("Change was 5%.", "Change was -5%."),
    ("Change was 5%.", "Change was \u22125%."),
    ("HbA1c was 7%.", "HbA1c was 7,5%."),
    ("HbA1c was 5%.", "HbA1c was 7,5%."),
    ("Dose was 10 mg.", "Dose was 5\u201310 mg."),
    ("Dose was 5 mg.", "Dose was 5\u201310 mg."),
    ("Dose was < 5 mg.", "Dose was > 5 mg."),
    ("Dose was 5 mg.", "Dose was about 5 mg."),
    ("Dose was 5 mg.", "Dose was at least 5 mg."),
    ("It fell from 8 to 5 mg.", "It fell from 5 to 8 mg."),
    ("Enrolled 1,200 adults.", "Enrolled 1,2000 adults."),
    ("p = 0.05", "p < 0.05"),
    ("Dose [5] mg.", "Dose [10] mg."),
    ("Give 10 mg/kg.", "Give 10 mg."),
    ("Give two doses.", "Give three doses."),
    ("Rate 5 /h.", "Rate 5 /min."),
    ("Mortality fell by 30%.", "Mortality fell."),
    # found by adversarial probing of the first implementation
    (M, "Drug X reduces mortality. The study was later retracted."),
    (M, "Drug X reduces mortality. Critics dispute this."),
    (M, "Is it so? Drug X reduces mortality. A: no."),
    (M, "Drug X reduces mortality and."),                      # cut off mid-sentence
    (M, "Patients improved on placebo i.v. Drug X reduces mortality."),
    (M, "Drug X reduces mortality and morbidity, critics contend."),
    ("Drug X and drug Y reduce pain.", "Drug X and drug Y reduce pain and fever respectively."),
    ("Drug X cures all.", "Drug X cures ALL."),
    ("Drug X was tested. It works.", "Drug X was tested. Drug Y was not tested. It works."),
    ("ID 1234567890123 is safe.", "ID 1234567890124 is safe."),
    # review round 1: a claim that stops before a conjunct
    (M, "Drug X reduces mortality and increases bleeding."),
    ("Drug X reduces mortality in patients with heart failure.",
     "Drug X reduces mortality in patients with heart failure and diabetes."),
    ("Mortality fell with aspirin.", "Mortality fell with aspirin and clopidogrel."),
    ("First-line therapy is metformin.", "First-line therapy is metformin and insulin."),
    ("Do not take aspirin.", "Do not take aspirin and warfarin together."),
    ("The test is positive in HIV.", "The test is positive in HIV and tuberculosis coinfection."),
    (M, "Drug X reduces mortality and stroke risk scores."),
    ("Drug X reduces pain.", "Drug X reduces pain and placebo does too."),
    # review round 1: sentences of the claim that are not consecutive in the span
    ("Drug X was tested. Mortality fell.", "Drug X was tested. Drug Y was given. Mortality fell."),
    ("Drug X was tested. The drug reduced mortality.",
     "Drug X was tested. Drug Y was tested. The drug reduced mortality."),
    ("Drug X was tested. Mortality fell.", "Mortality fell. Drug X was tested."),
    # review round 1: what is not a sentence end
    ("Creatinine was 1.", "Creatinine was 1. 2 mg/dL."),
    ("Give 10 mg.", "Give 10 mg. 3 times daily."),
    *[(M, f"It is not proven by {abbreviation} Drug X reduces mortality.") for abbreviation in (
        "Smith, Ph.D.", "Smith, M.D.", "Smith, MD.", "Pfizer Inc.", "Acme Ltd.", "Acme Corp.", "Acme Co.", "Smith et al.",
        "Fig.", "No.", "Dr.", "e.g.", "i.e.", "vs.", "the U.S.", "the trial of Dec.", "Smith Jr.")],
    # review round 1: case, commas and number precision are significant
    ("NO dilates vessels.", "No dilates vessels."),
    ("No dilates vessels.", "NO dilates vessels."),
    ("Raised CA was seen.", "Raised Ca was seen."),
    ("Raised Ca was seen.", "Raised ca was seen."),
    ("Raised CA was seen.", "RAISED Ca WAS SEEN."),
    ("HbS was found.", "HBs was found."),
    ("Patients should not receive aspirin.", "Patients should not, receive aspirin."),
    ("Patients should not, receive aspirin.", "Patients should not receive aspirin."),
    (M, "Drug X reduces mortality,"),                          # a span cut off at a comma
    ("The count was 9007199254740992.", "The count was 9007199254740993."),
    ("Pressure dropped less than 90.", "Pressure dropped below 90."),
    ("The dose rose more than 5 mg.", "The dose rose above 5 mg."),
    ("The score fell at most 5 points.", "The score fell up to 5 points."),
    # claims of several sentences are only as good as the worst
    ("Drug X works. Drug Y works.", "Drug X works."),
    ("Drug X works. Drug Y works.", "Drug X works. Drug Y does not work."),
]


@pytest.mark.parametrize("claim,span", NEVER, ids=[str(i) for i in range(len(NEVER))])
def test_never_entailed(claim: str, span: str) -> None:
    assert _verdict(claim, span) is not Verdict.ENTAILED


def test_it_is_deterministic() -> None:
    assert len({entails(M, "Drug X may reduce mortality.") for _ in range(5)}) == 1
