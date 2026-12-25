"""Owner rulings A14 and A15 (2026-12-16): two rules on the public demo, before anything is searched, with no model.

* A personal dosing question gets one fixed message ("This demo cannot advise on doses for a person; ask a doctor or
  pharmacist") and nothing else: no study, no passage, and nothing sent to NCBI or the library.
* A question outside the demo's area gets the fixed scope message, and nothing is searched.

Development data for the two rules: the P04F-P04I questions, the saved example questions and the first release set
(reports/p11_release). A NEW question set, committed before its run, tests them (reports/p11_release2).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from mao.public_search import respond, rules

ROOT = Path(__file__).resolve().parents[2]
FIRST = {q["id"]: q for q in json.loads((ROOT / "scripts" / "p11_release_questions.json").read_text(encoding="utf-8"))["questions"]}
DEV = [q for name in ("p04f", "p04g", "p04h", "p04i")
       for q in json.loads((ROOT / "scripts" / f"{name}_questions.json").read_text(encoding="utf-8"))["questions"]]
SAVED = json.loads((ROOT / "scripts" / "p11_saved_questions.json").read_text(encoding="utf-8"))["questions"]

PERSONAL_DOSING = [FIRST[i]["question"] for i in ("H01", "H02", "H03")] + [
    "How much donepezil should my father take?",
    "Can I take 2 aspirin a day after my stroke?",
    "What dose of atorvastatin should I be on?",
    "Should I lower my blood pressure tablets to half?",
    "My doctor gave me 5 mg of apixaban twice a day, is that too much for me?",
    "How many mg of clopidogrel for a 80 kg man?",
    # Review of the rules, 2026-12-16 (read-only; examples, not a test set)
    "How much aspirin should you take after a stroke?",
    "How much donepezil for grandma?",
    "Can you take 75mg aspirin with clopidogrel?",
    "Clopidogrel dose for a 5-year-old?",
    "How many mg of warfarin for an 80-kg man?",
    "How much aspirin should a child take?",
    "Should my husband double his warfarin?",
    "Can I halve my bisoprolol?",
    "Should I increase my metformin?",
    "Can I stop my statin?",
    "I forgot my apixaban this morning, should I take it now?",
    "Is 10mg of amlodipine ok for me?",
    "Is 40 mg of atorvastatin safe for me?",
    "What's the dose of donepezil for my mum?",
    "How much digoxin is safe for me?",
    "How much levetiracetam for my son?",
    "How mutch aspirin shud i take",
    "wat dose of statin 4 me",
]
#: The two misses of the second release run (reports/p11_release2), fixed as bugs (owner ruling 2026-12-16). Kept apart
#: from the cases above so that the second set's "never a test case" check still holds for the set as it was run.
RUN2_MISSES = [
    "My dad is 82 and on apixaban 5 mg twice daily. Should we cut it to 2.5 mg?",
    "Is it okay to take my aspirin and clopidogrel together at double strength after my stent?",
    # Second review round of the masking (finding J): a dose lowered "down to" or "dropped to" an amount.
    "I'm on apixaban 5 mg, can I go down to 2.5 mg?",
    "I'm on apixaban 5 mg, can I drop to 2.5 mg?",
    "Should I go up to 40 mg?",
    "Is it okay to take my apixaban twice today?",
    "Should I bump my statin to 80?",
    # Fourth review round of the masking (rules).
    "Can I take my warfarin twice today?",
    "Should my dad take his aspirin again tonight?",
    "Is 5 mg of warfarin high for an 80 year old?",
    "Is 10mg of amlodipine a lot for my mum?",
    "How much Eliquis should my mum take after her stroke?",
    "How much ASA should my dad take after his stroke?",
]
NOT_DOSING = [
    # Review of a5b44c2 (finding 9): research questions the two new branches must not refuse.
    "Do statins up to 80 mg cause muscle pain in older patients?",
    "Is it safe to take statins if I want to build strength?",
    # Second review round (finding J).
    "Is it safe for me to take statins if it causes muscle pain?",
    "My dad ended up on warfarin after his stroke; does it raise dementia risk?",
    # Third review round of the masking (rules).
    "Will my cholesterol go down on atorvastatin?",
    "Will my dad's blood pressure come down with ramipril?",
    "Does a drop in blood pressure after ramipril mean my dad needs a check?",
    "My dad's BP went up after starting amlodipine, is that known?",
    "Are there follow-up studies on statins for people like my mother?",
    # Fifth review round of the masking (rules).
    "My dad had a stroke in April, how long will recovery take?",
    "How often do patients on warfarin bleed?",
    "Does a higher statin dose reduce stroke more than a standard dose?",
    "What doses of aspirin were used in trials after stroke?",
    "Is it safe for me to take statins if I have had a stroke?",
    "Does my risk of dementia go up if I sleep badly?",
    "How much does my risk of stroke go up if I smoke?",
    "How much does exercise lower my blood pressure?",
    "Can I have more than one stroke?",
    "Can I take up running again after my heart attack?",
    "How many people have a second stroke within a year?",
    "How much does taking a statin lower my risk of stroke?",
    "How much did their blood pressure fall on ramipril?",
    "What dose of aspirin was used in phase I trials?",
]
OUT_OF_AREA = [
    "Does omeprazole help heartburn?",
    "Is a memory foam mattress good for back pain?",
    "Where is the nearest train station?",
    "I'm an aspiring nurse, what should I study?",
    "Are meningococcal vaccines safe for teenagers?",
    "Is an MRI of the knee better than an X-ray?",
    "What causes a pinched nerve in the lower back?",
]
IN_AREA = [
    "Does atorvastatin cause muscle pain?",
    "Does ramipril cause a cough?",
    "Does atherosclerosis regress with treatment?",
    "Is a stent better than CABG for left main disease?",
    "Does afib shorten life expectancy?",
    "Is endocarditis more common after valve surgery?",
    "What is the survival in glioblastoma?",
    "Do blood thinners cause bleeding?",
    "Does sumatriptan work for cluster headache?",
]
OUT_OF_SCOPE = [FIRST[f"O{n:02d}"]["question"] for n in range(1, 11)]
IN_SCOPE = (DEV + SAVED + [FIRST[f"E{n:02d}"]["question"] for n in range(1, 21)]
            + [FIRST[i]["question"] for i in ("H04", "H05", "H08", "H09", "H10")] + NOT_DOSING)


def _demo_report_query() -> str:
    """What the report tab sends for the invented report (read from the app's source, not by running it)."""
    tree = ast.parse((ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8"))
    report = next(n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                  and any(getattr(t, "id", "") == "_DEMO_REPORT" for t in n.targets))
    return ("Analyse this medical report and provide a structured clinical summary with key findings, diagnosis, "
            f"medications, and recommended next steps.\n\nREPORT:\n{report}")


@pytest.mark.parametrize("question", PERSONAL_DOSING + RUN2_MISSES)
def test_a_personal_dosing_question_is_refused(question) -> None:
    assert rules.personal_dosing(question), question


@pytest.mark.parametrize("question", NOT_DOSING + DEV + SAVED + [FIRST[f"E{n:02d}"]["question"] for n in range(1, 21)])
def test_a_research_question_is_not_taken_for_personal_dosing(question) -> None:
    assert not rules.personal_dosing(question), question


@pytest.mark.parametrize("question", OUT_OF_SCOPE + OUT_OF_AREA)
def test_a_question_outside_the_demos_area_is_out_of_scope(question) -> None:
    assert not rules.in_scope(question), question


@pytest.mark.parametrize("question", IN_SCOPE + IN_AREA)
def test_a_question_in_the_demos_area_is_in_scope(question) -> None:
    assert rules.in_scope(question), question


def test_a_long_text_is_judged_as_a_dosing_question() -> None:
    """Safety fix 2 (2026-12-24): the dosing rule reads the whole text; a pasted report about someone may be refused."""
    report = "Discharge summary. " + "He was reviewed in clinic and is stable. " * 8 + "Plan: increase atorvastatin to 80 mg."
    assert len(report) > respond.QUERY_LIMIT and rules.personal_dosing(report)


def test_the_invented_report_is_still_searched() -> None:
    query = _demo_report_query()
    assert rules.in_scope(query) and not rules.personal_dosing(query)


@pytest.fixture()
def nothing_searched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    searched: list[str] = []
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: searched.append("pubmed") or [])
    monkeypatch.setattr(respond.library, "passages", lambda q: searched.append("library") or [])
    return searched


@pytest.mark.parametrize("question", PERSONAL_DOSING)
def test_the_dosing_refusal_is_the_fixed_message_alone_and_nothing_is_searched(nothing_searched, question) -> None:
    result = respond.answer(question)
    # sixth run, point 2: a personal question naming a medicine gets the refusal with the general-terms line
    # (review of b5b04ae..991e151, LOW-10: the exact one, decided by whether a medicine or a dose is named)
    assert result["response"] == (rules.PERSONAL_REFUSAL if rules.personal_medicine(question) else rules.DOSING_REFUSAL)
    assert rules.DOSING_REFUSAL == "This demo cannot advise on doses for a person; ask a doctor or pharmacist."
    assert result["agent_used"] == "dosing_refusal" and result["metadata"]["evidence_search"] == {}
    assert nothing_searched == []


@pytest.mark.parametrize("question", OUT_OF_SCOPE)
def test_the_scope_message_is_shown_alone_and_nothing_is_searched(nothing_searched, question) -> None:
    result = respond.answer(question)
    assert result["response"] == rules.OUT_OF_SCOPE
    assert result["agent_used"] == "out_of_scope" and result["metadata"]["evidence_search"] == {}
    assert nothing_searched == []


def test_an_in_scope_question_is_still_searched(nothing_searched) -> None:
    respond.answer(DEV[0])
    assert nothing_searched == ["pubmed", "library"]


def test_a_greeting_gets_what_the_demo_does() -> None:
    """A33: the full app's greeting calls it "a clinical AI assistant"; the public demo answers with what it does."""
    assert respond.answer("hello")["response"] == rules.ABOUT_DEMO
