"""Owner rulings on the sixth run (2026-12-17), points 1-3.

1. The PubMed term is the medicines and classes required in the title AND the concepts a curated, frozen vocabulary
   recognises (conditions, non-drug interventions, key populations), each sent as a whole phrase with its synonyms.
   Words not in the vocabulary are not sent; outcome words are never required. Only when nothing at all is recognised
   is free text sent (question and filler words removed). Phrases are never split.
   Root cause of the sixth run's misses: addendum (a) of the fifth-run rulings sent every other content word, so
   PubMed required everyday words (E03 "live longer"), and the free words were de-duplicated by their last place,
   which split "heart failure" (E08: "(strokes failure normal heart rhythm)").
2. A personal reference with a named medicine or a dose figure is refused, with a line suggesting the question be
   asked in general terms.
3. Years, dates, trial registration dates and URLs stay visible.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from mao.public_search import concepts, doses, pubmed, respond, rules
from mao.public_search.pubmed import Study

ROOT = Path(__file__).resolve().parents[2]
VOCABULARY = json.loads((ROOT / "mao" / "data" / "concept_vocabulary.json").read_text(encoding="utf-8"))

E03 = "Do beta-blockers help people with heart failure live longer?"
E08 = "Do anticoagulants reduce strokes in people with heart failure who have a normal heart rhythm?"


def _concepts(question: str) -> str:
    term = pubmed.search_term(question)
    return term[:term.index(f" AND ({pubmed._ALLOWED})")]


def _keys(question: str) -> list[str]:
    return [c.key for c in concepts.recognised(question)]


# --- point 1: the concept vocabulary -----------------------------------------------------------------------------------

def test_the_concept_vocabulary_is_frozen_and_records_its_source() -> None:
    assert "MeSH" in VOCABULARY["source"] and VOCABULARY["retrieved"]
    for key, concept in VOCABULARY["concepts"].items():
        assert concept["kind"] in {"condition", "intervention", "population"}, key
        assert concept["source"].startswith("MeSH ") or concept["source"].startswith("curated phrase"), key
        assert concept["mesh"] or concept["search"], key  # something PubMed knows is sent


def test_no_question_phrase_belongs_to_two_concepts() -> None:
    seen: dict[str, str] = {}
    for key, concept in VOCABULARY["concepts"].items():
        for name in concept["names"]:
            flat = concepts.normalise(name)
            assert seen.setdefault(flat, key) == key, (name, seen[flat], key)


@pytest.mark.parametrize(("question", "expected"), [
    (E08, ["stroke", "heart failure", "sinus rhythm"]),
    (E03, ["heart failure"]),
    ("Does a transient ischaemic attack raise the risk of dementia?", ["transient ischaemic attack", "dementia"]),
    ("Is AF linked to TIA?", ["atrial fibrillation", "transient ischaemic attack"]),
    ("Does intensive blood pressure lowering after intracerebral haemorrhage help?",
     ["intensive blood pressure lowering", "intracerebral haemorrhage"]),
    ("Does closing a patent foramen ovale prevent another stroke?", ["pfo closure", "stroke"]),
    ("Is high blood pressure in pregnancy linked with heart disease later in life?",
     ["hypertension in pregnancy", "heart disease"]),
    ("Does regular walking help memory in mild cognitive impairment?", ["exercise", "mild cognitive impairment"]),
    ("Do statins lower the chance of developing dementia in older adults?", ["dementia", "older people"]),
    ("Is Parkinson's disease linked to coffee drinking?", ["parkinson disease", "coffee"]),
    ("Does heart failure with reduced ejection fraction respond to exercise?",
     ["heart failure with reduced ejection fraction", "exercise"]),
])
def test_concepts_are_recognised_as_whole_phrases(question, expected) -> None:
    assert _keys(question) == expected


def test_e08_heart_failure_and_sinus_rhythm_are_sent_whole_and_nothing_everyday() -> None:
    term = _concepts(E08)
    assert '"anticoagulants"[ti]' in term and '"warfarin"[ti]' in term
    assert '"Heart Failure"[mh]' in term and '"heart failure"[tiab]' in term
    assert '"sinus rhythm"[tiab]' in term
    for word in ("normal", "reduce", "people", "who", "have"):
        assert not re.search(rf"(?<![\w\"]){word}(?![\w\"])", term), word
    assert "failure normal" not in term and "(strokes" not in term


def _required(term: str) -> str:
    """The AND'ed parts before the last (seventh run, point 1: the last part is the OR group of every other word)."""
    return term.rsplit(") AND ", 1)[0] if ") AND " in term else ""


def test_e03_outcome_words_are_not_required() -> None:
    # Seventh run, point 1 replaces sixth-run point 1 here: outcome words are sent OR'ed, never AND'ed.
    term = _concepts(E03)
    assert '"beta blockers"[ti]' in term and '"Heart Failure"[mh]' in term
    for word in ("live", "longer"):
        assert not re.search(rf"\b{word}\b", _required(term)), word
    for word in ("help", "people"):
        assert not re.search(rf"\b{word}\b", term), word
    assert term.count(") AND (") == 1  # the class AND one OR group


@pytest.mark.parametrize("question", [
    "Does aspirin improve survival after stroke?",
    "Do statins reduce deaths and mortality in heart failure?",
    "Does warfarin cause bleeding and falls in older people?",
    "Does rehabilitation speed recovery and reduce hospital admissions after a heart attack?",
])
def test_outcome_words_are_never_required(question) -> None:
    required = _required(_concepts(question)).lower()
    for word in ("survival", "deaths", "mortality", "bleeding", "falls", "recovery", "hospital", "admissions"):
        assert word not in required, word


def test_words_outside_the_vocabulary_are_sent_or_ed_not_dropped() -> None:
    # Seventh run, point 1 (review HIGH-1): no word is dropped; only the medicine is required.
    term = _concepts("Does apixaban work in people with zebra-stripe syndrome?")
    assert term.startswith('("apixaban"[ti]') and term.count(") AND (") == 1
    assert term.endswith("(zebra OR stripe OR syndrome)")


def test_nothing_recognised_sends_the_free_words_or_ed() -> None:
    term = _concepts("Does gardening heart rhythm gardening improve wellbeing?")
    # seventh run, point 1: each word once, OR'ed, in order (a phrase is no longer joined: nothing is AND'ed)
    assert term == "(gardening OR heart OR rhythm OR wellbeing)"


def test_a_concept_group_is_its_mesh_heading_or_its_whole_phrases() -> None:
    group = concepts.recognised("transient ischaemic attack")[0].group
    assert group.startswith('("Ischemic Attack, Transient"[mh] OR ')
    assert '"transient ischemic attack"[tiab]' in group and '"transient ischaemic attack"[tiab]' in group
    sinus = concepts.recognised("sinus rhythm")[0].group
    assert "[mh]" not in sinus and '"sinus rhythm"[tiab]' in sinus


def test_a_medicine_name_inside_a_concept_phrase_stays_a_medicine() -> None:
    term = _concepts("Is antihypertensive treatment better than exercise for high blood pressure?")
    assert '"antihypertensives"[ti]' in term or '"antihypertensive"[ti]' in term
    assert '"Exercise"[mh]' in term and '"Hypertension"[mh]' in term


def test_search_syntax_never_reaches_a_concept_group() -> None:
    for c in concepts.recognised('stroke[ti] "TIA" (dementia) OR AF*'):
        assert all(ch not in c.key for ch in '[]"()*')


# --- point 2: a personal reference with a medicine or a dose ------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "My wife takes apixaban; does it cause memory problems?",
    "Is warfarin dangerous for my dad?",
    "We give our son levetiracetam - is it linked to mood changes?",
    "I'm on atorvastatin and wonder if it causes muscle pain.",
    "She was started on bisoprolol after her heart attack. Does it help?",
    "My mum's 20 mg is making her dizzy, is that common?",
    "Does my ramipril cause a cough?",
    "His doctor prescribed a fooxaban; is that safe?",
])
def test_a_personal_reference_with_a_medicine_or_a_dose_is_refused_with_the_general_line(question) -> None:
    assert rules.personal_medicine(question)
    result = respond.answer(question)
    assert result["agent_used"] == "dosing_refusal"
    assert result["response"] == rules.PERSONAL_REFUSAL
    assert rules.DOSING_REFUSAL in rules.PERSONAL_REFUSAL and "general terms" in rules.PERSONAL_REFUSAL
    assert '"Do statins cause memory loss?"' in rules.PERSONAL_REFUSAL


@pytest.mark.parametrize("question", [
    "Do statins cause memory loss?",
    "Does apixaban cause less bleeding than warfarin in patients with atrial fibrillation?",
    "Should people with heart failure take beta-blockers?",
    "Do older patients on warfarin bleed more?",
    "My dad had a stroke; does exercise help recovery?",  # personal, but no medicine and no dose
    "I read that coffee raises blood pressure. Is that true?",
    "Is phase I data on lecanemab reliable?",  # a roman numeral, not a person
])
def test_general_questions_and_personal_ones_without_a_medicine_are_not_refused_by_it(question) -> None:
    assert not rules.personal_medicine(question)


def test_the_existing_dosing_rule_is_kept() -> None:
    assert rules.personal_dosing("How many milligrams of aspirin should I take each day?")


# --- point 3: years, dates, registration dates and URLs stay visible ----------------------------------------------------

def _shown(text: str) -> str:
    study = Study(pmid="1", title="Colchicine after myocardial infarction", journal="J", year="2023",
                  shown_types=("Randomized Controlled Trial",), conclusions=(("CONCLUSIONS", text),), abstract=())
    return doses.hide_study(study).conclusions[0][1]


@pytest.mark.parametrize(("text", "kept"), [
    ("Colchicine 0.5 mg daily was given. Trial registration ChiCTR2000040129. Registered 22nd Nov. 2020.",
     ["22nd Nov. 2020", "ChiCTR2000040129"]),
    ("Colchicine 0.5 mg daily. http://www.chictr.org.cn/showproj.aspx?proj=66123 .",
     ["http://www.chictr.org.cn/showproj.aspx?proj=66123"]),
    ("Atorvastatin 80 mg: this update adds trials to the conclusions of the previous 2015 version of the review.",
     ["2015"]),
    ("Apixaban 5 mg twice daily; registered on 2019-03-14 at ClinicalTrials.gov (NCT01234567).",
     ["2019-03-14", "NCT01234567"]),
    ("Aspirin 75 mg was given between 2010 and 2016 in 14 centres.", ["2010", "2016"]),
    ("Warfarin 5 mg; registered 14 March 2018; see https://www.isrctn.com/ISRCTN12345678.",
     ["14 March 2018", "https://www.isrctn.com/ISRCTN12345678"]),
    ("Rivaroxaban 20 mg; enrolment from January 2015 to December 2019.", ["January 2015", "December 2019"]),
    ("Heparin 5000 units; recruitment 03/2016 to 11/2019; www.anzctr.org.au.", ["03/2016", "11/2019",
                                                                               "www.anzctr.org.au"]),
])
def test_dates_years_and_urls_stay_visible_in_a_dose_field(text, kept) -> None:
    shown = _shown(text)
    assert doses.MARKER in shown  # the dose is still hidden
    for part in kept:
        assert part in shown, (part, shown)


@pytest.mark.parametrize("text", [
    "Heparin 2000 versus 5000 was compared.",
    "Aspirin 2000 or 1000 daily.",
    "The dose of metformin was raised to 2000.",
    "Atorvastatin 2019 tablets daily",
    "Aspirin 81 mg; see https://example.org/aspirin?dose=2015",
    "Apixaban (2010) twice daily",
])
def test_a_figure_that_looks_like_a_year_but_reads_as_a_dose_is_still_hidden(text) -> None:
    assert not re.search(r"(?<!\d)(?:19|20)\d\d(?!\d)", _shown(text)), _shown(text)


# --- the independent dose check, corrected for point 3 (written apart from the masking) ----------------------------------

M = doses.MARKER


@pytest.mark.parametrize("text", [
    f"Apixaban {M}. From May 2014 to December 2015, 66 patients with nonvalvular AF were enrolled.",
    f"Tenecteplase {M}. Between Dec 10, 2019, and Jan 25, 2022, 1600 patients were enrolled.",
    f"Tenecteplase {M}. As of data cutoff (Jan 21, 2022), {M} (36·9%) of 802 patients in the tenecteplase group",
    f"Colchicine {M} daily. Registered 22nd Nov. 2020. http://www.chictr.org.cn/showproj.aspx?proj=66123 .",
    f"Atorvastatin {M}: the conclusions of the previous 2015 version of the review; see www.anzctr.org.au.",
    f"Apixaban {M}; registered on 2019-03-14; recruitment 03/2016 to 11/2019, between 2010 and 2016.",
])
def test_the_independent_dose_check_accepts_kept_dates_years_and_links(text) -> None:
    from tests.public_search.no_dose import amounts

    assert amounts(text) == []


@pytest.mark.parametrize("text", [
    "Heparin 2000 versus 5000 was compared.",
    "The dose of metformin was raised to 2000.",
    "Atorvastatin 2019 tablets daily",
    f"Aspirin 2020, {M} daily",
    "Warfarin 2015 daily was given.",
])
def test_the_independent_dose_check_still_flags_a_year_like_dose(text) -> None:
    from tests.public_search.no_dose import amounts

    assert amounts(text) != []


# --- review of b5b04ae..991e151, MEDIUM-2, -3, -4 and LOW-9: a date or link must not keep a dose ------------------------

@pytest.mark.parametrize(("text", "dose"), [
    ("Aspirin 2000 and 2010 daily", "2000"),
    ("Doses ranging from 2000 to 2020 were used.", "2000"),
    ("Doses of 2010 and 2016 were tested.", "2010"),
    ("Aspirin 3 times 2000", "2000"),
    ("Patients took aspirin 75 May 2019 daily.", "75"),
    ("Aspirin 99 June 2020.", "99"),
    ("Warfarin 50 Mar 2019.", "50"),
    ("Patients took aspirin 100.In the trial, it helped.", "100"),
    ("Metformin 500.in the morning.", "500"),
    ("The dose of warfarin was 75.de", "75"),
    ("Warfarin 5.org", "5"),
    ("Aspirin 81.com daily", "81"),
    ("Atorvastatin 40.uk", "40"),
    ("The dose of clopidogrel was 150.cn", "150"),
    ("aspirin 100www.x.org", "100"),
])
def test_a_date_or_link_shape_does_not_keep_a_dose(text, dose) -> None:
    from tests.public_search.no_dose import amounts

    shown = _shown(text)
    assert not re.search(rf"(?<![\d.]){re.escape(dose)}(?![\d])", shown), shown
    raw = Study(pmid="1", title="T", journal="J", year="2023", shown_types=(), conclusions=(("C", text),), abstract=())
    assert amounts(raw.conclusions[0][1]) != [], text  # the independent check flags the dose left in the raw text


@pytest.mark.parametrize("text", [
    f"Apixaban {doses.MARKER}; registered 20.05.2019 and 10.5.2019.",
    f"Apixaban {doses.MARKER}; enrolled between 2010 and 2016 in 14 centres.",
])
def test_the_independent_check_accepts_the_dates_the_masking_keeps(text) -> None:
    from tests.public_search.no_dose import amounts

    assert amounts(text) == []


# --- review of b5b04ae..991e151, MEDIUM-5 and LOW-12: everyday words are not concepts ---------------------------------

@pytest.mark.parametrize("question", [
    "Which treatment fits best after a stroke?",
    "What does an operation on the carotid involve for stroke?",
    "Is older evidence on aspirin still valid for stroke?",
    "Does listening to music matter in stroke?",
    "What is a stress test for heart failure?",
    "Is a mace spray dangerous for heart patients?",
    "Is a heating pad safe after a stroke?",
    "How many ms does an ECG wave last in heart failure?",
    "Did he fib about his dementia?",
])
def test_an_everyday_word_is_not_read_as_a_concept(question) -> None:
    keys = _keys(question)
    for wrong in ("seizures", "surgery", "older people", "music therapy", "chronic stress", "cardiovascular disease",
                  "peripheral artery disease", "multiple sclerosis", "atrial fibrillation"):
        assert wrong not in keys, (wrong, keys)


@pytest.mark.parametrize(("question", "key"), [
    ("Does PAD raise the risk of stroke?", "peripheral artery disease"),
    ("Is MS linked to dementia?", "multiple sclerosis"),
    ("Does a-fib cause dementia?", "atrial fibrillation"),
    ("Does chronic stress cause heart disease?", "chronic stress"),
    ("Does music therapy help dementia?", "music therapy"),
])
def test_acronyms_in_capitals_and_whole_phrases_are_still_read(question, key) -> None:
    assert key in _keys(question)


# --- review of b5b04ae..991e151, MEDIUM-7: pronouns typed without an apostrophe, and close people named alone -----------

@pytest.mark.parametrize("question", [
    "Ive taken aspirin for years, does it cause bleeding?",
    "Id like to know if aspirin helps me",
    "Im on ramipril, does it cause a cough?",
    "dad takes aspirin, is that risky?",
    "grandma is on warfarin - does it interact with cranberry?",
    "The wife takes warfarin, risks?",
    "Mum was put on apixaban after her stroke, is it safe?",
])
def test_a_close_person_or_an_unapostrophed_pronoun_with_a_medicine_is_refused(question) -> None:
    assert rules.personal_medicine(question)


@pytest.mark.parametrize("question", [
    "Should a mother with atrial fibrillation take warfarin in pregnancy?",
    "Do statins help a father of three with high cholesterol?",
    "Is IM injection of heparin effective?",
    "Does aspirin reduce strokes in women over 70?",
])
def test_a_general_question_naming_a_kind_of_person_is_not_refused_by_it(question) -> None:
    assert not rules.personal_medicine(question)


def test_a_journal_citation_is_kept_whole_and_the_check_accepts_it() -> None:
    from tests.public_search.no_dose import amounts

    text = "Suvorexant 20 mg may help. ANN NEUROL 2023;93:1234-1240."
    shown = _shown(text)
    assert "2023;93:1234-1240" in shown and "20 mg" not in shown
    assert amounts(shown) == []


@pytest.mark.parametrize(("text", "flagged"), [
    ("Twenty percent of deaths are due to cardiovascular disease; omega-3 trials were pooled.", False),
    ("Aspirin lowered events by 15 per cent.", False),
    ("Lidocaine 2 percent cream was applied with aspirin.", True),
])
def test_the_independent_check_reads_a_percentage_in_words(text, flagged) -> None:
    from tests.public_search.no_dose import amounts

    assert bool(amounts(text)) is flagged


class TestThePersonalRefusalUnderAnEmergencyMessage:
    """Point 2 applies under an emergency message too, as the dosing refusal does (third-run ruling, P12): a personal
    reference with a named medicine gets the refusal line after the emergency message, on the public demo only."""

    QUESTION = "My husband is on warfarin and his face is drooping and he cannot speak right now"

    @pytest.fixture
    def client(self, monkeypatch):
        from fastapi.testclient import TestClient

        from mao.api import main

        for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("MAO_HOSTED_SPACE", "1")
        monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: True)
        return TestClient(main.app)

    def test_the_question_is_personal_and_an_emergency_but_not_dosing(self) -> None:
        from mao.safety.emergency import check

        assert check(self.QUESTION).message
        assert rules.personal_medicine(self.QUESTION) and not rules.personal_dosing(self.QUESTION)

    def test_the_emergency_message_comes_first_then_the_personal_refusal(self, client) -> None:
        from mao.safety import emergency

        text = client.post("/chat", json={"query": self.QUESTION}).json()["response"]
        assert text == f"{emergency.STROKE_MESSAGE}\n\n{rules.PERSONAL_REFUSAL}"

    def test_the_local_build_is_unchanged(self, monkeypatch) -> None:
        from fastapi.testclient import TestClient

        from mao.api import main
        from mao.safety import emergency

        for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: True)
        assert TestClient(main.app).post("/chat", json={"query": self.QUESTION}).json()["response"] == emergency.STROKE_MESSAGE


@pytest.mark.parametrize(("text", "flagged"), [
    # Seventh run, E12 (PMIDs 42265997, 42263157): a giving word before a month-first date does not touch its figures.
    ("A comprehensive literature search was conducted from October 29, 2024, to April 14, 2025, to identify clinical "
     "studies.", []),
    ("Patients were followed on June 30, 2022 and again at March 1, 2023.", []),
    # Unchanged: a day-first date after a giving word, a dose word before the date, and an amount beside a date.
    ("The dose was titrated to 14 May 2025.", ["14"]),
    ("The dose was titrated to May 14, 2025.", ["14", "2025"]),
    ("Warfarin was increased to 14 mg on May 2, 2020.", ["14", "14 mg"]),
])
def test_the_independent_check_reads_a_month_first_date_after_a_giving_word(text, flagged) -> None:
    from tests.public_search.no_dose import amounts

    assert amounts(text) == flagged


# --- owner rulings on the seventh run, point 5 (review LOW-8): bare "they" is not personal ----------------------------

@pytest.mark.parametrize("question", [
    "Do statins still work when they are taken at night?",
    "Can they give warfarin to people who have had a brain bleed?",
    "How much did their blood pressure fall on ramipril?",
    "Do patients on apixaban bleed less than those on warfarin, and does it matter to them?",
    "When older adults stop aspirin, do they have more strokes themselves?",
])
def test_a_they_word_alone_does_not_make_a_question_personal(question) -> None:
    assert not rules.personal_medicine(question)


@pytest.mark.parametrize("question", [
    "My parents take warfarin; can they eat spinach?",
    "Can I give them apixaban, my grandparents are both on it?",
    "Our twins take melatonin, is it safe for them?",
    "He takes donepezil, will they stop it in the care home?",
])
def test_a_they_word_with_another_personal_reference_is_still_refused(question) -> None:
    assert rules.personal_medicine(question)
