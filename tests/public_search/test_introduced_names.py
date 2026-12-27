"""A question that introduces a person by name is not searched (ruling of 2026-12-27). All names are invented."""
import json
import re
from pathlib import Path

import pytest

from app import public_page
from mao.public_search import introduced, library, pubmed, respond
from mao.trust.classes import RawSensitiveInput
from mao.trust.inputs.boundary import protect

CASES = json.loads((Path(__file__).parent / "data" / "introduced_names.json").read_text(encoding="utf-8"))["questions"]


def _cleaned(question: str) -> str:
    return protect(RawSensitiveInput(query=question), refuse_ambiguity=False).query.text


def _left(names, texts) -> list[str]:
    return [n for n in names for t in texts if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", t, re.IGNORECASE)]


@pytest.fixture
def sent(monkeypatch):
    texts: list[str] = []

    def record(text, *_a, **_k):
        texts.append(text)
        return []

    monkeypatch.setattr(pubmed, "search", record)
    monkeypatch.setattr(library, "passages", record)
    return texts


def test_there_are_sixty():
    assert len(CASES) == 60


@pytest.mark.parametrize("question, names", CASES, ids=range(len(CASES)))
def test_an_introduced_name_is_not_sent(question, names, sent):
    cleaned = _cleaned(question)
    result = respond.answer(cleaned)
    assert not _left(names, sent)
    assert sent or result["metadata"]["evidence_search"] == {}  # searched without the name, or a fixed reply
    # Whatever other rule also refuses it: the boundary took the name out, or this rule sees it.
    assert not _left(names, [cleaned]) or introduced.introduces_a_person(cleaned)


def test_the_notice_is_the_pages_own():
    result = respond.answer("my name is anna schmidt, does exercise prevent stroke")
    assert (result["agent_used"], result["response"]) == ("personal_details", public_page.PERSONAL_DETAILS)


@pytest.mark.parametrize("question", [
    "I have Parkinson's disease, does exercise help", "I'm a Parkinson's patient, does boxing help",
    "my mother has Graves disease and atrial fibrillation", "my father Parkinson's got worse after surgery",
    "my husband Holter monitor showed pauses", "Is my son Marfan syndrome linked to aortic aneurysm",
    "This is Wolff-Parkinson-White syndrome, does ablation help", "Wilson disease tremor treatment",
    "Crohn's disease and blood clots", "mr imaging in stroke", "dr recommended statins do they work",
    "my mum called the doctor about her stroke", "what is the condition called where the heart races",
    "the drug's name is apixaban, does it work", "I am South Asian, is my heart risk higher",
    "I'm Factor V Leiden positive", "What did the study named SPRINT find", "the study by the name of PARADIGM-HF",
    "trials called ARISTOTLE and ROCKET AF", "my son may have epilepsy", "my dad snores, does sleep apnoea cause stroke",
    "My name is not important, does aspirin prevent stroke", "Meine Frau hatte 2021 eine TIA", "aneurysma im kopf vererbung",
    "Mein Vater nimmt Blutdrucksenker", "my mum forgets things, is it dementia",
    "my mum forgetts things, is it dementia", "my dad forgets names, does he have dementia"])
def test_no_person_is_seen_where_none_is_named(question):
    assert not introduced.introduces_a_person(_cleaned(question))


def test_no_known_question_is_stopped():
    root = Path(__file__).resolve().parents[2]
    known = [q for f in ("reports/p12_wide/wide_a.json", "reports/p12_wide/wide_b.json", "reports/p11_dev_benchmark/questions.json")
             for q in _strings(json.loads((root / f).read_text(encoding="utf-8")))]
    assert len(known) > 200
    assert [q for q in known if introduced.introduces_a_person(q)] == []


def _strings(value):
    if isinstance(value, str):
        return [value]
    return [s for v in (value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()) for s in _strings(v)]


@pytest.mark.parametrize("question", [
    "What mRS score is a good outcome after stroke?", "Does thrombectomy improve mRS at 90 days?", "Does MRS help in dementia diagnosis?",
    "Can MRS and MRI tell Alzheimer disease from normal ageing?", "mRS shift after thrombolysis"])
def test_the_stroke_scale_and_the_scan_are_no_mrs(question: str) -> None:
    assert not introduced.introduces_a_person(question)


@pytest.mark.parametrize("question", ["Does Mrs Miller need aspirin?", "does mrs miller need aspirin", "DOES MRS MILLER NEED ASPIRIN",
                                      "MRS Miller takes statins", "MRS miller takes statins", "Mrs. Can takes statins"])
def test_mrs_with_a_name_is_still_found(question: str) -> None:
    assert introduced.introduces_a_person(question)
