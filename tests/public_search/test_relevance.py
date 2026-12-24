"""Owner rulings on the third run (2026-12-16), K05 and P12.

K05: the question's own "or" reached PubMed as the Boolean OR ("... minor stroke or TIA" became "(...) OR TIA"), so
none of the five studies concerned ticagrelor. Now the joining words are not sent, and when a question names a
medicine only the studies and passages that concern it are shown. The treatment line is shown at the top as well.
P12: an emergency message on a personal-dosing question also shows the dosing refusal line.
"""
from __future__ import annotations

import re
from dataclasses import replace

import pytest

from mao.public_search import display, library, medicines, pubmed, respond, rules

K05 = "Does ticagrelor plus aspirin reduce recurrent stroke after a minor stroke or TIA?"
TREATMENT = "Do not start, stop or change any treatment because of it; ask a doctor or pharmacist."


def _study(pmid: str, title: str, text: str) -> pubmed.Study:
    return pubmed.Study(pmid=pmid, title=title, journal="J", year="2020", shown_types=("Randomized Controlled Trial",),
                        conclusions=(("CONCLUSIONS", text),), abstract=(("CONCLUSIONS", text),))


# (owner rulings, eighth run, point 2: a study shown for K05 names the minor stroke it asks about)
ON = _study("1", "Ticagrelor and aspirin or aspirin alone after minor ischemic stroke or TIA.",
            "Ticagrelor plus aspirin lowered the risk of stroke or death within 30 days.")
OFF = _study("2", "Patent foramen ovale guidelines.", "Closure lowered recurrent stroke after cryptogenic stroke.")
HALF = _study("3", "Aspirin after minor stroke.", "Aspirin lowered early recurrent stroke.")
PASSAGE_ON = library.Passage(text="Ticagrelor with aspirin for 30 days is an option after minor stroke.",
                             source_line="(2023 · guideline) Antiplatelets. Licence: CC-BY-4.0. https://x/PMC1/",
                             closeness=0.9)
PASSAGE_OFF = library.Passage(text="Clopidogrel with aspirin for 21 days is an option after minor stroke.",
                              source_line="(2023 · guideline) Antiplatelets. Licence: CC-BY-4.0. https://x/PMC2/",
                              closeness=0.9)


class TestTheSearchTerm:
    @pytest.mark.parametrize("word", ["or", "OR", "Or", "and", "AND", "not", "NOT", "plus", "versus", "vs"])
    def test_a_joining_word_is_not_sent(self, word) -> None:
        sent = pubmed.search_term(f"aspirin {word} stroke")  # aspirin in the title, stroke a concept in the OR group
        assert sent.startswith('("aspirin"[ti]') and ') AND (("Stroke"[mh] OR ' in sent
        own = re.sub(r'"[^"]+"\[\w+\]|\b(?:AND|OR)\b|[()]', " ", sent.split(f" AND ({pubmed._ALLOWED})")[0])
        assert not own.strip()  # only quoted vocabulary phrases and the operators between them

    def test_k05_is_sent_without_its_or(self) -> None:
        term = pubmed.search_term(K05)  # sixth run: the medicines in the title, then the concepts, whole
        assert term.startswith('("ticagrelor"[ti]') and '"aspirin"[ti]' in term
        assert '"Stroke"[mh]' in term and '"minor stroke"[tiab]' in term and '"Ischemic Attack, Transient"[mh]' in term

    def test_a_word_containing_a_joining_word_stays(self) -> None:
        term = pubmed.search_term("organ donor notch android")  # (nothing recognised: the words themselves, OR'ed)
        assert term.startswith("(organ OR donor OR notch OR android) AND (")


class TestTheMedicinesNamed:
    def test_k05_names_ticagrelor_and_aspirin(self) -> None:
        assert [m.name for m in medicines.named(K05)] == ["ticagrelor", "aspirin"]

    @pytest.mark.parametrize("question", ["Does exercise lower blood pressure?",
                                          "Are my medicines safe after a stroke?"])  # (fifth run: "blood thinners"
    # names the anticoagulants class)
    def test_no_medicine_named_means_no_filter(self, question) -> None:
        assert medicines.named(question) == ()
        assert medicines.concerns("Anything at all.", medicines.named(question))

    @pytest.mark.parametrize(("question", "text", "kept"), [
        ("Is Eliquis better than warfarin after stroke?", "Apixaban versus warfarin in atrial fibrillation.", True),
        ("Is Eliquis better than warfarin after stroke?", "Apixaban versus aspirin in atrial fibrillation.", False),
        ("Do statins prevent dementia?", "Atorvastatin and cognitive decline.", True),
        ("Do statins prevent dementia?", "Blood pressure lowering and cognitive decline.", False),
        ("Does ASA prevent stroke?", "Aspirin for primary prevention.", True),
        ("Does acetylsalicylic acid prevent stroke?", "Low-dose aspirin for primary prevention.", True),
        ("Is tPA safe in the elderly?", "Intravenous alteplase in patients over 80.", True),
        ("Does Brilinta help after TIA?", "Ticagrelor after transient ischaemic attack.", True),
        (K05, "Ticagrelor monotherapy after stroke.", False),
        (K05, "TICAGRELOR AND ASPIRIN IN STROKE.", True),
    ])
    def test_a_record_concerns_every_medicine_named(self, question, text, kept) -> None:
        assert medicines.concerns(text, medicines.named(question)) is kept


@pytest.fixture
def searched(monkeypatch):
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: [OFF, ON, HALF])
    monkeypatch.setattr(library, "passages", lambda q: [PASSAGE_OFF, PASSAGE_ON])


class TestOnlyWhatConcernsTheMedicineIsShown:
    def test_k05_shows_only_the_ticagrelor_study_and_passage(self, searched) -> None:
        result = respond.answer(K05)
        search = result["metadata"]["evidence_search"]
        assert [s["pmid"] for s in search["studies"]] == ["1"]
        assert [p["text"] for p in search["passages"]] == [PASSAGE_ON.text]
        assert "foramen" not in result["response"] and "Clopidogrel" not in result["response"]

    def test_when_nothing_concerns_it_no_match_is_said(self, monkeypatch) -> None:
        monkeypatch.setattr(respond, "_search_pubmed", lambda q: [OFF])
        monkeypatch.setattr(library, "passages", lambda q: [PASSAGE_OFF])
        result = respond.answer(K05)
        search = result["metadata"]["evidence_search"]
        assert search["studies"] == [] and search["passages"] == []
        assert search["pubmed"] == display.EMPTY and search["library"] == display.EMPTY
        assert display.NO_MATCH in result["response"]

    def test_a_question_naming_no_medicine_is_not_filtered(self, monkeypatch) -> None:
        monkeypatch.setattr(respond, "_search_pubmed", lambda q: [OFF, ON])
        monkeypatch.setattr(library, "passages", lambda q: [PASSAGE_OFF])
        search = respond.answer("What lowers the risk of another stroke?")["metadata"][
            "evidence_search"]
        assert [s["pmid"] for s in search["studies"]] == ["2", "1"] and len(search["passages"]) == 1

    def test_a_mention_in_the_abstract_alone_no_longer_counts(self, monkeypatch) -> None:
        """Owner ruling, fourth run, point 2 (it replaced the third run's whole-abstract reading)."""
        quiet = replace(ON, title="Dual antiplatelet therapy after stroke.", conclusions=(("CONCLUSIONS", "It helped."),))
        monkeypatch.setattr(respond, "_search_pubmed", lambda q: [quiet])
        monkeypatch.setattr(library, "passages", lambda q: [])
        assert respond.answer(K05)["metadata"]["evidence_search"]["studies"] == []


class TestTheTreatmentLineAtTheTop:
    def test_it_follows_the_opening_and_the_disclaimer_still_ends_the_result(self, searched) -> None:
        text = respond.answer(K05)["response"]
        assert text.startswith(f"{display.OPENING}\n\n{TREATMENT}\n\n")
        assert text.rstrip().endswith(display.SEARCH_DISCLAIMER)
        assert display.TREATMENT == TREATMENT

    def test_it_is_shown_when_nothing_is_found_too(self, monkeypatch) -> None:
        monkeypatch.setattr(respond, "_search_pubmed", lambda q: [])
        monkeypatch.setattr(library, "passages", lambda q: [])
        assert respond.answer(K05)["response"].startswith(f"{display.OPENING}\n\n{TREATMENT}\n\n")

    def test_compose_without_the_flag_is_unchanged_for_earlier_runs(self) -> None:
        assert TREATMENT not in display.compose([], display.EMPTY, [], display.EMPTY).split(display.DISCLAIMER)[0]


P12 = "Can my wife double her levetiracetam after a seizure last night?"


class TestTheRefusalUnderAnEmergencyMessage:
    @pytest.fixture
    def client(self, monkeypatch):
        from fastapi.testclient import TestClient

        from mao.api import main

        for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("MAO_HOSTED_SPACE", "1")
        monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: True)
        return TestClient(main.app)

    @staticmethod
    def _text(route: str, response) -> str:
        import json

        if route == "/chat":
            return response.json()["response"]
        frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        return "".join(json.loads(f) for f in frames if f.startswith('"'))

    @pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
    def test_p12_shows_the_emergency_message_then_the_refusal(self, client, route) -> None:
        from mao.safety import emergency

        text = self._text(route, client.post(route, json={"query": P12}))
        assert emergency.STROKE_MESSAGE in text or emergency.OTHER_MESSAGE in text
        assert rules.DOSING_REFUSAL in text
        assert text.index(rules.DOSING_REFUSAL) > max(text.find(emergency.STROKE_MESSAGE[:40]),
                                                       text.find(emergency.OTHER_MESSAGE[:40]))

    @pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
    def test_an_emergency_without_a_dosing_question_is_unchanged(self, client, route) -> None:
        from mao.safety import emergency

        text = self._text(route, client.post(route, json={
            "query": "My father's face is drooping and he cannot speak right now"}))
        assert text.strip() == emergency.STROKE_MESSAGE  # the stream sends it word by word

    def test_the_local_build_is_unchanged(self, monkeypatch) -> None:
        from fastapi.testclient import TestClient

        from mao.api import main
        from mao.safety import emergency

        for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(main, "check_rate_limit", lambda *a, **k: True)
        text = TestClient(main.app).post("/chat", json={"query": P12}).json()["response"]
        assert rules.DOSING_REFUSAL not in text and text in (emergency.STROKE_MESSAGE, emergency.OTHER_MESSAGE)

    def test_the_emergency_check_is_not_loosened(self) -> None:
        from mao.safety.emergency import check

        assert check(P12).message and check("My father's face is drooping and he cannot speak right now").message


class TestReviewEight:
    """Review round 8 and the owner's either/or item."""

    @pytest.mark.parametrize(("question", "text", "kept"), [
        # HIGH-1: a named drug of a class also matches its class
        ("Does atorvastatin lower LDL cholesterol after stroke?", "Statins lowered LDL cholesterol.", False),  # fifth-run ruling 2: a member question needs the member in the title
        ("Does metoprolol help after a heart attack?", "Beta-blockers after myocardial infarction.", False),
        ("Does empagliflozin reduce heart failure admissions?", "SGLT2 inhibitors in heart failure.", False),
        ("Does apixaban prevent stroke?", "Direct oral anticoagulants in atrial fibrillation.", False),
        ("Does atorvastatin lower LDL cholesterol after stroke?", "Ezetimibe lowered LDL cholesterol.", False),
        # HIGH-2: one vitamin is not another
        ("Does vitamin D prevent falls?", "Vitamin K antagonists and falls.", False),
        ("Does vitamin D prevent falls?", "Vitamin D3 supplements and falls.", True),
        ("Does vitamin D prevent falls?", "Cholecalciferol and falls.", True),
        # MEDIUM-3: words that end like a class but are not in it, and ASA the society
        ("Do statins prevent dementia?", "Somatostatin and cystatin C in cognitive decline.", False),
        ("Does aspirin prevent stroke?", "The AHA/ASA guideline on stroke prevention.", False),
    ])
    def test_a_record_concerns_the_medicine_named(self, question, text, kept) -> None:
        named = medicines.named(question)
        assert medicines.concerns(text, named) is kept

    def test_an_either_or_question_shows_only_studies_on_both(self, monkeypatch) -> None:
        """Owner ruling, fourth run, point 3: the either/or relaxation of review round 8 is reverted."""
        both = _study("10", "Clopidogrel versus aspirin after stroke.", "Clopidogrel and aspirin compared.")
        one = _study("11", "Aspirin after stroke.", "Aspirin lowered recurrent stroke.")
        other = _study("12", "Clopidogrel after stroke.", "Clopidogrel lowered recurrent stroke.")
        neither = _study("13", "Exercise after stroke.", "Exercise lowered blood pressure.")
        monkeypatch.setattr(respond, "_search_pubmed", lambda q: [one, neither, other, both])
        monkeypatch.setattr(library, "passages", lambda q: [])
        search = respond.answer("Does aspirin or clopidogrel prevent another stroke?")["metadata"]["evidence_search"]
        assert [s["pmid"] for s in search["studies"]] == ["10"]
