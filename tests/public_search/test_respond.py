"""P04J: what the public demo shows is fixed text from code, the studies' own sections, library passages and links.

Nothing from the question and nothing from a model is put into it. Offline: recorded NCBI responses, a scripted
retrieval and a scripted embedding.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mao.public_search import display, doses, library, medicines, pubmed, respond
from mao.rag import evidence_bundle as eb
from tests.public_search.records import raw

ASPIRIN = pubmed.parse_records(raw("aspirin_efetch.xml"))
GUIDELINE = pubmed.parse_records(raw("guideline_efetch.xml"))
NEAR = "Aspirin lowered the risk of recurrent stroke in adults after a minor ischaemic stroke."
FAR = "The museum opened a new wing for impressionist paintings last spring."
MARKER = "QUESTION-MARKER-7731"
#: The owner's wording for the public search path (2026-12-13), written out here so a change to it is seen.
SEARCH_DISCLAIMER = ("This is a research demo, not medical advice. It shows what published studies concluded, found by "
                     "an automatic search that can miss studies or show ones that do not fit your situation. Do not "
                     "start, stop or change any treatment because of it; ask a doctor or pharmacist.")


def _chunk(text: str, n: int) -> SimpleNamespace:
    return SimpleNamespace(text=text, score=1.0, scorer="passthrough",
                           metadata={"source": f"PMC{n}", "chunk_id": f"c{n}", "title": f"Paper {n}", "year": "2019"})


def _embed(texts):
    """Question first: NEAR-like passages point the same way as the question, anything else away from it."""
    return [[1.0, 0.0] if i == 0 or "stroke" in t.lower() else [0.0, 1.0] for i, t in enumerate(texts)]


@pytest.fixture
def offline(monkeypatch):
    """PubMed answers with the recorded aspirin search; the library holds one near and one far paper."""
    calls: list[str] = []
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: calls.append("pubmed") or list(ASPIRIN))
    monkeypatch.setattr(library, "_retrieve", lambda q: calls.append("library") or [_chunk(NEAR, 1), _chunk(FAR, 2)])
    monkeypatch.setattr(library, "_embed", _embed)
    monkeypatch.setattr(library, "CLOSENESS_FLOOR", 0.5)
    return calls


class TestTheFixedText:
    def test_the_opening_line_comes_first(self, offline) -> None:
        text = respond.answer("Does aspirin prevent recurrent stroke?")["response"]
        assert text.startswith(display.OPENING + "\n\n")
        assert display.OPENING == ("What published studies concluded, in their authors' own words. This is not medical "
                                   "advice and not an answer written for you. Read the source before relying on "
                                   "anything.")

    def test_the_search_disclaimer_ends_every_result(self, offline) -> None:
        from mao.safety.public_notice import RESEARCH_DISCLAIMER

        text = respond.answer("aspirin stroke")["response"]
        assert text.rstrip().endswith(SEARCH_DISCLAIMER) and RESEARCH_DISCLAIMER not in text
        assert "written by AI" not in text

    def test_the_search_disclaimer_is_the_owners_wording(self) -> None:
        assert display.SEARCH_DISCLAIMER == SEARCH_DISCLAIMER

    def test_where_a_model_writes_the_research_disclaimer_stays(self) -> None:
        from mao.safety.public_notice import RESEARCH_DISCLAIMER
        from mao.safety.verification import CLINICAL_DISCLAIMER, DISCLAIMER_MARKER

        assert RESEARCH_DISCLAIMER in CLINICAL_DISCLAIMER and DISCLAIMER_MARKER == RESEARCH_DISCLAIMER
        assert "written by AI" in RESEARCH_DISCLAIMER

    def test_both_sections_empty_is_the_no_match_line(self, offline, monkeypatch) -> None:
        monkeypatch.setattr(respond, "_search_pubmed", lambda q: [])
        monkeypatch.setattr(library, "_retrieve", lambda q: [_chunk(FAR, 2)])
        text = respond.answer("aspirin stroke")["response"]
        assert display.NO_MATCH in text and display.PUBMED_HEADING not in text and display.LIBRARY_HEADING not in text

    @pytest.mark.parametrize("failure", [pubmed.PubMedUnavailable("timeout"), pubmed.PubMedUnavailable("503")])
    def test_an_ncbi_failure_is_the_fixed_line_and_the_library_still_shows(self, offline, monkeypatch, failure) -> None:
        def down(q):
            raise failure

        monkeypatch.setattr(respond, "_search_pubmed", down)
        out = respond.answer("aspirin stroke")
        assert display.PUBMED_DOWN in out["response"] and NEAR in out["response"]
        assert display.NO_MATCH not in out["response"]
        assert out["metadata"]["evidence_search"]["pubmed"] == "unavailable"

    def test_a_library_failure_is_a_fixed_line_and_pubmed_still_shows(self, offline, monkeypatch) -> None:
        from mao.rag.retrieval.serving import PackageUnavailable

        def down(q):
            raise PackageUnavailable("cloud and replica down")

        monkeypatch.setattr(library, "_retrieve", down)
        text = respond.answer("aspirin stroke")["response"]
        assert display.LIBRARY_DOWN in text and display.quote(doses.hide(ASPIRIN[0].conclusions[0][1])) in text

    def test_a_question_too_long_for_pubmed_is_not_sent(self, offline) -> None:
        out = respond.answer("stroke " * 60)
        assert "pubmed" not in offline and display.PUBMED_TOO_LONG in out["response"]

    def test_an_egress_refusal_is_never_shown_as_pubmed_unavailable(self, offline, monkeypatch) -> None:
        from mao.trust.egress.gateway import EgressRefused

        def refused(q):
            raise EgressRefused("identifier")

        monkeypatch.setattr(respond, "_search_pubmed", refused)
        with pytest.raises(EgressRefused):
            respond.answer("aspirin stroke")


class TestOnlyVerbatimSectionsAndLinks:
    def test_every_conclusion_is_shown_verbatim_under_its_heading(self, offline) -> None:
        text = respond.answer("aspirin stroke")["response"]
        concerned = [s for s in ASPIRIN if medicines.concerns_study(s, medicines.named("aspirin stroke"))]
        assert display.PUBMED_HEADING in text and text.count(display.CONCLUSIONS_HEADING) == len(concerned) > 0
        for study in concerned:
            assert study.link in text and study.year in text
            for _, section in study.conclusions:
                assert display.quote(doses.hide(section)) in text  # verbatim except dose markers

    def test_every_line_is_fixed_text_a_record_field_a_section_or_a_source_line(self, offline) -> None:
        out = respond.answer(f"aspirin stroke {MARKER}")
        allowed = {"", "---", display.OPENING, f"**{display.PUBMED_HEADING}**", f"**{display.LIBRARY_HEADING}**",
                   display.CONCLUSIONS_HEADING, f"**IMPORTANT:** {SEARCH_DISCLAIMER}", doses.NOTE, display.TREATMENT,
                   display.FEW_STUDIES}
        # Verbatim except dose markers (owner ruling A14, layer 2); only the records that concern aspirin are shown.
        shown = {s["pmid"] for s in out["metadata"]["evidence_search"]["studies"]}
        for n, study in enumerate((doses.hide_study(s) for s in ASPIRIN if s.pmid in shown), 1):
            allowed |= {display.study_title(n, study, linked=True), display.study_line(study, linked=True)}
            allowed |= {f"*{display.escape(label)}*" for label, _ in study.conclusions if label}
            allowed |= {display.quote(section) for _, section in study.conclusions}
        for passage in out["metadata"]["evidence_search"]["passages"]:
            allowed |= {passage["source_line"], display.quote(passage["text"])}
        assert [line for line in out["response"].split("\n") if line not in allowed] == []
        assert MARKER not in out["response"]

    def test_a_study_without_a_labelled_conclusion_keeps_its_abstract_collapsed(self, offline, monkeypatch) -> None:
        monkeypatch.setattr(respond, "_search_pubmed", lambda q: list(GUIDELINE))
        out = respond.answer("stroke guideline")
        shown = {s["pmid"]: s for s in out["metadata"]["evidence_search"]["studies"]}
        recommendation = next(s for s in GUIDELINE if s.pmid == "35076659")
        assert shown["35076659"]["abstract"] == [{"label": a, "text": b} for a, b in recommendation.abstract]
        assert shown["35076659"]["conclusions"] == []
        assert display.NO_CONCLUSION in out["response"]
        for _, section in recommendation.abstract:
            assert section not in out["response"] and display.quote(section) not in out["response"]
        assert display.NO_ABSTRACT in out["response"]  # 21282504 has none

    def test_a_section_with_a_line_break_stays_one_quote(self) -> None:
        assert display.quote("first line\nsecond line") == "> first line\n> second line"


class TestTheLibrarySection:
    def test_only_passages_at_or_above_the_floor_at_most_three(self, offline, monkeypatch) -> None:
        monkeypatch.setattr(library, "_retrieve", lambda q: [_chunk(f"{NEAR} Stroke trial {i}.", i) for i in range(6)]
                            + [_chunk(FAR, 9)])
        out = respond.answer("aspirin stroke")
        passages = out["metadata"]["evidence_search"]["passages"]
        assert len(passages) == 3 and all(p["closeness"] >= 0.5 for p in passages)
        assert FAR not in out["response"]

    def test_a_passage_is_shown_verbatim_under_its_source_line(self, offline) -> None:
        out = respond.answer("aspirin stroke")
        (passage,) = out["metadata"]["evidence_search"]["passages"]
        assert passage["text"] == NEAR
        assert f"{passage['source_line']}\n\n> {NEAR}" in out["response"]
        # P11 M-2: the year and kind label; PMC1 is not in the library's labels, so its kind is unknown and left out
        # (A33). The title's
        # figure was hidden under ruling A14, layer 2, while the passage named a medicine; owner rulings, fifth run,
        # point 6: the title is a field of its own and states no dose, so its figure is shown.
        assert passage["source_line"].startswith("(2019) Paper 1. Licence: ")

    def test_the_floor_is_set_and_recorded(self) -> None:
        assert 0.0 < library.CLOSENESS_FLOOR < 1.0

    def test_closeness_is_the_cosine_of_the_embeddings(self) -> None:
        assert library.closeness([1.0, 0.0], [1.0, 0.0]) == 1.0
        assert library.closeness([1.0, 0.0], [0.0, 1.0]) == 0.0
        assert library.closeness([0.0, 0.0], [1.0, 0.0]) == 0.0

    def test_the_passages_are_the_bundle_selection_of_the_retrieved_papers(self, offline, monkeypatch) -> None:
        seen = []
        monkeypatch.setattr(eb, "build_bundle", lambda q, chunks, **k: seen.append(len(chunks)) or [])
        assert library.passages("aspirin stroke") == [] and seen == [2]


class TestChitchat:
    @pytest.mark.parametrize("greeting", ["hi", "Hello!", "thanks"])
    def test_a_greeting_gets_what_the_demo_does_and_searches_nothing(self, offline, greeting) -> None:
        """A33: the public demo answers a greeting with what it does (rules.ABOUT_DEMO), fixed text, no search."""
        from mao.public_search import rules

        out = respond.answer(greeting)
        assert out["response"] == rules.ABOUT_DEMO and offline == []


class TestNoModelIsCalled:
    def test_a_whole_answer_calls_no_model(self, offline, monkeypatch) -> None:
        from mao.providers import gateway

        class Refuses:
            name = "test"

            def complete(self, **kwargs):
                raise AssertionError("a model was called on the public search path")

        gateway.set_provider(Refuses())
        try:
            out = respond.answer("Does aspirin prevent recurrent stroke?")
        finally:
            gateway.reset_provider()
        assert out["agent_used"] == "evidence_search" and offline == ["pubmed", "library"]
