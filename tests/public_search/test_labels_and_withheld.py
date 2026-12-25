"""P11 M-2: the withheld list and the source labels apply to what the public search shows, PubMed and library alike.

A withheld PubMed record (by PMID) or library passage (by PMCID or PMID) is never shown. If the list cannot be read,
PubMed is shown as unreachable rather than unfiltered. Each shown source carries "<year> · <kind>": for PubMed,
from the record's year and publication types; for the library, from mao/data/source_labels.json.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from mao.public_search import display, library, pubmed, respond
from mao.rag import source_labels, withheld
from mao.public_search import medicines, outcomes
from tests.public_search.test_respond import ASPIRIN, GUIDELINE, NEAR, _chunk, _embed

WITHHELD_PMID = "35446890"          # PMC9022811, Expression of Concern (mao/data/withheld_articles.json)
LIBRARY_REVIEW = ("PMC10096668", "2023 · review")


@pytest.fixture
def shown(monkeypatch):
    """PubMed returns the recorded aspirin studies plus one withheld record; the library one near passage."""
    flagged = replace(ASPIRIN[0], pmid=WITHHELD_PMID, title="A paper under an expression of concern")
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: [flagged, *ASPIRIN])
    monkeypatch.setattr(library, "_retrieve", lambda q: [_chunk(NEAR, 1)])
    monkeypatch.setattr(library, "_embed", _embed)
    monkeypatch.setattr(library, "CLOSENESS_FLOOR", 0.5)
    yield flagged
    withheld.clear_cache()


def _outcome_first(question, studies, key=lambda s: s):
    """The order shown (search 1.2): the studies that name more of what is asked come first, else as they came."""
    return sorted(studies, key=lambda s: -outcomes.named(outcomes.asked(question), key(s)))


def test_a_withheld_pubmed_record_is_never_shown(shown) -> None:
    out = respond.answer("Does aspirin prevent recurrent stroke?")
    pmids = [s["pmid"] for s in out["metadata"]["evidence_search"]["studies"]]
    concerned = [s.pmid for s in ASPIRIN  # (those whose title names aspirin: owner ruling, fourth run, point 2)
                 if medicines.concerns_study(s, medicines.named("Does aspirin prevent recurrent stroke?"))]
    concerned = _outcome_first("Does aspirin prevent recurrent stroke?", concerned, key=lambda pmid: next(s for s in ASPIRIN if s.pmid == pmid))
    assert WITHHELD_PMID not in pmids and concerned and pmids == concerned
    assert shown.title not in out["response"] and WITHHELD_PMID not in out["response"]


def test_an_unreadable_list_shows_pubmed_as_unreachable_not_unfiltered(shown, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(withheld, "LIST_PATH", tmp_path / "missing.json")
    withheld.clear_cache()
    out = respond.answer("Does aspirin prevent recurrent stroke?")
    assert out["metadata"]["evidence_search"]["pubmed"] == display.UNAVAILABLE
    assert out["metadata"]["evidence_search"]["studies"] == []
    assert display.PUBMED_DOWN in out["response"]


def test_a_withheld_library_passage_is_never_shown(monkeypatch) -> None:
    bad = _chunk(NEAR, 9022811)                              # source "PMC9022811"
    monkeypatch.setattr(library, "_retrieve", lambda q: [bad])
    monkeypatch.setattr(library, "_embed", _embed)
    monkeypatch.setattr(library, "CLOSENESS_FLOOR", 0.5)
    assert library.passages("aspirin stroke") == []


def test_each_pubmed_study_carries_its_year_and_kind(shown) -> None:
    question = "Does aspirin prevent recurrent stroke?"
    out = respond.answer(question)
    concerned = _outcome_first(question, [s for s in ASPIRIN if medicines.concerns_study(s, medicines.named(question))])
    assert len(out["metadata"]["evidence_search"]["studies"]) == len(concerned) > 0
    for record, study in zip(out["metadata"]["evidence_search"]["studies"], concerned):
        label = source_labels.source_label(study.pmid, year=study.year, publication_types=study.shown_types)
        assert record["label"] == label and "kind unknown" not in label
        assert display.study_line(study).startswith(f"{label}. ")
        assert display.study_line(study, linked=True) in out["response"]  # the address is on the title (A33)


def test_a_guideline_is_labelled_a_guideline() -> None:
    assert source_labels.pubmed_kind(["Practice Guideline"]) == "guideline"
    assert source_labels.pubmed_kind(["Guideline"]) == "guideline"
    kinds = {s.pmid: display.study_label(s).split(" · ")[1] for s in GUIDELINE}
    assert kinds == {"21282504": "guideline", "38857611": "trial", "36016905": "trial", "26451020": "review",
                     "35076659": "guideline"}


def test_a_library_passage_carries_its_year_and_kind(monkeypatch) -> None:
    pmcid, label = LIBRARY_REVIEW
    chunk = _chunk(NEAR, 1)
    chunk.metadata["source"] = pmcid
    monkeypatch.setattr(library, "_retrieve", lambda q: [chunk])
    monkeypatch.setattr(library, "_embed", _embed)
    monkeypatch.setattr(library, "CLOSENESS_FLOOR", 0.5)
    (passage,) = library.passages("aspirin stroke")
    assert passage.source_line.startswith(f"({label}) ")


@pytest.mark.parametrize("source", ["https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10096668/",
                                    "https://pmc.ncbi.nlm.nih.gov/articles/pmc10096668", "PMC10096668_chunk_2"])
def test_a_library_passage_is_labelled_whatever_form_its_source_takes(monkeypatch, source) -> None:
    pmcid, label = LIBRARY_REVIEW
    chunk = _chunk(NEAR, 1)
    chunk.metadata["source"] = source
    monkeypatch.setattr(library, "_retrieve", lambda q: [chunk])
    monkeypatch.setattr(library, "_embed", _embed)
    monkeypatch.setattr(library, "CLOSENESS_FLOOR", 0.5)
    (passage,) = library.passages("aspirin stroke")
    assert passage.source_line.startswith(f"({label}) ")


@pytest.mark.parametrize("types, kind", [
    (["Practice Guideline", "Systematic Review"], "guideline"),
    (["Randomized Controlled Trial", "Meta-Analysis"], "review"),
    (["Systematic Review", "Meta-Analysis"], "review"),
    (["Case Reports", "Review"], "case report"),
    (["Randomized Controlled Trial", "Multicenter Study"], "trial"),
    (["Journal Article"], "kind unknown"),
])
def test_mixed_publication_types_take_the_most_specific_kind(types, kind) -> None:
    assert source_labels.pubmed_kind(types) == kind
