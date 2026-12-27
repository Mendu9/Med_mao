"""Search 1.3 (senior reviewer, 2026-12-26): when fewer than three studies are shown, up to three more from deeper in
PubMed's list stand under a heading of their own that promises nothing. Every rule on a study holds for them."""
import json
import time
import urllib.parse

import pytest

from mao.public_search import display, pubmed, related, rerank, respond
from mao.public_search.pubmed import Candidates, Study

ASKED = "Does walking help after a stroke?"


def _study(pmid: str, title: str = "Walking after stroke", conclusion: str = "It helped.") -> Study:
    said = (("CONCLUSIONS", conclusion),)
    return Study(pmid, f"{title} {pmid}", "J", "2024", ("Randomized Controlled Trial",), said, said)


@pytest.fixture
def route(monkeypatch):
    """The route with these first and deeper studies; the scorer gives `scores[pmid]`, else 0."""
    class Route:
        first = [_study("1")]
        deeper = [_study(str(n)) for n in range(10, 16)]
        scores = {"1": 15.0, **{str(n): 13.0 + n / 10 for n in range(10, 16)}}
        complete = False
        asked: list = []

    r = Route()
    r.asked = []

    def score(question, texts):
        r.asked.append(len(texts))
        return [r.scores.get(text.split(" It ")[0].split()[-1], 0.0) for text in texts]

    monkeypatch.setattr(rerank, "_score", score)
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: Candidates(r.first, complete=r.complete))
    monkeypatch.setattr(pubmed, "search_required", lambda q, read, **k: Candidates([]))
    monkeypatch.setattr(pubmed, "search_deeper", lambda q, read, **k: Candidates([s for s in r.deeper if s.pmid not in read]))
    monkeypatch.setattr(respond.library, "passages", lambda q: [])
    return r


def _related(out):
    return [s["pmid"] for s in out["metadata"]["evidence_search"]["related"]]


def test_a_thin_result_gets_at_most_three_related_studies_best_first(route):
    out = respond.answer(ASKED)
    assert [s["pmid"] for s in out["metadata"]["evidence_search"]["studies"]] == ["1"]
    assert _related(out) == ["15", "14", "13"]
    main, _, under = out["response"].partition(display.RELATED_HEADING)
    assert "stroke 15" not in main and "stroke 15" in under and "It helped" not in under


def test_three_studies_or_a_complete_search_get_none(route):
    route.first = [_study(n) for n in ("1", "2", "3")]
    route.scores.update({"2": 15.0, "3": 15.0})
    assert _related(respond.answer(ASKED)) == [] and display.RELATED_HEADING not in respond.answer(ASKED)["response"]
    route.first, route.complete = [_study("1")], True
    assert _related(respond.answer(ASKED)) == []


def test_below_the_floor_none_is_related(route):
    route.scores = {"1": 15.0, "10": rerank.HIGH_FLOOR - 0.1}
    assert _related(respond.answer(ASKED)) == []


def test_every_rule_on_a_study_holds_for_a_related_one(route, monkeypatch):
    route.deeper = [_study("10", "Walking after stroke"), _study("11", "Aspirin after migraine"), _study("12", "Aspirin after stroke"),
                    _study("13", "Aspirin after stroke", "It helped. Give 100 mg aspirin.")]
    monkeypatch.setattr(respond.withheld, "reason_for", lambda pmid: "retracted" if pmid == "12" else None)
    monkeypatch.setattr(rerank, "_score", lambda question, texts: [15.0] * len(texts))  # (a title's number is hidden as a dose)
    out = respond.answer("Does aspirin help after a stroke?")
    assert _related(out) == ["13"] and "100 mg" not in json.dumps(out)


def test_a_study_of_nothing_in_the_area_is_not_related(route):
    route.deeper = [_study("10", "Coronary stent or bypass"), _study("11", "Preventing dog bites", "It taught.")]
    route.first, route.scores = [], {"10": 15.0, "11": 15.0}
    assert _related(respond.answer("Is a stent better than a bypass?")) == ["10"]


def test_only_a_few_texts_are_scored_the_closest_in_words_first(route):
    route.deeper = [_study(str(n), "Stroke") for n in range(20, 60)] + [_study("15")]
    assert _related(respond.answer(ASKED)) == ["15"] and route.asked[-1] == related.READ


def test_a_failed_or_busy_or_late_search_leaves_the_answer_as_it_is(route, monkeypatch):
    def down(*a, **k):
        raise pubmed.PubMedUnavailable("down")
    monkeypatch.setattr(pubmed, "search_deeper", down)
    out = respond.answer(ASKED)
    assert _related(out) == [] and len(out["metadata"]["evidence_search"]["studies"]) == 1
    monkeypatch.setattr(respond, "RELATED_BEFORE_SECONDS", -1.0)
    monkeypatch.setattr(pubmed, "search_deeper", lambda *a, **k: pytest.fail("too late to ask"))
    assert _related(respond.answer(ASKED)) == []


def test_the_deeper_search_sends_the_same_term_and_leaves_out_what_was_read():
    urls = []

    def get(url):
        urls.append(urllib.parse.unquote_plus(url))
        return json.dumps({"esearchresult": {"idlist": ["1", "2"]}}).encode() if "esearch" in url else b"<PubmedArticleSet/>"

    pubmed.search_deeper(ASKED, {"1"}, get=get)
    assert f"retmax={pubmed.DEEPER}" in urls[0] and pubmed.search_term(ASKED) in urls[0]
    assert "id=2&" in urls[1]


def test_a_german_question_is_not_searched(monkeypatch):
    """Owner, 2026-12-26: the search stays English only; a German question gets the reply of search 1.2."""
    monkeypatch.setattr(respond, "_search_pubmed", lambda q: pytest.fail("searched"))
    assert respond.answer("Hilft Gehen nach einem Schlaganfall?")["agent_used"] == "ask_in_english"


def test_another_visitors_question_is_not_waited_for(route):
    """Security review of search 1.3: related studies are an extra; while another question is scored, none are looked at."""
    start = time.monotonic()
    with rerank._turn:
        with pytest.raises(rerank.RerankBusy):
            rerank.ranked(ASKED, route.deeper)
    assert route.asked == [] and time.monotonic() - start < 2
