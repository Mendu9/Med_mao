"""The second search (senior reviewer's rulings on the C2 diagnosis, 2026-12-24).

The broad term ORs a question's concepts, so common words can fill PubMed's first forty places with studies the gates
then drop. When fewer than three studies would be shown, a second search requires every medicine and concept. A study
the first search shows at the high floor stays; every rule applies to the new candidates as to the old ones; at most
`rerank.CANDIDATES` texts are scored for both; a failed second search never spoils the first.
"""
from __future__ import annotations

import json
import threading
import time
from urllib.parse import parse_qs, urlsplit

import pytest

from mao.public_search import concepts, populations, pubmed, rerank, respond
from mao.public_search.pubmed import Study
from mao.rag import withheld
from mao.trust.egress.gateway import EgressRefused

TAI_CHI = "Does tai chi reduce falls in survivors of a stroke?"
ANOTHER = "Does lowering blood pressure reduce the risk of another stroke?"
HIGH, LOW = rerank.HIGH_FLOOR, rerank.LOW_FLOOR


def _own(term: str) -> str:
    return term.split(f" AND ({pubmed._ALLOWED})")[0]


# --- the terms --------------------------------------------------------------------------------------------------------

class TestTheRequiredTerms:
    def test_every_concept_is_required_first_with_another_word_then_without(self) -> None:
        with_words, without = pubmed.required_terms(TAI_CHI)
        assert _own(without).count(") AND (") == 1 and '"Tai Ji"[mh]' in without and '"Stroke"[mh]' in without
        assert _own(with_words) == f"{_own(without)} AND (falls OR survivors)"

    def test_both_carry_the_fixed_limits(self) -> None:
        for term in pubmed.required_terms(TAI_CHI):
            assert f"NOT ({pubmed._BANNED})" in term and term.endswith("NOT (animals[mh] NOT humans[mh])")

    def test_every_medicine_is_required_in_the_title(self) -> None:
        for term in pubmed.required_terms("Are DOACs or warfarin better against dementia in atrial fibrillation?"):
            assert '"warfarin"[ti]' in term and '"apixaban"[ti]' in term and '"Dementia"[mh]' in term

    def test_one_concept_is_required_with_another_word_only(self) -> None:
        (term,) = pubmed.required_terms("Does regular cycling prevent a heart attack?")
        assert _own(term).endswith(" AND (regular OR cycling)")

    @pytest.mark.parametrize("question", [
        "Does aspirin help?",                  # a medicine alone
        "Does aspirin prevent stroke?",        # what the broad term requires already
        "Is stroke common",                    # one concept and one word that says little: see below
        "organ donor notch android",           # no concept
    ])
    def test_none_when_it_would_ask_nothing_new(self, question) -> None:
        terms = pubmed.required_terms(question)
        assert pubmed.search_term(question) not in terms
        if question != "Is stroke common":
            assert terms == []


class TestARepeatEvent:
    @pytest.mark.parametrize("question, event", [
        (ANOTHER, "stroke"),
        ("Does aspirin prevent a second stroke?", "stroke"),
        ("Do statins prevent recurrent strokes?", "stroke"),
        ("Do beta-blockers prevent another heart attack?", "heart attack"),
    ])
    def test_it_is_a_concept_of_the_second_term(self, question, event) -> None:
        for term in pubmed.required_terms(question):
            assert f'"recurrent {event}"[tiab]' in term and f'"previous {event}"[tiab]' in term
            assert '"Secondary Prevention"[mh]' in term
            assert '"another ' not in term and '"second ' not in term

    @pytest.mark.parametrize("question", ["Is a second dose of vaccine safe in dementia?", TAI_CHI,
                                          "Does another scan help after a stroke?",
                                          "Do statins prevent another. Stroke is common", "Is there another, stroke or not?"])
    def test_a_repeat_word_away_from_a_condition_is_not_one(self, question) -> None:
        assert concepts.repeat_event(question) is None

    def test_the_first_searches_and_the_gate_do_not_read_it(self) -> None:
        assert "Secondary Prevention" not in pubmed.search_term(ANOTHER)
        assert "Secondary Prevention" not in pubmed.discussed_term(ANOTHER)
        assert not any("repeat" in str(g) or "recurr" in str(g) for g in populations.asked(ANOTHER))


# --- the requests -----------------------------------------------------------------------------------------------------

class Ncbi:
    def __init__(self, *lists: list[str]) -> None:
        self.lists, self.urls = list(lists), []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if "efetch" in url:
            return b"<PubmedArticleSet/>"
        return json.dumps({"esearchresult": {"idlist": self.lists.pop(0)}}).encode()


@pytest.fixture
def authorised(monkeypatch) -> list[str]:
    sent: list[str] = []
    monkeypatch.setattr(pubmed, "authorise_scholarly", sent.append)
    return sent


class TestTheRequests:
    def test_both_terms_are_searched_and_the_new_records_fetched_once(self, authorised) -> None:
        ncbi = Ncbi(["1", "2", "3"], ["3", "4"])
        pubmed.search_required(TAI_CHI, {"2"}, get=ncbi)
        assert len(ncbi.urls) == 3
        assert parse_qs(urlsplit(ncbi.urls[2]).query)["id"] == ["1,3,4"]
        assert authorised[0] == TAI_CHI and all(url in authorised for url in ncbi.urls)

    def test_nothing_is_fetched_when_nothing_is_new(self, authorised) -> None:
        ncbi = Ncbi(["1"], ["1"])
        assert pubmed.search_required(TAI_CHI, {"1"}, get=ncbi) == [] and len(ncbi.urls) == 2

    def test_nothing_is_sent_without_a_term(self, authorised) -> None:
        ncbi = Ncbi()
        assert pubmed.search_required("Does aspirin help?", set(), get=ncbi) == [] and ncbi.urls == []

    def test_nothing_more_is_sent_when_its_time_is_over(self, authorised) -> None:
        ncbi = Ncbi(["1"], ["2"])
        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.search_required(TAI_CHI, set(), get=ncbi, until=time.monotonic() - 1)
        assert ncbi.urls == []

    def test_the_first_search_says_whether_it_returned_every_match(self, authorised) -> None:
        full = [str(i) for i in range(pubmed.MAX_CANDIDATES)]
        assert pubmed.search(TAI_CHI, get=Ncbi(full, [])).complete is False
        assert pubmed.search(TAI_CHI, get=Ncbi(full[:-1])).complete is True
        assert pubmed.search(TAI_CHI, get=Ncbi([])).complete is True


# --- which are shown --------------------------------------------------------------------------------------------------

def _study(pmid: str, title: str = "", comments: int = 0) -> Study:
    title = title or f"T{pmid}"
    return Study(pmid, title, "J", "2020", ("Randomized Controlled Trial",), (("CONCLUSIONS", "It helped."),),
                 (("METHODS", "Methods."), ("CONCLUSIONS", "It helped.")), comments=comments)


@pytest.fixture
def scorer(monkeypatch):
    """`scorer.of[pmid]` is the score of a study's shown text, `scorer.again[pmid]` of its abstract; else -10."""
    class S:
        of: dict[str, float]
        again: dict[str, float]
        batches: list[int]
        fail_on: int = 0

        def __call__(self, question, texts):
            self.batches.append(len(texts))
            if self.fail_on == len(self.batches):
                raise rerank.RerankUnavailable("the scorer failed")
            return [(self.again if "Methods." in t else self.of).get(t.split()[0][1:], -10.0) for t in texts]

    s = S()
    s.of, s.again, s.batches = {}, {}, []
    monkeypatch.setattr(rerank, "_score", s)
    return s


def _ids(studies) -> list[str]:
    return [s.pmid for s in studies]


def _more(*pmids: str, calls: list | None = None):
    def more(read):
        if calls is not None:
            calls.append(set(read))
        return [_study(p) for p in pmids]
    return more


class TestWhenItRuns:
    @pytest.mark.parametrize("shown, runs", [(0, True), (1, True), (2, True), (3, False), (5, False)])
    def test_only_when_fewer_than_three_would_be_shown(self, scorer, shown, runs) -> None:
        first, calls = [_study(str(i)) for i in range(1, 7)], []
        scorer.of = {str(i): HIGH + i for i in range(1, shown + 1)}
        rerank.chosen("q", first, _more("9", calls=calls))
        assert calls == ([{str(i) for i in range(1, 7)}] if runs else [])

    def test_it_runs_when_the_gates_left_nothing(self, scorer) -> None:
        scorer.of = {"9": LOW}
        assert _ids(rerank.chosen("q", [], _more("9"))) == ["9"]

    def test_not_when_the_text_limit_is_spent(self, scorer) -> None:
        first, calls = [_study(str(i), comments=9) for i in range(100, 160)], []
        rerank.chosen("q", first, _more("9", calls=calls))
        assert sum(scorer.batches) == rerank.CANDIDATES and calls == []


class TestWhatItAdds:
    def test_a_study_at_the_high_floor_stays_and_only_others_at_it_are_added(self, scorer) -> None:
        scorer.of = {"1": HIGH, "7": HIGH - 0.1, "8": HIGH + 3}
        assert _ids(rerank.chosen("q", [_study("1")], _more("7", "8"))) == ["8", "1"]

    def test_it_is_never_pushed_out_by_five_better_ones(self, scorer) -> None:
        scorer.of = {"1": HIGH, **{str(i): HIGH + i for i in range(2, 9)}}
        assert _ids(rerank.chosen("q", [_study("1")], _more(*"2345678"))) == ["8", "7", "6", "5", "1"]

    def test_below_the_high_floor_the_normal_rule_reads_all_together(self, scorer) -> None:
        scorer.of = {"1": 5.0, "7": 4.0}
        assert _ids(rerank.chosen("q", [_study("1")], _more("7"))) == ["1"]
        scorer.of = {"1": 5.0, "7": HIGH + 1, "8": HIGH, "9": HIGH + 2}
        assert _ids(rerank.chosen("q", [_study("1")], _more("7", "8", "9"))) == ["9", "7", "8"]

    @pytest.mark.parametrize("new, shown", [
        ({"7": 8.0, "8": 7.0}, ["7", "1"]),            # "8" is better than "1" too, but was not shown before
        ({"7": HIGH + 1, "8": HIGH}, ["7", "8", "1"]),
    ])
    def test_a_result_still_thin_keeps_the_study_the_first_search_would_show(self, scorer, new, shown) -> None:
        """Senior reviewer's ruling on C2 (2026-12-24): a second search never makes a thin result thinner."""
        scorer.of = {"1": 5.0, "2": 4.0, **new}
        assert _ids(rerank.chosen("q", [_study("1"), _study("2")], _more("7", "8"))) == shown

    def test_a_first_study_under_the_low_floor_is_not_kept(self, scorer) -> None:
        scorer.of = {"1": LOW - 0.1, "7": 8.0}
        assert _ids(rerank.chosen("q", [_study("1")], _more("7"))) == ["7"]

    def test_nothing_under_the_low_floor_is_shown(self, scorer) -> None:
        scorer.of = {"1": 0.0, "7": LOW - 0.1}
        assert rerank.chosen("q", [_study("1")], _more("7")) == []

    def test_both_searches_together_score_at_most_the_limit(self, scorer) -> None:
        rerank.chosen("q", [_study(str(i)) for i in range(100, 130)], _more(*map(str, range(200, 260))))
        assert scorer.batches == [30, rerank.CANDIDATES - 30]

    def test_a_study_read_already_is_not_read_again(self, scorer) -> None:
        rerank.chosen("q", [_study("1")], _more("1", "2"))
        assert scorer.batches == [1, 1]

    def test_a_discussed_new_study_gets_its_second_reading(self, scorer) -> None:
        scorer.of, scorer.again = {"7": 9.0}, {"7": HIGH + 1}
        scorer.of["1"] = HIGH
        assert _ids(rerank.chosen("q", [_study("1")], lambda read: [_study("7", comments=9)])) == ["7", "1"]


class TestAFailedSecondSearch:
    def test_a_scorer_that_fails_on_it_leaves_the_first_result(self, scorer) -> None:
        scorer.of, scorer.fail_on = {"1": 5.0}, 2
        assert _ids(rerank.chosen("q", [_study("1")], _more("7"))) == ["1"]

    def test_a_score_that_is_not_finite_leaves_the_first_result(self, scorer) -> None:
        scorer.of = {"1": 5.0, "7": float("nan"), "8": HIGH}
        assert _ids(rerank.chosen("q", [_study("1")], _more("7", "8"))) == ["1"]

    def test_the_turn_is_given_back_when_it_raises(self, scorer) -> None:
        def refused(read):
            raise EgressRefused("identifier")

        with pytest.raises(EgressRefused):
            rerank.chosen("q", [], refused)
        scorer.of = {"1": 5.0}
        assert _ids(rerank.chosen("q", [_study("1")])) == ["1"]


class TestTheTurn:
    """C2 correction (2026-12-24): the turn is given back while PubMed is asked, and taken again to score."""

    def test_another_question_is_ranked_during_the_second_search(self, scorer) -> None:
        scorer.of = {"1": HIGH, "2": HIGH, "7": HIGH + 1}
        others = []

        def more(read):
            other = threading.Thread(target=lambda: others.append(_ids(rerank.chosen("q", [_study("2")]))))
            other.start()
            other.join(2)
            return [_study("7")]

        assert _ids(rerank.chosen("q", [_study("1")], more)) == ["7", "1"] and others == [["2"]]

    def test_a_full_queue_on_return_shows_the_first_result(self, scorer) -> None:
        scorer.of = {"1": 5.0, "7": HIGH}
        taken = []

        def more(read):
            while rerank._slots.acquire(blocking=False):
                taken.append(1)
            return [_study("7")]

        try:
            assert _ids(rerank.chosen("q", [_study("1")], more)) == ["1"] and taken
        finally:
            for _ in taken:
                rerank._slots.release()

    def test_a_turn_not_free_in_time_shows_the_first_result(self, scorer, monkeypatch) -> None:
        monkeypatch.setattr(rerank, "MAX_WAIT_SECONDS", 0.05)
        scorer.of = {"1": 5.0, "7": HIGH}

        held = []

        def more(read):
            held.append(rerank._turn.acquire(timeout=1))
            return [_study("7")]

        try:
            assert _ids(rerank.chosen("q", [_study("1")], more)) == ["1"] and held == [True]
        finally:
            if held == [True]:
                rerank._turn.release()
        assert rerank._slots._value == 1 + rerank.MAX_WAITING

    def test_with_no_first_result_a_full_queue_is_the_true_busy_message(self, scorer, monkeypatch) -> None:
        monkeypatch.setattr(rerank, "MAX_WAIT_SECONDS", 0.05)
        with rerank._turn, pytest.raises(rerank.RerankBusy):
            rerank.chosen("q", [], _more("7"))

    def test_nothing_to_rank_takes_no_turn(self, scorer, monkeypatch) -> None:
        monkeypatch.setattr(rerank, "MAX_WAIT_SECONDS", 0.05)
        with rerank._turn:
            assert rerank.chosen("q", [], _more()) == []


# --- the route --------------------------------------------------------------------------------------------------------

@pytest.fixture
def route(monkeypatch, scorer):
    """`respond.answer` with a first and a second search given as lists."""
    def ask(question: str, first: list[Study], second, complete: bool = False) -> dict:
        def required(query, read, *, until):
            if isinstance(second, Exception):
                raise second
            return second

        monkeypatch.setattr(respond, "_search_pubmed", lambda q: pubmed.Candidates(first, complete=complete))
        monkeypatch.setattr(pubmed, "search_required", required)
        monkeypatch.setattr(respond, "_related", lambda *a: [])  # (search 1.3: test_related_studies.py)
        monkeypatch.setattr(respond, "_library_section", lambda q: ([], "empty"))
        return respond.answer(question)["metadata"]["evidence_search"]
    return ask



class TestTheRoute:
    def test_its_studies_are_shown(self, route, scorer) -> None:
        scorer.of = {"7": HIGH}
        found = route(TAI_CHI, [_study("1", "T1 Falls in older adults")], [_study("7", "T7 Tai chi after stroke")])
        assert [s["pmid"] for s in found["studies"]] == ["7"] and found["pubmed"] == "shown"

    def test_the_population_gate_drops_its_studies_too(self, route, scorer) -> None:
        scorer.of = {"7": HIGH + 3}
        found = route(TAI_CHI, [], [_study("7", "T7 Tai chi in Parkinson's disease")])
        assert found["studies"] == [] and found["pubmed"] == "empty"

    def test_the_medicine_rule_drops_its_studies_too(self, route, scorer) -> None:
        scorer.of = {"7": HIGH + 3}
        found = route("Does apixaban prevent stroke in atrial fibrillation?", [],
                      [_study("7", "T7 Warfarin for stroke in atrial fibrillation")])
        assert found["studies"] == []

    def test_a_withheld_study_is_dropped_too(self, route, scorer, monkeypatch) -> None:
        scorer.of = {"7": HIGH + 3}
        monkeypatch.setattr(withheld, "reason_for", lambda pmid: "retracted" if pmid == "7" else None)
        assert route(TAI_CHI, [], [_study("7", "T7 Tai chi after stroke")])["studies"] == []

    def test_its_doses_are_hidden_too(self, route, scorer, monkeypatch) -> None:
        monkeypatch.setattr(rerank, "_score", lambda question, texts: [HIGH] * len(texts))
        found = route("Does aspirin prevent stroke in atrial fibrillation?", [],
                      [_study("7", "T7 Aspirin 75 mg for stroke in atrial fibrillation")])
        assert len(found["studies"]) == 1 and "75" not in found["studies"][0]["title"]

    @pytest.mark.parametrize("failure", [pubmed.PubMedUnavailable("down"), withheld.WithheldListError("unreadable")])
    def test_a_failed_one_leaves_the_first_result(self, route, scorer, failure) -> None:
        scorer.of = {"1": 5.0}
        found = route(TAI_CHI, [_study("1", "T1 Tai chi after stroke")], failure)
        assert [s["pmid"] for s in found["studies"]] == ["1"] and found["pubmed"] == "shown"

    def test_a_refusal_is_never_hidden(self, route) -> None:
        with pytest.raises(EgressRefused):
            route(TAI_CHI, [], EgressRefused("identifier"))

    def test_a_slow_one_leaves_the_first_result_in_time(self, route, scorer, monkeypatch) -> None:
        monkeypatch.setattr(respond, "SECOND_SEARCH_SECONDS", 0.1)
        scorer.of, release = {"1": 5.0, "7": HIGH}, threading.Event()

        def slow(query, read, *, until):
            release.wait(5)
            return [_study("7", "T7 Tai chi after stroke")]

        route(TAI_CHI, [], [])  # (sets the stubs; the slow one replaces the second)
        first = pubmed.Candidates([_study("1", "T1 Tai chi after stroke")])
        monkeypatch.setattr(respond, "_search_pubmed", lambda q: first)
        monkeypatch.setattr(pubmed, "search_required", slow)
        began = time.monotonic()
        try:
            found = respond.answer(TAI_CHI)["metadata"]["evidence_search"]
            assert time.monotonic() - began < 2 and [s["pmid"] for s in found["studies"]] == ["1"]
        finally:
            release.set()

    def test_none_when_the_first_search_returned_every_match(self, route, scorer) -> None:
        scorer.of = {"7": HIGH}
        assert route(TAI_CHI, [], [_study("7", "T7 Tai chi after stroke")], complete=True)["studies"] == []
