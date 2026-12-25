"""Evidence quality: major trials are found and read fairly.

The diagnosis (reports/p11_evidence_quality/diagnosis.json): the one OR'ed query leaves well-known trials outside PubMed's
first forty, and the reranker scores some of them below the floor on their conclusion alone. So a second query asks for
the studies on everything the question names that journals published a comment on, and such a study scored below the
floor is read once more, on its abstract. No trial is named anywhere.
"""
from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

import pytest

from mao.public_search import pubmed, rerank
from mao.public_search.pubmed import Study
from tests.public_search.records import articles, article_set, with_link, with_pmid

QUESTION = "Does aspirin prevent stroke in atrial fibrillation?"
ASPIRIN = articles("aspirin_efetch.xml")


@pytest.fixture(autouse=True)
def _authorised(monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(pubmed, "authorise_scholarly", sent.append)
    return sent


class Ncbi:
    """Answers the broad search, the discussed search and the fetch from fixed ids."""

    def __init__(self, broad: list[str], discussed: list[str], records: bytes = b"<PubmedArticleSet/>") -> None:
        self.broad, self.discussed, self.records, self.urls = broad, discussed, records, []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if "efetch" in url:
            return self.records
        ids = self.discussed if "hascommentin" in url else self.broad
        return json.dumps({"esearchresult": {"idlist": ids}}).encode()

    def sent(self, i: int) -> dict[str, list[str]]:
        return parse_qs(urlsplit(self.urls[i]).query)


BROAD = [str(1000 + i) for i in range(pubmed.MAX_CANDIDATES)]


class TestTheDiscussedQuery:
    def test_every_part_the_question_names_is_required_with_the_same_limits(self) -> None:
        term = pubmed.discussed_term(QUESTION)
        own, limits = term.split(f" AND ({pubmed._ALLOWED})")
        assert '"aspirin"[ti]' in own and own.count(") AND (") == 2  # the medicine, stroke and atrial fibrillation
        assert '"Atrial Fibrillation"[mh]' in own and '"Stroke"[mh]' in own
        assert f"NOT ({pubmed._BANNED})" in limits and "NOT (animals[mh] NOT humans[mh])" in limits
        assert limits.endswith(" AND hascommentin")

    @pytest.mark.parametrize("question", ["Does aspirin help?", "Is stroke common?", "organ donor notch android"])
    def test_a_question_naming_fewer_than_two_things_has_none(self, question) -> None:
        assert pubmed.discussed_term(question) is None

    def test_the_question_cannot_change_its_syntax(self) -> None:
        term = pubmed.discussed_term('aspirin[au] OR "letter"[pt] stroke* 12345')
        own = term.split(f" AND ({pubmed._ALLOWED})")[0]
        assert "[au]" not in own and "[pt]" not in own and "*" not in own and "12345" not in term


class TestTheTwoSearchesAreMerged:
    def test_the_discussed_studies_come_first_and_none_is_fetched_twice(self) -> None:
        ncbi = Ncbi(BROAD, ["7", BROAD[3], "8"])
        pubmed.search(QUESTION, get=ncbi)
        assert len(ncbi.urls) == 3
        assert ncbi.sent(2)["id"][0].split(",") == ["7", BROAD[3], "8", *(i for i in BROAD if i != BROAD[3])]
        assert ncbi.sent(1)["retmax"] == [str(pubmed.MAX_DISCUSSED)] and ncbi.sent(1)["sort"] == ["relevance"]
        assert all(set(ncbi.sent(i)) <= {"db", "term", "id", "retmax", "sort", "retmode", "tool"} for i in range(3))

    def test_every_url_is_authorised(self, _authorised) -> None:
        ncbi = Ncbi(BROAD, ["7"])
        pubmed.search(QUESTION, get=ncbi)
        assert _authorised[0] == QUESTION and all(url in _authorised for url in ncbi.urls)

    def test_no_second_search_when_the_first_returned_every_match(self) -> None:
        ncbi = Ncbi(BROAD[:-1], ["7"])
        pubmed.search(QUESTION, get=ncbi)
        assert len(ncbi.urls) == 2 and not any("hascommentin" in u for u in ncbi.urls)

    def test_a_failed_second_search_is_pubmed_unavailable(self) -> None:
        def get(url: str) -> bytes:
            if "hascommentin" in url:
                raise OSError("down")
            return Ncbi(BROAD, [])(url)

        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.search(QUESTION, get=get)

    def test_a_record_of_a_banned_kind_is_dropped_from_the_second_search_too(self) -> None:
        retracted = with_link(with_pmid(ASPIRIN[0], "7"), "RetractionIn")
        ncbi = Ncbi(BROAD, ["7", "8"], article_set(retracted, with_pmid(ASPIRIN[1], "8")))
        assert [s.pmid for s in pubmed.search(QUESTION, get=ncbi)] == ["8"]


def test_a_study_carries_how_many_comments_were_published_on_it() -> None:
    plain = pubmed.parse_records(article_set(ASPIRIN[1]))[0].comments
    twice = with_link(with_link(ASPIRIN[1], "CommentIn"), "CommentIn")
    assert pubmed.parse_records(article_set(twice))[0].comments == plain + 2


# --- the reranker's second reading ------------------------------------------------------------------------------------

def _study(pmid: str, comments: int = 0, conclusion: str = "It helped.", abstract: str = "Methods and results.") -> Study:
    sections = (("METHODS", abstract), ("CONCLUSIONS", conclusion)) if conclusion else (("", abstract),)
    return Study(pmid, f"T{pmid}", "J", "2020", ("Randomized Controlled Trial",), sections[1:] if conclusion else (),
                 sections, comments=comments)


@pytest.fixture
def scorer(monkeypatch):
    """Scores by the text: `scorer.of[text]`, else 0; keeps each batch asked."""
    class S:
        of: dict[str, float] = {}
        asked: list[list[str]] = []

    s = S()
    s.of, s.asked = {}, []
    monkeypatch.setattr(rerank, "_score", lambda q, texts: (s.asked.append(list(texts)),
                                                            [s.of.get(t, 0.0) for t in texts])[1])
    return s


def _ids(studies) -> list[str]:
    return [s.pmid for s in studies]


class TestADiscussedStudyIsReadOnceMore:
    def test_one_below_the_floor_is_scored_on_its_abstract_and_keeps_the_better_score(self, scorer) -> None:
        top, trial = _study("1"), _study("2", comments=rerank.DISCUSSED)
        scorer.of = {rerank.text_of(top): 15.0, rerank.text_of(trial): 9.0, rerank.abstract_of(trial): 14.0}
        assert _ids(rerank.chosen("q", [top, trial])) == ["1", "2"]
        scorer.of[rerank.abstract_of(trial)] = 3.0
        assert _ids(rerank.chosen("q", [top, trial])) == ["1"]

    def test_the_abstract_ranks_it_and_what_is_shown_of_it_is_unchanged(self, scorer) -> None:
        """Owner ruling, 2026-12-23: the second reading may score the abstract, for ranking only."""
        from mao.public_search import respond

        trial = _study("2", comments=rerank.DISCUSSED)
        scorer.of = {rerank.abstract_of(trial): 14.0}
        (shown,) = rerank.chosen("q", [trial])
        assert shown is trial and respond._study_record(shown)["abstract"] == []
        assert [c["text"] for c in respond._study_record(shown)["conclusions"]] == ["It helped."]

    def test_the_floors_are_not_lowered_for_it(self, scorer) -> None:
        top, trial = _study("1"), _study("2", comments=50)
        scorer.of = {rerank.text_of(top): 15.0, rerank.abstract_of(trial): rerank.HIGH_FLOOR - 0.1}
        assert _ids(rerank.chosen("q", [top, trial])) == ["1"]

    @pytest.mark.parametrize("study, score", [
        (_study("2", comments=2), 9.0),                    # too few comments
        (_study("2", comments=9), 12.5),                   # above the floor already
        (_study("2", comments=9, conclusion=""), 9.0),     # its abstract was what was read
    ])
    def test_no_other_study_is(self, scorer, study, score) -> None:
        scorer.of = {rerank.text_of(study): score}
        rerank.chosen("q", [study])
        assert len(scorer.asked) == 1

    def test_never_more_than_the_budget_is_scored_the_closest_to_the_floor_first(self, scorer) -> None:
        studies = [_study(str(i), comments=9) for i in range(60)]
        scorer.of = {rerank.text_of(s): float(i % 11) for i, s in enumerate(studies)}
        rerank.chosen("q", studies)
        first, second = scorer.asked
        assert len(first) == rerank.FIRST_READ and len(first) + len(second) == rerank.CANDIDATES
        read = [s for s in studies if rerank.abstract_of(s) in second]
        assert {scorer.of[rerank.text_of(s)] for s in read} == {10.0, 9.0}

    def test_a_second_score_that_is_not_finite_shows_nothing(self, scorer) -> None:
        trial = _study("2", comments=9)
        scorer.of = {rerank.text_of(trial): 9.0, rerank.abstract_of(trial): float("nan")}
        with pytest.raises(rerank.RerankUnavailable):
            rerank.chosen("q", [trial])
