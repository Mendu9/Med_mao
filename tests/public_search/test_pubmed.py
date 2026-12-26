"""P04J (owner, 2026-12-13): live PubMed on the public demo shows the authors' own conclusions, verbatim, from
systematic reviews, meta-analyses, randomised trials and practice guidelines only. Offline, on recorded responses."""
from __future__ import annotations

import json
import re
from urllib.parse import parse_qs, urlsplit

import defusedxml.ElementTree as SafeET
import pytest

from mao.public_search import pubmed
from tests.public_search.records import (
    ENTITY_EXPANSION,
    EXTERNAL_ENTITY,
    article_set,
    articles,
    pmid,
    raw,
    with_abstract,
    with_link,
    with_only_type,
    with_pmid,
    with_type,
)

ASPIRIN = articles("aspirin_efetch.xml")
GUIDELINE = articles("guideline_efetch.xml")


def _section_texts(item: str) -> dict[str, str]:
    """Label -> the record's own section text, read independently of the module under test."""
    node = SafeET.fromstring(item)
    return {t.get("Label") or "": "".join(t.itertext()) for t in node.iter("AbstractText")}


class Recorder:
    """Stands in for the network: answers esearch and efetch from recorded bytes and keeps every URL asked."""

    def __init__(self, search: bytes, fetch: bytes) -> None:
        self.search, self.fetch, self.urls = search, fetch, []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        return self.search if "esearch.fcgi" in url else self.fetch


def _ids(*items: str) -> bytes:
    return json.dumps({"esearchresult": {"idlist": [pmid(i) for i in items]}}).encode()


@pytest.fixture(autouse=True)
def _authorised(monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(pubmed, "authorise_scholarly", sent.append)
    return sent


class TestTheConclusionsAreTheRecordsOwnText:
    def test_each_shown_conclusion_is_byte_for_byte_the_section_text(self) -> None:
        studies = pubmed.parse_records(raw("aspirin_efetch.xml"))
        assert [s.pmid for s in studies] == [pmid(i) for i in ASPIRIN]
        for study, item in zip(studies, ASPIRIN):
            own = _section_texts(item)
            assert study.conclusions, study.pmid
            for label, text in study.conclusions:
                assert own[label] == text
                assert re.search(r"CONCLUSION|INTERPRETATION|IMPLICATION", label)

    def test_only_conclusion_sections_are_shown_in_the_record_order(self) -> None:
        studies = {s.pmid: s for s in pubmed.parse_records(raw("aspirin_efetch.xml"))}
        assert [label for label, _ in studies["34870698"].conclusions] == ["CONCLUSIONS AND RELEVANCE"]
        assert [label for label, _ in studies["40174599"].conclusions] == ["INTERPRETATION"]

    def test_the_title_journal_year_and_types_come_from_the_record(self) -> None:
        study = pubmed.parse_records(raw("aspirin_efetch.xml"))[0]
        assert study.title == "Clopidogrel and Aspirin in Acute Ischemic Stroke and High-Risk TIA."
        assert study.journal == "The New England journal of medicine" and study.year == "2018"
        assert study.shown_types == ("Randomized Controlled Trial",)
        assert study.link == "https://pubmed.ncbi.nlm.nih.gov/29766750/"

    def test_without_a_labelled_conclusion_the_whole_abstract_is_kept(self) -> None:
        studies = {s.pmid: s for s in pubmed.parse_records(raw("guideline_efetch.xml"))}
        recommendation = studies["35076659"]
        assert recommendation.conclusions == ()
        assert recommendation.abstract == tuple(_section_texts(GUIDELINE[4]).items())
        assert studies["21282504"].abstract == () and studies["21282504"].conclusions == ()

    def test_an_unlabelled_abstract_is_kept_whole(self) -> None:
        item = with_abstract(GUIDELINE[3], "<AbstractText>One <i>whole</i> paragraph, no labels.</AbstractText>")
        (study,) = pubmed.parse_records(article_set(item))
        assert study.conclusions == () and study.abstract == (("", "One whole paragraph, no labels."),)

    def test_a_conclusion_is_never_cut(self) -> None:
        long = "Word " * 2000 + "end."
        item = with_abstract(GUIDELINE[3], f'<AbstractText Label="CONCLUSIONS">{long}</AbstractText>')
        (study,) = pubmed.parse_records(article_set(item))
        assert study.conclusions == (("CONCLUSIONS", long),)


class TestOnlyTheAllowedKindsAreEverShown:
    @pytest.mark.parametrize("never", ["Retracted Publication", "Retraction of Publication", "Expression of Concern",
                                       "Letter", "Comment", "Editorial", "Case Reports"])
    def test_a_banned_type_is_never_shown_even_beside_an_allowed_one(self, never) -> None:
        bad = with_pmid(with_type(ASPIRIN[0], never), "11111111")
        studies = pubmed.parse_records(article_set(bad, ASPIRIN[1]))
        assert [s.pmid for s in studies] == [pmid(ASPIRIN[1])]

    @pytest.mark.parametrize("link", ["RetractionIn", "RetractionOf", "PartialRetractionIn", "PartialRetractionOf",
                                      "ExpressionOfConcernIn", "ExpressionOfConcernFor", "CommentOn"])
    def test_a_record_with_a_retraction_or_concern_notice_is_never_shown(self, link) -> None:
        bad = with_pmid(with_link(ASPIRIN[0], link), "22222222")
        assert [s.pmid for s in pubmed.parse_records(article_set(bad, ASPIRIN[1]))] == [pmid(ASPIRIN[1])]

    @pytest.mark.parametrize("record", [
        # PubMed 25271544, retracted and republished.
        '<CommentsCorrections RefType="RetractedandRepublishedIn"><RefSource>JAMA. 2017 Apr 18;317(15):1583-1584. '
        'doi: 10.1001/jama.2017.1282.</RefSource><PMID Version="1">28418487</PMID></CommentsCorrections>',
        # PubMed 39260821, the republished one: on 2026-12-26 PubMed still had the abstract from before the correction.
        '<CommentsCorrections RefType="RetractedandRepublishedFrom"><RefSource>J Educ Eval Health Prof. 2024;21:41. '
        'doi: 10.3352/jeehp.2024.21.41.</RefSource><PMID Version="1">39814472</PMID></CommentsCorrections>',
        # Superseded by a corrected text, as with UpdateIn.
        '<CommentsCorrections RefType="CorrectedandRepublishedIn"><RefSource>J X. 2026;1:1</RefSource>'
        '<PMID Version="1">1</PMID></CommentsCorrections>'])
    def test_a_replaced_record_is_never_shown_from_either_side(self, record) -> None:
        listed = with_link(ASPIRIN[0], "UpdateOf")  # a link that does not matter, for the place in the record
        whole = re.sub(r'<CommentsCorrections RefType="UpdateOf">.*?</CommentsCorrections>', record, listed, flags=re.S)
        assert record in whole and pubmed.parse_records(article_set(listed))
        bad = with_pmid(whole, "33333333")
        assert [s.pmid for s in pubmed.parse_records(article_set(bad, ASPIRIN[1]))] == [pmid(ASPIRIN[1])]

    @pytest.mark.parametrize("kind", ["Letter", "Case Reports", "Journal Article", "Review", "Clinical Trial"])
    def test_a_record_with_no_allowed_type_is_never_shown(self, kind) -> None:
        assert pubmed.parse_records(article_set(with_only_type(ASPIRIN[0], kind))) == []

    @pytest.mark.parametrize("kind", ["Systematic Review", "Meta-Analysis", "Randomized Controlled Trial",
                                      "Practice Guideline", "Guideline"])
    def test_each_allowed_type_is_shown(self, kind) -> None:
        (study,) = pubmed.parse_records(article_set(with_only_type(ASPIRIN[0], kind)))
        assert study.shown_types == (kind,)

    def test_the_banned_records_are_dropped_even_when_ncbi_returns_them(self) -> None:
        bad = [with_pmid(with_type(ASPIRIN[0], "Retracted Publication"), "1"),
               with_pmid(with_link(ASPIRIN[2], "ExpressionOfConcernIn"), "2"),
               with_pmid(with_only_type(ASPIRIN[3], "Letter"), "3"),
               with_pmid(with_only_type(ASPIRIN[4], "Case Reports"), "4")]
        network = Recorder(_ids(*bad, ASPIRIN[1]), article_set(*bad, ASPIRIN[1]))
        assert [s.pmid for s in pubmed.search("aspirin stroke", get=network)] == [pmid(ASPIRIN[1])]

    def test_the_search_asks_ncbi_for_the_allowed_kinds_only(self, _authorised) -> None:
        network = Recorder(raw("aspirin_esearch.json"), raw("aspirin_efetch.xml"))
        pubmed.search("Does aspirin prevent recurrent stroke?", get=network)
        term = parse_qs(urlsplit(network.urls[0]).query)["term"][0]
        for kind in ("systematic review[pt]", "meta-analysis[pt]", "randomized controlled trial[pt]",
                     "practice guideline[pt]", "guideline[pt]"):
            assert kind in term
        assert term.split(" NOT ", 1)[1].count("[pt]") == len(pubmed.NEVER_TYPES) == 9


class TestXmlSafety:
    @pytest.mark.parametrize("document", [ENTITY_EXPANSION, EXTERNAL_ENTITY], ids=["expansion", "external"])
    def test_a_record_with_entities_is_refused(self, document) -> None:
        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.parse_records(document)

    def test_the_doctype_ncbi_sends_is_read(self) -> None:
        assert len(pubmed.parse_records(raw("aspirin_efetch.xml"))) == 5

    def test_a_response_that_is_not_xml_is_refused(self) -> None:
        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.parse_records(b"<html>Service unavailable")


class TestWhatIsSentToNcbi:
    def test_two_requests_esearch_then_efetch_of_its_ids(self, _authorised) -> None:
        # Seventh run, point 1: about forty candidates are asked for; the reranker chooses at most five to show.
        network = Recorder(raw("aspirin_esearch.json"), raw("aspirin_efetch.xml"))
        studies = pubmed.search("Does aspirin prevent recurrent stroke?", get=network)
        assert len(studies) == 5 and len(network.urls) == 2  # the recorded search returned five ids
        search, fetch = (parse_qs(urlsplit(u).query) for u in network.urls)
        assert urlsplit(network.urls[0]).netloc == urlsplit(network.urls[1]).netloc == "eutils.ncbi.nlm.nih.gov"
        assert search["db"] == ["pubmed"] and search["sort"] == ["relevance"]
        assert search["retmax"] == [str(pubmed.MAX_CANDIDATES)]
        assert fetch["id"] == [",".join(json.loads(raw("aspirin_esearch.json"))["esearchresult"]["idlist"])]

    def test_a_generic_tool_name_and_never_an_email(self, _authorised) -> None:
        network = Recorder(raw("aspirin_esearch.json"), raw("aspirin_efetch.xml"))
        pubmed.search("aspirin stroke", get=network)
        for url in network.urls:
            query = parse_qs(urlsplit(url).query)
            assert query["tool"] == [pubmed.TOOL] and "email" not in query and "api_key" not in query
            assert "@" not in url
        assert "@" not in pubmed.USER_AGENT and "github" not in pubmed.USER_AGENT.lower()

    def test_every_request_is_authorised_as_it_is_sent(self, _authorised) -> None:
        from urllib.parse import unquote_plus

        network = Recorder(raw("aspirin_esearch.json"), raw("aspirin_efetch.xml"))
        pubmed.search("aspirin stroke", get=network)
        # seventh run, point 1: the question itself first (its words leave split and lower-cased), then each URL
        assert _authorised == ["aspirin stroke", *(text for url in network.urls for text in (url, unquote_plus(url)))]

    def test_a_refused_request_is_never_sent(self, monkeypatch) -> None:
        from mao.trust.egress.gateway import EgressRefused

        def refuse(url):
            raise EgressRefused("refused")

        monkeypatch.setattr(pubmed, "authorise_scholarly", refuse)
        network = Recorder(raw("aspirin_esearch.json"), raw("aspirin_efetch.xml"))
        with pytest.raises(EgressRefused):
            pubmed.search("aspirin stroke", get=network)
        assert network.urls == []

    def test_no_hits_sends_no_fetch(self) -> None:
        network = Recorder(b'{"esearchresult": {"idlist": []}}', b"")
        assert pubmed.search("zzzz", get=network) == [] and len(network.urls) == 1

    @pytest.mark.parametrize("query, medicine, sent", [  # a medicine named goes in the title by name (fifth run);
        ('aspirin[au] OR "letter"[pt]', "aspirin", "(au OR letter OR pt)"),  # other words OR'ed, plain (seventh run)
        ("(stroke) AND NOT warfarin*", "warfarin", None),
        ("Aβ   plaques\nand tau", "", "(aβ OR plaques OR tau)"),
    ])
    def test_the_question_cannot_change_the_search_syntax(self, query, medicine, sent) -> None:
        term = pubmed.search_term(query)
        own = term.split(" AND (" + pubmed._ALLOWED)[0]
        assert "*" not in term and "[au]" not in term and "[pt]" not in own and '"letter"' not in own
        assert " AND NOT " not in own and not re.search(r"\b(?:AND|NOT)\b", own.replace(") AND (", ""))
        assert sent is None or own.endswith(sent)
        assert not medicine or term.startswith(f'("{medicine}"[ti]')

    def test_requests_keep_to_three_a_second(self, monkeypatch) -> None:
        clock = {"now": 100.0}
        waits: list[float] = []
        monkeypatch.setattr(pubmed.time, "monotonic", lambda: clock["now"])
        monkeypatch.setattr(pubmed.time, "sleep", lambda s: waits.append(s) or clock.__setitem__("now", clock["now"] + s))
        monkeypatch.setattr(pubmed, "_last_request", [0.0])
        for _ in range(4):
            pubmed._wait_your_turn()
        assert len(waits) == 3 and all(w >= pubmed.MIN_INTERVAL - 1e-9 for w in waits)
        assert pubmed.MIN_INTERVAL >= 1 / 3


class TestFailures:
    @pytest.mark.parametrize("failure", ["timeout", "http", "json", "xml"])
    def test_any_ncbi_failure_is_pubmed_unavailable(self, failure) -> None:
        import httpx

        def get(url: str) -> bytes:
            if failure == "timeout":
                raise httpx.ReadTimeout("slow")
            if failure == "http":
                raise httpx.HTTPStatusError("503", request=httpx.Request("GET", url), response=httpx.Response(503))
            if failure == "json":
                return b"<html>" if "esearch" in url else b""
            return raw("aspirin_esearch.json") if "esearch" in url else b"<html>oops"

        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.search("aspirin stroke", get=get)

    def test_the_real_client_refuses_an_oversized_response(self, monkeypatch) -> None:
        import httpx

        big = b"x" * (pubmed.MAX_RESPONSE_BYTES + 1)
        transport = httpx.MockTransport(lambda request: httpx.Response(200, content=big))
        monkeypatch.setattr(pubmed, "_transport", transport)
        monkeypatch.setattr(pubmed, "_wait_your_turn", lambda: None)
        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.http_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed")

    def test_the_real_client_sends_the_generic_agent_with_a_timeout(self, monkeypatch) -> None:
        import httpx

        seen = []
        transport = httpx.MockTransport(lambda request: seen.append(request) or httpx.Response(200, content=b"{}"))
        monkeypatch.setattr(pubmed, "_transport", transport)
        monkeypatch.setattr(pubmed, "_wait_your_turn", lambda: None)
        assert pubmed.http_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed") == b"{}"
        assert seen[0].headers["User-Agent"] == pubmed.USER_AGENT
        assert 0 < pubmed.TIMEOUT_SECONDS <= 15

    def test_the_real_client_refuses_any_other_host(self, monkeypatch) -> None:
        monkeypatch.setattr(pubmed, "_wait_your_turn", lambda: None)
        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.http_get("https://example.org/esearch.fcgi")
