"""P04J review round 1 (code, safety and privacy reviews, 2026-12-13): each finding's test.

Privacy HIGH: the identifier assertion sees the decoded question, not only the URL-encoded one.
Code HIGH: a wall-clock bound on each NCBI request; the throttle sleeps outside its lock and refuses a long queue.
Code HIGH: the line about a collapsed abstract says where the abstract is, for every client.
Safety MEDIUM: protocols, preprints, superseded and withdrawn records and animal-only studies are never shown.
Code and safety MEDIUM: shown text is escaped, not edited, so it renders as the record's own text and cannot load an
image or a link of its own.
"""
from __future__ import annotations

import re
import threading

import httpx
import pytest

from mao.public_search import display, library, pubmed, respond
from tests.public_search.records import article_set, articles, raw, with_abstract, with_link, with_type

ASPIRIN = articles("aspirin_efetch.xml")


class TestTheAssertionSeesTheDecodedQuestion:
    def test_a_multi_word_identifier_is_refused_before_ncbi_is_asked(self) -> None:
        from mao.trust.classes import InputChannel
        from mao.trust.egress.gateway import EgressRefused, RequestProtection, protected_request

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("NAME", "Harold Nkemdirim", InputChannel.QUERY)
        asked: list[str] = []
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                # (nothing recognised: the question's own words would be sent, and the name is refused first)
                pubmed.search("outcomes for Harold Nkemdirim", get=lambda url: asked.append(url) or b"")
        assert asked == []

    @pytest.mark.parametrize("question", ["stroke in Harold Nkemdirim", "Does aspirin help Harold Nkemdirim?",
                                          "HAROLD NKEMDIRIM heart failure"])
    def test_a_recorded_name_beside_a_concept_or_medicine_is_refused_before_ncbi_is_asked(self, question) -> None:
        # Owner rulings on the seventh run, point 1: every content word is sent, split and lower-cased in the OR
        # group, so the question itself is authorised before anything leaves (a split name is still a name).
        from mao.trust.classes import InputChannel
        from mao.trust.egress.gateway import EgressRefused, RequestProtection, protected_request

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("NAME", "Harold Nkemdirim", InputChannel.QUERY)
        asked: list[str] = []
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                pubmed.search(question, get=lambda url: asked.append(url) or b"")
        assert asked == []

    def test_the_decoded_text_is_what_is_authorised(self, monkeypatch) -> None:
        sent: list[str] = []
        monkeypatch.setattr(pubmed, "authorise_scholarly", sent.append)
        pubmed.search("aspirin stroke", get=lambda url: b'{"esearchresult": {"idlist": []}}')
        assert any('term=("aspirin"[ti]' in text and ') AND (("Stroke"[mh] OR ' in text for text in sent)


class TestTheNetworkIsBounded:
    def test_a_slow_response_is_cut_off_by_the_wall_clock(self, monkeypatch) -> None:
        clock = iter(range(0, 10_000, 30))
        monkeypatch.setattr(pubmed.time, "monotonic", lambda: float(next(clock)))
        monkeypatch.setattr(pubmed, "_wait_your_turn", lambda: None)
        monkeypatch.setattr(pubmed, "_transport", httpx.MockTransport(
            lambda request: httpx.Response(200, content=iter([b"a"] * 10))))
        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.http_get(f"{pubmed.ESEARCH_URL}?db=pubmed")

    def test_concurrent_visitors_get_slots_spaced_apart(self, monkeypatch) -> None:
        monkeypatch.setattr(pubmed.time, "monotonic", lambda: 100.0)
        monkeypatch.setattr(pubmed, "_last_request", [0.0])
        slots: list[float] = []
        threads = [threading.Thread(target=lambda: slots.append(pubmed._reserve_slot())) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ordered = sorted(slots)
        assert all(b - a >= pubmed.MIN_INTERVAL - 1e-9 for a, b in zip(ordered, ordered[1:]))

    def test_a_long_queue_is_refused_not_waited_for(self, monkeypatch) -> None:
        monkeypatch.setattr(pubmed.time, "monotonic", lambda: 100.0)
        monkeypatch.setattr(pubmed, "_last_request", [100.0 + pubmed.MAX_QUEUE_SECONDS])
        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed._reserve_slot()

    def test_no_proxy_from_the_environment_is_used(self, monkeypatch) -> None:
        made: list[dict] = []
        real = httpx.Client

        def client(**kwargs):
            made.append(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(pubmed.httpx, "Client", client)
        monkeypatch.setattr(pubmed, "_wait_your_turn", lambda: None)
        monkeypatch.setattr(pubmed, "_transport", httpx.MockTransport(lambda r: httpx.Response(200, content=b"{}")))
        pubmed.http_get(f"{pubmed.ESEARCH_URL}?db=pubmed")
        assert made[0]["trust_env"] is False and made[0]["follow_redirects"] is False

    @pytest.mark.parametrize("query", ["???", "[]()*", "   "])
    def test_a_question_with_no_words_is_not_sent(self, query) -> None:
        asked: list[str] = []
        assert pubmed.search(query, get=lambda url: asked.append(url) or b"") == [] and asked == []

    def test_any_parser_failure_is_pubmed_unavailable(self, monkeypatch) -> None:
        def boom(body):
            raise RecursionError

        monkeypatch.setattr(pubmed.SafeET, "fromstring", boom)
        with pytest.raises(pubmed.PubMedUnavailable):
            pubmed.parse_records(raw("aspirin_efetch.xml"))


class TestMoreRecordsAreNeverShown:
    @pytest.mark.parametrize("never", ["Clinical Trial Protocol", "Preprint"])
    def test_a_protocol_or_preprint(self, never) -> None:
        assert pubmed.parse_records(article_set(with_type(ASPIRIN[0], never))) == []

    def test_a_superseded_review(self) -> None:
        assert pubmed.parse_records(article_set(with_link(ASPIRIN[0], "UpdateIn"))) == []

    def test_a_withdrawn_review(self) -> None:
        item = re.sub(r"<ArticleTitle>", "<ArticleTitle>WITHDRAWN: ", ASPIRIN[0], count=1)
        assert pubmed.parse_records(article_set(item)) == []

    def test_an_animal_only_study(self) -> None:
        item = re.sub(r'<DescriptorName UI="D006801"[^>]*>Humans</DescriptorName>',
                      '<DescriptorName UI="D000818" MajorTopicYN="N">Animals</DescriptorName>', ASPIRIN[0])
        assert "Humans</DescriptorName>" not in item
        assert pubmed.parse_records(article_set(item)) == []

    def test_a_study_of_humans_and_animals_is_kept(self) -> None:
        item = ASPIRIN[0].replace("</MeshHeadingList>", '<MeshHeading><DescriptorName UI="D000818" '
                                  'MajorTopicYN="N">Animals</DescriptorName></MeshHeading></MeshHeadingList>', 1)
        assert len(pubmed.parse_records(article_set(item))) == 1

    def test_the_search_asks_for_human_studies(self) -> None:
        assert "NOT (animals[mh] NOT humans[mh])" in pubmed.search_term("stroke")


def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text, flags=re.S)


class TestShownTextIsEscapedNotEdited:
    HOSTILE = "Costs fell from $1,200 to $900 (*p* < 0.05) ![x](https://tracker.example/p.png) [link](https://x.example)"

    def test_a_section_renders_as_its_own_text(self) -> None:
        shown = display.quote(self.HOSTILE)
        assert _unescape(shown[2:]) == self.HOSTILE
        assert "![" not in shown and "](" not in shown and "$1" not in shown.replace("\\$1", "")

    def test_a_title_keeps_its_brackets(self) -> None:
        (study,) = pubmed.parse_records(article_set(ASPIRIN[1]))
        study = study.__class__(**{**study.__dict__, "title": "Effect of X (EXPLORE) in adults <65 years [trial]"})
        assert _unescape(display.study_title(1, study)[2:-2].split(". ", 1)[1]) == study.title

    def test_a_conclusion_with_markup_is_its_text_and_is_shown_whole(self) -> None:
        item = with_abstract(ASPIRIN[1], '<AbstractText Label="METHODS">M.</AbstractText>'
                             '<AbstractText Label="CONCLUSIONS">Lower <i>risk</i> of CO<sub>2</sub> retention.'
                             "</AbstractText>")
        (study,) = pubmed.parse_records(article_set(item))
        assert study.conclusions == (("CONCLUSIONS", "Lower risk of CO2 retention."),)


class TestTheTextSaysWhereEverythingIs:
    @pytest.fixture
    def offline(self, monkeypatch):
        monkeypatch.setattr(library, "_retrieve", lambda q: [])
        return monkeypatch

    def test_the_collapsed_abstract_line_points_to_the_link(self, offline) -> None:
        guideline = pubmed.parse_records(raw("guideline_efetch.xml"))
        offline.setattr(respond, "_search_pubmed", lambda q: guideline)
        text = respond.answer("stroke guideline")["response"]
        assert display.NO_CONCLUSION in text and "link" in display.NO_CONCLUSION

    def test_each_empty_section_says_so(self, offline) -> None:
        offline.setattr(respond, "_search_pubmed", lambda q: pubmed.parse_records(raw("aspirin_efetch.xml")))
        text = respond.answer("aspirin stroke")["response"]
        assert display.NO_LIBRARY_MATCH in text and display.NO_MATCH not in text

    def test_pubmed_empty_and_the_library_down(self, monkeypatch) -> None:
        def down(q):
            raise library.LibraryUnavailable("x")

        monkeypatch.setattr(respond, "_search_pubmed", lambda q: [])
        monkeypatch.setattr(library, "passages", down)
        text = respond.answer("aspirin stroke")["response"]
        assert display.NO_PUBMED_MATCH in text and display.LIBRARY_DOWN in text

    def test_the_library_heading_does_not_claim_the_passages_answer(self) -> None:
        assert "may not answer" in display.LIBRARY_HEADING
