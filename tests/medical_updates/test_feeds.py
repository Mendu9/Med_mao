"""The medical updates: what is read from recorded feeds, and what broken, huge, slow and hostile ones cannot do."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from mao import medical_updates as updates

DATA = Path(__file__).parent / "data"
NOW = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
RECORDED = {"who_outbreaks": "who_outbreaks.json", "who_news": "who_news.json", "ema_news": "ema_news.xml",
            "ema_new": "ema_new.xml", "ema_withdrawn": "ema_withdrawn.xml", "ecdc_news": "ecdc.xml",
            "trials": "trials.json"}
FEEDS = {feed.key: feed for feed in updates.FEEDS}


class Web:
    """The sources: the recorded answer of each address unless a test sets another."""

    def __init__(self) -> None:
        self.answers: dict[str, object] = {feed.url: (DATA / RECORDED[feed.key]).read_bytes() for feed in updates.FEEDS}
        self.answers[updates.TRIALS_VERSION_URL] = (DATA / "trials_version.json").read_bytes()
        self.answers[updates.HISTORY.url] = httpx.Response(404)  # as before the first run of the job
        self.answers |= {url: _news((900 + n, 400)) for n, url in enumerate(FEEDS["who_news"].more)}  # older than we show
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers[str(request.url)]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(200, content=answer)


def _news(*rows: tuple[int, int]) -> bytes:
    """A page of WHO's news: the number of each entry, and how many days old it is."""
    return json.dumps({"value": [{"Id": f"n{n}", "Title": f"News {n}", "ItemDefaultUrl": f"/{n}", "NewsType": "Statement",
                                  "PublicationDateAndTime": (NOW - timedelta(days=days)).isoformat()} for n, days in rows]}).encode()


@pytest.fixture()
def web(monkeypatch: pytest.MonkeyPatch) -> Web:
    fake = Web()
    monkeypatch.setattr(updates, "_transport", httpx.MockTransport(fake))
    monkeypatch.setattr(updates, "_now", lambda: NOW)
    monkeypatch.setattr(updates, "_states", {})
    return fake


def _all() -> None:
    for feed in (*updates.FEEDS, updates.HISTORY):
        updates.refresh(feed)


def _rss(*items: tuple[str, str, str]) -> bytes:
    body = "".join(f"<item><title>{t}</title><link>{u}</link><guid>{u}</guid><pubDate>{d}</pubDate></item>"
                   for t, u, d in items)
    return f"<rss version='2.0'><channel><title>x</title>{body}</channel></rss>".encode()


def _ecdc(web: Web, *items: tuple[str, str, str]) -> tuple[updates.Item, ...]:
    web.answers[FEEDS["ecdc_news"].url] = _rss(*items)
    updates.refresh(FEEDS["ecdc_news"])
    return updates.items()


DAY = "Wed, 16 Dec 2026 17:59:42 +0100"
PAGE = "https://www.ecdc.europa.eu/en/news-events/a"


# --- recorded feeds ----------------------------------------------------------------------------------------------

def test_every_feed_is_read(web: Web) -> None:
    _all()
    for feed in updates.FEEDS:
        state = updates.state(feed)
        assert state.items and state.checked == NOW and not state.failed, feed.key
    assert {i.source for i in updates.items()} == {"WHO", "EMA", "ECDC", "ClinicalTrials.gov"}
    assert all(i.title and i.kind and i.published for i in updates.items())


def test_an_outbreak_notice(web: Web) -> None:
    updates.refresh(FEEDS["who_outbreaks"])
    first = next(i for i in updates.items() if i.id == "2026-DON638")
    assert first.title == "Middle East respiratory syndrome (MERS) - China"
    assert first.url == "https://www.who.int/emergencies/disease-outbreak-news/item/2026-DON638"
    assert first.published.date().isoformat() == "2026-12-20" and first.kind == "Outbreak notice"


def test_a_who_statement_keeps_its_own_kind_and_a_safe_link(web: Web) -> None:
    updates.refresh(FEEDS["who_news"])
    first = updates.items()[0]
    assert first.kind == "Statement"
    assert first.url.startswith("https://www.who.int/news/item/24-12-2026-statement") and "(" not in first.url


def test_a_trial_has_its_status_dates_countries_and_the_registrys_own_data_date(web: Web) -> None:
    updates.refresh(FEEDS["trials"])
    trial = next(i for i in updates.items() if i.id == "NCT07127159")
    assert trial.url == "https://clinicaltrials.gov/study/NCT07127159"
    assert (trial.status, trial.event, trial.countries) == ("Completed", "2025-07-01", ("United States",))
    assert trial.changed.date().isoformat() == "2026-12-22" and trial.kind == "Changed trial"
    assert "Brain and nerves" in trial.topics
    assert updates.state(FEEDS["trials"]).data_date.date().isoformat() == "2026-12-22"


def test_an_unread_data_date_does_not_lose_the_trials(web: Web) -> None:
    web.answers[updates.TRIALS_VERSION_URL] = httpx.Response(500)
    updates.refresh(FEEDS["trials"])
    assert updates.items() and updates.state(FEEDS["trials"]).data_date is None


def test_newest_first_news_by_its_publication_and_trials_by_their_last_change(web: Web) -> None:
    _all()
    news = [i.published for i in updates.items() if i.source != "ClinicalTrials.gov"]
    trials = [i.changed for i in updates.items() if i.source == "ClinicalTrials.gov"]
    assert news == sorted(news, reverse=True) and trials == sorted(trials, reverse=True)
    assert any(i.changed and i.changed > i.published for i in updates.items() if i.source == "WHO"), "the two orders differ"


# --- WHO's own older entries -------------------------------------------------------------------------------------

WHO = "https://www.who.int/api/news/"
NEWS_PAGE = (WHO + "newsitems?$orderby=PublicationDateAndTime%20desc&$top=100&$select=Id,Title,PublicationDateAndTime,"
             "ItemDefaultUrl,NewsType")


def _who_pages(web: Web, *answers: object) -> list[str]:
    """What is shown, as numbers, and with it the addresses asked, when WHO's pages answer *answers*."""
    feed = FEEDS["who_news"]
    web.answers |= dict(zip((feed.url, *feed.more), answers))
    web.requests.clear()
    updates.refresh(feed)
    return [i.id for i in updates.items()]


def _asked(web: Web) -> list[str]:
    return [str(request.url) for request in web.requests]


def test_the_addresses_of_who_are_fixed() -> None:
    assert FEEDS["who_outbreaks"].url == (
        WHO + "diseaseoutbreaknews?$orderby=PublicationDateAndTime%20desc&$top=100"
        "&$select=DonId,Title,OverrideTitle,UseOverrideTitle,PublicationDateAndTime,LastModified,Summary")
    assert FEEDS["who_news"].url == NEWS_PAGE
    assert FEEDS["who_news"].more == tuple(f"{NEWS_PAGE}&$skip={n}" for n in (100, 200, 300, 400))
    assert not [feed.key for feed in updates.FEEDS if feed.more and feed.key != "who_news"]


def test_news_is_read_page_by_page_until_a_year_back(web: Web) -> None:
    pages = _news((1, 1)), _news((2, 100)), _news((3, 364), (4, 366)), _news((5, 400))
    assert _who_pages(web, *pages) == ["n1", "n2", "n3"]
    assert _asked(web) == [FEEDS["who_news"].url, *FEEDS["who_news"].more[:2]]
    assert not updates.state(FEEDS["who_news"]).failed


def test_no_more_than_five_pages_of_news(web: Web) -> None:
    assert _who_pages(web, *(_news((n, n)) for n in range(1, 6))) == ["n1", "n2", "n3", "n4", "n5"]
    assert len(web.requests) == 5


def test_an_entry_that_moved_to_the_next_page_is_shown_once(web: Web) -> None:
    assert _who_pages(web, _news((1, 1), (2, 2)), _news((2, 2), (3, 400))) == ["n1", "n2"]


@pytest.mark.parametrize("answer", [httpx.Response(503), httpx.ConnectError("x"), b"{", _news(), b'{"value": [1, null]}'],
                         ids=["503", "down", "cut", "no-rows", "bad-rows"])
def test_a_later_page_that_fails_keeps_what_we_knew_and_is_no_error(web: Web, monkeypatch: pytest.MonkeyPatch,
                                                                    answer: object) -> None:
    feed, clock = FEEDS["who_news"], [NOW]
    monkeypatch.setattr(updates, "_now", lambda: clock[0])
    first = _news((1, 1), (2, 50)), _news((3, 100), (4, 200)), _news((5, 300), (6, 362), (7, 400))
    assert _who_pages(web, *first) == ["n1", "n2", "n3", "n4", "n5", "n6"]
    clock[0] += timedelta(days=5)
    # n2 left the first page although that page reaches further back; n6 is more than a year old by now.
    assert _who_pages(web, _news((1, 1), (8, 60)), answer) == ["n1", "n8", "n3", "n4", "n5"]
    assert len(web.requests) == 2, "the pages behind a failed one wait for the next check"
    assert not updates.state(feed).failed and updates.state(feed).checked == clock[0] and not updates.due(feed)
    assert _who_pages(web, _news((1, 1), (8, 60)), _news((3, 100), (7, 400))) == ["n1", "n8", "n3"]


def test_the_first_page_decides_whether_the_check_is_good(web: Web) -> None:
    before = _who_pages(web, _news((1, 1)), _news((2, 100), (3, 400)))
    assert _who_pages(web, httpx.Response(503), _news((4, 50))) == before == ["n1", "n2"]
    assert updates.state(FEEDS["who_news"]).failed and len(web.requests) == 1


def test_slow_later_pages_are_given_up(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updates, "TOTAL_SECONDS", -1)
    monkeypatch.setattr(updates, "_fetch", lambda url: web.answers[url])
    assert _who_pages(web, _news((1, 1)), _news((2, 100))) == ["n1"]


# --- one entry per source id -------------------------------------------------------------------------------------

def test_a_duplicate_is_one_entry_with_the_later_date(web: Web) -> None:
    later = "Thu, 17 Dec 2026 10:00:00 +0100"
    found = _ecdc(web, ("Old", PAGE, DAY), ("New", PAGE, later))
    assert [i.title for i in found] == ["New"]


def test_a_corrected_title_replaces_the_old_one_and_says_so_until_it_leaves(web: Web) -> None:
    assert _ecdc(web, ("Three cases", PAGE, DAY))[0].note == ""
    for _ in range(2):
        found = _ecdc(web, ("Two cases", PAGE, DAY))
        assert [(i.title, i.note) for i in found] == [("Two cases", updates.TITLE_CHANGED)]


def test_a_withdrawn_application_replaces_the_entry_of_the_same_medicine(web: Web) -> None:
    page = "https://www.ema.europa.eu/en/medicines/human/EPAR/x"
    web.answers[FEEDS["ema_new"].url] = _rss(("X, Status: Opinion", page, DAY))
    web.answers[FEEDS["ema_withdrawn"].url] = _rss(("X, Status: Application withdrawn", page, DAY))
    updates.refresh(FEEDS["ema_new"])
    updates.refresh(FEEDS["ema_withdrawn"])
    assert [(i.title, i.note) for i in updates.items()] == [("X, Status: Application withdrawn", updates.WITHDRAWN)]


def test_an_entry_the_source_took_away_is_gone(web: Web) -> None:
    _ecdc(web, ("A", PAGE, DAY), ("B", PAGE + "b", DAY))
    assert [i.title for i in _ecdc(web, ("A", PAGE, DAY))] == ["A"]


# --- failures keep the last list ---------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    httpx.Response(503), httpx.Response(302, headers={"location": "https://evil.example/"}), httpx.ConnectError("x"),
    b"", b"<html><body>Maintenance</body></html>", b"<rss><channel><item><title>cut", b"\xff\xfe\x00broken",
    _rss(), _rss(("no date or link", "", "")),
    b'<!DOCTYPE r [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><rss><channel><item><title>&b;</title></item></channel></rss>',
    b'<!DOCTYPE r [<!ENTITY a SYSTEM "file:///etc/passwd">]><rss><channel><item><title>&a;</title></item></channel></rss>',
    b"<rss><channel>" + b" " * (updates.MAX_BYTES + 1) + b"</channel></rss>",
    b"<rss><channel>" + b"<a>" * 400_000 + b"</a>" * 400_000 + b"</channel></rss>",
], ids=["503", "redirect", "down", "empty", "html", "cut", "bytes", "no-items", "no-link", "bomb", "file", "huge", "deep"])
def test_a_bad_rss_answer_keeps_the_last_list(web: Web, answer: object, monkeypatch: pytest.MonkeyPatch) -> None:
    feed = FEEDS["ecdc_news"]
    updates.refresh(feed)
    before = updates.state(feed)
    monkeypatch.setattr(updates, "_now", lambda: NOW + timedelta(hours=12))
    web.answers[feed.url] = answer
    updates.refresh(feed)
    after = updates.state(feed)
    assert after.items == before.items and after.checked == NOW and after.failed
    assert all("evil" not in str(r.url) for r in web.requests)


@pytest.mark.parametrize("answer", [b"[]", b"null", b'{"value": 5}', b'{"value": [1, null, {"Title": 4}]}', b"{",
                                    b"[" * 200_000, b'{"value": []}'],
                         ids=["list", "null", "number", "bad-rows", "cut", "deep", "no-rows"])
@pytest.mark.parametrize("key", ["who_outbreaks", "who_news", "trials"])
def test_a_bad_json_answer_keeps_the_last_list(web: Web, key: str, answer: bytes) -> None:
    feed = FEEDS[key]
    updates.refresh(feed)
    before = updates.state(feed).items
    web.answers[feed.url] = answer.replace(b"value", b"studies") if key == "trials" else answer
    updates.refresh(feed)
    assert updates.state(feed).items == before and updates.state(feed).failed


def test_an_empty_list_of_withdrawn_applications_is_an_answer(web: Web) -> None:
    feed = FEEDS["ema_withdrawn"]
    updates.refresh(feed)
    web.answers[feed.url] = _rss()
    updates.refresh(feed)
    assert updates.state(feed).items == () and not updates.state(feed).failed


def test_a_slow_source_is_given_up(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    class Drip(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(200):
                time.sleep(0.02)
                yield b" "

    monkeypatch.setattr(updates, "TOTAL_SECONDS", 0.1)
    web.answers[FEEDS["ecdc_news"].url] = httpx.Response(200, stream=Drip())
    started = time.monotonic()
    updates.refresh(FEEDS["ecdc_news"])
    assert updates.state(FEEDS["ecdc_news"]).failed and time.monotonic() - started < 2


def test_one_bad_entry_does_not_lose_the_others(web: Web) -> None:
    found = _ecdc(web, ("Good", PAGE, DAY), ("", PAGE + "b", DAY), ("Bad date", PAGE + "c", "yesterday"))
    assert [(i.title, i.published is None) for i in found] == [("Good", False), ("Bad date", True)]


# --- hostile text ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("link", [
    "http://www.ecdc.europa.eu/en/a", "https://evil.example/a", "https://www.ecdc.europa.eu.evil.example/a",
    "https://www.ecdc.europa.eu" + "@evil.example/a", "https://www.ecdc.europa.eu:8443/a", "javascript:alert(1)",
    "//www.ecdc.europa.eu/a", "https://[bad/a", "https://ecdc.europa.eu/a", "https://evil.example\\" + "@www.ecdc.europa.eu/"])
def test_only_https_links_to_the_sources_own_host(web: Web, link: str) -> None:
    found = _ecdc(web, ("Good", PAGE, DAY), ("Bad", link, DAY))
    assert [i.title for i in found] == ["Good"]


def test_a_link_cannot_break_out_of_the_page(web: Web) -> None:
    found = _ecdc(web, ("Good", "https://www.ecdc.europa.eu/en/a)[x](https://evil.example/ &lt;b&gt;\"", DAY))
    assert not set(' ()<>[]"\\') & set(found[0].url)


def test_ids_that_would_change_the_link_are_dropped(web: Web) -> None:
    rows = [{"DonId": "../../x", "Title": "Bad", "PublicationDateAndTime": "2026-12-20T16:27:18Z"},
            {"DonId": "2026-DON1", "Title": "Good", "PublicationDateAndTime": "2026-12-20T16:27:18Z"},
            {"DonId": "DON588", "Title": "No year", "PublicationDateAndTime": "2025-11-21T19:00:00Z"}]  # WHO's own address
    web.answers[FEEDS["who_outbreaks"].url] = json.dumps({"value": rows}).encode()
    updates.refresh(FEEDS["who_outbreaks"])
    assert [i.title for i in updates.items()] == ["Good", "No year"]


def test_control_and_direction_characters_go_and_long_titles_are_cut(web: Web) -> None:
    found = _ecdc(web, ("A\u202e\u200b\n  B" + "c" * 5000, PAGE, DAY))
    assert found[0].title.startswith("A Bc") and len(found[0].title) <= updates.MAX_TITLE


def test_no_more_than_the_limit_of_entries(web: Web) -> None:
    assert len(_ecdc(web, *((f"T{n}", f"{PAGE}{n}", DAY) for n in range(500)))) == updates.MAX_ITEMS


def test_a_date_in_the_future_is_no_date(web: Web) -> None:
    assert _ecdc(web, ("A", PAGE, "Fri, 31 Dec 9999 23:59:59 +0000"))[0].published is None


# --- what is sent ------------------------------------------------------------------------------------------------

def test_only_fixed_addresses_and_nothing_about_us_or_a_visitor(web: Web) -> None:
    _all()
    assert {str(r.url) for r in web.requests} == {f.url for f in updates.FEEDS} | {
        FEEDS["who_news"].more[0], updates.TRIALS_VERSION_URL, updates.HISTORY.url}
    for request in web.requests:
        assert request.method == "GET" and request.url.scheme == "https" and not request.content
        assert set(request.headers) == {"host", "accept", "accept-encoding", "connection", "user-agent"}
        assert request.headers["user-agent"] == updates.USER_AGENT and "mao" not in updates.USER_AGENT.lower()


# --- the clock ---------------------------------------------------------------------------------------------------

def test_a_feed_is_due_every_twelve_hours_and_an_hour_after_a_failure(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    feed = FEEDS["ecdc_news"]
    clock = [NOW]
    monkeypatch.setattr(updates, "_now", lambda: clock[0])
    assert updates.due(feed)
    updates.refresh(feed)
    clock[0] += timedelta(hours=11)
    assert not updates.due(feed)
    clock[0] += timedelta(hours=1)
    assert updates.due(feed)
    web.answers[feed.url] = httpx.Response(500)
    updates.refresh(feed)
    assert not updates.due(feed)
    clock[0] += timedelta(hours=1)
    assert updates.due(feed)


def test_a_list_is_old_after_a_day(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    feed = FEEDS["ecdc_news"]
    updates.refresh(feed)
    assert not updates.is_old(feed)
    monkeypatch.setattr(updates, "_now", lambda: NOW + timedelta(hours=25))
    assert updates.is_old(feed)


def test_starting_twice_asks_each_source_once(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updates, "_threads", {})
    for _ in range(5):
        updates.start()
    assert updates.wait(10)
    assert len(web.requests) == len(updates.FEEDS) + 3
    updates.start()
    time.sleep(0.1)
    assert len(web.requests) == len(updates.FEEDS) + 3


def test_a_source_that_hangs_holds_nobody_longer_than_the_first_second(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    monkeypatch.setattr(updates, "_threads", {})
    monkeypatch.setattr(updates, "_began", 0.0)
    monkeypatch.setattr(updates, "refresh", lambda feed: release.wait(10))
    started = time.monotonic()
    try:
        updates.start()
        assert updates.running() == {*FEEDS, updates.HISTORY.key}
        for _ in range(5):  # five runs of the page, or five visitors
            updates.start()
            assert not updates.wait(0.3)
        assert time.monotonic() - started < 0.6
    finally:
        release.set()
    for thread in updates._threads.values():
        thread.join(5)
    assert not updates.running()


@pytest.mark.parametrize(("title", "infection"), [
    ("World AIDS Day 2026", True), ("HIV/AIDS in Europe", True), ("Hearing aids for older adults with dementia", False),
    ("Decision aids in stroke care", False)])
def test_aids_the_illness_and_aids_the_tools(web: Web, title: str, infection: bool) -> None:
    assert ("Infections" in _ecdc(web, (title, PAGE, DAY))[0].topics) is infection


@pytest.mark.parametrize(("title", "topics"), [  # titles of 2026-12-26; one that misled the first word list, and its like
    ("Patient safety at the heart of forthcoming WHO asthma guidelines", ()),
    ("Heart of the matter: new strategy", ()),
    ("New medicine for heart failure", ("Heart and blood vessels", "Medicines")),
    ("Women's heart health", ("Heart and blood vessels",)),
    ("Bangladesh and India ban toxic pesticide to boost suicide prevention and brain health", ("Mental health",)),
    ("WHO urges shift from institutional to community-based mental health care", ("Mental health",)),
    ("Global experimental and environmental fundamentals", ()),
    ("New WHO guidelines: up to 45% of dementia risk could be prevented or delayed", ("Brain and nerves",)),
    ("Brain tumours in children", ("Brain and nerves", "Cancer")),
    ("Eritrea eliminates trachoma: a major public health milestone", ("Infections",)),
    ("Global forum takes stock of progress on new TB vaccines for adults", ("Infections", "Vaccines")),
    ("EMA business hours over holiday period", ())])
def test_the_topics_of_a_title(title: str, topics: tuple[str, ...]) -> None:
    assert updates._item(FEEDS["ecdc_news"], id="1", title=title, url=PAGE, published=NOW).topics == topics


def test_an_unexpected_error_is_a_failed_check_and_not_a_lost_thread(web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    web.answers[FEEDS["ecdc_news"].url] = RuntimeError("unexpected")
    updates.refresh(FEEDS["ecdc_news"])
    assert updates.state(FEEDS["ecdc_news"]).failed
