"""What an entry says beyond its title: the source's own words, the facts of a trial, a change that is proven, one event."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from mao import medical_updates as updates
from tests.medical_updates.test_feeds import DAY, FEEDS, NOW, PAGE, Web, web  # noqa: F401 - web is a fixture
from tests.medical_updates.test_history import _run, clock  # noqa: F401 - clock is a fixture

# --- the source's own words --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("given", "shown"), [
    ("<p>Researchers have&nbsp;found <b>antibodies</b> in five samples.&nbsp;</p>", "Researchers have found antibodies in five samples."),
    ("  EMA has recommended a medicine for adults with sclerosing…,   Figures   of the meeting…", "EMA has recommended a medicine for adults with sclerosing…"),
    ("It met in December.Ambelvist is new.", "It met in December. Ambelvist is new."),
    ("A title", ""), ("a  TITLE.", ""), ("", ""), (None, ""), ("Short.", ""), ("It has been another remarkable…,  This gives us", ""),
    ("One two three four five six seven eight nine ten. " + "word " * 60, "One two three four five six seven eight nine ten. …"),
    ("word " * 60, " ".join(["word"] * 50) + "…")])
def test_an_extract_is_the_sources_words_and_at_most_fifty(given: object, shown: str) -> None:
    assert updates._extract(given, "A title") == shown
    assert len(shown.split()) <= 51


def test_a_sentence_does_not_end_at_an_initial_or_a_number() -> None:
    text = "Minister J.P. Nadda and Dr. Lee reported 10.8 cases for every person in the whole of the country today. " + "More " * 50
    assert updates._extract(text, "x").endswith("country today. …")


def _description(web: Web, key: str, title: str, text: str) -> updates.Item:  # noqa: F811
    link = PAGE if key.startswith("ecdc") else "https://www.ema.europa.eu/en/news/a"
    web.answers[FEEDS[key].url] = (f"<rss version='2.0'><channel><title>x</title><item><title>{title}</title><link>{link}</link>"
                                   f"<description>{text}</description><pubDate>{DAY}</pubDate></item></channel></rss>").encode()
    updates.refresh(FEEDS[key])
    return updates.state(FEEDS[key]).items[0]


def test_ema_and_ecdc_entries_carry_the_description_of_the_feed(web: Web) -> None:  # noqa: F811
    words = "Researchers have found antibodies in five samples from blood donors."
    assert _description(web, "ecdc_news", "Shamonda", f"&lt;p&gt;{words}&lt;/p&gt;").text == words
    assert _description(web, "ema_news", "News", words).text == words
    title = "Human medicines (EPAR): Xyz, Status: Opinion"
    assert _description(web, "ema_new", title, title).text == "", "EMA repeats the title there"


def test_an_outbreak_notice_carries_whos_summary_and_who_news_has_none(web: Web) -> None:  # noqa: F811
    row = {"DonId": "2026-DON638", "Title": "MERS - China", "PublicationDateAndTime": "2026-12-20T16:27:18Z",
           "Summary": "<p>On 18 December 2026, China notified WHO of three confirmed cases.</p>"}
    web.answers[FEEDS["who_outbreaks"].url] = json.dumps({"value": [row]}).encode()
    updates.refresh(FEEDS["who_outbreaks"])
    assert updates.state(FEEDS["who_outbreaks"]).items[0].text == "On 18 December 2026, China notified WHO of three confirmed cases."
    assert "Summary" in FEEDS["who_outbreaks"].url
    updates.refresh(FEEDS["who_news"])
    assert not any(item.text for item in updates.state(FEEDS["who_news"]).items)


# --- trials ------------------------------------------------------------------------------------------------------

def _study(changed: str = "2026-12-22", status: str = "RECRUITING", sites: int = 2, results: str = "", **eligibility: object) -> dict:
    return {"protocolSection": {
        "identificationModule": {"nctId": "NCT00000001", "briefTitle": "A stroke trial"},
        "statusModule": {"overallStatus": status, "studyFirstPostDateStruct": {"date": "2025-01-01"},
                         "lastUpdatePostDateStruct": {"date": changed}} | ({"resultsFirstPostDateStruct": {"date": results}} if results else {}),
        "descriptionModule": {"briefSummary": "This study tests whether a new drug prevents a second stroke in adults."},
        "eligibilityModule": {"sex": "ALL", "minimumAge": "18 Years", "maximumAge": "80 Years", "healthyVolunteers": False} | eligibility,
        "contactsLocationsModule": {"locations": [{"country": "France"}] * sites}}}


def _trial(web: Web, **study: object) -> updates.Item:  # noqa: F811
    web.answers[FEEDS["trials"].url] = json.dumps({"studies": [_study(**study)]}).encode()
    updates.refresh(FEEDS["trials"])
    return next(item for item in updates.items() if item.id == "NCT00000001")


def test_a_trial_says_its_purpose_and_who_can_take_part(web: Web) -> None:  # noqa: F811
    trial = _trial(web)
    assert trial.text == "This study tests whether a new drug prevents a second stroke in adults."
    assert trial.who == "all sexes, 18 Years to 80 Years, no healthy volunteers"
    assert (trial.sites, trial.results) == (2, None)
    for name in ("BriefSummary", "Sex", "MinimumAge", "MaximumAge", "HealthyVolunteers", "ResultsFirstPostDate"):
        assert name in FEEDS["trials"].url


@pytest.mark.parametrize(("given", "who"), [
    ({"sex": "FEMALE", "maximumAge": None, "healthyVolunteers": True}, "women only, 18 Years or older, healthy volunteers too"),
    ({"sex": "MALE", "minimumAge": None}, "men only, up to 80 Years, no healthy volunteers"),
    ({"minimumAge": None, "maximumAge": None, "healthyVolunteers": None}, "all sexes, any age"),
    ({"sex": "<b>", "minimumAge": "[x](y)", "maximumAge": 7, "healthyVolunteers": "no"}, "")])
def test_who_can_take_part_is_written_from_fixed_words(web: Web, given: dict, who: str) -> None:  # noqa: F811
    assert _trial(web, **given).who == who


def test_a_change_is_said_only_when_an_earlier_record_proves_it(web: Web) -> None:  # noqa: F811
    assert updates.changes(_trial(web, status="NOT_YET_RECRUITING")) == ()
    after = _trial(web, changed="2026-12-24", status="RECRUITING", sites=5)
    assert updates.changes(after) == ("Status: Not yet recruiting, now Recruiting", "Sites: 2, now 5")
    assert after.was.changed.date().isoformat() == "2026-12-22"
    assert updates.changes(_trial(web, changed="2026-12-24", status="RECRUITING", sites=5)) == updates.changes(after), "read again"
    assert updates.changes(_trial(web, changed="2026-12-25", status="RECRUITING", sites=5)) == (), "another change, of something else"


def test_completed_and_results_posted_are_two_things(web: Web) -> None:  # noqa: F811
    _trial(web)
    assert updates.changes(_trial(web, changed="2026-12-23", status="COMPLETED")) == ("Status: Recruiting, now Completed",)
    done = _trial(web, changed="2026-12-24", status="COMPLETED", results="2026-12-24")
    assert updates.changes(done) == ("Results posted",) and done.results.isoformat() == "2026-12-24"


def test_an_earlier_record_that_lacks_a_fact_proves_nothing_about_it() -> None:
    now = updates.Item("NCT1", "t", "u", "ClinicalTrials.gov", "Changed trial", NOW, NOW, status="Recruiting", sites=3)
    assert updates.changes(replace(now, was=updates.Was(NOW - timedelta(days=1), "", None, None))) == ()


def test_the_job_keeps_the_earlier_record_and_no_text(web: Web, clock, tmp_path: Path) -> None:  # noqa: F811
    web.answers[FEEDS["trials"].url] = json.dumps({"studies": [_study(sites=0)]}).encode()
    row = _run(tmp_path, first=True)["NCT00000001"]
    assert row["sites"] == 0 and "was" not in row and row["who"].startswith("all sexes")
    clock[0] += timedelta(days=1)
    web.answers[FEEDS["trials"].url] = json.dumps({"studies": [_study("2026-12-26", "COMPLETED", 4, "2026-12-26")]}).encode()
    row = _run(tmp_path)["NCT00000001"]
    assert row["was"] == ["2026-12-22T00:00:00Z", "Recruiting", 0, ""] and row["results"] == "2026-12-26"
    assert _run(tmp_path)["NCT00000001"] == row, "the file reads back as it is written"
    assert "prevents a second stroke" not in (tmp_path / "history.json").read_text(encoding="utf-8")
    web.answers[updates.HISTORY.url] = (tmp_path / "history.json").read_bytes()
    updates._states.clear()
    for feed in (FEEDS["trials"], updates.HISTORY):
        updates.refresh(feed)
    trial = next(i for i in updates.items() if i.id == "NCT00000001")
    assert updates.changes(trial) == ("Status: Recruiting, now Completed", "Sites: 0, now 4", "Results posted")


def test_a_newer_record_in_the_file_is_not_an_earlier_one(web: Web) -> None:  # noqa: F811
    live = _trial(web)
    newer = replace(live, changed=live.changed + timedelta(days=2), status="Completed", text="", was=None)
    joined = updates._joined(live, newer)
    assert joined.status == "Completed" and joined.text == live.text and updates.changes(joined) == ()


@pytest.mark.parametrize("bad", [{"who": "call us"}, {"sites": "4"}, {"sites": True}, {"sites": -1}, {"results": "soon"},
                                 {"was": ["2026-12-22T00:00:00Z", "Cured", 1, ""]}, {"was": ["2026-12-22T00:00:00Z"]},
                                 {"was": ["never", "Recruiting", 1, ""]}])
def test_a_trial_fact_in_the_file_that_we_would_not_write_is_refused(bad: dict) -> None:
    row = {"id": "NCT1", "title": "t", "url": "https://clinicaltrials.gov/study/NCT1", "source": "ClinicalTrials.gov",
           "kind": "Changed trial", "first_seen": "2026-12-20", "last_seen": "2026-12-26"}
    assert updates._kept(row) and updates._kept(row | bad) is None


# --- most relevant -----------------------------------------------------------------------------------------------

def _entry(title: str, day: str = "2026-12-20", kind: str = "News", source: str = "WHO") -> updates.Item:
    feed = {"WHO": FEEDS["who_news"], "EMA": FEEDS["ema_news"], "ECDC": FEEDS["ecdc_news"]}[source]
    host = updates.urlsplit(feed.url).netloc
    when = datetime.fromisoformat(f"{day}T12:00:00+00:00")
    return updates._item(feed, id=title + day, title=title, url=f"https://{host}/x", kind=kind, published=when)


def _events(*items: updates.Item) -> list[list[str]]:
    return [[item.title for item in event] for event in updates.events(items, NOW)]


DON, OPINION = "Outbreak notice", "New medicine or opinion"
EBOLA = "Ebola disease caused by Bundibugyo virus- Democratic Republic of the Congo"


def test_notices_on_one_outbreak_stand_together_with_the_newest_notice_first() -> None:
    urgent = "WHO chief ends stay in DR Congo with urgent appeal for peace to stop Ebola"
    found = _events(_entry(EBOLA, "2026-12-04", DON), _entry(EBOLA, "2026-12-18", DON), _entry(urgent, "2026-12-20"),
                    _entry("Ebola disease: Multi-country outbreak 2026", "2026-12-04", source="ECDC"))
    assert len(found) == 1 and found[0][0] == EBOLA and len(found[0]) == 4


MERS = "Middle East respiratory syndrome (MERS) - "
TAG = "Statement of the WHO Technical Advisory Group on Virus Evolution (TAG-VE) on MERS-Coronavirus"


def test_a_statement_on_the_disease_of_the_one_recent_outbreak_joins_it() -> None:
    statement = _entry(TAG, "2026-12-24", "Statement")
    assert _events(_entry(MERS + "China", "2026-12-20", DON), statement) == [[MERS + "China", TAG]]
    assert len(_events(_entry(MERS + "China", "2026-12-20", DON), _entry(MERS + "Qatar", "2026-12-19", DON), statement)) == 3, "which one?"
    assert len(_events(_entry(MERS + "China", "2026-12-01", DON), statement)) == 2, "too long ago"
    assert len(_events(_entry(MERS + "China", "2026-12-20", DON), _entry(TAG, "2026-12-18", "Statement"))) == 2, "before the notice"


@pytest.mark.parametrize(("one", "other"), [
    (("Middle East respiratory syndrome (MERS) - China", DON), ("Middle East respiratory syndrome (MERS) – Qatar", DON)),
    (("Mpox clade Ia, Germany", DON), ("Mpox vaccine study in Kenya starts", "News")),
    (("Malaria - Ethiopia", DON), ("Bhutan certified malaria-free by WHO", "News release")),
    (("Bhutan certified malaria-free by WHO", "News release"), ("Malaria gains under pressure as disease changes", "News release")),
    (("Human medicines European public assessment report (EPAR): Ifinwil, eflornithine, Status: Application withdrawn", "Withdrawn application"),
     ("Human medicines European public assessment report (EPAR): Viokat, diazoxide, Status: Application withdrawn", "Withdrawn application"))])
def test_different_events_stay_apart(one: tuple[str, str], other: tuple[str, str]) -> None:
    source = "EMA" if "EPAR" in one[0] else "WHO"
    assert len(_events(*(_entry(title, kind=kind, source=source) for title, kind in (one, other)))) == 2


def test_the_opinions_of_one_ema_meeting_are_one_event_led_by_its_highlights() -> None:
    lead = "Meeting highlights from the Committee for Medicinal Products for Human Use (CHMP) 7-10 December 2026"
    epar = [_entry(f"Human medicines European public assessment report (EPAR): {n}, Status: Opinion", "2026-12-11", OPINION, "EMA") for n in "AB"]
    found = _events(*epar, _entry(lead, "2026-12-11", source="EMA"),
                    _entry("New medicine for rare bile duct disease recommended for authorisation", "2026-12-11", source="EMA"))
    assert len(found) == 1 and found[0][0] == lead and len(found[0]) == 4


def test_the_same_news_from_two_sources_or_two_days_is_one_event() -> None:
    report = "Multi-agency report emphasises need for sustained action on antimicrobial use to tackle resistance"
    assert len(_events(_entry(report, source="EMA"), _entry(report, source="ECDC"))) == 1
    assert len(_events(_entry("Update to COVID-19 vaccine composition", "2026-12-23"),
                       _entry("Statement on the antigen composition of COVID-19 vaccines", "2026-12-21", "Statement"))) == 1


@pytest.mark.parametrize("title", [
    "EMA business hours over holiday period", "Evaluation of WHO's contribution to stroke care in Armenia",
    "Statement by WHO Director-General after meeting Ugandan Vice President on Ebola",
    "WHO Director-General returns to the Congo to fight Ebola", "María Lamas nominated as new Executive Director of EMA",
    "Call for expressions of interest for the Pharmacovigilance Risk Assessment Committee (PRAC)",
    "EMA Management Board: highlights of December 2026 meeting on medicines", "Executive Director speech on vaccines",
    "WHO’s Global Public Health Intelligence Activities – 2025", "WHO redesignates Institut Pasteur as a Collaborating Centre for Salmonella"])
@pytest.mark.parametrize("kind", ["News", "Statement", DON])
def test_office_news_is_never_among_the_most_relevant(title: str, kind: str) -> None:
    assert _events(_entry(title, kind=kind)) == []


def test_the_order_is_safety_outbreaks_medicines_then_topics_and_the_number_is_eight() -> None:
    news = [_entry(f"{word} study finds something new", f"2026-12-{day}") for word, day in
            (("Stroke", 25), ("Cancer", 24), ("Dementia", 23), ("Measles", 22), ("Hepatitis", 21), ("Epilepsy", 20))]
    outbreaks = [_entry(f"{name} - {place}", f"2026-12-1{n}", DON) for n, (name, place) in
                 enumerate((("Cholera", "Kenya"), ("Measles", "Peru"), ("Dengue", "India"), ("Plague", "China")))]
    medicine = _entry("EMA recommends first medicine for a rare disease", "2026-12-05", source="EMA")
    safety = _entry("Medical product alert: falsified medicines", "2026-12-01")
    found = _events(*news, *outbreaks, medicine, safety)
    assert [e[0] for e in found] == [safety.title, "Plague - China", "Dengue - India", "Measles - Peru", "Cholera - Kenya",
                                     medicine.title, news[0].title, news[1].title]


def test_an_event_with_more_notices_is_chosen_before_a_newer_one() -> None:
    newer = [_entry(f"{name} - Kenya", f"2026-12-2{n}", DON) for n, name in enumerate(("Cholera", "Measles", "Dengue", "Plague", "Zika"))]
    news = [_entry(f"{word} study finds something new", "2026-12-24") for word in ("Stroke", "Cancer", "Dementia", "Hepatitis")]
    found = _events(*newer, *news, _entry(EBOLA, "2026-12-18", DON), _entry(EBOLA, "2026-12-04", DON))
    assert [EBOLA, EBOLA] in found and ["Cholera - Kenya"] not in found and len(found) == 8


def test_places_left_free_go_to_the_next_best_and_old_or_plain_news_is_out() -> None:
    outbreaks = [_entry(f"{name} - Kenya", kind=DON) for name in ("Cholera", "Measles", "Dengue", "Plague", "Zika", "Mpox")]
    assert len(_events(*outbreaks)) == 6
    assert _events(_entry("Stroke study", "2026-11-20"), _entry("Road safety leaders gather", "2026-12-20")) == []
