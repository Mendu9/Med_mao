"""Medical updates: new titles from WHO, EMA, ECDC and ClinicalTrials.gov, read from their own feeds (owner, 2026-12-26).

Only fixed addresses are asked, every 12 hours, and nothing from a visitor is ever sent. The lists live in this process's
memory and are read by `app/medical_updates.py` alone: no search and no answer sees them (tests/medical_updates).

Older entries: WHO's own list goes back far enough, so we read its last year of news and its last 100 outbreak notices there.
For EMA, ECDC and ClinicalTrials.gov a job on GitHub (scripts/keep_updates_history.py) keeps older entries and earlier titles
in one file. It is read here like one more source, with the same limits and the same distrust, and only adds to what the
sources themselves say.

What a feed says is untrusted: it is kept as plain text of limited length, a link is kept only when it is https on the
source's own host, and an answer that is late, large, redirected or not what we expect leaves the last list in place.
"""
from __future__ import annotations

import html
import json
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

import defusedxml.ElementTree as SafeET
import httpx

#: Generic: nothing about the project, a person or an account.
USER_AGENT = "Mozilla/5.0 (compatible; feed-reader/1.0)"
EVERY = timedelta(hours=12)
RETRY_AFTER = timedelta(hours=1)
OLD_AFTER = timedelta(hours=24)
TIMEOUT_SECONDS = 10.0
#: Wall-clock bound on one answer, whatever pace the server sends at.
TOTAL_SECONDS = 20.0
MAX_BYTES = 3_000_000
MAX_ITEMS = 100  # of one answer; WHO gives no more either
NEWS_BACK = timedelta(days=365)
MAX_TITLE = 300
MAX_WORDS = 50  # of a source's own text
MAX_HISTORY_BYTES = 2_000_000  # the job never writes a larger file; MAX_BYTES is where reading stops
MAX_HISTORY = 20_000

TITLE_CHANGED = "The source changed this title after we first read it."
WITHDRAWN = "Application withdrawn, says the source."

#: Our own labels, from words of the title and, for a trial, of its conditions.
TOPICS: dict[str, re.Pattern[str]] = {name: re.compile(rf"\b(?:{words})", re.IGNORECASE) for name, words in {
    "Brain and nerves": r"brain(?! health)|neuro(?!endocrine|blastoma)|dementia|alzheimer|parkinson|stroke|epilep|seizure|multiple sclerosis|migraine|mening"
                        r"|encephal|cognitive|cerebr|intracerebr|intracranial|lewy|frontotempor|supranuclear|corticobasal|huntington"
                        r"|dravet|lennox|aphasia|hemi-?spatial|hemipleg|hemipar|rem sleep|deliri|motor neuron|amyotroph",
    "Mental health": r"mental (?:health|well-?being|illness|disorder)|suicid|depressi(?:on|ve)|anxiety|psychiatr|schizophren",
    "Heart and blood vessels": r"heart\b(?! of\b)|cardi|coronary|atrial|(?<!ocular )hypertens|blood pressure|vascular|thrombo|embolism|aneurysm|stroke"
                               r"|myocard|n?stemi\b|minoca|infarct|angina|carotid|aortic|ventricular (?:tachy|fibril|arrhyth)|tachycard|arrhythm"
                               r"|atheroscler|peripheral arter|(?:pre-?)?eclampsi|hf[pr]ef\b|blood clot|vte\b|(?-i:AF)\b",
    "Infections": r"infect|virus|viral|influenza|flu\b|covid|ebola|mpox|cholera|dengue|chikungunya|zika|malaria|measles|polio"
                  r"|tubercul|hiv\b|(?-i:AIDS)\b|hepatitis|mers\b|salmonell|shigell|fever|nipah|antimicrobial|antibiotic|outbreak"
                  r"|plague|anthrax|diphtheria|mening|sars|tb\b|rsv\b|marburg|bundibugyo|hantavir|syphilis|gonorrh|trachoma|leprosy|rabies",
    "Vaccines": r"vaccin|immuni[sz]",
    "Cancer": r"cancer|tumou?r|carcinoma|leuka?emia|lymphoma|melanoma|oncolog",
    "Medicines": r"medicin|\bEPAR|drug|pharmac|opinion",
}.items()}

STATUSES = {
    "NOT_YET_RECRUITING": "Not yet recruiting", "RECRUITING": "Recruiting", "ENROLLING_BY_INVITATION": "Enrolling by invitation",
    "ACTIVE_NOT_RECRUITING": "Active, not recruiting", "COMPLETED": "Completed", "SUSPENDED": "Suspended",
    "TERMINATED": "Stopped early", "WITHDRAWN": "Withdrawn before anyone took part", "UNKNOWN": "Status unknown"}
_EVENT = re.compile(r"\d{4}-\d\d(-\d\d)?", re.ASCII)
_WHO_KINDS = {"Statement", "News release", "Departmental update", "Note for Media", "Feature story", "Joint News Release"}


@dataclass(frozen=True)
class Was:
    """The record of a trial before its last change, as far as we read it: None or "" is not known."""
    changed: datetime
    status: str
    sites: int | None
    results: date | None


@dataclass(frozen=True)
class Item:
    id: str
    title: str
    url: str
    source: str
    kind: str
    published: datetime | None
    changed: datetime | None = None
    event: str = ""
    status: str = ""
    countries: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    note: str = ""
    first_seen: date | None = None
    last_seen: date | None = None
    earlier: tuple[tuple[str, date], ...] = ()  # each earlier title, with the last day it was seen
    text: str = ""  # the source's own words; never in the history file
    who: str = ""  # who can take part in a trial, in fixed words
    sites: int | None = None  # of a trial; None: not read, and then `results` is not known either
    results: date | None = None  # when the results of a trial were posted
    was: Was | None = None

    @property
    def latest(self) -> datetime:
        return max((d for d in (self.published, self.changed) if d), default=datetime.min.replace(tzinfo=timezone.utc))

    @property
    def listed(self) -> datetime:
        """The date that orders the list: of a trial its last change, of anything else its publication."""
        return self.latest if self.source == "ClinicalTrials.gov" else self.published or self.latest


@dataclass(frozen=True)
class Feed:
    key: str
    source: str
    name: str
    url: str
    read: Callable[[Feed, bytes], Iterable[Item | None]]
    kind: str = ""
    note: str = ""
    may_be_empty: bool = False
    more: tuple[str, ...] = ()  # the pages with older entries, asked one after the other until NEWS_BACK


@dataclass(frozen=True)
class State:
    items: tuple[Item, ...] = ()
    checked: datetime | None = None  # the last good answer
    tried: datetime | None = None
    failed: bool = False
    data_date: datetime | None = None  # ClinicalTrials.gov asks for the date it processed its data to be shown


class Unusable(Exception):
    """The source gave no list we can use; the last one stays."""


# --- reading, one entry at a time --------------------------------------------------------------------------------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _text(value: object, most: int = MAX_TITLE) -> str:
    """Plain text on one line: no control, format or direction characters, no more than *most* characters."""
    if not isinstance(value, str):
        return ""
    spaced = "".join(" " if c.isspace() else c for c in value[:most * 10])
    line = " ".join("".join(c for c in spaced if not unicodedata.category(c).startswith("C")).split())
    return line if len(line) <= most else line[:most - 1] + "…"


_SENTENCE_END = re.compile(r"(?<=[^\W_]{3})[.!?](?=\s)")


def _extract(value: object, title: str) -> str:
    """At most MAX_WORDS of the source's own words, to the end of a sentence where there is one, with "…" for what we leave out.
    EMA joins pieces of its page with "…,": only the first is one text. A text that only repeats the title is none."""
    if not isinstance(value, str):
        return ""
    text = _text(html.unescape(re.sub(r"<[^>]*>", " ", value[:20_000])), 20_000)
    text = re.sub(r"…,.*", "…", text)
    text = re.sub(r"(?<=[^\W\d_]{3}[.!?])(?=[A-Z][a-z])", " ", text)  # EMA's list drops the space between two paragraphs
    words = text.split()
    if len(words) < 3 or (text.endswith("…") and len(words) < 8) or re.sub(r"\W", "", text).lower() == re.sub(r"\W", "", title).lower():
        return ""
    if len(words) <= MAX_WORDS:
        return _text(text, 600)
    text = " ".join(words[:MAX_WORDS])
    ends = [end.end() for end in _SENTENCE_END.finditer(text + " ") if len(text[:end.end()].split()) >= 8]
    return _text(f"{text[:ends[-1]]} …" if ends else f"{text}…", 600)


def _date(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        found = (datetime.fromisoformat(value.replace("Z", "+00:00")) if value[:4].isdigit()
                 else parsedate_to_datetime(value))
        found = found.replace(tzinfo=found.tzinfo or timezone.utc).astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError, IndexError):
        return None
    return found if found <= _now() + timedelta(days=2) else None


def _link(url: str, host: str) -> str:
    """*url* when it is https on *host*, with every character that could end a link written as a code; else nothing."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    if parts.scheme != "https" or parts.netloc != host or not url.isprintable() or len(url) > 1000:
        return ""
    return f"https://{host}{quote(parts.path, safe='/%-._~')}" + (f"?{quote(parts.query, safe='=&%-._~')}" if parts.query else "")


def _item(feed: Feed, *, id: str, title: object, url: str, about: str = "", text: object = "", **rest: Any) -> Item | None:
    title, link = _text(title), _link(url, urlsplit(feed.url).netloc)
    if not (id and title and link):
        return None
    topics = tuple(name for name, words in TOPICS.items() if words.search(f"{title} {about}"))
    return Item(id=id, title=title, url=link, source=feed.source, topics=topics, text=_extract(text, title), **({"kind": feed.kind, "note": feed.note} | rest))


def _rss(feed: Feed, body: bytes) -> Iterator[Item | None]:
    channel = SafeET.fromstring(body, forbid_dtd=True).find("channel")
    if channel is None:
        raise Unusable("no channel")
    for entry in channel.findall("item")[:MAX_ITEMS]:
        url = (entry.findtext("link") or "").strip()
        yield _item(feed, id=url, title=entry.findtext("title"), url=url, text=entry.findtext("description"),
                    published=_date((entry.findtext("pubDate") or "").strip()))


def _rows(body: bytes, name: str, most: int = MAX_ITEMS) -> list[dict[str, Any]]:
    data = json.loads(body)
    rows = data.get(name) if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise Unusable("no list")
    return [row for row in rows[:most] if isinstance(row, dict)]


def _outbreaks(feed: Feed, body: bytes) -> Iterator[Item | None]:
    for row in _rows(body, "value"):
        number = str(row.get("DonId"))
        if re.fullmatch(r"(\d{4}-)?DON\d{1,6}", number, re.ASCII):
            title = row.get("OverrideTitle") if row.get("UseOverrideTitle") is True and row.get("OverrideTitle") else row.get("Title")
            yield _item(feed, id=number, title=title, url=f"https://www.who.int/emergencies/disease-outbreak-news/item/{number}",
                        published=_date(row.get("PublicationDateAndTime")), changed=_date(row.get("LastModified")),
                        text=row.get("Summary"))


def _who_news(feed: Feed, body: bytes) -> Iterator[Item | None]:
    for row in _rows(body, "value"):
        page = row.get("ItemDefaultUrl")
        if isinstance(page, str) and page.startswith("/"):
            kind = row.get("NewsType")
            yield _item(feed, id=_text(row.get("Id")), title=row.get("Title"), url=f"https://www.who.int/news/item{page}",
                        published=_date(row.get("PublicationDateAndTime")),
                        kind=kind if isinstance(kind, str) and kind in _WHO_KINDS else "News")


def _part(record: object, *names: str) -> Any:
    """The value under *names*, or None where the record is not built as expected."""
    for name in names:
        record = record.get(name) if isinstance(record, dict) else None
    return record


_AGE = r"\d{1,3} (?:Year|Month|Week|Day|Hour|Minute)s?"
_SEXES = {"ALL": "all sexes", "FEMALE": "women only", "MALE": "men only"}
_HEALTHY = {True: ", healthy volunteers too", False: ", no healthy volunteers"}
_WHO_CAN = re.compile(rf"(?:{'|'.join(_SEXES.values())}), (?:any age|{_AGE} (?:to {_AGE}|or older)|up to {_AGE})"
                      rf"(?:{'|'.join(_HEALTHY.values())})?", re.ASCII)


def _who_can(study: object) -> str:
    """Sex, age and healthy volunteers, in fixed words; nothing when the record does not give the sex."""
    sex, low, high, healthy = (_part(study, "eligibilityModule", name) for name in ("sex", "minimumAge", "maximumAge", "healthyVolunteers"))
    low, high = (age if isinstance(age, str) and re.fullmatch(_AGE, age, re.ASCII) else "" for age in (low, high))
    age = f"{low} to {high}" if low and high else f"{low} or older" if low else f"up to {high}" if high else "any age"
    return f"{_SEXES[sex]}, {age}{_HEALTHY.get(healthy, '') if isinstance(healthy, bool) else ''}" if sex in ("ALL", "FEMALE", "MALE") else ""


def _day(value: object) -> date | None:
    found = _date(value)
    return found.date() if found else None


def _on_our_topics(trial: Item) -> bool:
    """Whether the title or a condition of *trial* names an illness of the brain, the heart or the blood vessels. The registry
    also finds a trial by the terms it adds itself: from the keyword "PD-1" of a cancer trial it makes "Parkinson Disease 4"."""
    return bool({"Brain and nerves", "Heart and blood vessels"} & set(trial.topics))


def _trials(feed: Feed, body: bytes) -> Iterator[Item | None]:
    for row in _rows(body, "studies"):
        study = row.get("protocolSection")
        number = str(_part(study, "identificationModule", "nctId"))
        if not re.fullmatch(r"NCT\d{8}", number, re.ASCII):
            continue
        posted, changed = (_date(_part(study, "statusModule", name, "date"))
                           for name in ("studyFirstPostDateStruct", "lastUpdatePostDateStruct"))
        start = _part(study, "statusModule", "startDateStruct", "date")
        places = _part(study, "contactsLocationsModule", "locations")
        countries = {_text(_part(place, "country"), 60) for place in places} if isinstance(places, list) else set()
        trial = _item(feed, id=number, title=_part(study, "identificationModule", "briefTitle"),
                      url=f"https://clinicaltrials.gov/study/{number}", published=posted, changed=changed,
                    kind="New trial" if posted and posted == changed else "Changed trial",
                    event=start if isinstance(start, str) and _EVENT.fullmatch(start) else "",
                    status=STATUSES.get(str(_part(study, "statusModule", "overallStatus")), ""),
                    countries=tuple(sorted(countries - {""})), who=_who_can(study), sites=len(places) if isinstance(places, list) else 0,
                    results=_day(_part(study, "statusModule", "resultsFirstPostDateStruct", "date")),
                    text=_part(study, "descriptionModule", "briefSummary"),
                    about=_text(" ".join(str(c) for c in _part(study, "conditionsModule", "conditions") or ()), 1000))
        if trial is None or _on_our_topics(trial):
            yield trial


# --- the sources (terms of reuse: README, "Medical updates") -----------------------------------------------------

def _who(name: str, *fields: str, skip: int = 0) -> str:
    return f"https://www.who.int/api/news/{name}?" + urlencode(
        {"$orderby": "PublicationDateAndTime desc", "$top": MAX_ITEMS, "$select": ",".join(fields)} | ({"$skip": skip} if skip else {}),
        quote_via=quote, safe="$,")


_WHO_NEWS = ("newsitems", "Id", "Title", "PublicationDateAndTime", "ItemDefaultUrl", "NewsType")


TRIALS_VERSION_URL = "https://clinicaltrials.gov/api/v2/version"
_CONDITIONS = ('dementia OR stroke OR "Parkinson disease" OR "multiple sclerosis" OR epilepsy OR "heart failure" OR '
               '"atrial fibrillation" OR "coronary artery disease" OR hypertension OR "venous thromboembolism"')

FEEDS: tuple[Feed, ...] = (
    Feed("who_outbreaks", "WHO", "WHO outbreak notices",
         _who("diseaseoutbreaknews", "DonId", "Title", "OverrideTitle", "UseOverrideTitle", "PublicationDateAndTime",
              "LastModified", "Summary"), _outbreaks, "Outbreak notice"),
    # Not www.who.int/rss-feeds/news-english.xml: on 2026-12-26 it answered, but with news of 2018 to 2020.
    Feed("who_news", "WHO", "WHO news", _who(*_WHO_NEWS), _who_news,
         more=tuple(_who(*_WHO_NEWS, skip=n * MAX_ITEMS) for n in range(1, 5))),
    Feed("ema_news", "EMA", "EMA news", "https://www.ema.europa.eu/en/news.xml", _rss, "News"),
    Feed("ema_new", "EMA", "EMA new medicines and opinions", "https://www.ema.europa.eu/en/new-human-medicine-new.xml", _rss,
         "New medicine or opinion", may_be_empty=True),
    Feed("ema_withdrawn", "EMA", "EMA withdrawn applications", "https://www.ema.europa.eu/en/withdrawn-applications.xml", _rss,
         "Withdrawn application", WITHDRAWN, may_be_empty=True),
    Feed("ecdc_news", "ECDC", "ECDC news", "https://www.ecdc.europa.eu/en/taxonomy/term/1307/feed", _rss, "News"),
    Feed("trials", "ClinicalTrials.gov", "ClinicalTrials.gov",
         "https://clinicaltrials.gov/api/v2/studies?" + urlencode({
             "query.cond": _CONDITIONS, "sort": "LastUpdatePostDate:desc", "pageSize": 50,
             "fields": "NCTId,BriefTitle,OverallStatus,StartDate,LastUpdatePostDate,StudyFirstPostDate,LocationCountry,Condition,"
                       "BriefSummary,Sex,MinimumAge,MaximumAge,HealthyVolunteers,ResultsFirstPostDate",
         }, quote_via=quote), _trials),
)


# --- the kept history --------------------------------------------------------------------------------------------

#: The sources in the file. Not WHO: its own list goes back far enough, so no copy is needed.
KEPT = tuple(feed for feed in FEEDS if feed.source != "WHO")
_KINDS = {feed.kind for feed in KEPT if feed.kind} | {"New trial", "Changed trial"}
_FEED_OF = {feed.source: feed for feed in KEPT}


def _was(value: object) -> Was | None:
    """The earlier record of a trial in the file; an error when it is not what the job writes."""
    if value is None:
        return None
    changed, status, sites, results = value
    if status not in {"", *STATUSES.values()} or not _count(sites) or not (when := _date(changed)):
        raise ValueError("not ours")
    return Was(when, status, sites, date.fromisoformat(results) if results else None)


def _count(value: object) -> bool:
    return value is None or (type(value) is int and 0 <= value < 100_000)


def _kept(row: dict[str, Any]) -> Item | None:
    """One entry of the file, or None unless every part of it is what the job writes: our own words only from our own lists,
    a link only to the source's own host, and everything else plain text."""
    try:
        words = {"kind": row["kind"], "status": row.get("status", ""), "note": row.get("note", "")}
        topics, countries = tuple(row.get("topics", [])), row.get("countries", [])
        if not (words["kind"] in _KINDS and words["status"] in {"", *STATUSES.values()} and set(topics) <= set(TOPICS)
                and words["note"] in {"", TITLE_CHANGED, WITHDRAWN} and isinstance(countries, list)
                and _count(row.get("sites")) and (not row.get("who") or _WHO_CAN.fullmatch(row["who"]))
                and (not row.get("event") or _EVENT.fullmatch(row["event"]))):
            return None
        item = _item(_FEED_OF[row["source"]], id=_text(row["id"], 1000), title=row["title"], url=row["url"],
                     published=_date(row.get("published")), changed=_date(row.get("changed")), event=row.get("event", ""),
                     countries=tuple(_text(c, 60) for c in countries), first_seen=date.fromisoformat(row["first_seen"]),
                     last_seen=date.fromisoformat(row["last_seen"]),
                     earlier=tuple((_text(title), date.fromisoformat(day)) for title, day in row.get("earlier", [])),
                     who=row.get("who", ""), sites=row.get("sites"), was=_was(row.get("was")),
                     results=date.fromisoformat(row["results"]) if row.get("results") else None, **words)
        return item and replace(item, topics=topics)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def read_history(feed: Feed, body: bytes) -> Iterator[Item | None]:
    return (_kept(row) for row in _rows(body, "entries", MAX_HISTORY))


#: Not one of FEEDS: the page says nothing about it when it is missing or old, which it is until the job has run once.
HISTORY = Feed("history", "", "Kept history",
               "https://raw.githubusercontent.com/Mendu9/Med_mao/updates-history/updates-history.json", read_history)


# --- asking ------------------------------------------------------------------------------------------------------

#: Replaced in tests by an `httpx.MockTransport`; None is the real network.
_transport: httpx.BaseTransport | None = None


def _fetch(url: str) -> bytes:
    started = time.monotonic()
    # identity: a small compressed answer cannot become a huge one. trust_env=False: no proxy or password file is read.
    with httpx.Client(transport=_transport, timeout=TIMEOUT_SECONDS, follow_redirects=False, trust_env=False,
                      headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}) as client:
        with client.stream("GET", url) as response:
            if response.status_code != 200 or response.headers.get("content-encoding", "identity") != "identity":
                raise Unusable("answer")
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > MAX_BYTES or time.monotonic() - started > TOTAL_SECONDS:
                    raise Unusable("size or time")
            return bytes(body)


def _one_each(found: Iterable[Item]) -> dict[str, Item]:
    """One entry per id: a withdrawal before anything else, then the latest."""
    best: dict[str, Item] = {}
    for item in found:
        old = best.get(item.id)
        if old is None or (item.note == WITHDRAWN, item.latest) > (old.note == WITHDRAWN, old.latest):
            best[item.id] = item
    return best


def _joined(item: Item, before: Item | None) -> Item:
    """*item* with what we knew of it: since when, its earlier titles, and that the source withdrew it."""
    if before is None:
        return item
    if before.note == WITHDRAWN and item.note != WITHDRAWN:
        return replace(before, last_seen=item.last_seen)
    was = before.was
    if item.source == "ClinicalTrials.gov" and item.changed and before.changed and item.changed != before.changed:
        if before.changed > item.changed:  # the file has read a newer record than this list
            return replace(before, text=item.text)
        was = Was(before.changed, before.status, before.sites, before.results)
    earlier = dict(before.earlier)
    if before.title != item.title and before.last_seen:
        earlier[before.title] = before.last_seen
    earlier |= dict(item.earlier)
    earlier.pop(item.title, None)
    changed = earlier or before.title != item.title or before.note == TITLE_CHANGED
    return replace(item, first_seen=before.first_seen or item.first_seen, earlier=tuple(earlier.items()), was=was,
                   note=item.note or (TITLE_CHANGED if changed else ""))


_states: dict[str, State] = {}


def state(feed: Feed) -> State:
    return _states.get(feed.key, State())


def _with_older(feed: Feed, found: list[Item], known: Iterable[Item]) -> list[Item]:
    """*found*, the first page of *feed*, with its older pages and nothing older than NEWS_BACK. A later page that fails is no
    error for the visitor: what we knew from there on stays, and the next check asks again."""
    since, started = _now() - NEWS_BACK, time.monotonic()
    for url in feed.more if found else ():
        oldest = min((item.published for item in found if item.published), default=_now())
        if oldest < since:
            break
        try:
            if time.monotonic() - started > TOTAL_SECONDS:
                raise Unusable("time")
            page = [item for item in feed.read(feed, _fetch(url)) if item]
            if not page:
                raise Unusable("nothing in it")
        except Exception:  # noqa: BLE001 - untrusted input
            found = found + [item for item in known if item.published and item.published < oldest]
            break
        found = found + page
    return [item for item in found if item.published is None or item.published >= since]


def refresh(feed: Feed) -> None:
    """Ask *feed* once. Whatever goes wrong is a failed check: the last list stays."""
    before, now = state(feed), _now()
    try:
        read = [item for item in feed.read(feed, _fetch(feed.url)) if item]
        found = _one_each(_with_older(feed, read, before.items) if feed.more else read)
        if not found and not feed.may_be_empty:
            raise Unusable("nothing in it")
    except Exception:  # noqa: BLE001 - untrusted input; the page says that the check failed
        _states[feed.key] = replace(before, tried=now, failed=True)
        return
    if feed is not HISTORY:
        known, today = {item.id: item for item in before.items}, now.date()
        found = {key: _joined(replace(item, first_seen=today, last_seen=today), known.get(key)) for key, item in found.items()}
    _states[feed.key] = State(tuple(found.values()), now, now,
                              data_date=_data_date() if feed.key == "trials" else None)


def _data_date() -> datetime | None:
    try:
        return _date(_part(json.loads(_fetch(TRIALS_VERSION_URL)), "dataTimestamp"))
    except Exception:  # noqa: BLE001 - the page then says the date is not known
        return None


def items() -> tuple[Item, ...]:
    """Every entry, newest first, one per source and id: what the sources say now, and what only the history still has."""
    by_source: dict[str, list[Item]] = {}
    for feed in FEEDS:
        by_source.setdefault(feed.source, []).extend(state(feed).items)
    # (a file from before 1.3.1 also has trials on other illnesses: read, so that the job finds its file whole, but not shown)
    kept = {(item.source, item.id): item for item in state(HISTORY).items
            if item.source != "ClinicalTrials.gov" or _on_our_topics(item)}
    live = [_joined(item, kept.pop((item.source, item.id), None)) for found in by_source.values()
            for item in _one_each(found).values()]
    return tuple(sorted([*live, *kept.values()], key=lambda item: item.listed, reverse=True))


def changes(item: Item) -> tuple[str, ...]:
    """What changed in the record of a trial, as far as the record before it proves it. Nothing: no earlier record was read, or
    something else changed. "Completed" is a status; that results were posted is a fact of its own."""
    was, found = item.was, []
    if was is None:
        return ()
    if was.status and item.status and was.status != item.status:
        found.append(f"Status: {was.status}, now {item.status}")
    if was.sites is not None and item.sites is not None:
        if was.sites != item.sites:
            found.append(f"Sites: {was.sites}, now {item.sites}")
        if item.results and not was.results:
            found.append("Results posted")
    return tuple(found)


# --- the most relevant events: fixed word rules over titles, no AI ------------------------------------------------

EVENTS = 8
EVENTS_BACK = timedelta(weeks=4)
SAFETY, OUTBREAK, MEDICINE, TOPIC = range(4)
MOST = {SAFETY: 2, OUTBREAK: 4, MEDICINE: 2}  # at most, before news on our topics; places left free go to the next best
_OUTBREAK_KIND, _MEDICINE_KINDS = "Outbreak notice", ("New medicine or opinion", "Withdrawn application")

#: The work of an office, whatever it is about; and medicines for animals.
_OFFICE = re.compile(r"\b(?:calls? for expressions?|expressions? of interest|conferences?|congress|summit|symposium|forum|workshop"
                     r"|webinar|meetings?(?! highlights)|management board|council|agency week|agreement|cooperation|collaborat\w+"
                     r"|business hours|evaluation|visits?|returns? to|nominated|appoint\w*|speech|end-of-year|director-general"
                     r"|activities|veterinary|animal species|world \w+ day)\b(?!.*emergency committee)", re.IGNORECASE)
_SAFETY = re.compile(r"product alert|safety (?:alert|warning|signal|communication)|falsified|substandard|counterfeit|contaminat|recall"
                     r"|shortage|highlights from the pharmacovigilance", re.IGNORECASE)
_DECISION = re.compile(r"recommend\w*\b.*\b(?:medicine|vaccine|authoris|approv)|medicine\w*\b.*\b(?:recommended|approved|authorised)"
                       r"|highlights from the committee for medicinal products for human|vaccine composition"
                       r"|composition of .*vaccine|prequalif", re.IGNORECASE)
_DISEASE = re.compile(r"ebola|mpox|cholera|dengue|chikungunya|zika|malaria|measles|polio|influenza|hepatitis|nipah|hantavirus|marburg"
                      r"|plague|anthrax|diphtheria|yellow fever|lassa|shamonda|mers\b|middle east respiratory|rift valley|west nile"
                      r"|mening|oropouche|typhoid|crimean", re.IGNORECASE)
_NO_PLACE = {"Global", "Multi", "Region", "Republic", "Democratic", "Kingdom", "Federation", "United", "States", "African", "European",
             "Arab", "South", "North"}
_NO_SUBJECT = {"the", "and", "for", "with", "from", "statement", "update", "new", "who", "ema", "ecdc"}


def _rank(item: Item) -> int | None:
    """Which kind of event *item* tells of, by its list and the words of its title; None: only under "Everything"."""
    if (_OFFICE.search(item.title) and "Emergency Committee" not in item.title) or "/veterinary/" in item.url:
        return None
    if _SAFETY.search(item.title):
        return SAFETY
    if item.kind == _OUTBREAK_KIND:
        return OUTBREAK
    if item.kind in _MEDICINE_KINDS or _DECISION.search(item.title):
        return MEDICINE
    return TOPIC if item.topics else None


def _disease(item: Item) -> str:
    found = _DISEASE.search(item.title)
    return {"middle east respiratory": "mers"}.get(found[0].lower(), found[0].lower()) if found else ""


def _places(item: Item) -> set[str]:
    """The names after the disease in the title of an outbreak notice, such as "Nipah virus infection-India"."""
    _, *rest = re.split(r"\s*[-–—,]\s*(?=(?:the )?[A-Z])", item.title)
    return set(re.findall(r"[A-Z][^\W\d_]{3,}", " ".join(rest))) - _NO_PLACE


def _subject(item: Item) -> set[str]:
    return {word.rstrip("s") for word in re.findall(r"[a-z][a-z0-9-]{2,}", item.title.lower())} - _NO_SUBJECT


def _same_event(one: Item, other: Item) -> bool:
    notices = [item for item in (one, other) if item.kind == _OUTBREAK_KIND]
    if notices:
        if not _disease(one) or _disease(one) != _disease(other):
            return False
        places = _places(notices[0])
        if len(notices) == 2:
            return bool(places & _places(other)) or not (places or _places(other))
        news = other if notices[0] is one else one
        return any(place in news.title for place in places) or "multi-country" in news.title.lower()
    if "EMA" == one.source == other.source and _MEDICINE_KINDS[1] not in (one.kind, other.kind) and one.published.date() == other.published.date() \
            and _rank(one) == _rank(other) == MEDICINE:
        return True  # the opinions of one meeting of EMA's committee
    if {one.kind, other.kind} & set(_MEDICINE_KINDS) or abs(one.published - other.published) > timedelta(days=14):
        return False
    first, second = _subject(one), _subject(other)
    return len(first & second) >= max(3, 0.8 * min(len(first), len(second)))


def events(found: Iterable[Item], now: datetime) -> list[tuple[Item, ...]]:
    """At most EVENTS different events of the last weeks, the most relevant kind first. Each is its leading notice and then the
    others on the same event, newest first."""
    ranked = {item: rank for item in found if item.source != "ClinicalTrials.gov" and item.published
              and item.published >= now - EVENTS_BACK and (rank := _rank(item)) is not None}
    groups: list[list[Item]] = []
    # Outbreak notices first: news joins a notice, and a notice never joins news.
    for item in sorted(ranked, key=lambda item: (item.kind != _OUTBREAK_KIND, -item.published.timestamp())):
        joins = [group for group in groups if any(_same_event(member, item) for member in group)]
        if not joins and item.kind == "Statement" and _disease(item):
            # Without a place in its title: on the recent outbreak of its disease, when there is only one.
            joins = [group for group in groups if group[0].kind == _OUTBREAK_KIND and _disease(group[0]) == _disease(item)]
            if len(joins) != 1 or not timedelta(0) <= item.published - joins[0][0].published <= timedelta(days=14):
                joins = []
        if joins:
            joins[0].append(item)
        else:
            groups.append([item])
    for group in groups:
        group.sort(key=lambda item: item.published, reverse=True)
        group.sort(key=lambda item: (ranked[item], "highlights" not in item.title.lower()))
    groups.sort(key=lambda group: group[0].published, reverse=True)
    groups.sort(key=lambda group: ranked[group[0]])
    most = sorted(groups, key=len, reverse=True)  # the events with the most notices are chosen first, then the newest
    by_rank = {rank: [group for group in most if ranked[group[0]] == rank] for rank in range(4)}
    first = [group for rank, places in MOST.items() for group in by_rank[rank][:places]]
    first += by_rank[TOPIC][:EVENTS - len(first)]
    first += [group for group in sorted(most, key=lambda group: ranked[group[0]]) if group not in first][:EVENTS - len(first)]
    return [tuple(group) for group in groups if group in first]


# --- the clock ---------------------------------------------------------------------------------------------------

def due(feed: Feed) -> bool:
    last = state(feed)
    return last.tried is None or _now() - last.tried >= (RETRY_AFTER if last.failed else EVERY)


def is_old(feed: Feed) -> bool:
    checked = state(feed).checked
    return checked is None or _now() - checked > OLD_AFTER


_lock = threading.Lock()
_threads: dict[str, threading.Thread] = {}
_began = 0.0  # when the newest refresh was started


def start() -> None:
    """Ask every source that is due, each in a thread of its own, so that one that hangs holds up no other and no visitor.

    The page calls this at each visit: with nobody on the page nothing is asked, and a server that slept catches up.
    """
    global _began
    with _lock:
        for feed in (*FEEDS, HISTORY):
            running = _threads.get(feed.key)
            if due(feed) and not (running and running.is_alive()):
                _threads[feed.key] = threading.Thread(target=refresh, args=(feed,), daemon=True, name=f"updates-{feed.key}")
                _threads[feed.key].start()
                _began = time.monotonic()


def running() -> frozenset[str]:
    """The keys of the feeds that are being asked now."""
    return frozenset(key for key, thread in list(_threads.items()) if thread.is_alive())


def wait(seconds: float) -> bool:
    """Wait until no source is being asked, at most until *seconds* after the refresh began: a source that hangs holds up
    the first second of its refresh, not every run of the page."""
    while running():
        if time.monotonic() - _began >= seconds:
            return False
        time.sleep(0.05)
    return True
