"""Live PubMed for the public demo: esearch then efetch, over httpx, parsed with defusedxml.

What is sent (owner rulings on the seventh run, 2026-12-17, point 1: retrieve broadly, then rerank): each medicine or
class the de-identified question names, or a word that looks like one, required in the title with its other names
OR'ed; and one group OR'ing every other content word, never AND'ed, so no word can empty the results and none is
dropped. A concept the vocabulary recognises is one whole item of that group (its MeSH heading or its phrases), the
other words go without a field tag so PubMed maps synonyms and spellings itself. Question and filler words are not
sent. About forty candidates come back in Best Match order; `mao.public_search.rerank` chooses what is shown. Then the
fixed publication-type limits, a generic tool name and no e-mail address (owner, 2026-12-13). Every URL is authorised through
`authorise_scholarly` as it is sent, so the request's identifier assertion sees exactly what leaves. At most
`MIN_INTERVAL` apart across the process, within NCBI's three requests a second without a key.

What is kept: only records whose publication types include an allowed kind and none of the banned ones, and that
carry no retraction or expression-of-concern link, checked here on the record whatever NCBI's filter returned.
A conclusion is a whole `AbstractText` section, never cut.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from urllib.parse import unquote_plus, urlencode, urlsplit

import defusedxml.ElementTree as SafeET
import httpx
from defusedxml import DefusedXmlException

from mao.core import capacity
from mao.public_search import concepts, medicines
from mao.trust.egress.sinks import authorise_scholarly

HOST = "eutils.ncbi.nlm.nih.gov"
ESEARCH_URL = f"https://{HOST}/entrez/eutils/esearch.fcgi"
EFETCH_URL = f"https://{HOST}/entrez/eutils/efetch.fcgi"
#: Generic: no person, address or account (owner, 2026-12-13).
TOOL = "mao_evidence_search"
USER_AGENT = "mao-evidence-search/1.0"
MAX_STUDIES = 5
#: Candidates asked for, in Best Match order, for the reranker to choose from (seventh run, point 1: about 30-40).
MAX_CANDIDATES = 40
TIMEOUT_SECONDS = 10.0
#: Wall-clock bound on one request, whatever pace the server sends at (review 2026-12-13).
TOTAL_SECONDS = 15.0
MAX_RESPONSE_BYTES = 8_000_000
#: NCBI allows three requests a second without an API key.
MIN_INTERVAL = 0.35
#: A visitor whose turn is further off than this is told PubMed cannot be reached, rather than kept waiting.
MAX_QUEUE_SECONDS = 5.0

SHOWN_TYPES = ("Systematic Review", "Meta-Analysis", "Randomized Controlled Trial", "Practice Guideline", "Guideline")
NEVER_TYPES = frozenset({"Retracted Publication", "Retraction of Publication", "Expression of Concern", "Letter",
                         "Comment", "Editorial", "Case Reports", "Clinical Trial Protocol", "Preprint"})
#: CommentsCorrections links that mark a record as retracted, under concern, superseded, or itself a comment.
NEVER_LINKS = frozenset({"RetractionIn", "RetractionOf", "PartialRetractionIn", "PartialRetractionOf",
                         "RetractionAndReplacementIn", "RetractionAndReplacementOf", "ExpressionOfConcernIn",
                         "ExpressionOfConcernFor", "CommentOn", "UpdateIn"})
_ALLOWED = " OR ".join(f"{t.lower()}[pt]" for t in SHOWN_TYPES)
_BANNED = " OR ".join(f"{t.lower()}[pt]" for t in sorted(NEVER_TYPES))
_CONCLUSION_RE = re.compile(r"CONCLUSION|INTERPRETATION|IMPLICATION")
#: Anything that is not a word, a space or plain punctuation is search syntax ([tags], "phrases", (groups), wild*).
_SYNTAX_RE = re.compile(r"[^\w\s\-'.,]")
#: Words not sent when a question names nothing the vocabularies recognise and its own words are searched (sixth run,
#: point 1): question, comparison and filler words, and the joining words NCBI reads as operators ("or", "and",
#: "not") or word for word ("plus", "versus"; third run, K05).
_FILLER = frozenset("""
a an the and or not plus versus vs v compared compare comparing comparison against than as alone either both
do does did done is are was were be been being am can could should would will shall may might must
which what who whom whose when where why how whether if
better best worse worst more less most least superior inferior equivalent similar same well
add adds adding added outcome outcomes
effective effectiveness efficacy efficacious work works working worked help helps helping helpful useful
benefit benefits beneficial good safe safer safest
prevent prevents preventing prevented reduce reduces reducing reduced lower lowers lowered decrease decreases
improve improves improving improved slow slows slowing cause causes caused lead leads
risk risks chance chances likelihood odds
another again second repeat further
people patients patient person persons someone those individuals
having have has had get gets getting take takes taking taken took use uses using used give gives given giving
treat treats treating treated treatment treatments therapy therapies medicine medicines medication medications drug
drugs pill pills tablet tablets
of in on for with without after before during to from by at into about among over under per such like
it its it's their them they this that these there my your his her our i me we you us
really actually still also just only even much many very any all some
""".split())

Getter = Callable[[str], bytes]


class PubMedUnavailable(Exception):
    """NCBI could not be reached, or answered with something that cannot be read safely. Carries no text."""


@dataclass(frozen=True)
class Study:
    """One record as it may be shown: every field is the record's own text."""

    pmid: str
    title: str
    journal: str
    year: str
    shown_types: tuple[str, ...]
    #: (label, text) of each conclusion section, in record order.
    conclusions: tuple[tuple[str, str], ...]
    #: (label, text) of every section; shown, collapsed, only when there is no labelled conclusion.
    abstract: tuple[tuple[str, str], ...]
    #: The record's major MeSH topics and its substances (owner ruling, fourth run, point 2): read to judge which
    #: medicines it concerns, never shown.
    topics: tuple[str, ...] = ()

    @property
    def link(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


def _concepts(query: str) -> list[str]:
    """The term's AND'ed parts (owner rulings on the seventh run, point 1): one per medicine or class named (any of
    its names in the title), then one group OR'ing every other content word: each concept the vocabulary recognises,
    whole; each recognised phrase whose group does not carry all its words, whole too; and each remaining word, once,
    less question and filler words and bare numbers."""
    clean = _SYNTAX_RE.sub(" ", query)
    parts = ["(" + " OR ".join(f'"{name}"[ti]' for name in medicine.search_names) + ")"
             for medicine in medicines.named(clean)]
    rest = medicines.without_medicines(clean)
    either = [concept.group for concept in concepts.recognised(rest)]
    either += [f'"{phrase}"[tiab]' for phrase in concepts.uncarried(rest)]
    either += [w for w in dict.fromkeys(concepts.leftover(rest))
               if w not in _FILLER and len(w) > 1 and not w.isdigit()]
    if either:
        parts.append(f"({' OR '.join(either)})")
    return parts


def search_term(query: str) -> str:
    """The esearch term: the medicines required, every other content word OR'ed (seventh run, point 1), then the
    fixed limits."""
    return f"{' AND '.join(_concepts(query))} AND ({_ALLOWED}) NOT ({_BANNED}) NOT (animals[mh] NOT humans[mh])"


def search(query: str, *, get: Getter | None = None) -> list[Study]:
    """At most `MAX_CANDIDATES` candidate studies for *query*, in PubMed's Best Match order; the reranker chooses the
    ones shown. Raises `PubMedUnavailable`.

    `EgressRefused` from the authorisation propagates: it is a defect upstream, never "PubMed is down".
    """
    fetch = get or http_get
    if not _concepts(query):  # nothing but question and filler words: nothing to search
        return []
    # Seventh run, point 1: every content word is sent, split into the OR group and lower-cased, so a name would no
    # longer be whole in the URL. The question itself is authorised first: an identifier anywhere in it is refused
    # before anything leaves, whatever shape the term gives its words.
    authorise_scholarly(query)
    found = _send(fetch, f"{ESEARCH_URL}?" + urlencode({
        "db": "pubmed", "term": search_term(query), "retmax": str(MAX_CANDIDATES), "sort": "relevance",
        "retmode": "json", "tool": TOOL}))
    ids = _ids(found)
    if not ids:
        return []
    records = _send(fetch, f"{EFETCH_URL}?" + urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml",
                                                          "tool": TOOL}, safe=","))
    order = {pmid: i for i, pmid in enumerate(ids)}
    studies = [s for s in parse_records(records) if s.pmid in order]
    return sorted(studies, key=lambda s: order[s.pmid])[:MAX_CANDIDATES]


def _send(fetch: Getter, url: str) -> bytes:
    # Outside the try: a refusal is never turned into "PubMed cannot be reached". The decoded URL too, so the
    # identifier assertion sees "Harold Nkemdirim" and not only "Harold+Nkemdirim" (privacy review, 2026-12-13).
    authorise_scholarly(url)
    authorise_scholarly(unquote_plus(url))
    try:
        return fetch(url)
    except PubMedUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - any transport failure is the one fixed line
        raise PubMedUnavailable(type(exc).__name__) from None


def _ids(body: bytes) -> list[str]:
    try:
        ids = json.loads(body)["esearchresult"]["idlist"]
    except Exception:  # noqa: BLE001
        raise PubMedUnavailable("esearch") from None
    if not isinstance(ids, list) or not all(isinstance(i, str) and i.isdigit() for i in ids):
        raise PubMedUnavailable("esearch")
    return ids[:MAX_CANDIDATES]


def parse_records(body: bytes) -> list[Study]:
    """The showable studies in an efetch response. Entities, external or not, are refused with the whole response."""
    try:
        root = SafeET.fromstring(body)
    except (DefusedXmlException, SafeET.ParseError, ValueError):
        raise PubMedUnavailable("efetch") from None
    except Exception:  # noqa: BLE001 - a hostile body (RecursionError, MemoryError) is the fixed line, never a 500
        raise PubMedUnavailable("efetch") from None
    studies = []
    for article in root.findall("PubmedArticle"):
        study = _study(article)
        if study is not None:
            studies.append(study)
    return studies


def _text(node) -> str:
    return "".join(node.itertext()) if node is not None else ""


def _study(article) -> Study | None:
    citation = article.find("MedlineCitation")
    body = citation.find("Article") if citation is not None else None
    pmid = citation.findtext("PMID") if citation is not None else None
    if body is None or not pmid or not pmid.isdigit():
        return None
    types = [_text(t) for t in body.findall("PublicationTypeList/PublicationType")]
    links = {c.get("RefType") for c in citation.findall("CommentsCorrectionsList/CommentsCorrections")}
    shown = tuple(t for t in SHOWN_TYPES if t in types)
    if not shown or NEVER_TYPES.intersection(types) or NEVER_LINKS.intersection(links):
        return None
    title = _text(body.find("ArticleTitle"))
    mesh = {_text(d) for d in citation.findall("MeshHeadingList/MeshHeading/DescriptorName")}
    if title.upper().startswith("WITHDRAWN") or ("Animals" in mesh and "Humans" not in mesh):
        return None
    sections = tuple((s.get("Label") or "", _text(s)) for s in body.findall("Abstract/AbstractText"))
    conclusions = tuple((label, text) for (label, text), node in zip(sections, body.findall("Abstract/AbstractText"))
                        if _CONCLUSION_RE.search(label.upper()) or node.get("NlmCategory") == "CONCLUSIONS")
    return Study(pmid=pmid, title=title, journal=body.findtext("Journal/Title") or "",
                 year=_year(body), shown_types=shown, conclusions=conclusions, abstract=sections,
                 topics=_topics(citation))


def _topics(citation) -> tuple[str, ...]:
    """Each major MeSH topic (a descriptor or one of its qualifiers marked major) and each substance, once."""
    major = [_text(h.find("DescriptorName")) for h in citation.findall("MeshHeadingList/MeshHeading")
             if h.find("DescriptorName") is not None
             and "Y" in {h.find("DescriptorName").get("MajorTopicYN"), *(q.get("MajorTopicYN") for q in h.findall("QualifierName"))}]
    substances = [_text(c) for c in citation.findall("ChemicalList/Chemical/NameOfSubstance")]
    return tuple(dict.fromkeys(t for t in major + substances if t))


def _year(body) -> str:
    year = body.findtext("Journal/JournalIssue/PubDate/Year")
    if year:
        return year
    medline = body.findtext("Journal/JournalIssue/PubDate/MedlineDate") or ""
    found = re.match(r"\d{4}", medline)
    return found[0] if found else body.findtext("ArticleDate/Year") or ""


# --- the network -------------------------------------------------------------------------------------------------

_lock = threading.Lock()
_last_request = [0.0]
#: Replaced in tests by an `httpx.MockTransport`; None is the real network.
_transport: httpx.BaseTransport | None = None


def _reserve_slot() -> float:
    """The next free send time, `MIN_INTERVAL` after the last one reserved; refused if it is too far off."""
    with _lock:
        now = time.monotonic()
        slot = max(now, _last_request[0] + MIN_INTERVAL)
        if slot - now > MAX_QUEUE_SECONDS:
            raise PubMedUnavailable("busy")
        _last_request[0] = slot
        return slot


def _wait_your_turn() -> None:
    """Space requests `MIN_INTERVAL` apart across every visitor of this process; the sleep is outside the lock."""
    wait = _reserve_slot() - time.monotonic()
    if wait > 0:
        time.sleep(wait)


def http_get(url: str) -> bytes:
    """GET *url* from NCBI only, within the timeout and the size limit.

    P11 (M-1): nothing is sent while `mao.core.capacity` knows PubMed to be down, and every request that is sent
    reports its outcome there. A full queue or a foreign host is this process's refusal, not PubMed's failure, and
    is not reported.
    """
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc != HOST:
        raise PubMedUnavailable("host")
    if not capacity.pubmed_reachable():
        raise PubMedUnavailable("unreachable")
    _wait_your_turn()
    try:
        body = _fetch(url)
    except PubMedUnavailable:
        capacity.note_pubmed(False)
        raise
    capacity.note_pubmed(True)
    return body


def _fetch(url: str) -> bytes:
    started = time.monotonic()
    try:
        # trust_env=False: no proxy from the environment can carry the question elsewhere.
        with httpx.Client(transport=_transport, timeout=TIMEOUT_SECONDS, follow_redirects=False, trust_env=False,
                          headers={"User-Agent": USER_AGENT}) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_RESPONSE_BYTES:
                        raise PubMedUnavailable("size")
                    if time.monotonic() - started > TOTAL_SECONDS:
                        raise PubMedUnavailable("slow")
                return bytes(body)
    except PubMedUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PubMedUnavailable(type(exc).__name__) from None


__all__: Sequence[str] = ("PubMedUnavailable", "Study", "http_get", "parse_records", "search", "search_term")
