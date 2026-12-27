"""The one entry both chat routes call on the public demo, after the emergency check and the input boundary.

`answer` takes the de-identified question and returns the result the routes return: chitchat keeps its fixed
replies by rule; anything else is searched in PubMed and the library and shown by `display.compose`. No model is
called. `run` is the async wrapper: off the event loop, with the request's context (so the egress assertion and the
deadline reach the worker), and with the same refusal rule as `run_graph`: an identifier refused at any sink fails
the request with the structured 422.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as TooSlow
from contextvars import ContextVar
from dataclasses import asdict
from typing import Any

from mao.core import capacity
from mao.core.context_pool import submit_in_context
from mao.public_search import (ages, area, display, doses, emergency_numbers, excerpts, german_area, help_replies, introduced, leaving,
                               library, medicines, outcomes, own_symptom, populations, pubmed, related, rerank, rules, senses, spelling)
from mao.rag import withheld
from mao.rag.source_labels import source_label
from mao.trust.egress.sinks import authorise_scholarly

logger = logging.getLogger(__name__)

AGENT = "evidence_search"
#: A longer text is not a question (the report tab sends a whole report); it is not sent to NCBI.
QUERY_LIMIT = 300
#: The second search may take this long, all its requests together; then the first result is shown.
SECOND_SEARCH_SECONDS = 5.0
#: The related studies (search 1.3) are looked for only when the answer has taken less than this so far: with their search's
#: `SECOND_SEARCH_SECONDS` and the scoring the answer stays under 16 seconds.
RELATED_BEFORE_SECONDS = 9.0
#: Runs the second search, so that a request that hangs cannot hold the reply (its own time limits end it).
_second_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="second-search")


#: Told each step as it starts (S9): a key of STEPS, never anything of the question. The request's context carries it.
on_step: ContextVar[Callable[[str], None] | None] = ContextVar("public_search_on_step", default=None)
STEPS = ("pubmed", "library", "rank", "more")


def _step(name: str) -> None:
    leaving.stop_if_left()
    tell = on_step.get()
    if tell is not None:
        tell(name)


def _search_pubmed(query: str) -> list[pubmed.Study]:
    return pubmed.search(query)


def _pubmed_section(query: str) -> tuple[list[pubmed.Study], str]:
    if len(query) > QUERY_LIMIT:
        return [], display.TOO_LONG
    try:
        studies = _search_pubmed(query)
    except pubmed.PubMedUnavailable as exc:
        logger.warning("public search: PubMed unavailable (%s)", exc)
        return [], display.UNAVAILABLE
    try:
        # P11 M-2: a withheld article (by PMID) is never shown; an unreadable list shows PubMed as unreachable.
        studies = pubmed.Candidates([s for s in studies if withheld.reason_for(s.pmid) is None],
                                    complete=getattr(studies, "complete", True))
    except withheld.WithheldListError:
        logger.error("public search: the withheld list cannot be read")
        return [], display.UNAVAILABLE
    return studies, display.SHOWN if studies else display.EMPTY


def _admitted(studies: Sequence[pubmed.Study], named, asked, groups=(), stage=frozenset()) -> list[pubmed.Study]:
    """The candidates that may be ranked, their doses hidden: every rule on a study, for either search."""
    studies = [s for s in studies if not outcomes.without_results(s)]  # search 1.2: a design paper answers nothing
    if named:
        # Every medicine named, in a record's title (or its major topics) (owner rulings, fourth run, points 2 and
        # 3); showing nothing is acceptable.
        studies = [s for s in studies if medicines.concerns_study(s, named)]
    if asked:
        studies = [s for s in studies if populations.admits(asked, s.title, [text for _, text in s.conclusions],
                                                            [text for _, text in s.abstract])
                   and populations.age_admits(asked, s) and populations.severity_admits(asked, s)]
    if groups:  # safety fix 2, item 4
        studies = [s for s in studies if ages.admits(groups, s)]
    if stage:  # search 1.3
        studies = [s for s in studies if populations.stage_admits(stage, s.title)]
    # Owner ruling A14, layer 2: no dose amount is shown on the public demo, whatever the question.
    return [doses.hide_study(s) for s in studies]


def _second_search(query: str, named, asked, groups=(), widened: set[str] | None = None, stage=frozenset(),
                   seen: set[str] | None = None) -> rerank.More:
    """The second search (C2 rulings, 2026-12-24), under every rule of the first. One that fails, or is not back in
    `SECOND_SEARCH_SECONDS`, finds nothing."""
    def more(read: Collection[str]) -> list[pubmed.Study]:
        _step("more")
        try:
            search = submit_in_context(_second_pool, pubmed.search_required, query, read,
                                       until=time.monotonic() + SECOND_SEARCH_SECONDS)
            found = search.result(SECOND_SEARCH_SECONDS)
            studies = [s for s in found if withheld.reason_for(s.pmid) is None]
            if seen is not None:
                seen.update(s.pmid for s in found)
            if widened is not None:
                widened.update(getattr(found, "widened", ()))
        except (pubmed.PubMedUnavailable, withheld.WithheldListError, TooSlow) as exc:
            logger.warning("public search: the second search failed (%s)", type(exc).__name__)
            return []
        return _admitted(studies, named, asked, groups, stage)
    return more


def _related(query: str, seen: Collection[str], named, asked, groups, stage) -> list[pubmed.Study]:
    """Up to three studies from deeper in the list, under every rule of the others; none when anything fails."""
    try:
        search = submit_in_context(_second_pool, pubmed.search_deeper, query, seen, until=time.monotonic() + SECOND_SEARCH_SECONDS)
        found = [s for s in search.result(SECOND_SEARCH_SECONDS) if withheld.reason_for(s.pmid) is None and _in_area(rerank.text_of(s))]
        return related.chosen(query, _admitted(found, named, asked, groups, stage))
    except (pubmed.PubMedUnavailable, withheld.WithheldListError, TooSlow, rerank.RerankUnavailable) as exc:
        logger.warning("public search: no related studies (%s)", type(exc).__name__)
        return []


def _library_section(query: str) -> tuple[list[library.Passage], str]:
    try:
        shown = library.passages(query)
    except library.LibraryUnavailable:
        return [], display.UNAVAILABLE
    return shown, display.SHOWN if shown else display.EMPTY


def _fitting(question: str, passages: list[library.Passage], state: str, scorer_down: bool) -> tuple[list[library.Passage], str]:
    """The passages that fit the question by the ranking model (ruling of 2026-12-27), scored on the text shown. When it is
    busy or fails none is shown, never an unchecked one, and a question refused its turn once does not wait again."""
    if not passages:
        return passages, state
    try:
        if scorer_down:
            raise rerank.RerankUnavailable("the scorer was busy or down for the studies")
        fits = rerank.fitting(question, [p.text for p in passages])
    except rerank.RerankUnavailable:
        return [], display.UNCHECKED
    passages = [p for p, fit in zip(passages, fits) if fit]
    return passages, state if passages else display.EMPTY


def _study_record(study: pubmed.Study) -> dict[str, Any]:
    return {"pmid": study.pmid, "label": display.study_label(study), "title": study.title, "journal": study.journal, "year": study.year,
            "types": list(study.shown_types), "link": study.link,
            "conclusions": [{"label": a, "text": b} for a, b in study.conclusions],
            # The whole abstract only where there is no labelled conclusion: the app shows it collapsed.
            "abstract": [] if study.conclusions else [{"label": a, "text": b} for a, b in study.abstract],
            "shown": excerpts.of(study)}


def _fixed(agent: str, text: str) -> dict[str, Any]:
    """A fixed reply in place of a search: the text alone, with no study and no passage."""
    return {"response": text, "agent_used": agent, "intent": agent,
            "metadata": {"evidence_search": {}, "sources": [], "web_sources": []}}


def refuses(query: str) -> str | None:
    """The refusal of a personal question, or None: read in *query* as typed, corrected, and with every unknown word
    that is close to a medicine's name read as one (ruling on C3, points 3 and c). Each reading can only add one."""
    return next((refusal for text in dict.fromkeys((query, spelling.correct(query))) if (refusal := rules.refusal(text))), None)


def _in_area(text: str) -> bool:
    """A related study is of the demo's area: "stent" or "attack" alone also finds others."""
    return rules.in_scope(text) or area.names_one(area.medical(text))


def in_scope(query: str) -> bool:
    """`rules.in_scope`, for the question as asked or in medical words, or a condition or procedure of the area's wider
    list (search 1.2)."""
    medical = area.medical(senses.plain(query))
    return rules.in_scope(query) or rules.in_scope(medical) or area.names_one(medical)


def _searched_text(typed: str) -> str | None:
    """The text a question is searched in: with its typing errors corrected, or as typed; None outside the area."""
    # Both texts are read for a refusal only; from here on the corrected word replaces the typed one (C3, point 4).
    # A text longer than the limit is not searched in PubMed, so it is not corrected.
    corrected = spelling.correct(typed) if len(typed) <= QUERY_LIMIT else typed
    # Scope alone is read in the corrected text (ruling of 2026-12-24); every other refusal reads both. A correction
    # that leads out of the area is wrong and is dropped.
    return next((text for text in (corrected, typed) if in_scope(text)), None)


def fixed_reply(query: str) -> dict[str, Any] | None:
    """The reply to a question that is not searched, or None. By rule, before anything is searched: nothing leaves, and
    no search model is needed, so the page can give it while the demo still starts (search 1.2)."""
    from mao.agents.router import is_chitchat

    # Owner rulings A14 and A15.
    refused = refuses(query)
    numbers = emergency_numbers.reply(query)  # safety fix 2, item 3
    if refused:
        return _fixed("dosing_refusal", f"{numbers}\n\n{refused}" if numbers else refused)
    if numbers:
        return _fixed("emergency_numbers", numbers)
    outside = _searched_text(query) is None and not german_area.in_area(query)
    if outside:
        # A33: the full app's greeting says "a clinical AI assistant", which the public demo is not. The dosing rules go
        # first; the emergency check runs before this function is called.
        about = help_replies.reply(query)
        if about or is_chitchat(query):
            return _fixed("about_demo", about or rules.ABOUT_DEMO)
    german = german_area.reply(query)
    if german:
        return _fixed(*german)
    if outside:
        return _fixed("out_of_scope", rules.OUT_OF_SCOPE)
    # Ruling of 2026-12-27: a question that introduces a person by name is not searched.
    return _fixed("personal_details", introduced.PERSONAL_DETAILS) if introduced.introduces_a_person(query) else None


def answer(query: str) -> dict[str, Any]:
    """The public demo's result for the de-identified *query*."""
    fixed = fixed_reply(query)
    if fixed:
        return fixed
    started = time.monotonic()
    typed = query
    query = _searched_text(typed) or typed
    # Search 1.2: the search and the scorer read the medical words for the question's everyday ones. Every rule on what
    # may be shown still reads the question itself.
    medical, replaced = area.read(rules.without_the_story(query))
    if len(medical) > QUERY_LIMIT:
        medical, replaced = query, ()
    if medical != typed:
        # The identifier assertion reads the text as typed before a correction can hide a name in it; the corrected
        # text passes it again in `pubmed.search`, before anything is sent.
        authorise_scholarly(typed)
    _step("pubmed")
    studies, pubmed_state = _pubmed_section(medical)
    _step("library")
    passages, library_state = _library_section(query)
    # Owner ruling, third run (K05): a question naming a medicine shows only what concerns that medicine.
    named = medicines.named(query)
    if named:
        # (the studies: `_admitted`)
        passages = [p for p in passages if medicines.concerns_passage(p.text, named)]
        library_state = display.EMPTY if library_state == display.SHOWN and not passages else library_state
    # Owner rulings on the eighth run, point 2: every condition or population the question names is named by what
    # is shown, and no conflicting subtype is; showing nothing is acceptable.
    asked = populations.asked(area.written_out(query))
    if asked:
        passages = [p for p in passages if populations.admits_text(asked, p.text)]
        library_state = display.EMPTY if library_state == display.SHOWN and not passages else library_state
    # Safety fix 2, item 4: nothing about people of another age than the question asks about (the studies: `_admitted`).
    groups = ages.asked(query, asked)
    if groups:
        passages = [p for p in passages if ages.admits_text(groups, p.text)]
        library_state = display.EMPTY if library_state == display.SHOWN and not passages else library_state
    stage = populations.stage_asked(query)
    widened: set[str] = set()
    seen = {s.pmid for s in studies}
    more_to_find = not getattr(studies, "complete", True)
    second = None if getattr(studies, "complete", True) else _second_search(medical, named, asked, groups, widened, stage, seen)
    studies = _admitted(studies, named, asked, groups, stage)
    passages = [doses.hide_passage(p) for p in passages]
    # Owner rulings on the seventh run, point 1: the candidates left are scored against the whole question, on the
    # text that would be shown, and only those above the floor are shown, best first, at most five. A scorer that
    # cannot run shows nothing. (Owner ruling, 2026-12-23: a discussed study's second reading may score its abstract;
    # what is shown of it is unchanged.)
    scorer_down = False
    try:
        if studies:
            _step("rank")
        asks = outcomes.asked(medical)
        studies = rerank.chosen(medical, studies, second, (lambda s: outcomes.named(asks, s)) if asks else None)
    except rerank.RerankBusy:  # owner rulings on the eighth run, point 4: a true busy message
        studies, pubmed_state, scorer_down = [], display.BUSY_STATE, True
    except rerank.RerankUnavailable:
        studies, pubmed_state, scorer_down = [], display.UNAVAILABLE, True
    passages, library_state = _fitting(medical, passages, library_state, scorer_down)
    pubmed_state = display.SHOWN if studies else pubmed_state  # (the second search may find what the first did not)
    pubmed_state = display.EMPTY if pubmed_state == display.SHOWN and not studies else pubmed_state
    beside: list[pubmed.Study] = []
    if more_to_find and len(studies) < rerank.FEW and pubmed_state in (display.SHOWN, display.EMPTY) \
            and time.monotonic() - started < RELATED_BEFORE_SECONDS:
        leaving.stop_if_left()
        beside = _related(medical, seen, named, asked, groups, stage)
    own = display.OWN_SYMPTOM + "\n\n" if own_symptom.told(typed) else ""
    return {
        "response": own + display.compose(studies, pubmed_state, passages, library_state, doses_hidden=True,
                                    treatment_first=True, linked=True, related=beside,
                                    searched="\n\n".join(filter(None, (
                                        display.searched_line(query, typed) if query != typed else "",
                                        display.medical_line(replaced),
                                        display.also_counted(asked) if studies or passages or beside else "",
                                        display.WIDENED if any(s.pmid in widened for s in studies) else "")))),
        "agent_used": AGENT,
        "intent": AGENT,
        "metadata": {
            "evidence_search": {
                "pubmed": pubmed_state, "library": library_state,
                "studies": [_study_record(s) for s in studies],
                "related": [_study_record(s) for s in beside],
                "passages": [asdict(p) for p in passages],
                "closeness_floor": library.CLOSENESS_FLOOR,
                "passage_floor": rerank.PASSAGE_FLOOR,
                "doses_hidden": True,
            },
            "sources": [], "web_sources": [],
        },
    }


async def run(query: str, request_id: str) -> dict[str, Any]:
    """`answer` in the executor, with this request's context; refusals as `run_graph` answers them."""
    from mao.api.executor import get_executor
    from mao.api.invocation import _protection
    from mao.api.protected_input import identifier_at_egress
    from mao.core.context_pool import submit_in_context
    from mao.trust.egress.gateway import EgressRefused

    try:
        # Through the one helper that carries this request's context into the worker (P3 privacy guard).
        work = submit_in_context(get_executor(), answer, query)
        capacity.hold_until(work)  # a visitor who leaves does not end it at once
        result = await asyncio.wrap_future(work)
    except EgressRefused:
        raise identifier_at_egress(_protection(), request_id) from None
    if _protection().refusals:
        raise identifier_at_egress(_protection(), request_id)
    return result
