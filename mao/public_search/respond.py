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
from dataclasses import asdict
from typing import Any

from mao.public_search import ages, display, doses, emergency_numbers, library, medicines, populations, pubmed, rerank, rules
from mao.rag import withheld
from mao.rag.source_labels import source_label

logger = logging.getLogger(__name__)

AGENT = "evidence_search"
#: A longer text is not a question (the report tab sends a whole report); it is not sent to NCBI.
QUERY_LIMIT = 300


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
        studies = [s for s in studies if withheld.reason_for(s.pmid) is None]
    except withheld.WithheldListError:
        logger.error("public search: the withheld list cannot be read")
        return [], display.UNAVAILABLE
    return studies, display.SHOWN if studies else display.EMPTY


def _library_section(query: str) -> tuple[list[library.Passage], str]:
    try:
        shown = library.passages(query)
    except library.LibraryUnavailable:
        return [], display.UNAVAILABLE
    return shown, display.SHOWN if shown else display.EMPTY


def _study_record(study: pubmed.Study) -> dict[str, Any]:
    return {"pmid": study.pmid, "label": display.study_label(study), "title": study.title, "journal": study.journal, "year": study.year,
            "types": list(study.shown_types), "link": study.link,
            "conclusions": [{"label": a, "text": b} for a, b in study.conclusions],
            # The whole abstract only where there is no labelled conclusion: the app shows it collapsed.
            "abstract": [] if study.conclusions else [{"label": a, "text": b} for a, b in study.abstract]}


def _fixed(agent: str, text: str) -> dict[str, Any]:
    """A fixed reply in place of a search: the text alone, with no study and no passage."""
    return {"response": text, "agent_used": agent, "intent": agent,
            "metadata": {"evidence_search": {}, "sources": [], "web_sources": []}}


def answer(query: str) -> dict[str, Any]:
    """The public demo's result for the de-identified *query*."""
    from mao.agents.router import is_chitchat

    # Owner rulings A14 and A15: by rule, before anything is searched (nothing leaves for these questions).
    refused = rules.refusal(query)
    numbers = emergency_numbers.reply(query)  # safety fix 2, item 3
    if refused:
        return _fixed("dosing_refusal", f"{numbers}\n\n{refused}" if numbers else refused)
    if numbers:
        return _fixed("emergency_numbers", numbers)
    # A33: the full app's greeting says "a clinical AI assistant", which the public demo is not. The dosing rules go
    # first; the emergency check runs before this function is called.
    if is_chitchat(query) or rules.about_demo(query):
        return _fixed("about_demo", rules.ABOUT_DEMO)
    if not rules.in_scope(query):
        return _fixed("out_of_scope", rules.OUT_OF_SCOPE)
    studies, pubmed_state = _pubmed_section(query)
    passages, library_state = _library_section(query)
    # Owner ruling, third run (K05): a question naming a medicine shows only what concerns that medicine.
    named = medicines.named(query)
    if named:
        # Every medicine named, in a record's title (or its major topics) or a passage's own text (owner rulings,
        # fourth run, points 2 and 3); showing nothing is acceptable.
        studies = [s for s in studies if medicines.concerns_study(s, named)]
        passages = [p for p in passages if medicines.concerns_passage(p.text, named)]
        library_state = display.EMPTY if library_state == display.SHOWN and not passages else library_state
    # Owner rulings on the eighth run, point 2: every condition or population the question names is named by what
    # is shown, and no conflicting subtype is; showing nothing is acceptable.
    asked = populations.asked(query)
    if asked:
        studies = [s for s in studies if populations.admits(asked, s.title, [text for _, text in s.conclusions],
                                                            [text for _, text in s.abstract])]
        passages = [p for p in passages if populations.admits_text(asked, p.text)]
        library_state = display.EMPTY if library_state == display.SHOWN and not passages else library_state
    # Safety fix 2, item 4: a study of people of another age than the question asks about is not shown.
    groups = ages.asked(query, asked)
    if groups:
        studies = [s for s in studies if ages.admits(groups, s)]
        passages = [p for p in passages if ages.admits_text(groups, p.text)]
        library_state = display.EMPTY if library_state == display.SHOWN and not passages else library_state
    # Owner ruling A14, layer 2: no dose amount is shown on the public demo, whatever the question.
    studies = [doses.hide_study(s) for s in studies]
    passages = [doses.hide_passage(p) for p in passages]
    # Owner rulings on the seventh run, point 1: the candidates left are scored against the whole question, on the
    # text that would be shown, and only those above the floor are shown, best first, at most five. A scorer that
    # cannot run shows nothing.
    try:
        studies = rerank.chosen(query, studies)
    except rerank.RerankBusy:  # owner rulings on the eighth run, point 4: a true busy message
        studies, pubmed_state = [], display.BUSY_STATE
    except rerank.RerankUnavailable:
        studies, pubmed_state = [], display.UNAVAILABLE
    pubmed_state = display.EMPTY if pubmed_state == display.SHOWN and not studies else pubmed_state
    return {
        "response": display.compose(studies, pubmed_state, passages, library_state, doses_hidden=True,
                                    treatment_first=True, linked=True),
        "agent_used": AGENT,
        "intent": AGENT,
        "metadata": {
            "evidence_search": {
                "pubmed": pubmed_state, "library": library_state,
                "studies": [_study_record(s) for s in studies],
                "passages": [asdict(p) for p in passages],
                "closeness_floor": library.CLOSENESS_FLOOR,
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
        result = await asyncio.wrap_future(submit_in_context(get_executor(), answer, query))
    except EgressRefused:
        raise identifier_at_egress(_protection(), request_id) from None
    if _protection().refusals:
        raise identifier_at_egress(_protection(), request_id)
    return result
