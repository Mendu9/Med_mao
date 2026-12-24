"""The fixed text of the public demo, and the one layout of a search result.

Every line of a result is one of: a constant below, a study's title line or detail line built from its record
fields, a section label, a section of the record quoted whole, a library source line, or a library passage quoted
whole. Nothing from the question and nothing from a model is inserted.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from mao.public_search import doses
from mao.public_search.library import Passage, shown_label
from mao.public_search.pubmed import Study
from mao.rag.source_labels import source_label

OPENING = ("What published studies concluded, in their authors' own words. This is not medical advice and not an "
           "answer written for you. Read the source before relying on anything.")
PUBMED_HEADING = "Live from PubMed, not from the reviewed library"
LIBRARY_HEADING = "The closest passages in the reviewed library (they may not answer your question)"
CONCLUSIONS_HEADING = "Authors' conclusions:"
NO_MATCH = "No close match in PubMed or the library."
NO_PUBMED_MATCH = "No close match in PubMed."
NO_LIBRARY_MATCH = "No close match in the library."
PUBMED_DOWN = "PubMed cannot be reached right now."
PUBMED_TOO_LONG = "PubMed is searched only for questions of up to 300 characters."
LIBRARY_DOWN = "The library cannot be reached right now."
NO_CONCLUSION = ("This abstract has no labelled conclusion. Read the whole abstract at the link; in the app it is "
                 "also below the answer, collapsed.")
NO_ABSTRACT = "This record has no abstract in PubMed. Read it at the link."
#: Owner, 2026-12-13: on the search path the research disclaimer is replaced by this one, since no model writes here.
#: RESEARCH_DISCLAIMER stays wherever a model writes text (the local build).
SEARCH_DISCLAIMER = ("This is a research demo, not medical advice. It shows what published studies concluded, found by "
                     "an automatic search that can miss studies or show ones that do not fit your situation. Do not "
                     "start, stop or change any treatment because of it; ask a doctor or pharmacist.")
DISCLAIMER = f"---\n**IMPORTANT:** {SEARCH_DISCLAIMER}"
#: Shown in the chat while the public demo searches and ranks; the answer replaces it (owner ruling on the tuning,
#: 2026-12-18, point 1).
SEARCHING = "Searching PubMed and ranking studies, this can take about 10 seconds."
#: Owner rulings on the eighth run, point 4: when too many questions are being ranked at once.
BUSY = "Many people are searching right now. Please try again in a minute."
#: A33, design point E: under one or two studies. A fixed line only; no threshold changes with it.
FEW_STUDIES = ("Few close matches were found. Naming the condition, the treatment and the outcome may find more.")
_PMID = re.compile(r"[1-9][0-9]{0,9}")
#: Owner ruling, third run (2026-12-16): the treatment line at the top of a public result as well as the bottom.
TREATMENT = "Do not start, stop or change any treatment because of it; ask a doctor or pharmacist."

#: The state of each section, as metadata carries it.
SHOWN, EMPTY, UNAVAILABLE, TOO_LONG = "shown", "empty", "unavailable", "too_long"
#: PubMed's section when the ranking is busy (eighth run, point 4).
BUSY_STATE = "busy"

#: Characters that Markdown (and Streamlit's $ maths) would act on. Each is shown escaped, never removed, so the
#: page renders the record's own text and a record cannot add an image, a link or emphasis (review 2026-12-13).
_ACTIVE_RE = re.compile(r"([\\`*_{}\[\]()<>#!|$~])")


def escape(text: str) -> str:
    return _ACTIVE_RE.sub(r"\\\1", text)


def quote(text: str) -> str:
    """A whole section or passage as one block quote, every line of it, escaped."""
    return "> " + escape(text).replace("\n", "\n> ")


def _plain(text: str) -> str:
    """A title or journal name on one line, escaped."""
    return escape(" ".join(text.split()))


def _linkable(study: Study) -> bool:
    return bool(_PMID.fullmatch(study.pmid or ""))


def study_title(n: int, study: Study, *, linked: bool = False) -> str:
    """The numbered title. *linked* (A33, design point B) makes it the link to the record: the address is built from the
    PMID alone, and only from digits; the title is escaped, so it cannot add a link or emphasis of its own."""
    if not (linked and _linkable(study)):
        return f"**{n}. {_plain(study.title)}**"
    return f"**{n}. [{_plain(study.title)}](https://pubmed.ncbi.nlm.nih.gov/{study.pmid}/)**"


def study_label(study: Study) -> str:
    """P11 M-2: "<year> · <kind>", the kind from the record's publication types; an unknown kind is left out (A33)."""
    return shown_label(source_label(study.pmid, year=study.year, publication_types=study.shown_types))


def study_line(study: Study, *, linked: bool = False) -> str:
    """Year and kind, journal, publication types and the address; with *linked* the address is on the title instead
    (A33, design point B), so no bare address wraps on a phone."""
    details = [part for part in (study_label(study), _plain(study.journal)) if part]
    line = f"{'. '.join(details)}. {'; '.join(study.shown_types)}."
    return line if linked and _linkable(study) else f"{line} {study.link}"


def _study(n: int, study: Study, linked: bool = False) -> list[str]:
    blocks = [f"{study_title(n, study, linked=linked)}\n{study_line(study, linked=linked)}"]
    if study.conclusions:
        blocks.append(CONCLUSIONS_HEADING)
        for label, text in study.conclusions:
            blocks.append(f"*{escape(label)}*\n{quote(text)}" if label else quote(text))
    else:
        blocks.append(NO_CONCLUSION if study.abstract else NO_ABSTRACT)
    return blocks


def compose(studies: Sequence[Study], pubmed: str, passages: Sequence[Passage], library: str, *,
            doses_hidden: bool = False, treatment_first: bool = False, linked: bool = False) -> str:
    """The whole result. *pubmed* is one of SHOWN, EMPTY, UNAVAILABLE, TOO_LONG, BUSY_STATE; *library* one of the
    first four.

    With *doses_hidden* (the public demo, ruling A14) the studies and passages given are already masked by
    `doses`, and doses.NOTE follows the opening whenever any is shown. With *treatment_first* (the public demo, after
    the third run) TREATMENT follows the opening, before the note. With *linked* (the public demo, A33) each title is
    its record's link and FEW_STUDIES follows one or two studies. Earlier runs and the saved searches were composed
    without it, and are checked against this function without it.
    """
    blocks = [OPENING]
    if treatment_first:
        blocks.append(TREATMENT)
    if doses_hidden and (studies or passages):
        blocks.append(doses.NOTE)
    if pubmed == UNAVAILABLE:
        blocks.append(PUBMED_DOWN)
    elif pubmed == TOO_LONG:
        blocks.append(PUBMED_TOO_LONG)
    elif pubmed == BUSY_STATE:
        blocks.append(BUSY)
    if library == UNAVAILABLE:
        blocks.append(LIBRARY_DOWN)
    if pubmed == EMPTY and library == EMPTY:
        blocks.append(NO_MATCH)
    elif pubmed == EMPTY:
        blocks.append(NO_PUBMED_MATCH)
    elif library == EMPTY:
        blocks.append(NO_LIBRARY_MATCH)
    if studies:
        blocks.append(f"**{PUBMED_HEADING}**")
        for n, study in enumerate(studies, 1):
            blocks.extend(_study(n, study, linked))
        if linked and len(studies) <= 2:
            blocks.append(FEW_STUDIES)
    if passages:
        blocks.append(f"**{LIBRARY_HEADING}**")
        for passage in passages:
            blocks.append(f"{passage.source_line}\n\n{quote(passage.text)}")
    blocks.append(DISCLAIMER)
    return "\n\n".join(blocks)
