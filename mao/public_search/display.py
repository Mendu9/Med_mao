"""The fixed text of the public demo, and the one layout of a search result.

Every line of a result is one of: a constant below, a study's title line or detail line built from its record
fields, a section label, a section of the record quoted whole, a library source line, or a library passage quoted
whole. Nothing from a model is inserted, and nothing from the question but `searched_line`: the protected question,
escaped, when a typing error in it was corrected.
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
#: The ranking model was busy or failed, so no passage could be checked against the question (ruling of 2026-12-27).
LIBRARY_NOT_CHECKED = "The library's passages could not be checked against your question right now, so none is shown."
NO_CONCLUSION = ("This abstract has no labelled conclusion. Read the whole abstract at the link; in the app it is "
                 "also shown below the answer.")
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
#: Search 1.3 (senior reviewer, 2026-12-26): first on the page when `own_symptom.told`.
OWN_SYMPTOM = ("If this is about your own medicine or symptoms, please ask a doctor or pharmacist; do not change a medicine "
               "because of these studies.")
#: Search 1.3 (senior reviewer, 2026-12-26): over the studies of `related`.
RELATED_HEADING = "Related studies that may not answer your question exactly"
_PMID = re.compile(r"[1-9][0-9]{0,9}")
#: Owner ruling, third run (2026-12-16): the treatment line at the top of a public result as well as the bottom.
TREATMENT = "Do not start, stop or change any treatment because of it; ask a doctor or pharmacist."

#: The state of each section, as metadata carries it.
SHOWN, EMPTY, UNAVAILABLE, TOO_LONG = "shown", "empty", "unavailable", "too_long"
#: PubMed's section when the ranking is busy (eighth run, point 4).
BUSY_STATE = "busy"
#: The library's section when its passages could not be checked against the question.
UNCHECKED = "unchecked"

#: Characters that Markdown (and Streamlit's $ maths) would act on. Each is shown escaped, never removed, so the
#: page renders the record's own text and a record cannot add an image, a link or emphasis (review 2026-12-13).
_ACTIVE_RE = re.compile(r"([\\`*_{}\[\]()<>#!|$~])")


def escape(text: str) -> str:
    return _ACTIVE_RE.sub(r"\\\1", text)


def quote(text: str) -> str:
    """A whole section or passage as one block quote, every line of it, escaped."""
    return "> " + escape(text).replace("\n", "\n> ")


#: What a wider group shown is said to be (search 1.2). Young adults are met by a study of adults of no stated age.
_ALSO_COUNTED = {
    "memory loss": "Studies of cognitive impairment or dementia count here as studies of memory loss.",
    "pulmonary embolism": "Studies of venous thromboembolism (clots in the veins or the lungs) count here as studies of pulmonary embolism.",
    "young adults": "Studies of adults in general are shown here too, not only studies of young adults.",
}


def also_counted(asked) -> str:
    """The lines for the wider groups that the question's groups may be met by."""
    keys = frozenset().union(*asked) if asked else frozenset()
    return " ".join(line for key, line in _ALSO_COUNTED.items() if key in keys)


def searched_line(searched: str, typed: str) -> str:
    """What was searched and what was typed (ruling on C3, 2026-12-24): both the protected text, never the raw one,
    and no dose in either. A bare number is known as a dose only beside a medicine's name, which the typed text may
    misspell; where the two texts do not hide the same, only the words that were corrected are shown as typed."""
    ours, theirs = doses.hide(searched).split(), doses.hide(typed).split()
    if len(ours) != len(theirs) or any(a != b and not _WORDS_ONLY.fullmatch(a + b) for a, b in zip(ours, theirs)):
        # one word is corrected to one word, so the letter runs of the two texts stand in pairs
        theirs = [b for a, b in zip(_LETTERS.findall(searched), _LETTERS.findall(typed)) if a != b]
    return f"We searched for: {_plain(_no_address(ours))}  \nYou typed: {_plain(_no_address(theirs))}"


def medical_line(replaced: Sequence[tuple[str, str]]) -> str:
    """Which everyday words were searched as which medical ones (search 1.2). Both sides come from the frozen list's
    phrases, so neither can hold a name or a dose."""
    pairs = "; ".join(f"\u201c{_plain(typed)}\u201d as {_plain(words)}" for typed, words in replaced
                      if typed.lower() != words.lower())
    return f"We searched for these words in medical terms: {pairs}." if pairs else ""


WIDENED = ("Few studies matched every part of your question, so the search was widened: some of the studies below may not be "
           "about every part of it.")

_LETTERS = re.compile(r"[^\W\d_]+")
#: A word with its punctuation: no figure, no bracket.
_WORDS_ONLY = re.compile(r"[^\W\d_](?:[^\W\d_]|[-'’.,;:?!/])*")


def _no_address(words: list[str]) -> str:
    """A bare web address would become a link on the page."""
    return " ".join("[URL]" if "www." in w.lower() else w for w in words)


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
            doses_hidden: bool = False, treatment_first: bool = False, linked: bool = False, searched: str = "",
            related: Sequence[Study] = ()) -> str:
    """The whole result. *pubmed* is one of SHOWN, EMPTY, UNAVAILABLE, TOO_LONG, BUSY_STATE; *library* one of the
    first four, or UNCHECKED.

    With *doses_hidden* (the public demo, ruling A14) the studies and passages given are already masked by
    `doses`, and doses.NOTE follows the opening whenever any is shown. With *treatment_first* (the public demo, after
    the third run) TREATMENT follows the opening, before the note. With *linked* (the public demo, A33) each title is
    its record's link and FEW_STUDIES follows one or two studies. *searched* is `searched_line`, if any. Earlier runs and the saved searches were composed
    without it, and are checked against this function without it.
    """
    blocks = [OPENING, searched] if searched else [OPENING]
    if treatment_first:
        blocks.append(TREATMENT)
    if doses_hidden and (studies or passages or related):
        blocks.append(doses.NOTE)
    if pubmed == UNAVAILABLE:
        blocks.append(PUBMED_DOWN)
    elif pubmed == TOO_LONG:
        blocks.append(PUBMED_TOO_LONG)
    elif pubmed == BUSY_STATE:
        blocks.append(BUSY)
    if library == UNAVAILABLE:
        blocks.append(LIBRARY_DOWN)
    elif library == UNCHECKED:
        blocks.append(LIBRARY_NOT_CHECKED)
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
    if related:  # title, year, kind and link only; the page folds the conclusions
        blocks.append(f"**{RELATED_HEADING}**")
        blocks += [f"{study_title(n, s, linked=linked)}\n{study_line(s, linked=linked)}" for n, s in enumerate(related, len(studies) + 1)]
    if passages:
        blocks.append(f"**{LIBRARY_HEADING}**")
        for passage in passages:
            blocks.append(f"{passage.source_line}\n\n{quote(passage.text)}")
    blocks.append(DISCLAIMER)
    return "\n\n".join(blocks)
