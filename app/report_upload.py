"""Under the public question box: find the medical terms of a PDF report, and ask a question about them (A27).

Senior reviewer, 2026-12-25, "medical terms only": the report is read in a process of its own
(`mao.public_search.report_reader`) and only words of our own lists come back. No box is ticked beforehand, because a report
also names what someone does not have and the illnesses of a family; and no term is put into a statement about a person. The
question that the ticked terms make is searched as a typed one is: same route, limits and checks.

Uploads stay off until the owner says yes: `ON` is the one switch.
"""
from __future__ import annotations

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.runtime.uploaded_file_manager import UploadedFile

from mao.public_search import report_reader, respond

ON = False

LABEL = "Or find the medical terms in a report (PDF)"
#: The facts, checked in the code. Before `ON`: who is responsible and how to reach them, the legal wording and the older
#: sentences that say no upload and no medical details (`app/public_page.py`, README, PRIVACY.md) are the owner's.
WHAT_HAPPENS = (
    "**What happens to the PDF.** It is read on this server, in memory, only to look for words of our own medical word list. "
    "Its text is not shown, stored, written to a log or sent anywhere, and the file is dropped as soon as it has been read. "
    "The terms we find stay in this visit until you remove them or leave; a question you search stays in the conversation until "
    "you clear it or leave. The server is run by Hugging Face and may be outside "
    "the EU. Only a question that you search is sent: to PubMed in the United States, and, as search terms, to the database "
    "of our library (Qdrant Cloud).")
AGREE = ("I agree that this PDF, which can hold information about health, is read in this way. It is my own report, or an "
         "invented one.")
FOUND = "We found these medical terms in your report:"
NOT_ABOUT_YOU = ("A report also names what a person does not have and the illnesses of relatives, and a name can look like an "
                 "illness. Tick only the terms you want to ask about.")
WITH_ANOTHER = "These work only together with one of the terms above:"
NONE_ALONE = "This demo covers the brain, the heart and the blood vessels. None of these terms is about them on its own:"
MOST = 3
TOO_MANY = f"Please tick at most {MOST} terms: a study must be about all of them."
SEARCH = "Search the research"
ANOTHER = "Remove these terms"

_READING, _ROUND = "report_reading", "report_round"


def question(terms: list[str]) -> str:
    """A question about the ticked terms. It says nothing about anyone."""
    named = terms[0] if len(terms) == 1 else f"{', '.join(terms[:-1])} and {terms[-1]}"
    return f"What does research say about {named}?"


def _taken_out(file: UploadedFile) -> bytes:
    """The file's bytes, once Streamlit's own store has let go of it: it would keep the file until the visit ends."""
    context = get_script_run_ctx()
    data = file.getvalue()
    context.uploaded_file_mgr.remove_file(session_id=context.session_id, file_id=file.file_id)
    file.close()
    return data


def _take_the_file() -> None:
    """Read a new file and keep only what the reader gave back. The next uploader has a new key, so that the page forgets
    the file's name too."""
    turn = st.session_state.setdefault(_ROUND, 0)
    file = st.file_uploader("PDF report", type=["pdf"], key=f"report_file_{turn}")
    if file is None:
        return
    with st.spinner("Looking for medical terms..."):
        reading = report_reader.read(_taken_out(file))
        alone = [term for term in reading.terms if respond.fixed_reply(question([term])) is None]
    st.session_state[_READING] = (reading, alone)
    st.session_state[_ROUND] = turn + 1
    st.rerun()


def _ticked(terms: list[str]) -> list[str]:
    turn = st.session_state[_ROUND]
    return [term for term in terms if st.checkbox(term, value=False, key=f"report_term_{turn}_{term}")]


def render() -> str | None:
    """The upload, or the terms of the last one; the question to search once the visitor asks for it."""
    if not ON:
        return None
    with st.expander(LABEL, expanded=_READING in st.session_state):
        st.caption(WHAT_HAPPENS)
        if st.checkbox(AGREE, value=False, key="report_agreed"):  # no file is taken before (GDPR, article 9)
            _take_the_file()
        else:
            st.session_state.pop(_READING, None)  # agreement taken back
        if _READING not in st.session_state:
            return None
        reading, alone = st.session_state[_READING]
        if reading.kind != "terms":
            st.info(report_reader.MESSAGES[reading.kind])
            if not reading.all_pages:
                st.caption(report_reader.PART_READ)
            return None
        others = [term for term in reading.terms if term not in alone]
        st.markdown(FOUND)
        st.caption(NOT_ABOUT_YOU)
        if not reading.all_pages:
            st.caption(report_reader.PART_READ)
        ticked = _ticked(alone)
        if others:
            st.caption(WITH_ANOTHER if alone else NONE_ALONE)
            ticked += _ticked(others)
        if len(ticked) > MOST:
            st.warning(TOO_MANY)
        elif ticked:
            st.markdown(f"_{question(ticked)}_")
        asked = st.button(SEARCH, key="report_search", disabled=not 0 < len(ticked) <= MOST)
        if st.button(ANOTHER, key="report_forget"):
            del st.session_state[_READING]
            st.session_state[_ROUND] += 1
            st.rerun()
        return question(ticked) if asked else None
