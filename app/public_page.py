"""What the public Space says about itself (P11 2.3, 2.4 and the owner's additions of 2026-12-13). Text only.

The privacy notice states facts checked in the code on 2026-12-13, and each is held by a test:

* the question leaves, with the personal details the app recognises removed, for PubMed and for the library's
  search database;
* on a public Space no turn is saved (``mao.api.chat_support._persist_session``) and logs carry no question text
  (P10: request id, a random session id, the question's length, the route taken and the time);
* traces are content-free and kept in memory or in files a restart clears.
"""
from __future__ import annotations

ISSUES_URL = "https://github.com/Mendu9/Med_mao/issues"

RESULTS_TAB_LABEL = "Evaluation & Reliability"
#: The version of this build. A release sets it; the results tab says whether that version has a test of its own.
VERSION = "1.3.1"

#: The public page shows Chat, Evaluation & Reliability and Medical updates (OPEN_ISSUES A33, 2026-12-24 and 26). No graph tab there:
#: graph search was rejected, and its result stays in Evaluation & Reliability. The Patient Report tab is hidden there until PDF
#: uploads return (owner, 2026-12-24); its code and its tests stay, so setting this to True brings it back. The full
#: app shows every tab whatever this says.
REPORT_TAB_ON_PUBLIC_PAGE = False

#: Under the title, and above the question box, on the public page: what the demo does, and nothing it does not do.
ABOUT = "Search published research on the brain, stroke, dementia, and the heart and blood vessels."
ASK = ("Ask a question in your own words. The demo searches PubMed and a small reviewed library, and shows what the "
       "studies' authors concluded, in their own words. No AI writes the answer.")

#: Streamlit draws captions at 60% opacity: 3.7:1 on white, under the 4.5:1 minimum. The notices are captions.
#: The selected tab's red label is 3.3:1 on white (A33). The red is set on the tab button, so the button itself takes
#: the text colour of the tab row, light or dark (12.5:1 on white, measured in Chrome); the red line under it stays.
READABLE_CAPTIONS = ('<style>[data-testid="stCaptionContainer"] {color: inherit !important; opacity: 0.85;} '
                     'button[data-baseweb="tab"][aria-selected="true"] {color: inherit !important;} '
                     # A33, design point D: the chat reads at most about 900 px wide; the results tab keeps the width.
                     # The first panel is picked by its id: it is not its parent's first div (the tab row is).
                     'div[data-baseweb="tab-panel"][id$="-tabpanel-0"] {max-width: 900px;} '
                     # S9: Streamlit leaves six lines of space above the title.
                     # Its own bar at the top is opaque in 1.40, the Space's version, and would cover the title.
                     '[data-testid="stHeader"] {background: transparent; height: 2rem;} '
                     '[data-testid="stMainBlockContainer"] {padding-top: 2.5rem;} '
                     '[data-testid="stMainBlockContainer"] h1 {padding-top: 0; padding-bottom: 0;} '
                     '[data-testid="stMainBlockContainer"] h2 {font-size: 1.6rem; padding-top: 0;} '
                     # S9: the authors' own words are the answer, so they are not paler than the rest.
                     '[data-testid="stMarkdownContainer"] blockquote {opacity: 1;} '
                     # S9: on a phone the reply starts higher on the first screen.
                     '@media (max-width: 640px) {[data-testid="stMainBlockContainer"] {padding-top: 1.2rem;} '
                     '[data-testid="stMainBlockContainer"] h1 {font-size: 1.8rem;} '
                     '[data-testid="stMainBlockContainer"] h2 {font-size: 1.3rem;}}</style>')

#: The Chat tab's one heading on the public page (A33, design point C).
CHAT_HEADING = "Search the research"

#: Buttons under the empty question box (A33, design point A). Each runs a normal live search. Chosen 2026-12-24: each
#: showed five studies that fit it in a live run in the test image (PubMed live); all three are saved searches (S9: three).
EXAMPLES = (
    "Does exercise after a stroke improve walking?",
    "Does regular aerobic exercise lower blood pressure?",
    "Do cholinesterase inhibitors help people with dementia with Lewy bodies?",
)
EXAMPLES_LABEL = "Or try an example:"

#: Folded on the public page, so that the question box is on the first screen of a phone (A33).
ABOUT_THIS_DEMO = "Privacy, and how to report a problem"

PRIVACY_NOTICE = (
    "**Privacy.** No accounts. Your question, with the personal details the app recognises removed, is sent to PubMed "
    "(US National Library of Medicine) to search, and, turned into search terms, to the database that holds this "
    "demo's library (Qdrant Cloud). Nothing else leaves. Questions and answers are not stored and not written to any "
    "log. The demo runs on Hugging Face, which hosts it under its own terms. "
    "Do not enter personal or medical details."
)

#: A copy somebody runs is not the public demo: it may call a model and the web, and it can keep what it is asked.
LOCAL_PRIVACY_NOTICE = (
    "**Privacy.** No accounts. This copy runs on your own computer or server. The app removes the personal details it "
    "recognises from your question, but it can miss some. The rest may be sent to the AI model provider set up for "
    "this copy, to PubMed, to web search services and Wikipedia, and to the database that holds the library. The "
    "question, with those details removed, and the answer are saved in this copy's database if one is connected, and "
    "answers are kept in its cache for up to an hour. Do not enter personal or medical details."
)

REPORT_PROBLEM = (
    f"**Report a problem:** [open an issue on GitHub]({ISSUES_URL}). Please do not include medical details."
)

EVALS_SCOPE = (
    "Three kinds of results, with their failures. The newest test looked at what one version of the search shows for new "
    "questions. The release tests, run on 2026-12-19, tested the whole demo as it was then, and both failed. The Phase 2 "
    "experiments are earlier work, measured before this demo's search changed, so they are not a test of what this demo "
    "shows today."
)

#: What a visitor reads when the search could not run: fixed text, never an exception or an internal address.
SERVICE_ERROR = "Something went wrong on our side, so this search did not run. Please try again in a minute."
#: While the in-process API loads its models after a quiet spell (owner ruling on the in-image test, 2026-12-19).
STARTING = ("The demo is starting up after a quiet spell. Searches will work in about three minutes; "
            "the saved example searches below work now.")

#: Beside the question box (reviewer, release 1.3.1): a question that introduces a person is not searched.
NO_NAMES = "Do not type names or personal details."
#: Beside the question box: a search never uses the question before it (owner, 2026-12-23).
QUESTION_HINT = "Each question is searched on its own. Name the condition or medicine each time."

#: The box's limit is the API's; a longer question used to read as a fault on our side (A33).
TOO_LONG = "This question is too long to search. Please shorten it to under 8,000 characters."
#: An identifier the protected boundary could not remove (the API's 422 IDENTIFIER_AT_EGRESS), in plain words (R2).
PERSONAL_DETAILS = ("This question seems to contain personal details, so it was not searched. Please ask it again "
                    "without them.")
#: Any other refusal of a question, on the public page (R2).
NOT_SEARCHED_GENERAL = "This question could not be searched. Please rephrase it and try again."
#: The input guard's "Invalid request", in plain words, on the public page (A33).
NOT_SEARCHED = ("This question was not searched, because part of it reads like an instruction to the app. Please ask "
                "the question on its own.")
#: Saved searches were stored with the live heading; where they are shown it reads as what they are (A33).
SAVED_PUBMED_HEADING = "From PubMed on the day it was saved, not from the reviewed library"

#: S9 (2026-12-26): how long the page waits for the next sign of a search before it offers another try. Measured: 95 of
#: 100 searches end within 13 seconds.
WAIT_SECONDS = 90
TIMED_OUT = "This search took too long, so it was stopped. Nothing is wrong with your question."
INTERRUPTED = "This search was stopped before it finished. Ask the question again to see its studies."
TRY_AGAIN = "Try this question again"
#: What is happening while a search runs: each line is shown when the step itself starts (mao.public_search.respond.STEPS).
STEPS = {"pubmed": "Searching PubMed", "library": "Searching the reviewed library",
         "rank": "Ranking the studies by how well they fit your question", "more": "Looking for more studies"}
FIT = "The authors conclude:"
FIT_ABSTRACT = "From the end of the abstract, which has no labelled conclusion. Harms and other results may stand earlier in it: open the whole abstract."
WHO, NO_WHO = "Who was studied:", "Who was studied: this page found no sentence on it in the abstract. Read the source."
LIMIT, NO_LIMIT = "A limit or a doubt the authors name:", "Limits: this page did not pick out a limit. Please read the abstract on PubMed."
LIMIT_ABOVE = "Limits: see the authors' words above."
WHOLE_ABSTRACT = "The whole abstract"
NO_CONCLUSION = "This page found no conclusion in the abstract. Please read the whole abstract."
RELATED_FOLD = "What its authors conclude"
EARLIER_SEARCHES = "Earlier searches"
SAVED_SEARCHES = "Saved example searches"
SAVED_PICKER = "Choose a saved search"
HOW_IT_WORKS = "How it works"
HOW_IT_WORKS_TEXT = """**What runs in this demo**
- Your question is checked for signs of an emergency and for personal medicine questions, by fixed rules.
- The demo searches PubMed, and a small library of articles that we reviewed for licence and origin.
- A small ranking model (MedCPT) puts the studies in order. Fixed rules leave out studies about another medicine or another group of people. They can miss some.
- The page shows the authors' own sentences. No AI writes, sums up or translates anything.

**What was only tried on our own computer**
- Answers written by an AI model. They did not reach our bar for release, so they are not here.
- Searching through links between medical terms (a graph). It did not help and was rejected."""

__all__ = ["EARLIER_SEARCHES", "HOW_IT_WORKS", "HOW_IT_WORKS_TEXT", "SAVED_PICKER", "SAVED_SEARCHES", "STEPS", "TIMED_OUT", "TRY_AGAIN", "WAIT_SECONDS", "ABOUT", "ABOUT_THIS_DEMO", "ASK", "CHAT_HEADING", "EXAMPLES", "EXAMPLES_LABEL", "EVALS_SCOPE", "ISSUES_URL", "LOCAL_PRIVACY_NOTICE", "NOT_SEARCHED", "NOT_SEARCHED_GENERAL", "PERSONAL_DETAILS",
           "NO_NAMES", "PRIVACY_NOTICE", "QUESTION_HINT", "READABLE_CAPTIONS", "REPORT_PROBLEM", "REPORT_TAB_ON_PUBLIC_PAGE",
           "RESULTS_TAB_LABEL", "VERSION", "SAVED_PUBMED_HEADING", "SERVICE_ERROR", "STARTING", "TOO_LONG"]
