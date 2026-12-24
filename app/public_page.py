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

#: The 43% check judged another graph, not the one drawn, so its figure is in the tab's note, not in the label.
GRAPH_TAB_LABEL = "Rejected experiment: a map of links"
RESULTS_TAB_LABEL = "Test results"

#: Under the title, and above the question box, on the public page: what the demo does, and nothing it does not do.
ABOUT = "Search published research on the brain, stroke, dementia, and the heart and blood vessels."
ASK = ("Ask a question in your own words. The demo searches PubMed and a small reviewed library, and shows what the "
       "studies' authors concluded, in their own words. No AI writes the answer.")

#: Streamlit draws captions at 60% opacity: 3.7:1 on white, under the 4.5:1 minimum. The notices are captions.
READABLE_CAPTIONS = ('<style>[data-testid="stCaptionContainer"] {color: inherit !important; opacity: 0.85;}</style>')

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
    "Two sets of results, with their failures. The release tests, run on 2026-12-19, tested the whole search of this "
    "demo. Everything else is Phase 2: earlier experiments, measured before this demo's search changed. They are not a "
    "test of what this demo shows today."
)

#: What a visitor reads when the search could not run: fixed text, never an exception or an internal address.
SERVICE_ERROR = "Something went wrong on our side, so this search did not run. Please try again in a minute."
#: While the in-process API loads its models after a quiet spell (owner ruling on the in-image test, 2026-12-19).
STARTING = ("The demo is starting up after a quiet spell. Searches will work in about three minutes; "
            "the saved example searches below work now.")

#: Beside the question box: a search never uses the question before it (owner, 2026-12-23).
QUESTION_HINT = "Each question is searched on its own. Name the condition or medicine each time."

__all__ = ["ABOUT", "ASK", "EVALS_SCOPE", "GRAPH_TAB_LABEL", "ISSUES_URL", "LOCAL_PRIVACY_NOTICE", "PRIVACY_NOTICE",
           "QUESTION_HINT", "READABLE_CAPTIONS", "REPORT_PROBLEM", "RESULTS_TAB_LABEL", "SERVICE_ERROR", "STARTING"]
