"""S9 (2026-12-26): how the public chat lays out an answer, what it no longer says twice, and the way on after a failure."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from app import public_page
from mao.public_search import display
from tests.app.test_saved_searches_page import _expanders_inside_expanders, _text_under

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")
QUESTION = "Does aspirin prevent recurrent stroke?"


def _study(n: int) -> dict:
    return {"pmid": str(n), "title": f"Study {n}", "label": "2020", "journal": "J", "types": ["Randomized Controlled Trial"],
            "conclusions": [{"label": "CONCLUSIONS", "text": f"Part {n}."}], "abstract": [],
            "shown": {"fits": {"text": f"Part {n}.", "concluded": True}, "who": f"{n} adults were enrolled.",
                      "limit": None, "limit_in_text": False}}


def _reply(studies: list[dict], opening: str = "Opening line.") -> tuple[str, dict]:
    return (f"{opening}\n\n**{display.PUBMED_HEADING}**\n\nold layout\n\n{display.DISCLAIMER}",
            {"evidence_search": {"studies": studies, "passages": []}})


@pytest.fixture()
def ask(monkeypatch: pytest.MonkeyPatch):
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in ("SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SPACE_ID", "owner/space")
    posts: list[dict] = []

    class Stream:
        status_code = 200

        def __init__(self, frames):
            self.frames = frames

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            for frame in self.frames:
                if isinstance(frame, Exception):
                    raise frame
                yield f"data: {frame}"

    def run(*frames, question: str = QUESTION, at: AppTest | None = None) -> AppTest:
        def post(url, **k):
            posts.append({"url": url, **k})
            return Stream(frames)

        monkeypatch.setattr(requests, "post", post)
        at = at or AppTest.from_file(APP, default_timeout=60).run()
        at.chat_input[0].set_value(question).run()
        at.run()  # AppTest keeps what was drawn before the page's own rerun; a browser does not
        assert not at.exception, [e.message for e in at.exception]
        return at

    run.posts = posts
    return run


def _answer(ask, studies: list[dict], **k) -> AppTest:
    text, meta = _reply(studies)
    return ask(json.dumps(text), f"__meta__:{json.dumps(meta)}", "[DONE]", **k)


def _open_text(node) -> str:
    """What is read without opening anything."""
    if getattr(node, "type", "") == "expander":
        return ""
    own = str(getattr(node, "value", "")) if getattr(node, "type", "") in ("markdown", "caption", "warning", "info") else ""
    return "\n".join([own, *(_open_text(c) for c in (getattr(node, "children", None) or {}).values())])


def test_three_studies_are_open_and_the_rest_is_folded(ask) -> None:
    at = _answer(ask, [_study(n) for n in range(1, 6)])
    text = _open_text(at.tabs[0])
    for n in (1, 2, 3):
        assert f"https://pubmed.ncbi.nlm.nih.gov/{n}/" in text and f"Part {n}." in text and f"{n} adults were enrolled." in text
    assert "Study 4" not in text and "old layout" not in text and "Opening line." in text
    assert text.count(public_page.NO_LIMIT) == 3
    more = next(e for e in at.expander if e.label == "2 more studies")
    assert "Part 4." in _text_under(more) and "Part 5." in _text_under(more)
    assert _expanders_inside_expanders(at._tree) == []


def test_the_end_of_an_abstract_is_never_called_a_conclusion(ask) -> None:
    study = {**_study(1), "conclusions": [], "abstract": [{"label": "", "text": "All of it."}]}
    study["shown"]["fits"]["concluded"] = False
    at = _answer(ask, [study])
    assert public_page.FIT_ABSTRACT in _open_text(at.tabs[0]) and public_page.FIT not in _open_text(at.tabs[0])
    assert "All of it." in _text_under(next(e for e in at.expander if e.label.startswith(public_page.WHOLE_ABSTRACT)))


def test_a_folded_study_never_denies_the_limit_in_its_own_words(ask) -> None:
    study = _study(4)
    study["shown"]["limit_in_text"] = True
    at = _answer(ask, [_study(1), _study(2), _study(3), study])
    more = _text_under(next(e for e in at.expander if e.label == "1 more study"))
    assert public_page.LIMIT_ABOVE in more and public_page.NO_LIMIT not in more


def test_a_number_and_the_german_notice_are_never_folded(ask) -> None:
    from app.streamlit_app import GERMAN_NOTICE
    from mao.public_search import respond

    number = respond.answer("Wie lautet die Notrufnummer in Deutschland?")["response"]
    at = ask(json.dumps(number), "[DONE]", question="Wie lautet die Notrufnummer in Deutschland?")
    at = ask(json.dumps(f"{GERMAN_NOTICE}\n\nEtwas."), "[DONE]", question="Was sind Warnzeichen eines Schlaganfalls?", at=at)
    at = _answer(ask, [_study(1)], at=at)
    text = _open_text(at.tabs[0])
    assert "116117" in text and GERMAN_NOTICE in text


def test_the_german_notice_stays_after_an_earlier_emergency(ask) -> None:
    from app.streamlit_app import GERMAN_NOTICE

    at = ask("[DONE]", question="Mein Gesicht haengt und ich kann den Arm nicht heben, Schlaganfall")
    at = ask(json.dumps("Etwas."), "[DONE]", question="Was sind die Warnzeichen eines Schlaganfalls?", at=at)
    assert GERMAN_NOTICE in at.session_state["messages"][-1]["content"]


def test_the_disclaimer_and_the_emergency_line_are_shown_once(ask) -> None:
    from app.streamlit_app import EMERGENCY_NOTICE

    text, meta = _reply([_study(1)], opening=f"{EMERGENCY_NOTICE}\n\nOpening line.")
    at = ask(json.dumps(text), f"__meta__:{json.dumps(meta)}", "[DONE]")
    shown = _open_text(at.tabs[0])
    assert shown.count(display.SEARCH_DISCLAIMER) == 1
    assert shown.count(EMERGENCY_NOTICE) == 1, "the one that opens the tab"
    assert at.session_state["messages"][-1]["content"].count(display.DISCLAIMER) == 1, "what is stored stays whole"


def test_a_text_with_no_records_is_shown_word_for_word(ask) -> None:
    refusal = "This demo does not answer questions about a personal dose. Ask your doctor or pharmacist."
    assert refusal in _open_text(ask(json.dumps(refusal), "[DONE]").tabs[0])


def test_an_emergency_message_is_never_folded_away(ask) -> None:
    from app.streamlit_app import _emergency_check

    urgent = "My face is drooping and I cannot lift my arm"
    message = _emergency_check(urgent).message
    assert message
    at = ask("[DONE]", question=urgent)
    at = _answer(ask, [_study(1)], at=at)
    first = message.splitlines()[0]
    assert first in _open_text(at.tabs[0])


def test_earlier_searches_are_folded(ask) -> None:
    at = _answer(ask, [_study(1)], question="First question about aspirin?")
    at = _answer(ask, [_study(2)], question="Second question about aspirin?", at=at)
    text = _open_text(at.tabs[0])
    assert "Part 2." in text and "First question" not in text
    assert "Study 1" in _text_under(next(e for e in at.expander if e.label == "First question about aspirin?"))
    assert _expanders_inside_expanders(at._tree) == []


def test_the_page_asks_for_the_steps_and_names_them(ask, monkeypatch) -> None:
    from streamlit.delta_generator import DeltaGenerator

    seen, markdown = [], DeltaGenerator.markdown
    monkeypatch.setattr(DeltaGenerator, "markdown", lambda self, body, *a, **k: (seen.append(str(body)), markdown(self, body, *a, **k))[1])
    at = ask("__step__:pubmed", "__step__:rank", json.dumps("Done."), "[DONE]")
    assert ask.posts[-1]["headers"]["X-MAO-Steps"] == "1" and ask.posts[-1]["timeout"][1] == public_page.WAIT_SECONDS
    assert f"- {public_page.STEPS['pubmed']}: finished\n- **{public_page.STEPS['rank']} …**" in seen
    assert public_page.STEPS["pubmed"] not in _open_text(at.tabs[0]), "gone once the answer is there"


def test_every_step_of_the_search_has_its_words() -> None:
    from mao.public_search import respond

    assert set(public_page.STEPS) == set(respond.STEPS)


def _late() -> Exception:
    """What requests raises when the wait ends between two frames."""
    from requests.packages.urllib3.exceptions import ReadTimeoutError

    return requests.exceptions.ConnectionError(ReadTimeoutError(None, "/chat/stream", "Read timed out."))


@pytest.mark.parametrize("slow", [requests.exceptions.ReadTimeout("slow"), _late()], ids=["first frame", "later frame"])
def test_after_a_timeout_the_same_question_can_be_tried_again(ask, slow) -> None:
    at = ask("__step__:pubmed", slow)
    assert public_page.TIMED_OUT in _open_text(at.tabs[0])
    assert len([p for p in ask.posts if "/chat" in p["url"]]) == 1, "no second long wait"
    at.button(key="try_again").click().run()
    assert not at.exception
    assert ask.posts[-1]["json"]["query"] == QUESTION


def test_a_good_answer_offers_no_second_try(ask) -> None:
    assert not [b for b in _answer(ask, [_study(1)]).button if b.key == "try_again"]


@pytest.mark.parametrize("status", [429, 503])
def test_a_late_refusal_is_a_plain_message(ask, status) -> None:
    at = ask(f"__refused__:{json.dumps({'status': status, 'detail': 'busy' if status == 429 else 'internal words'})}")
    text = _open_text(at.tabs[0])
    assert "internal words" not in text and "__refused__" not in text
    assert (public_page.SERVICE_ERROR in text) == (status == 503)


def test_how_it_works_says_what_was_only_tried_at_home(ask) -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    text = _text_under(next(e for e in at.expander if e.label == public_page.HOW_IT_WORKS))
    assert "What runs in this demo" in text and "What was only tried on our own computer" in text
    assert not [b for b in at.button if b.label == "Clear conversation"], "nothing to clear yet"
    assert len([b for b in at.button if b.key and b.key.startswith("example_")]) == 3


def test_a_search_ended_by_a_new_question_says_so(ask) -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.session_state["messages"] = [{"role": "user", "content": "First question about aspirin?"}]
    at = _answer(ask, [_study(1)], at=at)
    first = next(e for e in at.expander if e.label == "First question about aspirin?")
    assert public_page.INTERRUPTED in [c.value for c in first.caption]


def test_the_chosen_saved_search_stays_after_an_answer(ask) -> None:
    """Streamlit 1.40 forgets a widget that is drawn after the page's own rerun."""
    at = AppTest.from_file(APP, default_timeout=60).run()
    choice = at.selectbox(key="saved_search").options[1]
    at.selectbox(key="saved_search").set_value(choice).run()
    at = _answer(ask, [_study(1)], at=at)
    assert at.selectbox(key="saved_search").value == choice


def test_the_bar_of_streamlit_does_not_cover_the_title() -> None:
    """Seen on 1.40 in Chrome: with less space above it, the title was hidden behind an opaque bar."""
    assert '[data-testid="stHeader"] {background: transparent;' in public_page.READABLE_CAPTIONS


def test_a_reply_about_a_country_that_is_not_listed_is_never_folded(ask) -> None:
    meta = f"__meta__:{json.dumps({'intent': 'emergency_numbers'})}"
    at = ask(json.dumps("Call your local number."), meta, "[DONE]", question="What is the emergency number in Japan?")
    assert "Call your local number." in _open_text(_answer(ask, [_study(1)], at=at).tabs[0])


@pytest.mark.parametrize("main, beside", [(1, 1), (0, 1), (1, 0), (5, 3)])
def test_related_studies_stand_under_their_own_heading(ask, main, beside) -> None:
    """Search 1.3 on the page: title, design, year and link are read at once, the conclusion is folded."""
    heading = f"**{display.RELATED_HEADING}**"
    studies = [_study(n) for n in range(1, main + 1)]
    related = [{**_study(n), "title": f"Beside {n}"} for n in range(21, 21 + beside)]
    opening = "Opening line." if main else f"Opening line.\n\n{display.NO_PUBMED_MATCH}"
    blocks = [opening, *([f"**{display.PUBMED_HEADING}**", "old layout"] if main else []), *([heading, "old layout"] if beside else [])]
    meta = {"evidence_search": {"studies": studies, "related": related, "passages": []}}
    at = ask(json.dumps("\n\n".join(blocks)), f"__meta__:{json.dumps(meta)}", "[DONE]")
    text = _open_text(at.tabs[0])
    assert text.count(heading) == bool(beside) and "Opening line." in text
    assert ("old layout" in text) is False
    if not main:
        assert display.NO_PUBMED_MATCH in text and f"**{display.PUBMED_HEADING}**" not in text
    for n, study in enumerate(related, main + 1):
        below = text[text.index(heading):]
        assert f"**{n}. [Beside {study['pmid']}](https://pubmed.ncbi.nlm.nih.gov/{study['pmid']}/)**" in below
        assert "2020" in below and "Randomized Controlled Trial" in below and f"Part {study['pmid']}." not in below
        fold = next(e for e in at.expander if e.label == f"{public_page.RELATED_FOLD}: study {n}")
        assert f"Part {study['pmid']}." in _text_under(fold)
    assert _expanders_inside_expanders(at._tree) == []


def test_an_earlier_search_keeps_its_related_studies(ask) -> None:
    meta = {"evidence_search": {"studies": [_study(1)], "related": [{**_study(21), "title": "Beside"}], "passages": []}}
    text = f"Opening.\n\n**{display.PUBMED_HEADING}**\n\nx\n\n**{display.RELATED_HEADING}**\n\nx"
    at = ask(json.dumps(text), f"__meta__:{json.dumps(meta)}", "[DONE]", question="First question about aspirin?")
    at = _answer(ask, [_study(2)], at=at)
    fold = _text_under(next(e for e in at.expander if e.label == "First question about aspirin?"))
    assert display.RELATED_HEADING in fold and "Beside" in fold and "Part 21." in fold
    assert _expanders_inside_expanders(at._tree) == []


def test_a_study_without_a_conclusion_says_so(ask) -> None:
    study = {**_study(1), "conclusions": [], "abstract": [{"label": "METHODS AND RESULTS", "text": "We enrolled 40 adults."}]}
    study["shown"]["fits"] = None
    assert public_page.NO_CONCLUSION in _open_text(_answer(ask, [study]).tabs[0])


def test_the_page_never_says_that_no_limit_is_named() -> None:
    assert public_page.NO_LIMIT == "Limits: this page did not pick out a limit. Please read the abstract on PubMed."
