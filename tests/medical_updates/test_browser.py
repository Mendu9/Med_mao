"""The Medical updates tab in a real browser: what is chosen and what is listed agree, also after a question in the chat.

AppTest cannot show this fault: there the browser's own memory of a choice is missing. Skipped where there is no browser."""
from __future__ import annotations

import re
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect
NEWS, TRIALS = "News and notices", "Clinical trials"
WAITING = "A search is running."


@pytest.fixture(scope="module")
def address() -> Iterator[str]:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    server = subprocess.Popen([sys.executable, str(Path(__file__).with_name("serve.py")), str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1).close()
                break
            except OSError:
                time.sleep(0.5)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.kill()
        server.wait()


@pytest.fixture(scope="module")
def browser() -> Iterator[object]:
    with playwright.sync_playwright() as p:
        for channel in (None, "chrome", "msedge"):
            try:
                opened = p.chromium.launch(channel=channel)
                break
            except playwright.Error:
                continue
        else:
            pytest.skip("no browser on this machine")
        yield opened
        opened.close()


@pytest.fixture(params=[(1280, 900), (390, 844)], ids=["desktop", "phone"])
def page(request: pytest.FixtureRequest, browser, address: str) -> Iterator[object]:
    opened = browser.new_page(viewport=dict(zip(("width", "height"), request.param, strict=True)))
    opened.set_default_timeout(20_000)
    opened.goto(address)
    _tab(opened, "Medical updates")
    expect(opened.get_by_text("3 more notices on this event")).to_be_visible(timeout=20_000)
    _view(opened, "Everything")
    _listed(opened, "News entry", 20)
    yield opened
    opened.close()


def _tab(page, name: str) -> None:
    page.get_by_role("tab", name=name, exact=True).click()


def _view(page, name: str) -> None:
    page.get_by_text(name, exact=True).click()


def _ask(page) -> None:
    _tab(page, "Chat")
    page.get_by_test_id("stChatInputTextArea").fill("Hello")
    page.keyboard.press("Enter")
    expect(page.get_by_role("button", name="Clear conversation")).to_be_visible()
    expect(page.get_by_test_id("stChatMessage")).to_have_count(2)
    expect(page.get_by_test_id("stStatusWidget")).to_have_count(0)
    page.wait_for_timeout(1500)  # the second run, after the answer, is the one that lost the choice
    _tab(page, "Medical updates")


def _entries(page, title: str):
    return page.get_by_role("link", name=re.compile(rf"^{title} \d\d$")).filter(visible=True)


def _listed(page, title: str, count: int) -> None:
    expect(_entries(page, title)).to_have_count(count, timeout=20_000)
    other = "News entry" if title == "Trial entry" else "Trial entry"
    expect(_entries(page, other)).to_have_count(0)


def test_trials_stay_chosen_and_listed_after_a_chat_question(page) -> None:
    _view(page, TRIALS)
    _listed(page, "Trial entry", 20)
    _ask(page)
    _listed(page, "Trial entry", 20)
    _view(page, NEWS)
    _listed(page, "News entry", 20)


def test_news_stays_chosen_and_listed_after_a_chat_question(page) -> None:
    _view(page, TRIALS)
    _listed(page, "Trial entry", 20)
    _view(page, NEWS)
    _listed(page, "News entry", 20)
    _ask(page)
    _listed(page, "News entry", 20)
    _view(page, TRIALS)
    _listed(page, "Trial entry", 20)


def test_a_filter_stays_with_its_list_after_a_chat_question(page) -> None:
    page.get_by_text("Filter the list", exact=True).filter(visible=True).click()
    page.get_by_role("combobox", name=re.compile("Topic")).filter(visible=True).click()
    page.get_by_role("option", name="Cancer", exact=True).click()
    expect(_entries(page, "News entry").first).to_have_text("News entry 01")
    expect(_entries(page, "News entry").nth(1)).to_have_text("News entry 03")
    _ask(page)
    expect(_entries(page, "News entry").nth(1)).to_have_text("News entry 03")
    expect(page.get_by_text("Cancer", exact=True).filter(visible=True)).to_have_count(1)


def test_show_more_counts_for_one_list(page) -> None:
    page.get_by_role("button", name="Show more").filter(visible=True).click()
    _listed(page, "News entry", 36)  # and the four outbreak notices
    _view(page, TRIALS)
    _listed(page, "Trial entry", 20)
    _ask(page)
    _view(page, NEWS)
    _listed(page, "News entry", 36)  # and the four outbreak notices


def test_while_an_answer_is_awaited_the_other_list_never_stands_under_the_choice(page) -> None:
    _tab(page, "Chat")
    page.get_by_test_id("stChatInputTextArea").fill("Slow question about stroke")
    page.keyboard.press("Enter")
    expect(page.get_by_test_id("stChatMessage").first).to_be_visible()
    _tab(page, "Medical updates")
    _view(page, TRIALS)
    page.wait_for_timeout(300)
    assert _entries(page, "News entry").count() == 0
    expect(page.get_by_text(WAITING)).to_be_visible()  # why a choice made now does nothing yet
    page.wait_for_timeout(1000)  # Streamlit fades what waits
    for text in (WAITING, "Not for emergencies."):
        faded = page.get_by_text(text).filter(visible=True).first.evaluate(
            "e => { let least = 1; for (; e; e = e.parentElement) least = Math.min(least, getComputedStyle(e).opacity); return least }")
        assert faded == 1, text
    expect(page.get_by_text(WAITING)).not_to_be_visible(timeout=20_000)
    _listed(page, "Trial entry", 20)


def test_a_choice_in_the_tab_itself_does_not_bring_the_waiting_line(page) -> None:
    _view(page, "Most relevant")
    for _ in range(10):
        page.wait_for_timeout(100)
        assert not page.get_by_text(WAITING).is_visible()
    _view(page, "Everything")
    _listed(page, "News entry", 20)
