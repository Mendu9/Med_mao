"""S9 part 1 (2026-12-26): "Evaluation & Reliability". One screen says what was tested, when, by whom, with what result
and what limit; each number stands with its own version and its own denominator; both failed tests stay in sight."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from app import public_page
from app.dashboard import ui
from tests.app.test_public_page_cleanup import _results, page  # noqa: F401 - the fixture

ROOT = Path(__file__).resolve().parents[2]


def _open_text(tab) -> str:
    """What the tab shows before anything is opened."""
    folded = {id(e.proto) for x in tab.expander for kind in ("markdown", "caption", "warning", "info") for e in getattr(x, kind)}
    return "\n".join(str(e.value) for e in tab if hasattr(e, "value") and e.type in ("markdown", "caption", "warning", "info")
                     and id(e.proto) not in folded)


def _tab(page):  # noqa: F811
    return _results(page(True))


def test_the_tab_has_its_new_name() -> None:
    assert public_page.RESULTS_TAB_LABEL == "Evaluation & Reliability"


def test_the_first_screen_says_what_a_reader_needs(page) -> None:  # noqa: F811
    text = _open_text(_tab(page))
    for needle in (ui.NOT_TESTED, "Search 1.2", "2026-12-25", "100 new questions", "Two AI readers", "no doctor", "91 of 100",
                   "166 and 164 of 200", "4 of 200", "**Main limit.**", "Not counted in this test: questions refused", ui.FULL_REPORT_URL):
        assert needle in text, needle


def test_both_failed_tests_are_in_sight_with_their_reasons(page) -> None:  # noqa: F811
    text = _open_text(_tab(page))
    assert text.count("**failed**") == 2 and text.count("2026-12-19") >= 1
    assert "one of the two AI readers objected to the wording of the emergency message" in text
    assert "not tested again" in text and "early Parkinson's disease" in text and "advanced disease" in text
    assert "two of the studies shown were about the wrong group of people" in text


def test_the_long_parts_are_folded(page) -> None:  # noqa: F811
    tab = _tab(page)
    assert not any(x.proto.expanded for x in tab.expander)
    shown = _open_text(tab)
    for folded in ("95% interval", ui.BANNER, public_page.EVALS_SCOPE):
        assert folded not in shown
    assert any("95% interval" in m.value for x in tab.expander for m in x.markdown)


def test_no_word_sounds_like_clinical_proof(page) -> None:  # noqa: F811
    text = _open_text(_tab(page)).lower()
    for word in ("accuracy", "accurate", "proven", "validated", "reliable", "safe to use", "certified"):
        assert word not in text, word


def test_numbers_of_the_search_test_are_those_of_its_record() -> None:
    record = ROOT / "reports" / "p3" / "SEARCH_1_2.md"
    if not record.exists():
        pytest.skip("the record is not part of a release")
    text = record.read_text(encoding="utf-8")
    assert "| 100 asked | **91** |" in text and "**83.0% / 82.0%**" in text and "**4 / 4 of 200**" in text
    values = dict(zip(ui.MEASURES, ui.VERSION_TESTS[0].results))
    assert values["Questions with at least one study shown"] == "91 of 100"
    assert [round(100 * int(n) / 200, 1) for n in re.findall(r"16\d", values["Shown studies that say something about the question"])] == [83.0, 82.0]


def test_a_new_test_of_this_version_has_its_places(page, monkeypatch) -> None:  # noqa: F811
    """Six measures, each apart; what a test did not count is said, never left out or filled from another test."""
    assert len(ui.MEASURES) == 6
    assert all(len(t.results) == 6 for t in ui.VERSION_TESTS)
    assert ui.VERSION_TESTS[0].results[3:] == (ui.NOT_COUNTED,) * 3
    assert ui.VERSION_TESTS[0].version != public_page.VERSION
    new = ui.VersionTest(public_page.VERSION, "2027-01-02", "80 new questions", "The new test's own verdict.",
                         ("70 of 80", "300 of 350", "2 of 350", "20 of 20", "0 of 80", "6 of 12"), "Its limit.")
    text = ui.version_test_text(new, public_page.VERSION)
    assert ui.NOT_TESTED not in text and "The new test's own verdict." in text and "6 of 12" in text
    assert ui.NOT_TESTED in ui.version_test_text(ui.VERSION_TESTS[0], public_page.VERSION)
