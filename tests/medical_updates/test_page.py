"""The Medical updates tab: on, and gone with one switch; when on, plain text, filters, honest notices, and never part of a search."""
from __future__ import annotations

import importlib
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import medical_updates as page
from mao import medical_updates as updates

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "app" / "streamlit_app.py")
NOW = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
FEEDS = {feed.key: feed for feed in updates.FEEDS}


def _item(n: int = 1, **changes: object) -> updates.Item:
    values = {"id": f"id{n}", "title": f"Title {n}", "url": f"https://www.who.int/news/item/{n}", "source": "WHO",
              "kind": "Statement", "published": NOW - timedelta(days=n), "topics": ("Infections",)} | changes
    return updates.Item(**values)


TRIAL = _item(3, id="NCT1", title="A stroke trial", url="https://clinicaltrials.gov/study/NCT1", kind="Changed trial",
              source="ClinicalTrials.gov", topics=("Brain and nerves",), status="Recruiting", event="2025-07",
              countries=("France", "Germany", "Italy", "Spain", "Austria"), changed=NOW - timedelta(days=2))


def _put(key: str, *items: updates.Item, **changes: object) -> None:
    values = {"items": items, "checked": NOW, "tried": NOW} | changes
    updates._states[key] = updates.State(**values)


@pytest.fixture()
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    importlib.reload(importlib.import_module("app.graph_explorer"))
    for name in ("SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE", "MAO_OPERATOR_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setattr(updates, "_states", {})
    monkeypatch.setattr(updates, "_now", lambda: NOW)
    monkeypatch.setattr(updates, "start", lambda: None)
    monkeypatch.setattr(updates, "wait", lambda seconds: False)
    monkeypatch.setattr(updates, "running", lambda: frozenset())
    return AppTest.from_file(APP, default_timeout=60)


@pytest.fixture()
def on(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(page, "ON", True)
    for feed in updates.FEEDS:
        _put(feed.key)
    _put("who_news", _item(1), _item(40, title="Old one"))
    _put("ecdc_news", _item(2, title="Flu in Europe", source="ECDC", url="https://www.ecdc.europa.eu/en/a",
                            topics=("Vaccines",)))
    _put("trials", TRIAL, data_date=NOW - timedelta(days=4))
    return app


def _list(at: AppTest, name: str = page.NEWS):
    """One of the two lists: each is a tab of its own inside the tab."""
    assert not at.exception, [e.message for e in at.exception]
    return next(tab for tab in at.tabs if tab.label == name)


def _shown(at) -> str:
    if isinstance(at, AppTest):
        assert not at.exception, [e.message for e in at.exception]
    return "\n".join(str(e.value) for kind in (at.markdown, at.caption, at.info, at.warning) for e in kind)


def test_this_release_shows_the_tab_last_on_the_public_page_and_in_the_full_app(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    assert page.ON is True
    assert [t.label for t in app.run().tabs] == ["Chat", "Evaluation & Reliability", page.LABEL]
    monkeypatch.delenv("SPACE_ID")
    assert app.run().tabs[-1].label == page.LABEL


def test_switched_off_there_is_no_tab_and_no_source_is_asked(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[int] = []
    monkeypatch.setattr(updates, "start", lambda: started.append(1))
    monkeypatch.setattr(page, "ON", False)
    assert page.tabs() == []
    assert page.LABEL not in [t.label for t in app.run().tabs] and not started


def test_on_the_news_is_shown_with_source_kind_dates_and_link(on: AppTest) -> None:
    shown = _shown(_list(on.run()))
    assert "[Title 1](https://www.who.int/news/item/1)" in shown
    assert "WHO · Statement · Published 25 Dec 2026" in shown
    assert "Last checked 26 Dec 2026, 12:00 UTC" in shown
    assert "A stroke trial" not in shown


def _everything(at: AppTest) -> AppTest:
    return at.run().radio(key="updates_choice").set_value(page.EVERYTHING).run()


def test_the_sources_own_words_are_marked_as_such_and_escaped(on: AppTest) -> None:
    _put("who_news", _item(1, text="Three *cases* were found."), _item(2))
    shown = _shown(on.run())
    assert "In WHO's words: “Three \\*cases\\* were found\\.”" in shown and shown.count("In WHO's words") == 1


def test_a_trial_says_purpose_people_results_and_only_a_proven_change(on: AppTest) -> None:
    facts = {"text": "To test a drug.", "who": "all sexes, 18 Years or older", "sites": 4, "status": "Completed"}
    was = updates.Was(NOW - timedelta(days=9), "Recruiting", 4, None)
    _put("trials", replace(TRIAL, **facts, was=was), replace(TRIAL, id="NCT2", **facts), replace(TRIAL, id="NCT3", **facts, results=NOW.date(), was=was),
         replace(TRIAL, id="NCT4", kind="New trial"))
    shown = _shown(_list(on.run(), page.TRIALS))
    assert shown.count("Compared with the record of 17 Dec 2026: Status: Recruiting, now Completed") == 2
    assert shown.count("; Results posted") == 1 and shown.count(page.UPDATED) == 1 and shown.count(page.NEW_RECORD) == 1
    assert shown.count("Completed · No results posted") == 2 and shown.count("Completed · Results posted 26 Dec 2026") == 1
    assert "In the registry record's words: “To test a drug\\.”" in shown and "Who can take part: all sexes, 18 Years or older" in shown


def test_notices_on_one_event_stand_under_one_entry_with_all_links(on: AppTest) -> None:
    kind = {"kind": "Outbreak notice"}
    _put("who_outbreaks", *(_item(n, id=f"d{n}", title="Ebola - Congo", url=f"https://www.who.int/d/{n}", **kind) for n in range(3, 8)))
    _put("who_news", _item(1), _item(2, title="Ebola in Congo: aid arrives"))
    at = on.run()
    assert "5 more notices on this event" in [e.label for e in _list(at).expander]
    assert all(f"https://www.who.int/d/{n})" in _shown(at) for n in range(3, 8)) and "Ebola in Congo" in _shown(at)


def test_an_opinion_of_ema_is_not_shown_as_a_recommendation(on: AppTest) -> None:
    kind = {"kind": "New medicine or opinion", "source": "EMA", "topics": ()}
    _put("ema_new", *(_item(3, id=f"e{n}", title=f"EPAR: {n}, Status: Opinion", **kind) for n in range(3)))
    assert _shown(on.run()).count(page.OPINION) == 2, "once for the entry, once for the folded ones"


def test_the_line_on_the_choice_says_how_many_of_each_kind() -> None:
    assert "up to 2 safety alerts, 4 outbreaks and 2 decisions on medicines" in page.HOW_CHOSEN


def test_filters_in_use_are_said_outside_the_folded_box(on: AppTest) -> None:
    at = _everything(on)
    assert page.IN_USE not in _shown(at)
    at = at.selectbox(key="updates_news_topic").set_value("Infections").run()
    line = next(c.value for c in at.caption if c.value.startswith(page.IN_USE))
    assert line == f"{page.IN_USE} Topic: Infections" and line not in [c.value for e in at.expander for c in e.caption]


def test_with_nothing_relevant_the_page_says_where_the_rest_is(on: AppTest) -> None:
    _put("who_news", _item(40))
    _put("ecdc_news")
    assert page.NOTHING_RELEVANT in _shown(on.run()) and "Title 40" in _shown(_everything(on))


def test_trials_have_their_own_view_with_status_dates_and_countries(on: AppTest) -> None:
    shown = _shown(_list(on.run(), page.TRIALS))
    assert "A stroke trial" in shown and "Title 1" not in shown
    assert "Recruiting · France, Germany, Italy and 2 more · Updated 24 Dec 2026" in shown
    assert "[Registry record NCT1](https://clinicaltrials.gov/study/NCT1)" in shown and page.UPDATED in shown
    folded = next(e for e in _list(on.run(), page.TRIALS).expander if e.label == page.MORE_FACTS)
    assert "First posted 23 Dec 2026 · Trial start 2025-07 · France, Germany, Italy, Spain, Austria" in _shown(folded)
    assert "ClinicalTrials.gov processed this data on 22 Dec 2026" in shown


def test_the_date_that_orders_the_list_stands_first(on: AppTest) -> None:
    _put("who_news", _item(1, title="Newer"), _item(5, title="Older but changed today", changed=NOW))
    at = _everything(on)
    shown = _shown(_list(at))
    assert shown.index("Newer") < shown.index("Older but changed today")
    assert "Published 21 Dec 2026 · Last changed 26 Dec 2026" in shown


def test_the_filters(on: AppTest) -> None:
    at = _everything(on)
    at = at.selectbox(key="updates_news_source").set_value("ECDC").run()
    assert "Flu in Europe" in _shown(at) and "Title 1" not in _shown(at)
    at = at.selectbox(key="updates_news_topic").set_value("Infections").run()
    assert page.NOTHING in _shown(at)
    at = at.selectbox(key="updates_news_source").set_value(page.ALL).run()
    assert "Title 1" in _shown(at) and "Flu in Europe" not in _shown(at)
    at = at.selectbox(key="updates_news_since").set_value("Last 7 days").run()
    assert "Old one" not in _shown(at) and "Title 1" in _shown(at)


def test_medical_entries_come_first_and_everything_is_one_click_away(on: AppTest) -> None:
    _put("ema_news", _item(3, title="Business hours", source="EMA", kind="News", topics=()))
    at = on.run()
    assert at.radio(key="updates_choice").value == page.RELEVANT and page.HOW_CHOSEN in _shown(at)
    assert "Flu in Europe" in _shown(at) and "Business hours" not in _shown(at)
    assert not _list(at).selectbox, "a short list needs no filters"
    at.radio(key="updates_choice").set_value(page.EVERYTHING).run()
    assert "Flu in Europe" in _shown(at) and "Business hours" in _shown(at)
    assert not _list(at, page.TRIALS).radio, "every trial is medical"


def test_the_country_filter_is_only_for_trials(on: AppTest) -> None:
    at = _everything(on)
    assert [s.label for s in _list(at).selectbox] == ["Source", "Topic", "Date"]
    assert [s.label for s in _list(at, page.TRIALS).selectbox] == ["Country", "Topic", "Date"]
    assert at.selectbox(key="updates_trials_country").options == [page.ALL, *sorted(TRIAL.countries)]


def test_long_lists_come_in_parts(on: AppTest) -> None:
    _put("who_news", *(_item(n, title=f"Entry number {n:03}") for n in range(1, 60)))
    _put("ecdc_news")
    at = _everything(on)
    assert _shown(at).count("Entry number") == page.PART
    assert _shown(at.button(key="updates_news_more").click().run()).count("Entry number") == 2 * page.PART


def _many(on: AppTest) -> None:
    _put("ecdc_news")
    topics = ("Infections", "Cancer")
    _put("who_news", *(_item(n, title=f"Entry number {n:03}", topics=(topics[n % 2],)) for n in range(1, 120)))
    _put("trials", *(replace(TRIAL, id=f"NCT{n}", title=f"Trial number {n:03}") for n in range(1, 60)))


def test_show_more_counts_for_one_list_and_starts_again_when_a_filter_of_that_list_changes(on: AppTest) -> None:
    _many(on)
    at = _everything(on).button(key="updates_news_more").click().run()
    assert _shown(at).count("Entry number") == 2 * page.PART and _shown(at).count("Trial number") == page.PART
    at = at.selectbox(key="updates_trials_topic").set_value("Brain and nerves").run()
    assert _shown(at).count("Entry number") == 2 * page.PART
    at = at.selectbox(key="updates_news_topic").set_value("Cancer").run()
    assert _shown(at).count("Entry number") == page.PART


def test_filters_and_counts_outlive_a_run_that_ends_before_the_tab_is_drawn(on: AppTest) -> None:
    """`st.rerun()` after an answer in the chat ends the run early, and Streamlit then forgets the widgets it did not draw."""
    _many(on)
    script = ("import streamlit as st\nfrom app import medical_updates\n"
              "if not st.session_state.get('ends_early'):\n    medical_updates.render()\n")
    at = _everything(AppTest.from_string(script, default_timeout=30))
    chosen = {"updates_news_source": "WHO", "updates_news_topic": "Cancer", "updates_news_since": "Last 12 months",
              "updates_trials_country": "France", "updates_trials_topic": "Brain and nerves", "updates_trials_since": "Last 90 days"}
    for key, value in chosen.items():
        at.selectbox(key=key).set_value(value)
    at.run().button(key="updates_news_more").click().run()
    at.session_state["ends_early"] = True
    assert not at.run().selectbox
    at.session_state["ends_early"] = False
    at.run()
    assert {key: at.selectbox(key=key).value for key in chosen} == chosen and at.radio(key="updates_choice").value == page.EVERYTHING
    assert _shown(at).count("Entry number") == 2 * page.PART


def test_a_kept_country_that_no_trial_has_any_more_is_dropped(on: AppTest) -> None:
    at = on.run().selectbox(key="updates_trials_country").set_value("Spain").run()
    _put("trials", replace(TRIAL, countries=("France",)))
    at = at.run()
    assert at.selectbox(key="updates_trials_country").value == page.ALL and "A stroke trial" in _shown(at)


HOSTILE = ("<script>alert(1)</script> ![x](https://evil.example/p.png) [a](https://evil.example) **b** `c` $d$ "
           ":red[e] :smile: www.evil.example")


def test_hostile_text_is_escaped(on: AppTest) -> None:
    _put("who_news", _item(1, title=HOSTILE, text=HOSTILE))
    line = next(m.value for m in on.run().markdown if "alert" in m.value)
    text = line[line.index("[") + 1:line.rindex("](https://www.who.int/")]
    for n, character in enumerate(text):
        if character in "<>![]()*`$:_|~#&":
            assert text[n - 1] == "\\", text[n - 3:n + 3]
    assert ":smile:" not in text.replace("\\", "")
    words = line[line.index("“") + 1:line.rindex("”")]
    assert words == text, "a source's text is escaped as its title is"
    assert not any(m.allow_html for m in on.run().markdown if "alert" in m.value)


def test_notes_are_said(on: AppTest) -> None:
    _put("who_news", _item(1, note=updates.TITLE_CHANGED), _item(2, note=updates.WITHDRAWN))
    assert updates.TITLE_CHANGED in _shown(on.run()) and updates.WITHDRAWN in _shown(on.run())


def test_older_entries_are_in_the_same_list_and_the_date_filter(on: AppTest) -> None:
    ecdc = {"source": "ECDC", "url": "https://www.ecdc.europa.eu/en/b", "kind": "News"}
    _put(updates.HISTORY.key, _item(200, title="From June", **ecdc), _item(500, title="Long ago", **ecdc))
    at = _everything(on)
    assert "From June" in _shown(at) and "Long ago" in _shown(at) and page.OLDER in _shown(at)
    at = at.selectbox(key="updates_news_since").set_value("Last 12 months").run()
    assert "From June" in _shown(at) and "Long ago" not in _shown(at)


def test_without_a_history_nothing_is_said_about_it(on: AppTest) -> None:
    _put(updates.HISTORY.key, checked=None, failed=True)
    at = on.run()
    assert page.OLDER not in _shown(at) and "histor" not in " ".join(w.value for w in at.warning).lower()


def test_a_changed_title_shows_the_earlier_one_as_plain_text(on: AppTest) -> None:
    _put("who_news", _item(1, note=updates.TITLE_CHANGED, earlier=(("Oldest", NOW.date()), ("**Was** [x](y)", NOW.date()))))
    shown = _shown(on.run())
    assert "Earlier title, until 26 Dec 2026: \\*\\*Was\\*\\* \\[x\\]\\(y\\)" in shown and "Oldest" not in shown


def test_an_old_list_is_shown_with_a_warning(on: AppTest) -> None:
    _put("who_news", _item(1), checked=NOW - timedelta(hours=25), failed=True)
    at = on.run()
    assert "Title 1" in _shown(at)
    assert ["WHO news: last checked 25 Dec 2026, 11:00 UTC. The list may be out of date."] == [w.value for w in at.warning
                                                                                            if "last checked" in w.value]


def test_after_a_quiet_day_one_line_says_the_lists_are_being_updated(on: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    for feed in updates.FEEDS:
        _put(feed.key, checked=NOW - timedelta(hours=30))
    _put("who_news", _item(1), checked=NOW - timedelta(hours=30))
    monkeypatch.setattr(updates, "running", lambda: frozenset(FEEDS))
    at = on.run()
    assert "Title 1" in _shown(at) and _shown(_list(at)).count(page.UPDATING) == 1
    assert not [w for w in at.warning if "last checked" in w.value]


def test_a_source_that_failed_is_named_while_others_are_asked(on: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("who_news", "ema_news"):
        _put(key, checked=NOW - timedelta(hours=30), failed=True)
    monkeypatch.setattr(updates, "running", lambda: frozenset({"ema_news"}))
    warnings = [w.value for w in on.run().warning if "last checked" in w.value]
    assert len(warnings) == 1 and warnings[0].startswith("WHO news")


def test_the_run_is_held_a_second_at_most_and_only_for_an_old_list(on: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    held: list[float] = []
    monkeypatch.setattr(updates, "wait", held.append)
    on.run()
    assert held == []
    _put("who_news", _item(1), checked=NOW - timedelta(hours=30))
    on.run()
    updates._states.clear()
    on.run()
    assert held == [1, 1]


def test_the_last_check_is_that_of_the_oldest_list(on: AppTest) -> None:
    _put("ema_new", checked=NOW - timedelta(hours=3))
    assert "Last checked 26 Dec 2026, 09:00 UTC" in _shown(on.run())


def test_a_source_never_read_says_so_and_nothing_at_all_says_loading(on: AppTest) -> None:
    _put("who_news", checked=None, failed=True)
    assert any("WHO news cannot be reached" in w.value for w in on.run().warning)
    updates._states.clear()
    assert page.LOADING in _shown(on.run())


def test_the_words_of_the_page_claim_nothing(on: AppTest) -> None:
    shown = _shown(on.run())
    assert page.WHAT_THIS_IS in shown and "World Health Organization" in shown
    fixed = " ".join(v for v in vars(page).values() if isinstance(v, str)).lower()
    assert not any(word in fixed for word in ("breakthrough", "cure", "proven", "is approved"))


def test_the_page_opens_in_under_a_second_from_the_cache(on: AppTest) -> None:
    for feed in updates.FEEDS:
        _put(feed.key, *(_item(n, id=f"{feed.key}{n}", source=feed.source) for n in range(500 if feed.more else updates.MAX_ITEMS)))
    _put(updates.HISTORY.key, *(_item(n, id=f"old{n}", source="ECDC") for n in range(500)))
    script = "from app import medical_updates\nmedical_updates.render()\n"
    at = AppTest.from_string(script, default_timeout=30).run()
    started = time.perf_counter()
    at.run()
    assert not at.exception and time.perf_counter() - started < 1


# --- never in a search or an answer ------------------------------------------------------------------------------

def test_only_the_page_reads_the_updates_and_they_read_nothing_of_ours() -> None:
    readers = {path.relative_to(ROOT).as_posix() for folder in ("mao", "app", "scripts", "deploy")
               for path in (ROOT / folder).rglob("*.py") if "medical_updates" in path.read_text(encoding="utf-8")}
    assert readers <= {"app/medical_updates.py", "app/streamlit_app.py", "mao/medical_updates.py",
                       "scripts/keep_updates_history.py"}
    source = (ROOT / "mao" / "medical_updates.py").read_text(encoding="utf-8")
    assert "import mao" not in source and "from mao" not in source and "open(" not in source


def test_the_search_never_loads_them() -> None:
    code = ("import sys, mao.public_search.respond, mao.api.public_search_route; "
            "sys.exit(any('medical_updates' in name for name in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, timeout=120).returncode == 0
