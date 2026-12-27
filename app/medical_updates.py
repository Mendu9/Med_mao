"""The Medical updates tab: titles from official sources, with their dates and links (owner, 2026-12-26).

Our own words are fixed labels only: no summary and no claim. A short text is an extract in the source's own words. `mao/medical_updates.py` reads the sources; nothing a visitor
does here is sent to them. `ON` is the one switch: with it off there is no tab, and no source is asked.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, timedelta

import streamlit as st

from mao import medical_updates as updates
from mao.public_search.display import TREATMENT
from mao.safety.public_notice import EMERGENCY_NOTICE, on_public_space

ON = True

LABEL = "Medical updates"
HEADING = "Official updates"  # not the name of the tab again
WHAT_THIS_IS = ("From WHO, EMA, ECDC and ClinicalTrials.gov, in their own words. We do not check or rate it, and our search and "
                f"answers do not use it. This is not medical advice. {TREATMENT}")
NEWS, TRIALS = "News and notices", "Clinical trials"
RELEVANT, EVERYTHING = "Most relevant", "Everything"
HOW_CHOSEN = (f"At most {updates.EVENTS} events of the last four weeks: up to {updates.MOST[updates.SAFETY]} safety alerts, "
              f"{updates.MOST[updates.OUTBREAK]} outbreaks and {updates.MOST[updates.MEDICINE]} decisions on medicines, then news on our topics. "
              "Fixed word rules choose, not AI; events with more notices are taken first. All entries are under Everything.")
OPINION = "An EMA opinion can be for or against a medicine. The list does not say which; EMA's page does."
NOTHING_RELEVANT = "No such event in the last four weeks. All entries are under Everything."
TRIALS_NOTE = ("New and changed trials about the brain, the heart and the blood vessels. A listed trial is not proof that a "
               "treatment works or is safe.")
FILTERS = "Filter the list"
ALL = "All"
SINCE = {"Any time": None, "Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90, "Last 12 months": 365}
IN_USE = "Filters in use:"
NOTHING = "No entry fits these filters."
LOADING = "The lists are being loaded from the sources. This takes a few seconds."
WAITING = "A search is running. What you choose here takes effect when it has finished."
UPDATING = "The lists are being updated."
LOOK_AGAIN = "Show the lists"
MORE = "Show more"
OLDER = ("Older entries of EMA, ECDC and ClinicalTrials.gov come from a list that we keep ourselves. The source may have changed "
         "or removed them since. For WHO we show about the last year of news and the last 100 outbreak notices, from WHO's own list.")
UPDATED, NEW_RECORD = "Record updated", "New record"
MORE_FACTS = "More about this trial"
EARLIER = "Earlier title, until"
PART = 20
ABOUT_SOURCES = "About the sources"
#: What each source asks of those who reuse its texts (read on 2026-12-26; README, "Medical updates").
SOURCES = (
    "The titles are the sources' own words. A short text is an extract of at most 50 words from what the source gives with its list; "
    "\"…\" marks what we left out. WHO gives none with its news. Of a trial we also show status, countries, dates, who can take part and "
    "the number of sites, and we say what changed only when we have read the record before it. The topics are our own labels, set by "
    "words in the title or in a trial's conditions. None of these organisations has checked or endorses this page.\n\n"
    "- **WHO**: source [World Health Organization](https://www.who.int/). Shown for information, not for commercial use.\n"
    "- **EMA**: source [European Medicines Agency](https://www.ema.europa.eu/).\n"
    "- **ECDC**: source [European Centre for Disease Prevention and Control](https://www.ecdc.europa.eu/), "
    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); shortened by us as said above.\n"
    "- **ClinicalTrials.gov**: source [ClinicalTrials.gov](https://clinicaltrials.gov/), a database of the United States Government.")

#: Streamlit holds a choice made in this tab until a running search has finished, and can then tell the visitor nothing from here.
#: So the line is always in the page, and the browser shows it once a run has lasted longer than a choice in this tab takes.
WAIT_STYLE = """<style>
.st-key-updates_wait {max-height: 0; overflow: hidden; visibility: hidden; margin-bottom: -1rem;}
.stApp[data-test-script-state="running"] .st-key-updates_wait {max-height: 6rem; visibility: visible; margin-bottom: 0;
  transition: max-height 0s 1.5s, visibility 0s 1.5s, margin-bottom 0s 1.5s;}
:is(.st-key-updates_wait, .st-key-updates_emergency) [data-stale="true"] {opacity: 1 !important;}
</style>"""


def _plain(text: str) -> str:
    """*text* so that Markdown shows it and does nothing with it. The invisible joiner keeps `:name:` from turning into an
    emoji, which Streamlit does after the escapes are read."""
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", text).replace("\\:", "\\:\u2060")


def _day(when: date | None) -> str:
    return f"{when.day} {when:%b %Y}" if when else "date not given"


def _where(item: updates.Item) -> str:
    more = len(item.countries) - 3
    return ", ".join(_plain(c) for c in item.countries[:3]) + (f" and {more} more" if more > 0 else "")


def _facts(item: updates.Item) -> str:
    facts = [item.source, item.kind, f"Published {_day(item.published)}"]
    if item.changed and (item.published is None or item.changed.date() != item.published.date()):
        facts.append(f"Last changed {_day(item.changed)}")
    return " · ".join(facts)


def _trial(item: updates.Item) -> list[str]:
    """What is said of a trial. A change only when the record before it proves it; results only when we read about them."""
    known = "" if item.sites is None else f"Results posted {_day(item.results)}" if item.results else "No results posted"
    facts = [item.status, known, _where(item), f"Updated {_day(item.changed or item.published)}"]
    changed = updates.changes(item)
    note = (f"Compared with the record of {_day(item.was.changed)}: {'; '.join(changed)}" if changed else
            NEW_RECORD if item.kind == "New trial" else UPDATED)
    return [" · ".join(fact for fact in facts if fact), f"**{note}**"]


def _entry(item: updates.Item) -> str:
    trial = item.source == "ClinicalTrials.gov"
    lines = [f"**[{_plain(item.title)}]({item.url})**", *(_trial(item) if trial else [_facts(item)])]
    if _is_opinion(item):
        lines.append(OPINION)
    if item.note:
        lines.append(f"**{item.note}**")
    if item.earlier:
        title, day = item.earlier[-1]
        lines.append(f"{EARLIER} {_day(day)}: {_plain(title)}")
    if item.text:
        lines.append(f"{'In the registry record' if trial else f'In {item.source}'}'s words: “{_plain(item.text)}”")
    if item.who:
        lines.append(f"Who can take part: {item.who}. The full conditions are in the record.")
    if trial:
        lines.append(f"[Registry record {_plain(item.id)}]({item.url})")
    return "  \n".join(lines)


def _more_facts(item: updates.Item) -> str:
    facts = [f"First posted {_day(item.published)}", item.event and f"Trial start {item.event}",
             item.sites and f"Sites: {item.sites}", ", ".join(_plain(c) for c in item.countries)]
    return " · ".join(fact for fact in facts if fact)


def _is_opinion(item: updates.Item) -> bool:
    return item.source == "EMA" and "Status: Opinion" in item.title


def _event(event: tuple[updates.Item, ...]) -> None:
    """The leading notice, and the links of the others on the same event."""
    first, *others = event
    st.markdown(_entry(first))
    if others:
        with st.expander(f"{len(others)} more notice{'s' if len(others) > 1 else ''} on this event"):
            if any(map(_is_opinion, others)):
                st.caption(OPINION)
            st.markdown("\n".join(f"- [{_plain(i.title)}]({i.url})  \n  {_facts(i)}" for i in others))


def _notices(feeds: list[updates.Feed], name: str) -> None:
    """When the sources were last read, and which of them are missing or old."""
    checked = [updates.state(feed).checked for feed in feeds if updates.state(feed).checked]
    if checked:
        st.caption(f"Last checked {_day(min(checked))}, {min(checked):%H:%M} UTC. We look every 12 hours.")
    asked = updates.running()
    if any(feed.key in asked for feed in feeds):
        st.caption(UPDATING)
        st.button(LOOK_AGAIN, key=f"updates_{name}_again")
    for feed in feeds:
        state = updates.state(feed)
        if feed.key in asked:
            continue
        if state.checked is None and state.failed:
            st.warning(f"{feed.name} cannot be reached at the moment.")
        elif state.checked and updates.is_old(feed):
            st.warning(f"{feed.name}: last checked {_day(state.checked)}, {state.checked:%H:%M} UTC. The list may be out of date.")


def _keep(widget: Callable[..., str], label: str, options: list[str], key: str, **more: object) -> str:
    """A choice we keep ourselves. `st.rerun()` after an answer in the chat ends a run before this tab is drawn;
    Streamlit (1.40) then forgets it, while the browser goes on showing the old choice."""
    kept = f"{key}_kept"
    before = st.session_state.get(key, st.session_state.get(kept))
    st.session_state[key] = before if before in options else options[0]
    st.session_state[kept] = widget(label, options, key=key, **more)
    return st.session_state[kept]


def _chosen(found: list[updates.Item], name: str) -> tuple[list[updates.Item], tuple[str, ...]]:
    """The entries that fit the filters of the list *name*, and what is chosen in them."""
    columns = st.expander(FILTERS).columns(3)  # folded: on a phone they would fill the first screen
    if name == "trials":
        first = _keep(columns[0].selectbox, "Country", [ALL, *sorted({c for i in found for c in i.countries})], "updates_trials_country")
        found = [i for i in found if first in (ALL, *i.countries)]
    else:
        first = _keep(columns[0].selectbox, "Source", [ALL, *dict.fromkeys(f.source for f in updates.FEEDS if f.key != "trials")],
                        "updates_news_source")
        found = [i for i in found if first in (ALL, i.source)]
    topic = _keep(columns[1].selectbox, "Topic", [ALL, *updates.TOPICS], f"updates_{name}_topic")
    date_ = _keep(columns[2].selectbox, "Date", list(SINCE), f"updates_{name}_since")
    names = ("Country" if name == "trials" else "Source", "Topic", "Date")
    used = [f"{label}: {_plain(value)}" for label, value in zip(names, (first, topic, date_), strict=True) if value not in (ALL, "Any time")]
    if used:
        st.caption(f"{IN_USE} {' · '.join(used)}")
    since = updates._now() - timedelta(days=SINCE[date_]) if SINCE[date_] else None
    return [i for i in found if topic in (ALL, *i.topics) and (since is None or i.listed >= since)], (first, topic, date_)


def _render_list(name: str) -> None:
    """One list, "news" or "trials", with its own filters and its own count of "Show more"."""
    trials = name == "trials"
    feeds = [feed for feed in updates.FEEDS if (feed.key == "trials") == trials]
    if trials:
        st.caption(TRIALS_NOTE)
    _notices(feeds, name)
    if trials:
        data_date = updates.state(feeds[0]).data_date
        st.caption(f"ClinicalTrials.gov processed this data on {_day(data_date)}." if data_date else
                   "ClinicalTrials.gov did not say when it processed this data.")
    found = [item for item in updates.items() if (item.source == "ClinicalTrials.gov") == trials]
    if not trials and _keep(st.radio, "Which news", [RELEVANT, EVERYTHING], "updates_choice", horizontal=True,
                            label_visibility="collapsed") == RELEVANT:
        st.caption(HOW_CHOSEN)
        events = updates.events(found, updates._now())
        for event in events:
            _event(event)
        if not events:
            st.info(NOTHING_RELEVANT)
        return
    found, filters = _chosen(found, name)
    part_key = f"updates_{name}_part"
    counted_for, parts = st.session_state.get(part_key, (filters, 1))
    if counted_for != filters:
        parts = 1  # another choice starts again at the top
    for item in found[:parts * PART]:
        st.markdown(_entry(item))
        if trials:
            st.expander(MORE_FACTS).caption(_more_facts(item))
    if not found:
        st.info(NOTHING)
    if len(found) > parts * PART:
        st.button(MORE, key=f"updates_{name}_more", on_click=lambda: st.session_state.update({part_key: (filters, parts + 1)}))


@st.fragment
def render() -> None:
    """The whole tab. A fragment: a filter runs this part again and not the chat."""
    updates.start()
    if on_public_space():
        st.container(key="updates_emergency").warning(EMERGENCY_NOTICE)  # first on every public tab
    st.markdown(f"## {HEADING}")
    st.caption(WHAT_THIS_IS)
    if any(updates.is_old(feed) for feed in updates.FEEDS):
        updates.wait(1)  # every tab is drawn at each run: longer would hold back a question asked in the chat
    if all(updates.state(feed).tried is None for feed in updates.FEEDS):
        st.info(LOADING)
        st.button(LOOK_AGAIN, key="updates_again")
        return
    with st.container(key="updates_wait"):
        st.markdown(WAIT_STYLE, unsafe_allow_html=True)
        st.info(WAITING)
    # Tabs, not a radio button: each list is drawn under its own name, so the choice and the list cannot disagree.
    for tab, name in zip(st.tabs([NEWS, TRIALS]), ("news", "trials"), strict=True):
        with tab:
            _render_list(name)
    if updates.state(updates.HISTORY).items:
        st.caption(OLDER)
    with st.expander(ABOUT_SOURCES):
        st.markdown(SOURCES)


def tabs() -> list[tuple[str, Callable[[], None]]]:
    """The tab for the page's list of tabs; none while it is off."""
    return [(LABEL, render)] if ON else []
