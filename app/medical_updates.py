"""The Medical updates tab: titles from official sources, with their dates and links (owner, 2026-12-26).

Our own words are fixed labels only: no summary and no claim. `mao/medical_updates.py` reads the sources; nothing a visitor
does here is sent to them. `ON` is the one switch: with it off there is no tab, and no source is asked.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, timedelta

import streamlit as st

from mao import medical_updates as updates
from mao.safety.public_notice import EMERGENCY_NOTICE, on_public_space

ON = True

LABEL = "Medical updates"
WHAT_THIS_IS = ("New titles from the World Health Organization (WHO), the European Medicines Agency (EMA), the European Centre for "
                "Disease Prevention and Control (ECDC) and the US registry ClinicalTrials.gov. The titles are the sources' own "
                "words. We do not check, rate or summarise them, and they are not used in our search or answers. This is not "
                "medical advice. Do not start, stop or change any treatment because of it; ask a doctor or pharmacist.")
NEWS, TRIALS = "News and notices", "Clinical trials"
TRIALS_NOTE = ("New and changed trials about the brain, the heart and the blood vessels. A listed trial is not proof that a "
               "treatment works or is safe.")
FILTERS = "Filter the list"
ALL = "All"
SINCE = {"Any time": None, "Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90, "Last 12 months": 365}
NOTHING = "No entry fits these filters."
LOADING = "The lists are being loaded from the sources. This takes a few seconds."
UPDATING = "The lists are being updated."
LOOK_AGAIN = "Show the lists"
MORE = "Show more"
OLDER = ("Older entries of EMA, ECDC and ClinicalTrials.gov come from a list that we keep ourselves. The source may have changed "
         "or removed them since. For WHO we show about the last year of news and the last 100 outbreak notices, from WHO's own list.")
EARLIER = "Earlier title, until"
PART = 20
ABOUT_SOURCES = "About the sources"
#: What each source asks of those who reuse its texts (read on 2026-12-26; README, "Medical updates").
SOURCES = (
    "We show titles, types, dates, trial status and countries, and leave out the rest. The topics are our own labels, set by "
    "words in the title or in a trial's conditions. None of these organisations has checked or endorses this page.\n\n"
    "- **WHO**: source World Health Organization, [who.int](https://www.who.int/). Shown for information, not for commercial use.\n"
    "- **EMA**: source European Medicines Agency, [ema.europa.eu](https://www.ema.europa.eu/).\n"
    "- **ECDC**: source European Centre for Disease Prevention and Control, [ecdc.europa.eu](https://www.ecdc.europa.eu/), "
    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); shortened by us as said above.\n"
    "- **ClinicalTrials.gov**: source ClinicalTrials.gov, a database of the United States Government, "
    "[clinicaltrials.gov](https://clinicaltrials.gov/).")

_PART_KEY = "updates_part"


def _plain(text: str) -> str:
    """*text* so that Markdown shows it and does nothing with it. The invisible joiner keeps `:name:` from turning into an
    emoji, which Streamlit does after the escapes are read."""
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", text).replace("\\:", "\\:\u2060")


def _day(when: date | None) -> str:
    return f"{when.day} {when:%b %Y}" if when else "date not given"


def _facts(item: updates.Item) -> str:
    trial = item.source == "ClinicalTrials.gov"
    facts = [item.source, item.kind, item.status]
    if item.event:
        facts.append(f"Trial start {item.event}")
    facts.append(f"{'First posted' if trial else 'Published'} {_day(item.published)}")
    if item.changed and (item.published is None or item.changed.date() != item.published.date()):
        facts.append(f"Last changed {_day(item.changed)}")
    if item.countries:
        more = len(item.countries) - 3
        facts.append(", ".join(_plain(c) for c in item.countries[:3]) + (f" and {more} more" if more > 0 else ""))
    return " · ".join(fact for fact in facts if fact)


def _entry(item: updates.Item) -> str:
    lines = [f"**[{_plain(item.title)}]({item.url})**", _facts(item)] + ([f"**{item.note}**"] if item.note else [])
    if item.earlier:
        title, day = item.earlier[-1]
        lines.append(f"{EARLIER} {_day(day)}: {_plain(title)}")
    return "  \n".join(lines)


def _notices(feeds: list[updates.Feed]) -> None:
    """When the sources were last read, and which of them are missing or old."""
    checked = [updates.state(feed).checked for feed in feeds if updates.state(feed).checked]
    if checked:
        st.caption(f"Last checked {_day(min(checked))}, {min(checked):%H:%M} UTC. We look every 12 hours.")
    asked = updates.running()
    if any(feed.key in asked for feed in feeds):
        st.caption(UPDATING)
        st.button(LOOK_AGAIN, key="updates_again")
    for feed in feeds:
        state = updates.state(feed)
        if feed.key in asked:
            continue
        if state.checked is None and state.failed:
            st.warning(f"{feed.name} cannot be reached at the moment.")
        elif state.checked and updates.is_old(feed):
            st.warning(f"{feed.name}: last checked {_day(state.checked)}, {state.checked:%H:%M} UTC. The list may be out of date.")


def _chosen(found: list[updates.Item], trials: bool) -> list[updates.Item]:
    """The filters, and the entries that fit them."""
    columns = st.expander(FILTERS).columns(3)  # folded: on a phone they would fill the first screen
    if trials:
        country = columns[0].selectbox("Country", [ALL, *sorted({c for i in found for c in i.countries})], key="updates_country")
        found = [i for i in found if country in (ALL, *i.countries)]
    else:
        source = columns[0].selectbox("Source", [ALL, *dict.fromkeys(f.source for f in updates.FEEDS if f.key != "trials")],
                                      key="updates_source")
        found = [i for i in found if source in (ALL, i.source)]
    topic = columns[1].selectbox("Topic", [ALL, *updates.TOPICS], key="updates_topic")
    days = SINCE[columns[2].selectbox("Date", list(SINCE), key="updates_since")]
    since = updates._now() - timedelta(days=days) if days else None
    return [i for i in found if topic in (ALL, *i.topics) and (since is None or i.latest >= since)]


@st.fragment
def render() -> None:
    """The whole tab. A fragment: a filter runs this part again and not the chat."""
    updates.start()
    if on_public_space():
        st.warning(EMERGENCY_NOTICE)  # first on every public tab
    st.markdown(f"## {LABEL}")
    st.caption(WHAT_THIS_IS)
    if any(updates.is_old(feed) for feed in updates.FEEDS):
        updates.wait(1)  # every tab is drawn at each run: longer would hold back a question asked in the chat
    if all(updates.state(feed).tried is None for feed in updates.FEEDS):
        st.info(LOADING)
        st.button(LOOK_AGAIN, key="updates_again")
        return
    trials = st.radio("Show", [NEWS, TRIALS], horizontal=True, key="updates_view", label_visibility="collapsed") == TRIALS
    feeds = [feed for feed in updates.FEEDS if (feed.key == "trials") == trials]
    if trials:
        st.caption(TRIALS_NOTE)
    _notices(feeds)
    if trials:
        data_date = updates.state(feeds[0]).data_date
        st.caption(f"ClinicalTrials.gov processed this data on {_day(data_date)}." if data_date else
                   "ClinicalTrials.gov did not say when it processed this data.")
    found = _chosen([item for item in updates.items() if (item.source == "ClinicalTrials.gov") == trials], trials)
    shown = st.session_state.get(_PART_KEY, 1) * PART
    for item in found[:shown]:
        st.markdown(_entry(item))
    if not found:
        st.info(NOTHING)
    if len(found) > shown:
        st.button(MORE, key="updates_more", on_click=lambda: st.session_state.update({_PART_KEY: shown // PART + 1}))
    if updates.state(updates.HISTORY).items:
        st.caption(OLDER)
    with st.expander(ABOUT_SOURCES):
        st.markdown(SOURCES)


def tabs() -> list[tuple[str, Callable[[], None]]]:
    """The tab for the page's list of tabs; none while it is off."""
    return [(LABEL, render)] if ON else []
