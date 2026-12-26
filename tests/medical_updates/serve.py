"""The whole page with invented lists and no network, for the browser tests: python tests/medical_updates/serve.py PORT"""
from __future__ import annotations

import os
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ |= {"SPACE_ID": "owner/space", "MAO_API_URL": "http://127.0.0.1:9", "API_URL": "http://127.0.0.1:9"}


def fill() -> None:
    from mao import medical_updates as updates

    now = updates._now()

    def items(source: str, title: str, url: str, topics: tuple[str, str], **more: object) -> tuple[updates.Item, ...]:
        return tuple(updates.Item(id=f"{source}{n}", title=f"{title} {n:02}", url=f"{url}{n}", source=source, kind="News",
                                  published=now - timedelta(days=n), topics=(topics[n % 2],), **more) for n in range(1, 51))

    lists = {"who_news": items("WHO", "News entry", "https://www.who.int/news/item/", ("Infections", "Cancer")),
             "trials": items("ClinicalTrials.gov", "Trial entry", "https://clinicaltrials.gov/study/NCT",
                             ("Brain and nerves", "Heart and blood vessels"), countries=("France",))}
    updates.start = lambda: None
    for feed in updates.FEEDS:
        updates._states[feed.key] = updates.State(items=lists.get(feed.key, ()), checked=now, tried=now)


def slow_down() -> None:
    """A question that starts with "Slow" is answered (by the closed port) only after some seconds."""
    import requests

    post = requests.post

    def later(*args: object, **more: object) -> requests.Response:
        time.sleep(6 if str((more.get("json") or {}).get("query", "")).startswith("Slow") else 0)
        return post(*args, **more)

    requests.post = later


if __name__ == "__main__":
    fill()
    slow_down()
    from streamlit.web import bootstrap

    options = {"server.port": int(sys.argv[1]), "server.address": "127.0.0.1", "server.headless": True,
               "server.fileWatcherType": "none", "browser.gatherUsageStats": False}
    bootstrap.load_config_options(options)
    bootstrap.run(str(ROOT / "app" / "streamlit_app.py"), False, [], options)
