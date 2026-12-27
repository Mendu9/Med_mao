"""Keep what the Medical updates tab has shown: ask the sources once and write the history with it.

    python scripts/keep_updates_history.py OLD.json NEW.json       (the two may be one file)
    python scripts/keep_updates_history.py --first NEW.json        (there is no history yet)

Run twice a day by .github/workflows/updates-history.yml. For each entry the file holds what the page shows, the first and the
last day it was in the source's list, and every earlier title with the last day it was seen. Of a trial also its number of sites,
who can take part, and the record before its last change, which proves what changed. The sources' texts are not kept. EMA and ECDC entries stay for
good; a trial goes 90 days after its last change (the registry has its own history). WHO is not asked and not in the file: the
page reads older entries from WHO's own list.

The file never passes updates.MAX_HISTORY_BYTES: the trials that changed longest ago go first. When there are none left to drop,
the job stops with an error and the file stays as it is, until a person decides. It also stops, and writes nothing, when the old
file is damaged or no source answers. A source that fails keeps its entries.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mao import medical_updates as updates  # noqa: E402

TRIALS = "ClinicalTrials.gov"
TRIAL_DAYS = 90
FORMAT = 1
ABOUT = ("Titles, dates and links from EMA, ECDC and ClinicalTrials.gov, kept for the Medical updates tab of the Med MAO "
         "research demo. The titles are the sources' own words; the topics are our own labels. These texts are not under this "
         "repository's licence. EMA: source European Medicines Agency. ECDC: CC BY 4.0, shortened. ClinicalTrials.gov: source ClinicalTrials.gov. "
         "None of them has checked or endorses this list.")


def _row(item: updates.Item) -> dict[str, object]:
    def when(moment: datetime | None) -> str:
        return moment.strftime("%Y-%m-%dT%H:%M:%SZ") if moment else ""

    row = {"id": item.id, "title": item.title, "url": item.url, "source": item.source, "kind": item.kind,
           "published": when(item.published), "changed": when(item.changed), "event": item.event, "status": item.status,
           "countries": list(item.countries), "topics": list(item.topics), "note": item.note,
           "first_seen": item.first_seen.isoformat(), "last_seen": item.last_seen.isoformat(),
           "earlier": [[title, day.isoformat()] for title, day in item.earlier],
           "who": item.who, "sites": item.sites, "results": item.results.isoformat() if item.results else "",
           "was": item.was and [when(item.was.changed), item.was.status, item.was.sites,
                                item.was.results.isoformat() if item.was.results else ""]}
    return {name: value for name, value in row.items() if value not in ("", None, [])}


def _lines(items: Sequence[updates.Item]) -> list[str]:
    """One line an entry, in an order that does not change, so that each version differs from the last in few lines."""
    return [json.dumps(_row(item), ensure_ascii=False)
            for item in sorted(items, key=lambda item: (item.first_seen, item.source, item.id))]


def _file(lines: Sequence[str]) -> bytes:
    head = f'{{"about": {json.dumps(ABOUT)}, "format": {FORMAT}, "entries": [\n'
    return (head + ",\n".join(lines) + "\n]}\n").encode()


def read(body: bytes) -> list[updates.Item]:
    """The entries of *body*. Every one must read back as it is written: a file that lost or gained anything is not used."""
    try:
        data = json.loads(body)
        items = [item for item in updates.read_history(updates.HISTORY, body) if item]
        whole = data["format"] == FORMAT and data["entries"] == [json.loads(line) for line in _lines(items)] != []
    except Exception as error:  # noqa: BLE001 - whatever is wrong with it, it is not overwritten
        raise SystemExit(f"the history file is damaged ({type(error).__name__}); nothing was written") from error
    if not whole or len({(item.source, item.id) for item in items}) != len(items):
        raise SystemExit("the history file is damaged; nothing was written")
    return items


def _fitting(items: Sequence[updates.Item]) -> bytes:
    """The file with *items*, without old trials, and with no more of the others than fit."""
    since = updates._now() - timedelta(days=TRIAL_DAYS)
    trials = sorted((i for i in items if i.source == TRIALS and i.latest >= since), key=lambda i: i.latest)
    news = [i for i in items if i.source != TRIALS]
    size = len(_file(_lines([*news, *trials])))
    while trials and size > updates.MAX_HISTORY_BYTES:
        size -= len(_lines([trials.pop(0)])[0].encode()) + 2
    body = _file(_lines([*news, *trials]))
    if len(body) > updates.MAX_HISTORY_BYTES:
        raise SystemExit("the history file is full: a person must decide what goes; nothing was written")
    return body


def main(argv: Sequence[str]) -> int:
    old, new = argv
    kept = [] if old == "--first" else read(Path(old).read_bytes())
    updates._states[updates.HISTORY.key] = updates.State(items=tuple(kept))
    for feed in updates.KEPT:
        updates.refresh(feed)
        if updates.state(feed).failed:
            print(f"::warning::{feed.name} could not be read; its entries stay as they were")
    if all(updates.state(feed).failed for feed in updates.KEPT):
        raise SystemExit("no source could be read; nothing was written")
    body = _fitting(updates.items())
    Path(new).write_bytes(body)
    print(f"{len(kept)} entries before, {body.count(b'first_seen')} now, {len(body)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
