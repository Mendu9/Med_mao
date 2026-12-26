"""The kept history of the updates: what the job writes, what the page takes from the file, and what a bad file cannot do."""
from __future__ import annotations

import importlib.util
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
import yaml

from mao import medical_updates as updates
from tests.medical_updates.test_feeds import DAY, FEEDS, NOW, PAGE, Web, _rss, web  # noqa: F401 - web is a fixture

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("keep_updates_history", ROOT / "scripts" / "keep_updates_history.py")
job = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(job)
EPAR = "https://www.ema.europa.eu/en/medicines/human/EPAR/x"


@pytest.fixture()
def clock(web: Web, monkeypatch: pytest.MonkeyPatch) -> list[datetime]:  # noqa: F811
    now = [NOW]
    monkeypatch.setattr(updates, "_now", lambda: now[0])
    return now


def _run(tmp_path: Path, first: bool = False) -> dict[str, dict]:
    file = tmp_path / "history.json"
    updates._states.clear()
    assert job.main(["--first", str(file)] if first else [str(file), str(file)]) == 0
    return {row["id"]: row for row in json.loads(file.read_text(encoding="utf-8"))["entries"]}


def _ecdc_says(web: Web, *items: tuple[str, str, str]) -> None:  # noqa: F811
    web.answers[FEEDS["ecdc_news"].url] = _rss(*items)


# --- the job -----------------------------------------------------------------------------------------------------

def test_the_first_run_keeps_what_is_shown_with_the_days_it_was_seen(web: Web, clock, tmp_path: Path) -> None:  # noqa: F811
    rows = _run(tmp_path, first=True)
    row = rows["NCT07127159"]
    assert row["title"] and row["source"] == "ClinicalTrials.gov"
    assert row["first_seen"] == row["last_seen"] == "2026-12-26" and "earlier" not in row
    assert {r["source"] for r in rows.values()} == {"EMA", "ECDC", "ClinicalTrials.gov"}
    assert rows["NCT07127159"]["countries"] == ["United States"] and "Brain and nerves" in rows["NCT07127159"]["topics"]


def test_who_is_not_asked_and_not_kept(web: Web, clock, tmp_path: Path) -> None:  # noqa: F811
    _run(tmp_path, first=True)
    assert {feed.source for feed in updates.FEEDS} - {feed.source for feed in updates.KEPT} == {"WHO"}
    assert not [r for r in web.requests if "who.int" in str(r.url)]
    assert b"who.int" not in (tmp_path / "history.json").read_bytes()


def test_entries_stay_titles_are_kept_and_days_move(web: Web, clock, tmp_path: Path) -> None:  # noqa: F811
    _ecdc_says(web, ("Three cases", PAGE, DAY), ("Leaves", PAGE + "b", DAY))
    _run(tmp_path, first=True)
    for days, title in ((1, "Two cases"), (2, "One case")):
        clock[0] = NOW + timedelta(days=days)
        _ecdc_says(web, (title, PAGE, DAY))
        rows = _run(tmp_path)
    assert rows[PAGE]["title"] == "One case" and rows[PAGE]["note"] == updates.TITLE_CHANGED
    assert rows[PAGE]["earlier"] == [["Three cases", "2026-12-26"], ["Two cases", "2026-12-27"]]
    assert (rows[PAGE]["first_seen"], rows[PAGE]["last_seen"]) == ("2026-12-26", "2026-12-28")
    assert (rows[PAGE + "b"]["title"], rows[PAGE + "b"]["last_seen"]) == ("Leaves", "2026-12-26")


def test_a_withdrawn_entry_keeps_its_mark(web: Web, clock, tmp_path: Path) -> None:  # noqa: F811
    web.answers[FEEDS["ema_new"].url] = _rss(("X, Status: Opinion", EPAR, DAY))
    web.answers[FEEDS["ema_withdrawn"].url] = _rss(("X, Status: Application withdrawn", EPAR, DAY))
    _run(tmp_path, first=True)
    web.answers[FEEDS["ema_withdrawn"].url] = _rss()
    for _ in range(2):
        row = _run(tmp_path)[EPAR]
        assert row["note"] == updates.WITHDRAWN and row["title"] == "X, Status: Application withdrawn"


def test_a_failed_feed_keeps_its_entries_and_is_named(web: Web, clock, tmp_path: Path, capsys) -> None:  # noqa: F811
    before = _run(tmp_path, first=True)
    web.answers[FEEDS["ecdc_news"].url] = httpx.Response(503)
    assert _run(tmp_path) == before
    assert "::warning::ECDC news" in capsys.readouterr().out


def test_when_no_source_answers_the_job_fails_and_writes_nothing(web: Web, clock, tmp_path: Path) -> None:  # noqa: F811
    _run(tmp_path, first=True)
    for feed in updates.KEPT:  # WHO still answers, but the job does not ask it
        web.answers[feed.url] = httpx.Response(503)
    updates._states.clear()
    out = tmp_path / "new.json"
    with pytest.raises(SystemExit, match="no source"):
        job.main([str(tmp_path / "history.json"), str(out)])
    assert not out.exists()


def test_trials_go_ninety_days_after_their_last_change_and_news_stays(web: Web, clock, tmp_path: Path) -> None:  # noqa: F811
    _ecdc_says(web, ("News", PAGE, DAY))
    _run(tmp_path, first=True)
    clock[0] = NOW + timedelta(days=200)
    web.answers[FEEDS["trials"].url] = httpx.Response(503)
    _ecdc_says(web, ("Other", PAGE + "b", DAY))
    rows = _run(tmp_path)
    assert PAGE in rows and not [r for r in rows.values() if r["source"] == "ClinicalTrials.gov"]


def test_over_the_size_limit_the_oldest_trials_go_first_and_then_the_job_stops(web: Web, clock, tmp_path: Path,  # noqa: F811
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    before = _run(tmp_path, first=True)
    size = (tmp_path / "history.json").stat().st_size
    assert updates.MAX_HISTORY_BYTES <= updates.MAX_BYTES * 0.7
    monkeypatch.setattr(updates, "MAX_HISTORY_BYTES", size - 1000)
    after = _run(tmp_path)
    gone = set(before) - set(after)
    assert gone and all(before[i]["source"] == "ClinicalTrials.gov" for i in gone)
    kept = [r["changed"] for r in after.values() if r["source"] == "ClinicalTrials.gov"]
    assert max(before[i]["changed"] for i in gone) <= min(kept)
    monkeypatch.setattr(updates, "MAX_HISTORY_BYTES", 1000)
    held = (tmp_path / "history.json").read_bytes()
    updates._states.clear()
    with pytest.raises(SystemExit, match="full"):
        job.main([str(tmp_path / "history.json"), str(tmp_path / "history.json")])
    assert (tmp_path / "history.json").read_bytes() == held


@pytest.mark.parametrize("damage", [
    lambda t: "", lambda t: t[:len(t) // 2], lambda t: "[]", lambda t: t.replace('"format": 1', '"format": 2'),
    lambda t: t.replace('"url": "https://www.ema.europa.eu/', '"url": "https://evil.example/', 1),
    lambda t: t.replace('"title": "', '"title": "\\u202e', 1), lambda t: t.replace('"id"', '"idd"', 1),
    lambda t: t.replace('"source": "EMA"', '"source": "XYZ"', 1), lambda t: t.replace('"entries": [', '"entries": [5,')],
    ids=["empty", "cut", "list", "format", "host", "control", "no-id", "source", "number"])
def test_a_damaged_file_stops_the_job_and_is_left_as_it_is(web: Web, clock, tmp_path: Path, damage) -> None:  # noqa: F811
    _run(tmp_path, first=True)
    file = tmp_path / "history.json"
    broken = damage(file.read_text(encoding="utf-8"))
    assert broken != file.read_text(encoding="utf-8")
    file.write_text(broken, encoding="utf-8", newline="\n")
    held = file.read_bytes()
    updates._states.clear()
    with pytest.raises(SystemExit, match="damaged"):
        job.main([str(file), str(file)])
    assert file.read_bytes() == held


def test_nothing_new_on_the_same_day_gives_the_same_bytes(web: Web, clock, tmp_path: Path) -> None:  # noqa: F811
    _run(tmp_path, first=True)
    held = (tmp_path / "history.json").read_bytes()
    clock[0] += timedelta(hours=3)
    _run(tmp_path)
    assert (tmp_path / "history.json").read_bytes() == held


# --- the page's side ---------------------------------------------------------------------------------------------

def _kept(web: Web, *rows: object) -> None:  # noqa: F811
    web.answers[updates.HISTORY.url] = json.dumps({"format": 1, "entries": list(rows)}).encode()
    updates.refresh(updates.HISTORY)


ROW = {"id": PAGE, "title": "Old news", "url": PAGE, "source": "ECDC", "kind": "News", "published": "2026-03-01T10:00:00Z",
       "first_seen": "2026-03-01", "last_seen": "2026-04-01"}
WHO_ROW = ROW | {"id": "w", "source": "WHO", "url": "https://www.who.int/news/item/w"}


def test_the_page_reads_one_fixed_file_and_adds_its_older_entries(web: Web) -> None:  # noqa: F811
    assert updates.HISTORY.url == "https://raw.githubusercontent.com/Mendu9/Med_mao/updates-history/updates-history.json"
    updates.refresh(FEEDS["ecdc_news"])
    live = updates.items()
    _kept(web, ROW)
    assert len(updates.items()) == len(live) + 1 and updates.items()[-1].title == "Old news"


def test_the_live_entry_wins_and_gets_the_earlier_title(web: Web) -> None:  # noqa: F811
    _ecdc_says(web, ("New title", PAGE, DAY))
    updates.refresh(FEEDS["ecdc_news"])
    _kept(web, ROW | {"earlier": [["Oldest", "2026-03-02"]]})
    (item,) = updates.items()
    assert (item.title, item.note) == ("New title", updates.TITLE_CHANGED)
    assert item.earlier == (("Oldest", date(2026, 3, 2)), ("Old news", date(2026, 4, 1)))


@pytest.mark.parametrize("change", [
    {"url": "https://evil.example/a"}, {"url": "http://www.ecdc.europa.eu/a"}, {"url": "https://www.who.int/a"},
    {"source": "Evil"}, {"source": ["ECDC"]}, {"kind": "**Cure**"}, {"kind": ["News"]}, {"status": "Proven"}, {"note": "<b>x</b>"},
    {"event": "soon"}, {"title": ""}, {"title": 5}, {"id": 5}, {"topics": ["Miracles"]}, {"countries": "France"},
    WHO_ROW, WHO_ROW | {"kind": "Statement"}, {"kind": "Statement"}, {"kind": "Outbreak notice"},
    {"earlier": [["x"]]}, {"earlier": "x"}, {"last_seen": "yesterday"}, {"first_seen": None}])
def test_an_entry_that_is_not_as_we_write_it_is_left_out(web: Web, change: dict) -> None:  # noqa: F811
    _kept(web, ROW | {"id": "good"}, ROW | change)
    assert [i.id for i in updates.items()] == ["good"]


def test_text_from_the_file_is_plain(web: Web) -> None:  # noqa: F811
    _kept(web, ROW | {"title": "A\u202e\n B", "earlier": [["C\u200b\nD", "2026-03-02"]]})
    assert (updates.items()[0].title, updates.items()[0].earlier[0][0]) == ("A B", "C D")


@pytest.mark.parametrize("answer", [httpx.Response(404), httpx.Response(302, headers={"location": "https://evil.example/"}),
                                    httpx.ConnectError("x"), b"", b"{", b"[" * 200_000, b'{"entries": 5}',
                                    b" " * (updates.MAX_BYTES + 1)],
                         ids=["missing", "redirect", "down", "empty", "cut", "deep", "no-list", "huge"])
def test_without_a_usable_file_the_live_lists_are_shown_as_before(web: Web, answer: object) -> None:  # noqa: F811
    updates.refresh(FEEDS["ecdc_news"])
    live = updates.items()
    web.answers[updates.HISTORY.url] = answer
    updates.refresh(updates.HISTORY)
    assert updates.items() == live and updates.HISTORY not in updates.FEEDS


def test_a_later_failure_keeps_the_history_that_was_read(web: Web) -> None:  # noqa: F811
    _kept(web, ROW)
    web.answers[updates.HISTORY.url] = httpx.Response(503)
    updates.refresh(updates.HISTORY)
    assert [i.title for i in updates.items()] == ["Old news"]


# --- the GitHub job ----------------------------------------------------------------------------------------------

TEXT = (ROOT / "deploy" / "github" / "updates-history.yml").read_text(encoding="utf-8")
FLOW = yaml.safe_load(TEXT)
LOCK = ROOT / "deploy" / "github" / "updates-history.lock.txt"


def test_the_job_may_write_contents_only_and_has_no_other_secret() -> None:
    (task,) = FLOW["jobs"].values()
    assert FLOW["permissions"] == {"contents": "write"} and "permissions" not in task and task["timeout-minutes"] == 5
    assert "secrets" not in TEXT and "pull_request" not in TEXT and TEXT.count("github.token") == 1
    assert "github.token" in str(task["steps"][-1]["env"]), "only the step that commits sees the token"
    assert task["steps"][0]["with"]["persist-credentials"] is False
    used = [step["uses"] for step in task["steps"] if "uses" in step]
    assert used and all(re.fullmatch(r"actions/[a-z-]+@[0-9a-f]{40}", name) for name in used), used
    assert "--force" not in TEXT and "push -f" not in TEXT and "+$" not in TEXT


def test_the_job_installs_only_the_readers_packages_as_the_app_has_them() -> None:
    assert re.findall(r"pip install [^\n]*", TEXT) == [
        "pip install --require-hashes --only-binary :all: -r deploy/github/updates-history.lock.txt"]
    whole = (ROOT / "requirements.lock.txt").read_text(encoding="utf-8")
    blocks = re.findall(r"^\S+==(?:.*\\\n)+.*$", LOCK.read_text(encoding="utf-8"), re.M)
    assert {b.split("==")[0] for b in blocks} == {"anyio", "certifi", "defusedxml", "h11", "httpcore", "httpx", "idna",
                                                  "typing-extensions"}
    assert all(block in whole for block in blocks)


def test_the_page_and_the_job_name_the_same_file() -> None:
    assert updates.HISTORY.url.endswith("/updates-history/updates-history.json")
    assert "BRANCH: updates-history\n" in TEXT and "FILE: updates-history.json\n" in TEXT
