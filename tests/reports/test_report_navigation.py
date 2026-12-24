"""reports/README.md and reports/phases/*.md are navigation, checked like evidence: every relative link resolves to a
file tracked on this branch, and every integrated or historical REPORT_INDEX entry is reachable from a phase page.
Worktree-only, local-only and executor-owned items are named in code spans, never linked."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
PAGES = [REPORTS / "README.md", *sorted((REPORTS / "phases").glob("PHASE_*.md"))]
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def _tracked(rel: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"HEAD:{rel}"], cwd=ROOT, capture_output=True).returncode == 0


def test_there_is_a_page_for_each_phase() -> None:
    assert [p.name for p in PAGES[1:]] == ["PHASE_1.md", "PHASE_2.md", "PHASE_3.md", "PHASE_4.md"]


@pytest.mark.parametrize("page", PAGES, ids=[p.name for p in PAGES])
def test_every_link_resolves_to_a_tracked_file(page: Path) -> None:
    for target in LINK.findall(page.read_text(encoding="utf-8")):
        rel = (page.parent / target).resolve().relative_to(ROOT).as_posix()
        assert _tracked(rel), f"{page.name}: {target}"


def test_every_integrated_or_historical_index_entry_is_reachable_from_a_phase_page() -> None:
    linked = set()
    for page in PAGES:
        for target in LINK.findall(page.read_text(encoding="utf-8")):
            linked.add((page.parent / target).resolve().relative_to(ROOT).as_posix())
    entries = json.loads((REPORTS / "REPORT_INDEX.json").read_text(encoding="utf-8"))["entries"]
    missing = [e["id"] for e in entries
               if e["integration_state"] in ("integrated", "historical") and e["canonical_path"] not in linked]
    assert missing == []
