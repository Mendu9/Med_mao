"""reports/REPORT_INDEX.json is a checksum of where evidence lives, not a description of it.

Every entry pins the git blob of its primary record at the commit that last wrote it. An integrated or historical
record that is amended later fails here until the index is updated with it, so the index cannot silently go stale. A
candidate or executor-owned entry is verified on its own branch when that commit is present, and skipped (by name)
in a clone that does not carry the branch."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INDEX = json.loads((ROOT / "reports" / "REPORT_INDEX.json").read_text(encoding="utf-8"))
ENTRIES = INDEX["entries"]
ON_LINEAGE = ("integrated", "historical")
FIELDS = {"id", "workstream", "owner", "source_branch", "source_sha", "canonical_path", "blob", "evidence_status", "contract",
          "reviewer", "integration_state"}


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def _blob(rev: str, path: str) -> str:
    out = _git("rev-parse", f"{rev}:{path}")
    return out.stdout.strip() if out.returncode == 0 else ""


def _has(sha: str) -> bool:
    return _git("cat-file", "-e", f"{sha}^{{commit}}").returncode == 0


def test_every_entry_is_complete_unique_and_in_a_declared_state() -> None:
    assert len({e["id"] for e in ENTRIES}) == len(ENTRIES)
    for entry in ENTRIES:
        assert set(entry) == FIELDS, entry["id"]
        assert entry["integration_state"] in INDEX["integration_states"], entry["id"]


@pytest.mark.parametrize("entry", ENTRIES, ids=[e["id"] for e in ENTRIES])
def test_the_pinned_blob_is_the_record_at_its_source_commit(entry: dict) -> None:
    if not _has(entry["source_sha"]):
        assert entry["integration_state"] not in ON_LINEAGE, f"{entry['id']}: integrated evidence must be present"
        pytest.skip(f"{entry['id']}: {entry['source_branch']} @ {entry['source_sha']} is not in this clone")
    assert _blob(entry["source_sha"], entry["canonical_path"]).startswith(entry["blob"]), entry["id"]


@pytest.mark.parametrize("entry", [e for e in ENTRIES if e["integration_state"] in ON_LINEAGE],
                         ids=[e["id"] for e in ENTRIES if e["integration_state"] in ON_LINEAGE])
def test_integrated_evidence_is_on_this_lineage_unchanged_since_its_pin(entry: dict) -> None:
    assert _git("merge-base", "--is-ancestor", entry["source_sha"], "HEAD").returncode == 0, entry["id"]
    assert _blob("HEAD", entry["canonical_path"]).startswith(entry["blob"]), (
        f"{entry['id']}: {entry['canonical_path']} changed after {entry['source_sha']}; update the index")
    for ref in (entry["reviewer"], entry["contract"]):
        if ref.startswith("reports/"):
            path = ref.split()[0].rstrip("/")
            assert _git("cat-file", "-e", f"HEAD:{path}").returncode == 0, f"{entry['id']}: {path}"
