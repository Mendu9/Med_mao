"""Phase-2 Output check (owner ruling 'Final Exit Gate Completion', U-1): `reports/PHASE_2_REVIEW.md` cites only
evidence that exists, quotes digests that match the committed blobs, never claims the original W8 prerequisite, carries
the 35 confirmed classifications verbatim, and leaves no Join residual without a reconciliation entry."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
REVIEW = REPO / "reports" / "PHASE_2_REVIEW.md"
IA1 = REPO / "reports" / "groupd" / "reviews" / "P2_W8_IA_1_independent_assessment.md"
RECON = REPO / "reports" / "groupd" / "phase2" / "RESIDUAL_RECONCILIATION.json"
REGISTER = REPO / "reports" / "groupd" / "RESIDUAL_REGISTER.json"
#: prepared link records, held outside the Lab store pending the owner decision (see the README there)
LAB = REPO / "reports" / "groupd" / "phase2" / "lab_link_pending"

PATH_RE = re.compile(r"`((?:reports|mao|tests|scripts)/[^`\s]+)`")
DIGEST_RE = re.compile(r"`((?:reports|mao|tests|scripts)/[^`\s]+)`[^`|]*?sha256 `([0-9a-f]{8})…([0-9a-f]{4})`")


def _text() -> str:
    return REVIEW.read_text(encoding="utf-8")


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=True).stdout


def _committed_digests(rel: str) -> set[str]:
    """sha256 of every committed version of `rel` on this branch: a citation names the version current when the
    citing text was written, and an append-only record may have grown since (the review is append-only too)."""
    commits = _git("log", "--format=%H", "--", rel).decode().split()
    return {hashlib.sha256(_git("cat-file", "blob", f"{c}:{rel}")).hexdigest() for c in commits}


def _cells(text: str) -> list[tuple[str, str]]:
    rows = re.findall(r"^\| ((?:ROUTE|REWRITE|EXTRACT|EVIDENCE|VERIFY):[A-Z0-9_]+:(?:held_out|tuning)) \|(.*)$", text, re.M)
    return [(cell, rest.split("|")[2].strip()) for cell, rest in rows]


def test_the_final_status_is_pending_until_an_addendum_decides_it() -> None:
    first = next(line for line in _text().splitlines() if line.startswith("**Final status:"))
    assert first == "**Final status: PENDING.** This document is the Phase-2 Output named by `02_IMPLEMENTATION_PLAN.md` (Phase 2,"


def test_the_original_prerequisite_is_never_claimed() -> None:
    lines = [line for line in _text().splitlines() if "P2-PREREQ-W8-REPRO" in line or "p2_prereq_w8_fresh_reexecution" in line]
    assert lines, "the review must state the original prerequisite"
    for line in lines:
        assert "NOT MET" in line, line


#: paths the review cites because they must NOT exist in the candidate tree
CITED_AS_ABSENT = {
    "mao/data/bm25_corpus.json": "the oversized BM25 blob is not tracked (P2-0)",
}


def test_every_cited_path_exists_or_is_cited_as_absent() -> None:
    missing = []
    for rel in sorted(set(PATH_RE.findall(_text()))):
        if any(ch in rel for ch in "<{*"):
            continue
        exists = (REPO / rel.rstrip("/")).exists()
        if rel in CITED_AS_ABSENT:
            assert not exists, f"{rel}: {CITED_AS_ABSENT[rel]}"
        elif not exists:
            missing.append(rel)
    assert not missing


def test_every_cited_digest_matches_the_committed_blob() -> None:
    pairs = DIGEST_RE.findall(_text())
    assert len(pairs) >= 8
    for rel, head, tail in pairs:
        assert any(d.startswith(head) and d.endswith(tail) for d in _committed_digests(rel)), rel


def test_the_35_classifications_are_carried_verbatim() -> None:
    ours, theirs = _cells(_text()), _cells(IA1.read_text(encoding="utf-8"))
    assert len(theirs) == 35 and ours == theirs
    finals = [re.sub(r"\*|\(.*\)", "", c).strip() for _, c in ours]
    assert {k: finals.count(k) for k in set(finals)} == {
        "REPRODUCED": 23, "NOT_REPRODUCED": 7, "NOT_MEASURABLE": 3, "VERIFIED": 2}


def test_every_join_residual_has_a_reconciliation_entry_with_a_destination() -> None:
    register = json.loads(REGISTER.read_text(encoding="utf-8"))
    recon = json.loads(RECON.read_text(encoding="utf-8"))
    vocabulary = set(recon["destination_vocabulary"])
    by_id = {r["id"]: r for r in recon["residuals"]}
    for residual in register["residuals"]:
        assert residual["id"] in by_id, residual["id"]
    for entry in recon["residuals"]:
        assert entry["owner"] and entry["risk"] and entry["closing_status"], entry["id"]
        assert re.match(r"[A-Z0-9_]+", entry["destination"]).group(0) in vocabulary, entry["id"]


@pytest.mark.parametrize(("name", "qualifies", "disposition"), [
    ("P2_FA_W8_ROUTE_HOLD.decisions.json", "exp:static_router/w8-route@1", "HOLD"),
    ("P2_FA_W8_REWRITE_MARGINAL.decisions.json", "exp:static_router/w8-rewrite@1", "RETAINED, MARGINAL (not cited as robust)"),
])
def test_the_lab_links_the_historical_w8_decision_to_its_current_disposition(name: str, qualifies: str, disposition: str) -> None:
    record = json.loads((LAB / name).read_text(encoding="utf-8"))
    assert record["qualifies"] == qualifies and record["current_disposition"] == disposition
    assert record["historical_record_unchanged"] is True and record["kind"] == "qualification"


@pytest.mark.parametrize("name", ["P2_FA_W8_ROUTE_HOLD.decisions.json", "P2_FA_W8_REWRITE_MARGINAL.decisions.json"])
def test_the_parked_lab_link_text_re_derives_from_its_pinned_fa3_source(name: str) -> None:
    """ADV-P2-2: the text each parked record carries is exactly the FA-3 entry its pointer names, in the pinned blob."""
    from mao.evallab.history import resolve_pointer

    record = json.loads((LAB / name).read_text(encoding="utf-8"))
    data = _git("cat-file", "blob", record["source"]["git_blob"])
    assert hashlib.sha256(data).hexdigest() == record["source"]["sha256"]
    assert resolve_pointer(json.loads(data), record["pointer"]) == record["text"]
