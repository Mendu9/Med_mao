"""Frozen W8 gold sets, loaded only when frozen (m8g_frozen_before_scoring).

:func:`load` returns a role's items and per-split IDENT-1 dataset identities. It
REFUSES unless the gold file and ``reports/w8/gold/DIGESTS.json`` are committed,
unmodified against HEAD, and the items hash to the committed canonical digest -
so no arm can score a gold set whose digest is not already in Git history.
REWRITE reuses the frozen W7-S1 evaluation set (answerable questions).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mao.benchmarks.static_router.identity import format_dataset

REPO = Path(__file__).resolve().parents[3]
GOLD = REPO / "reports" / "w8" / "gold"
DIGESTS = GOLD / "DIGESTS.json"
W7S1_EVALSET = REPO / "reports" / "w7s1" / "evalset" / "evalset.json"
W7S1_EVALSET_SHA256 = "435b668f634a27e2e23facb957a560d4ad957c79eaf54aeafacfa9063a770811"


class GoldNotFrozen(RuntimeError):
    """A gold set is not committed, was modified after its commit, or does not match its digest."""


def canonical_sha256(items: Sequence[dict[str, Any]]) -> str:
    body = json.dumps(sorted(items, key=lambda i: i["item_id"]), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _committed_and_clean(path: Path) -> None:
    rel = path.relative_to(REPO).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=REPO, capture_output=True, text=True)
    if tracked.returncode != 0:
        raise GoldNotFrozen(f"{rel} is not committed")
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=REPO)
    if dirty.returncode != 0:
        raise GoldNotFrozen(f"{rel} differs from its committed version")


def frozen_commit(role: str) -> str:
    """The commit that last changed the role's gold file (its freeze commit)."""
    rel = (W7S1_EVALSET if role == "REWRITE" else GOLD / f"{role.lower()}.json").relative_to(REPO).as_posix()
    return subprocess.run(["git", "log", "-1", "--format=%H", "--", rel], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout.strip()


def _rewrite_items() -> tuple[list[dict[str, Any]], str]:
    body = json.loads(W7S1_EVALSET.read_text(encoding="utf-8"))
    if body["evalset_sha256"] != W7S1_EVALSET_SHA256:
        raise GoldNotFrozen("W7-S1 evaluation set digest mismatch")
    items = [{"item_id": q["question_id"], "split": q["split"], "question": q["question"],
              "category": q["category"], "answerable": bool(q["hops"])} for q in body["questions"] if q["hops"]]
    return items, format_dataset("w7s1-evalset", "1.0.0", W7S1_EVALSET_SHA256)


def load(role: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """(items, {split: dataset identity}) for *role*, refusing an unfrozen gold set."""
    if role == "REWRITE":
        _committed_and_clean(W7S1_EVALSET)
        items, base = _rewrite_items()
    else:
        path = GOLD / f"{role.lower()}.json"
        _committed_and_clean(path)
        _committed_and_clean(DIGESTS)
        digest = json.loads(DIGESTS.read_text(encoding="utf-8"))["sets"][role]
        items = json.loads(path.read_text(encoding="utf-8"))["items"]
        sha = canonical_sha256(items)
        if sha != digest["canonical_sha256"]:
            raise GoldNotFrozen(f"{role}: items hash to {sha[:12]}, committed digest {digest['canonical_sha256'][:12]}")
        base = digest["dataset_identity"]
    for item in items:
        if role in ("EXTRACT",):
            item["gold"] = [tuple(g) for g in item["gold"]]
        if role == "EVIDENCE":
            item["sentences"] = [tuple(s) for s in item["sentences"]]
    return items, {split: f"{base}/{split}" for split in ("tuning", "held_out")}


__all__ = ["GoldNotFrozen", "canonical_sha256", "frozen_commit", "load"]
