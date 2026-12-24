"""Hash-chained attempt ledger, anchors and reconciliation (protocol 1.2.8: Attempt ledger and anchors).

Entries are one JSON line each, carrying the sha256 of the previous line, written and fsynced before the action
they precede. An anchor commits the ledger head to a tracked file. Reconciliation of an interrupted attempt never
deletes, repairs or reconstructs anything: it either verifies the unanchored tail or fails (run stops).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GENESIS = "0" * 64
KINDS = ("START", "CHECKPOINT", "END", "RECONCILE")


class LedgerBroken(RuntimeError):
    """The chain, an anchor, a file digest or a baseline does not verify (ledger discrepancy, run stops)."""


def _line(record: Mapping[str, Any]) -> bytes:
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- file states


@dataclass(frozen=True)
class FileState:
    sha256: str
    lines: int

    def to_json(self) -> dict[str, Any]:
        return {"sha256": self.sha256, "lines": self.lines}


def file_state(path: Path) -> FileState:
    data = path.read_bytes() if path.exists() else b""
    return FileState(sha256_bytes(data), data.count(b"\n"))


def prefix_state(path: Path, lines: int) -> FileState:
    """The state of the first ``lines`` complete lines (a file several units append to is compared by prefix)."""
    data = path.read_bytes() if path.exists() else b""
    parts = data.split(b"\n")
    if lines > len(parts) - 1:
        raise LedgerBroken(f"{path.name} has fewer than {lines} complete lines")
    prefix = b"".join(p + b"\n" for p in parts[:lines])
    return FileState(sha256_bytes(prefix), lines)


def tail_lines(path: Path, after: int) -> list[bytes]:
    """Complete lines after the first ``after``; a trailing incomplete (torn) line raises."""
    data = path.read_bytes() if path.exists() else b""
    if data and not data.endswith(b"\n"):
        raise LedgerBroken(f"{path.name} ends with a torn line")
    return data.split(b"\n")[after:-1] if data else []


# --------------------------------------------------------------------------- ledger


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def entries(self) -> list[dict[str, Any]]:
        """All entries, verifying the chain; a torn last line or a broken link raises LedgerBroken."""
        if not self.path.exists():
            return []
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            raise LedgerBroken("ledger ends with a torn line")
        prev = GENESIS
        out: list[dict[str, Any]] = []
        for raw in data.split(b"\n")[:-1]:
            try:
                entry = json.loads(raw)
            except ValueError as exc:
                raise LedgerBroken("ledger line is not JSON") from exc
            if entry.get("prev") != prev or entry.get("kind") not in KINDS:
                raise LedgerBroken(f"chain broken at entry {len(out)}")
            prev = sha256_bytes(raw + b"\n")
            out.append(entry)
        return out

    def head(self) -> tuple[int, str]:
        entries = self.entries()
        if not entries:
            return 0, GENESIS
        data = self.path.read_bytes().split(b"\n")[:-1]
        return len(entries), sha256_bytes(data[-1] + b"\n")

    def append(self, kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if kind not in KINDS:
            raise ValueError(kind)
        _, prev = self.head()
        record = {"kind": kind, "prev": prev, **payload}
        with self.path.open("ab") as handle:
            handle.write(_line(record))
            handle.flush()
            os.fsync(handle.fileno())
        return record


# --------------------------------------------------------------------------- anchors

#: ``committer(paths, message) -> commit sha``. The runner commits on p2/final-gate; tests use a fake.
Committer = Callable[[Sequence[Path], str], str]


@dataclass(frozen=True)
class Anchor:
    commit: str
    head_sha256: str
    entries: int
    last_kind: str


class Anchors:
    """Appends ledger heads to the tracked anchors file and commits it (an anchor)."""

    def __init__(self, anchors_file: Path, committer: Committer) -> None:
        self.file = anchors_file
        self.committer = committer
        anchors_file.parent.mkdir(parents=True, exist_ok=True)

    def recorded(self) -> list[dict[str, Any]]:
        if not self.file.exists():
            return []
        return [json.loads(line) for line in self.file.read_text(encoding="utf-8").splitlines() if line.strip()]

    def anchor(self, ledger: Ledger) -> Anchor:
        count, head = ledger.head()
        previous = self.recorded()
        if previous and (count < previous[-1]["entries"]):
            raise LedgerBroken("an anchored head must extend the previous one")
        last_kind = ledger.entries()[-1]["kind"] if count else "NONE"
        with self.file.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps({"entries": count, "head_sha256": head, "last_kind": last_kind},
                                    sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        commit = self.committer([self.file], f"chore: anchor W8 reproduction ledger head {count}")
        return Anchor(commit, head, count, last_kind)


def verify_anchor_chain(ledger: Ledger, recorded: Iterable[Mapping[str, Any]]) -> None:
    """Each anchored head must be the hash of the ledger line at that count, and each must extend the previous."""
    data = ledger.path.read_bytes().split(b"\n")[:-1] if ledger.path.exists() else []
    ledger.entries()
    last = 0
    for anchor in recorded:
        n = int(anchor["entries"])
        if n < last or n > len(data):
            raise LedgerBroken("anchor does not extend the previous one or exceeds the ledger")
        expected = sha256_bytes(data[n - 1] + b"\n") if n else GENESIS
        if anchor["head_sha256"] != expected:
            raise LedgerBroken(f"anchored head {n} does not match the ledger")
        last = n


@dataclass(frozen=True)
class SuppliedAnchors:
    """Anchor identities the executor supplies only after reporting them to the owner (W-5, X-3)."""

    start: Anchor
    previous_end: Anchor | None   # None only for the run's first attempt


def require_reported_anchors(supplied: SuppliedAnchors, ledger: Ledger, unit: str, first_attempt_of_run: bool
                             ) -> None:
    """The runner starts an attempt's first model-bearing operation only with matching reported anchors."""
    entries = ledger.entries()
    if supplied.start.entries < 1 or supplied.start.entries > len(entries):
        raise LedgerBroken("supplied START anchor is not in the ledger")
    start = entries[supplied.start.entries - 1]
    if start["kind"] != "START" or start.get("unit") != unit:
        raise LedgerBroken("supplied START anchor does not name this unit's START entry")
    later = entries[supplied.start.entries:]
    if any(e.get("unit") == unit and e["kind"] in ("START", "END") for e in later):
        raise LedgerBroken("supplied START anchor is not the unit's open attempt")
    ends_before = [i + 1 for i, e in enumerate(entries[:supplied.start.entries - 1]) if e["kind"] == "END"]
    if supplied.previous_end is None:
        if not first_attempt_of_run or ends_before:
            raise LedgerBroken("the preceding END anchor is required for every attempt but the run's first")
    else:
        if not ends_before or supplied.previous_end.entries < ends_before[-1] or                 supplied.previous_end.entries >= supplied.start.entries:
            raise LedgerBroken("supplied previous END anchor does not cover the latest END before this START")
    verify_anchor_chain(ledger, [{"entries": a.entries, "head_sha256": a.head_sha256}
                                 for a in (supplied.previous_end, supplied.start) if a is not None])


# --------------------------------------------------------------------------- START baseline


def verify_start_baseline(recorded: Mapping[str, Mapping[str, Any]], files: Mapping[str, Path],
                          shared: Iterable[str] = ()) -> None:
    """The unit's files must equal what its preceding END recorded (shared files: by recorded prefix)."""
    shared = set(shared)
    for name, path in files.items():
        want = recorded.get(name)
        if want is None:
            if path.exists() and path.stat().st_size:
                raise LedgerBroken(f"{name} exists but no preceding END recorded it")
            continue
        got = prefix_state(path, int(want["lines"])) if name in shared else file_state(path)
        if got.sha256 != want["sha256"] or got.lines != int(want["lines"]):
            raise LedgerBroken(f"{name} differs from the preceding END")


# --------------------------------------------------------------------------- reconciliation

#: Run-file event types the harness writes for one item, and the preamble/terminal lines allowed in the tail.
_ITEM_EVENTS = {"model.called", "retry", "route.selected", "verification.completed", "evidence.selected",
                "rewrite.produced"}
_FRAME_EVENTS = {"run.started", "run.failed", "cost.updated", "run.completed"}


def _check_tail(name: str, lines: list[bytes]) -> list[str]:
    """Problems with the lines a file has beyond its last CHECKPOINT (at most the one in-progress item)."""
    problems: list[str] = []
    items: set[str] = set()
    for raw in lines:
        try:
            row = json.loads(raw)
        except ValueError:
            return [f"{name}: unparseable line beyond the last checkpoint"]
        if name == "raw":
            items.add(str(row.get("item_id")))
        elif name == "run":
            if "schema" in row and "run_id" in row and "type" not in row:
                continue  # a new run file's header
            kind = row.get("type")
            if kind in _ITEM_EVENTS:
                items.add(str((row.get("attrs") or {}).get("item_id")))
            elif kind not in _FRAME_EVENTS:
                problems.append(f"run: unexpected event {kind!r} beyond the last checkpoint")
        elif name == "capture":
            if row.get("record") not in ("attempt", "outcome"):
                problems.append("capture: unexpected record beyond the last checkpoint")
            items.add(str(row.get("item_id")))
        else:
            items.add(str(row.get("item_id", row.get("key", ""))))
    if len(items) > 1:
        problems.append(f"{name}: extends beyond the last checkpoint by more than the in-progress item")
    return problems


@dataclass
class Reconciliation:
    ok: bool
    problems: list[str]
    in_progress: dict[str, int]
    unmatched_attempts: list[dict[str, Any]]


def reconcile(ledger: Ledger, unit: str, files: Mapping[str, Path], anchored_entries: int,
              shared: Iterable[str] = ()) -> Reconciliation:
    """Verify an interrupted attempt of ``unit`` against its last checkpoint; never modifies anything."""
    shared = set(shared)
    problems: list[str] = []
    try:
        entries = ledger.entries()
    except LedgerBroken as exc:
        return Reconciliation(False, [str(exc)], {}, [])
    if anchored_entries > len(entries):
        return Reconciliation(False, ["the last anchor is beyond the ledger"], {}, [])
    starts = [i for i, e in enumerate(entries) if e["kind"] == "START" and e.get("unit") == unit]
    if not starts:
        return Reconciliation(False, ["no START for this unit"], {}, [])
    start = starts[-1]
    if any(e["kind"] == "END" and e.get("unit") == unit for e in entries[start:]):
        return Reconciliation(False, ["the last attempt of this unit is not interrupted"], {}, [])
    checkpoints = [e for e in entries[start:] if e["kind"] == "CHECKPOINT" and e.get("unit") == unit]
    with_files = [cp for cp in checkpoints if cp.get("files")]
    baseline = with_files[-1]["files"] if with_files else entries[start].get("files", {})
    for cp in checkpoints:
        for name, want in cp.get("files", {}).items():
            path = files.get(name)
            if path is None:
                problems.append(f"{name}: recorded but not supplied")
                continue
            try:
                got = prefix_state(path, int(want["lines"]))
            except LedgerBroken as exc:
                problems.append(str(exc))
                continue
            if got.sha256 != want["sha256"]:
                problems.append(f"{name}: changed below a checkpointed line count")
    in_progress: dict[str, int] = {}
    unmatched: list[dict[str, Any]] = []
    for name, path in files.items():
        after = int(baseline.get(name, {}).get("lines", 0))
        try:
            tail = tail_lines(path, after)
        except LedgerBroken as exc:
            problems.append(str(exc))
            continue
        in_progress[name] = len(tail)
        problems.extend(_check_tail(name, tail))
        if name == "capture":
            rows = [json.loads(t) for t in tail]
            done = {(r.get("item_id"), r.get("attempt_index")) for r in rows if r.get("record") == "outcome"}
            unmatched.extend(r for r in rows if r.get("record") == "attempt"
                             and (r.get("item_id"), r.get("attempt_index")) not in done)
    return Reconciliation(not problems, problems, in_progress, unmatched)


__all__ = ["GENESIS", "Anchor", "Anchors", "FileState", "Ledger", "LedgerBroken", "Reconciliation",
           "SuppliedAnchors", "file_state", "prefix_state", "reconcile", "require_reported_anchors",
           "tail_lines", "verify_anchor_chain", "verify_start_baseline"]
