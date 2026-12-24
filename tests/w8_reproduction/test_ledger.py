"""Ledger chain, anchors, START baseline and reconciliation (protocol 1.2.8: Attempt ledger and anchors;
ledger crash and tamper tests, test (h))."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts.w8_repro import ledger as L


class FakeCommitter:
    def __init__(self) -> None:
        self.commits: list[str] = []

    def __call__(self, paths: Sequence[Path], message: str) -> str:
        sha = f"{len(self.commits) + 1:040x}"
        self.commits.append(sha)
        return sha


def _ledger(tmp_path: Path) -> L.Ledger:
    return L.Ledger(tmp_path / "ATTEMPTS.jsonl")


def _append_lines(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")


class TestChain:
    def test_a_clean_chain_verifies(self, tmp_path: Path) -> None:
        led = _ledger(tmp_path)
        led.append("START", {"unit": "u", "attempt": 1, "time": 1.0, "files": {}})
        led.append("END", {"unit": "u"})
        assert [e["kind"] for e in led.entries()] == ["START", "END"]

    @pytest.mark.parametrize("damage", ["modify", "truncate", "delete_first", "torn"])
    def test_tampering_is_detected(self, tmp_path: Path, damage: str) -> None:
        led = _ledger(tmp_path)
        for i in range(3):
            led.append("CHECKPOINT", {"unit": "u", "index": i, "files": {}})
        data = led.path.read_bytes()
        lines = data.split(b"\n")[:-1]
        if damage == "modify":
            lines[1] = lines[1].replace(b'"index":1', b'"index":9')
            led.path.write_bytes(b"\n".join(lines) + b"\n")
        elif damage == "truncate":
            led.path.write_bytes(data[:-10])
        elif damage == "delete_first":
            led.path.write_bytes(b"\n".join(lines[1:]) + b"\n")
        else:
            led.path.write_bytes(data + b'{"kind":"END"')
        with pytest.raises(L.LedgerBroken):
            led.entries()


class TestAnchors:
    def test_anchor_records_and_verifies_the_head(self, tmp_path: Path) -> None:
        led = _ledger(tmp_path)
        anchors = L.Anchors(tmp_path / "anchors.jsonl", FakeCommitter())
        led.append("START", {"unit": "u", "attempt": 1, "time": 1.0, "files": {}})
        a = anchors.anchor(led)
        assert a.entries == 1 and a.last_kind == "START"
        L.verify_anchor_chain(led, anchors.recorded())

    def test_a_deleted_earlier_attempt_breaks_the_anchored_head(self, tmp_path: Path) -> None:
        led = _ledger(tmp_path)
        anchors = L.Anchors(tmp_path / "anchors.jsonl", FakeCommitter())
        led.append("START", {"unit": "u", "attempt": 1, "time": 1.0, "files": {}})
        led.append("END", {"unit": "u"})
        anchors.anchor(led)
        led.path.write_bytes(b"")  # the attempt "disappears"
        led.append("START", {"unit": "u", "attempt": 1, "time": 2.0, "files": {}})
        with pytest.raises(L.LedgerBroken):
            L.verify_anchor_chain(led, anchors.recorded())

    def test_reported_anchors_gate_the_first_model_bearing_operation(self, tmp_path: Path) -> None:
        led = _ledger(tmp_path)
        anchors = L.Anchors(tmp_path / "anchors.jsonl", FakeCommitter())
        led.append("START", {"unit": "u", "attempt": 1, "time": 1.0, "files": {}})
        start = anchors.anchor(led)
        L.require_reported_anchors(L.SuppliedAnchors(start, None), led, "u", first_attempt_of_run=True)
        with pytest.raises(L.LedgerBroken):  # every attempt but the run's first needs the preceding END anchor
            L.require_reported_anchors(L.SuppliedAnchors(start, None), led, "u", first_attempt_of_run=False)
        with pytest.raises(L.LedgerBroken):  # an anchor that does not name this unit's START
            L.require_reported_anchors(L.SuppliedAnchors(start, None), led, "other", first_attempt_of_run=True)
        forged = L.Anchor(start.commit, "f" * 64, start.entries, "START")
        with pytest.raises(L.LedgerBroken):
            L.require_reported_anchors(L.SuppliedAnchors(forged, None), led, "u", first_attempt_of_run=True)


class TestStartBaseline:
    def test_files_must_equal_the_preceding_end(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw.jsonl"
        _append_lines(raw, [{"item_id": "a"}])
        recorded = {"raw": L.file_state(raw).to_json()}
        L.verify_start_baseline(recorded, {"raw": raw})
        _append_lines(raw, [{"item_id": "b"}])
        with pytest.raises(L.LedgerBroken):
            L.verify_start_baseline(recorded, {"raw": raw})

    def test_a_shared_file_is_compared_by_prefix(self, tmp_path: Path) -> None:
        rankings = tmp_path / "rankings.jsonl"
        _append_lines(rankings, [{"key": "k1"}])
        recorded = {"rankings": L.file_state(rankings).to_json()}
        _append_lines(rankings, [{"key": "k2"}])  # another unit appended
        L.verify_start_baseline(recorded, {"rankings": rankings}, shared=["rankings"])
        with pytest.raises(L.LedgerBroken):
            L.verify_start_baseline(recorded, {"rankings": rankings})


def _attempt_with_checkpoint(tmp_path: Path) -> tuple[L.Ledger, dict[str, Path]]:
    led = _ledger(tmp_path)
    raw, run, capture = tmp_path / "raw.jsonl", tmp_path / "run.jsonl", tmp_path / "capture.jsonl"
    _append_lines(run, [{"schema": "re1", "run_id": "run_x"}, {"type": "run.started", "seq": 1}])
    led.append("START", {"unit": "u", "attempt": 1, "time": 1.0, "files": {}})
    _append_lines(raw, [{"item_id": "a"}])
    _append_lines(capture, [{"record": "attempt", "item_id": "a", "attempt_index": 1},
                            {"record": "outcome", "item_id": "a", "attempt_index": 1}])
    _append_lines(run, [{"type": "model.called", "attrs": {"item_id": "a", "resumed": False}}])
    files = {"raw": raw, "run": run, "capture": capture}
    led.append("CHECKPOINT", {"unit": "u", "index": 1, "item_id": "a",
                              "files": {k: L.file_state(p).to_json() for k, p in files.items()}})
    return led, files


class TestReconciliation:
    def test_crash_after_an_event_before_its_checkpoint_reconciles(self, tmp_path: Path) -> None:
        led, files = _attempt_with_checkpoint(tmp_path)
        _append_lines(files["raw"], [{"item_id": "b"}])
        _append_lines(files["run"], [{"type": "model.called", "attrs": {"item_id": "b", "resumed": False}}])
        _append_lines(files["capture"], [{"record": "attempt", "item_id": "b", "attempt_index": 2}])
        result = L.reconcile(led, "u", files, anchored_entries=1)
        assert result.ok and result.in_progress["raw"] == 1
        assert [a["item_id"] for a in result.unmatched_attempts] == ["b"]  # charged as bounded-unknown

    def test_crash_between_raw_write_and_event_reconciles_but_leaves_an_orphan_row(self, tmp_path: Path) -> None:
        led, files = _attempt_with_checkpoint(tmp_path)
        _append_lines(files["raw"], [{"item_id": "b"}])
        result = L.reconcile(led, "u", files, anchored_entries=1)
        assert result.ok  # the orphan row is then a Freshness count-rule failure (test_freshness)

    def test_a_completed_pass_crashing_before_end_may_leave_the_harness_frame_lines(self, tmp_path: Path) -> None:
        led, files = _attempt_with_checkpoint(tmp_path)
        _append_lines(files["run"], [{"type": "cost.updated"}, {"type": "run.completed"}])
        assert L.reconcile(led, "u", files, anchored_entries=1).ok

    @pytest.mark.parametrize("damage", ["below_checkpoint", "two_items", "torn", "unexpected_event"])
    def test_unexplained_or_altered_evidence_fails(self, tmp_path: Path, damage: str) -> None:
        led, files = _attempt_with_checkpoint(tmp_path)
        if damage == "below_checkpoint":
            files["raw"].write_text(json.dumps({"item_id": "z"}) + "\n", encoding="utf-8")
        elif damage == "two_items":
            _append_lines(files["raw"], [{"item_id": "b"}, {"item_id": "c"}])
        elif damage == "torn":
            with files["raw"].open("a", encoding="utf-8") as h:
                h.write('{"item_id": "b"')
        else:
            _append_lines(files["run"], [{"type": "tool.called"}])
        result = L.reconcile(led, "u", files, anchored_entries=1)
        assert not result.ok and result.problems

    def test_reconciliation_never_modifies_anything(self, tmp_path: Path) -> None:
        led, files = _attempt_with_checkpoint(tmp_path)
        files["raw"].write_text("garbage\n", encoding="utf-8")
        before = {k: p.read_bytes() for k, p in files.items()} | {"ledger": led.path.read_bytes()}
        assert not L.reconcile(led, "u", files, anchored_entries=1).ok
        after = {k: p.read_bytes() for k, p in files.items()} | {"ledger": led.path.read_bytes()}
        assert before == after
