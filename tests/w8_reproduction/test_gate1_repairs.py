"""Targeted tests of the Gate-1 runner repairs (owner ruling: N-1 to N-6, N-8, L-6, L-9), with crash and tamper cases.
Fakes only: an httpx MockTransport behind the capturing client, a fake committer, temporary git repositories built
with plumbing commands. Nothing leaves the process."""
from __future__ import annotations

import json
import logging
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import groq
import httpx
import pytest

from scripts.w8_repro import capture as C
from scripts.w8_repro import execute as X
from scripts.w8_repro import ledger as L
from scripts.w8_repro import pytest_guard as G
from scripts.w8_repro import runner as R

HOSTED_UNIT = "cell:REWRITE:LLM:held_out"
_REAL_SCAN = R.other_runner_processes  # before the autouse stub


class FakeCommitter:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, paths: Sequence[Path], message: str) -> str:
        self.n += 1
        return f"{self.n:040x}"


@pytest.fixture(autouse=True)
def _no_other_runner(monkeypatch) -> None:
    """R-2: the recovery tests never depend on what else runs on the host (tests that need a scan result set it)."""
    monkeypatch.setattr(R, "other_runner_processes", lambda *a, **k: [])


@pytest.fixture()
def wired(tmp_path: Path, monkeypatch) -> SimpleNamespace:
    import mao.core.llm as llm

    state = SimpleNamespace(sent=0)

    def handler(request: httpx.Request) -> httpx.Response:
        state.sent += 1
        body = json.loads(request.content)
        return httpx.Response(200, json={
            "id": f"chatcmpl-{state.sent}", "object": "chat.completion", "created": 0, "model": body["model"],
            "system_fingerprint": "fp_x", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "a rewritten query"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}})

    monkeypatch.setattr(C.httpx, "HTTPTransport", lambda **kw: httpx.MockTransport(handler))
    monkeypatch.setattr(llm, "_groq_client", groq.Groq(api_key="dummy-not-a-key"))
    monkeypatch.setattr(X, "require_execution_authorization", lambda *a, **k: None)
    monkeypatch.setattr(X, "boundary_problems", lambda *a, **k: [])
    monkeypatch.setattr(X, "verify_anchor_commits", lambda supplied: None)
    monkeypatch.setattr(X, "ANCHORS", tmp_path / "tracked" / "anchors.jsonl")
    state.committer = FakeCommitter()
    state.paths = R.Paths(tmp_path / "cache" / "w8" / "reproduction")
    state.anchors = L.Anchors(X.ANCHORS, state.committer)
    led = L.Ledger(state.paths.ledger)
    R.end(led, state.anchors, R.Unit.parse("cell:ROUTE:SLM_LOCAL_MINICPM:tuning"), outcome_label="completed",
          failures=[], files={}, totals={"local_cpu_wall_hours": 0.0})
    state.prev_end = state.anchors.anchor(led)
    return state


def _entries(w: SimpleNamespace) -> list[dict[str, Any]]:
    return L.Ledger(w.paths.ledger).entries()


def _begin(w: SimpleNamespace, unit: str = HOSTED_UNIT) -> L.Anchor:
    return R.begin(R.Unit.parse(unit), w.paths, w.anchors)


def _run(w: SimpleNamespace, start: L.Anchor, unit: str = HOSTED_UNIT) -> dict[str, Any]:
    supplied = L.SuppliedAnchors(start, w.prev_end)
    u = R.Unit.parse(unit)
    if u.kind == "cell":
        return X.run_cell(u, supplied, first_attempt_of_run=False, paths=w.paths, committer=w.committer)
    return X.run_rewrite_unit(u, supplied, first_attempt_of_run=False, paths=w.paths, committer=w.committer)


def _end_unit(w: SimpleNamespace, unit: str, label: str, failures: Sequence[Any] = (), **extra: Any) -> None:
    """END of a unit's attempt; its anchor becomes the reported previous-END anchor of the next attempt."""
    w.prev_end = R.end(L.Ledger(w.paths.ledger), w.anchors, R.Unit.parse(unit), outcome_label=label,
                       failures=list(failures), files={}, totals={"local_cpu_wall_hours": 0.0}, extra=extra)


# --------------------------------------------------------------------------- N-1 one pass, bounded attempts


def test_a_cleanly_completed_unit_is_never_begun_again(wired: SimpleNamespace) -> None:
    unit = "cell:VERIFY:LLM:held_out"
    _begin(wired, unit)
    _end_unit(wired, unit, R.REFUSED, refusal="operator precondition")
    _begin(wired, unit)                                       # a pre-work refusal is not a pass
    _end_unit(wired, unit, "completed")
    with pytest.raises(R.Refused, match="one pass per cell"):
        _begin(wired, unit)
    for kind in ("guard:open:LLM", "preflight:LLM"):           # "a whole preflight is never repeated"
        _begin(wired, kind)
        _end_unit(wired, kind, "completed")
        with pytest.raises(R.Refused, match="one pass per cell"):
            _begin(wired, kind)


def test_failed_passes_resume_within_the_budget_and_then_stop(wired: SimpleNamespace) -> None:
    from scripts.w8_repro.failures import FailureKind

    unit = "cell:VERIFY:LLM:held_out"
    for _ in range(3):  # the first execution plus two resumptions
        _begin(wired, unit)
        _end_unit(wired, unit, "completed_with_failures", [FailureKind.RATE_LIMIT])
    with pytest.raises(R.Refused):
        _begin(wired, unit)


def test_consecutive_refusals_before_work_are_bounded(wired: SimpleNamespace) -> None:
    unit = "cell:VERIFY:LLM:held_out"
    for _ in range(R.MAX_CONSECUTIVE_REFUSALS):
        _begin(wired, unit)
        _end_unit(wired, unit, R.REFUSED, refusal="operator precondition")
    with pytest.raises(R.Refused, match="escalate to the owner"):
        _begin(wired, unit)


# --------------------------------------------------------------------------- N-2 discrepancies get END and stop the run


def test_a_stray_raw_row_after_start_is_a_run_stopping_discrepancy_not_a_crash(wired: SimpleNamespace) -> None:
    start = _begin(wired)
    raw = wired.paths.raw(R.Unit.parse(HOSTED_UNIT))
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text('{"item_id": "stray"}\n', encoding="utf-8")
    out = _run(wired, start)
    end = _entries(wired)[-1]
    assert "refused" in out and wired.sent == 0
    assert end["kind"] == "END" and [f["kind"] for f in end["failures"]] == ["ledger_discrepancy"]
    assert end["stops_run"] and not end["consumes_resumption"]
    with pytest.raises(R.Refused, match="no interrupted attempt"):   # never reconciled into a resumable crash
        R.reconcile_unit(R.Unit.parse(HOSTED_UNIT), wired.paths, wired.anchors, detected_time=0.0)
    with pytest.raises(R.Refused, match="run has stopped"):
        _begin(wired, "cell:VERIFY:LLM:held_out")


def test_a_tampered_recorded_anchor_is_a_run_stopping_discrepancy(wired: SimpleNamespace) -> None:
    start = _begin(wired)
    rows = X.ANCHORS.read_text(encoding="utf-8").splitlines()
    last = json.loads(rows[-1])
    last["head_sha256"] = "0" * 64
    X.ANCHORS.write_text("\n".join(rows[:-1] + [json.dumps(last)]) + "\n", encoding="utf-8")
    _run(wired, start)
    end = _entries(wired)[-1]
    assert end["kind"] == "END" and end["stops_run"] and wired.sent == 0
    assert "recorded anchors" in end["refusal"]


def test_wrong_supplied_anchors_refuse_without_end_and_the_reported_ones_run(wired: SimpleNamespace) -> None:
    start = _begin(wired)
    wrong = L.Anchor(start.commit, "f" * 64, start.entries, "START")
    before = len(_entries(wired))
    with pytest.raises(R.Refused, match="re-run with the reported anchors"):
        _run(wired, wrong)
    assert len(_entries(wired)) == before and wired.sent == 0                # nothing written, no CHECKPOINT
    _run(wired, start)
    assert _entries(wired)[-1]["kind"] == "END" and wired.sent == 26


def test_a_scoring_raw_mismatch_is_recorded_as_a_discrepancy(wired: SimpleNamespace) -> None:
    cell = R.Unit.parse(HOSTED_UNIT)
    _begin(wired, "guard:open:LLM")
    _end_unit(wired, "guard:open:LLM", "completed")
    _begin(wired, "preflight:LLM")
    _end_unit(wired, "preflight:LLM", "completed", preflight={"comparable": True})
    _begin(wired)
    raw = wired.paths.raw(cell)
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text('{"item_id": "q1"}\n', encoding="utf-8")
    wired.prev_end = R.end(L.Ledger(wired.paths.ledger), wired.anchors, cell, outcome_label="completed",
                           failures=[], files={"raw": raw}, totals={"local_cpu_wall_hours": 0.0},
                           extra={"attempt": 1})
    raw.write_text('{"item_id": "q1"}\n{"item_id": "q2"}\n', encoding="utf-8")   # changed after the model pass
    out = _run(wired, _begin(wired, "scoring:LLM"), "scoring:LLM")
    end = _entries(wired)[-1]
    assert "refused" in out and [f["kind"] for f in end["failures"]] == ["ledger_discrepancy"] and end["stops_run"]


# --------------------------------------------------------------------------- N-3 the serial lock


def test_the_lock_lives_outside_the_evidence_namespace(tmp_path: Path) -> None:
    paths = R.Paths(tmp_path / "w8" / "reproduction")
    assert paths.root not in paths.lock.parents


def test_the_lock_is_taken_before_any_attempt_evidence(wired: SimpleNamespace) -> None:
    start = _begin(wired)
    before = wired.paths.ledger.read_bytes()
    with R.serial_lock(wired.paths.lock), pytest.raises(R.Refused, match="holds the serial lock"):
        _run(wired, start)
    assert wired.paths.ledger.read_bytes() == before and wired.sent == 0


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def test_a_stale_lock_is_recovered_only_on_request_and_only_when_its_holder_is_gone(tmp_path: Path) -> None:
    lock = tmp_path / "locks" / "x.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": _dead_pid(), "created": 1.0, "time": 1.0}), encoding="utf-8")
    with pytest.raises(R.Refused, match="--recover-stale-lock"):
        with R.serial_lock(lock):
            pass
    with R.serial_lock(lock, recover_stale=True) as recovered:
        assert recovered is not None and recovered["holder_running"] is False
        assert json.loads(lock.read_text(encoding="utf-8"))["pid"] != recovered["stale_holder"]["pid"]
    assert not lock.exists()
    log = lock.with_name(lock.name + ".recoveries.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == 1


def test_a_live_or_unreadable_lock_is_never_broken(tmp_path: Path) -> None:
    lock = tmp_path / "locks" / "x.lock"
    with R.serial_lock(lock):                                   # held by this (live) process
        with pytest.raises(R.Refused, match="still running"):
            with R.serial_lock(lock, recover_stale=True):
                pass
    lock.write_text("not json", encoding="utf-8")
    with pytest.raises(R.Refused, match="unreadable"):
        with R.serial_lock(lock, recover_stale=True):
            pass
    assert lock.read_text(encoding="utf-8") == "not json"


def test_a_lock_that_changed_during_recovery_is_restored_and_refused(tmp_path: Path) -> None:
    """P-6: what was moved aside must be the holder judged stale; otherwise it is put back and nothing proceeds."""
    lock = tmp_path / "locks" / "x.lock"
    lock.parent.mkdir(parents=True)
    fresh = {"pid": 4242, "created": 2.0, "time": 2.0}
    lock.write_text(json.dumps(fresh), encoding="utf-8")                    # another recovery's fresh lock
    with pytest.raises(R.Refused, match="changed during recovery"):
        R._retire_stale_lock(lock, {"pid": _dead_pid(), "created": 1.0, "time": 1.0})
    assert json.loads(lock.read_text(encoding="utf-8")) == fresh             # restored


def test_a_live_holder_within_the_creation_time_tolerance_is_never_broken(tmp_path: Path) -> None:
    import os

    lock = tmp_path / "locks" / "x.lock"
    lock.parent.mkdir(parents=True)
    created = R._process_identity(os.getpid())
    assert created is not None
    lock.write_text(json.dumps({"pid": os.getpid(), "created": created + 0.000001, "time": 1.0}), encoding="utf-8")
    with pytest.raises(R.Refused, match="still running"):
        with R.serial_lock(lock, recover_stale=True):
            pass


def test_no_unit_begins_while_another_units_attempt_is_open(wired: SimpleNamespace) -> None:
    _begin(wired)                                                           # left open
    with pytest.raises(R.Refused, match="another unit's attempt is open"):
        _begin(wired, "cell:VERIFY:LLM:held_out")


def test_the_closing_guard_needs_a_clean_scoring_pass(wired: SimpleNamespace) -> None:
    """P-4: a premature closing guard is refused before work, so it can still run after scoring."""
    _run(wired, _begin(wired, "guard:close:LLM"), "guard:close:LLM")
    end = _entries(wired)[-1]
    assert end["outcome"] == R.REFUSED and "after the arm's scoring pass" in end["refusal"]
    _begin(wired, "guard:close:LLM")                                        # not "one pass per cell"


def test_no_preflight_or_scoring_starts_after_a_graph_identity_failure(wired: SimpleNamespace) -> None:
    from scripts.w8_repro.failures import FailureKind

    _begin(wired, "preflight:LLM")
    _end_unit(wired, "preflight:LLM", "failed", [FailureKind.GRAPH_IDENTITY])
    with pytest.raises(R.Refused, match="graph identity failed"):
        _begin(wired, "preflight:SLM_HOSTED_QWEN")


def test_a_recovery_is_recorded_in_the_start_entry(wired: SimpleNamespace) -> None:
    R.begin(R.Unit.parse(HOSTED_UNIT), wired.paths, wired.anchors, lock_recovered={"stale_holder": {"pid": 1}})
    assert _entries(wired)[-1]["lock_recovered"] == {"stale_holder": {"pid": 1}}


# --------------------------------------------------------------------------- N-4, N-5, N-6, L-9


def test_a_rewrite_environment_refusal_is_refused_before_work(wired: SimpleNamespace, monkeypatch) -> None:
    def refuse(**_kwargs: Any) -> dict[str, Any]:
        raise R.Refused("environment: LangSmith tracing is enabled")

    monkeypatch.setattr(X, "environment_or_refuse", refuse)
    _begin(wired, "guard:open:LLM")
    _end_unit(wired, "guard:open:LLM", "completed")
    start = _begin(wired, "preflight:LLM")
    _run(wired, start, "preflight:LLM")
    end = _entries(wired)[-1]
    assert end["outcome"] == R.REFUSED and end["failures"] == [] and "preflight" not in end
    assert not wired.paths.heartbeat(R.Unit.parse("preflight:LLM"), 1).exists()   # before the heartbeat started


def test_a_raising_module_check_never_hides_a_closed_capture(wired: SimpleNamespace, monkeypatch) -> None:
    original = C.DurableLog.append
    count = [0]

    def flaky(self: C.DurableLog, record: dict[str, Any]) -> None:
        if record.get("record") == "outcome":
            count[0] += 1
            if count[0] == 26:                                   # the LAST outcome: no later attempt to refuse
                raise C.CaptureUnflushable("disk")
        original(self, record)

    def broken(_sink: dict[str, Any]) -> list[Any]:
        raise OSError("a module file vanished")

    monkeypatch.setattr(C.DurableLog, "append", flaky)
    monkeypatch.setattr(X, "module_failures", broken)
    _run(wired, _begin(wired))
    end = _entries(wired)[-1]
    kinds = [f["kind"] for f in end["failures"]]
    assert "ledger_discrepancy" in kinds and "runtime_defect" in kinds
    assert end["capture_closed"] and end["stops_run"]


def test_a_second_process_on_a_started_attempt_must_reconcile(wired: SimpleNamespace, monkeypatch) -> None:
    """A process that dies WITHOUT Python's exception path (simulated by a BaseException the runner never catches,
    as for a kill) leaves START and its first CHECKPOINT open: a second process must reconcile, not re-run."""
    start = _begin(wired)

    class Killed(BaseException):
        pass

    def crash(_unit: Any) -> Any:
        raise Killed()

    original = X.cell_items
    monkeypatch.setattr(X, "cell_items", crash)
    with pytest.raises(Killed):
        _run(wired, start)
    cp = _entries(wired)[-1]
    assert cp["kind"] == "CHECKPOINT" and cp["phase"] == "process_started" and "supplied_anchors" in cp
    monkeypatch.setattr(X, "cell_items", original)
    with pytest.raises(R.Refused, match="reconcile it"):
        _run(wired, start)


def test_a_python_exception_after_start_is_a_runtime_defect_not_a_crash(wired: SimpleNamespace,
                                                                         monkeypatch) -> None:
    """P-1: the exception is recorded with END (level 1) and re-raised; the cell is never resumed."""
    start = _begin(wired)

    def defect(_unit: Any) -> Any:
        raise RuntimeError("a transient load failure")

    monkeypatch.setattr(X, "cell_items", defect)
    with pytest.raises(RuntimeError):
        _run(wired, start)
    end = _entries(wired)[-1]
    assert end["kind"] == "END" and end["outcome"] == "failed" and end["exception_class"] == "RuntimeError"
    assert [f["kind"] for f in end["failures"]] == ["runtime_defect"] and end["cell_not_measurable"]
    assert not end["consumes_resumption"]
    with pytest.raises(R.Refused, match="NOT_MEASURABLE"):
        _begin(wired)


def test_an_unclassified_failed_pass_is_level_1(wired: SimpleNamespace, monkeypatch) -> None:
    """P-8: the harness aborted but nothing classified a failure: UNCLASSIFIABLE, never a free repeat."""
    from mao.benchmarks.static_router import harness

    def abort(*_a: Any, **_k: Any) -> Any:
        raise harness.ArmAborted("3 consecutive failures")

    monkeypatch.setattr(harness, "run_arm", abort)
    _run(wired, _begin(wired))
    end = _entries(wired)[-1]
    assert end["outcome"] == "failed" and "unclassifiable" in [f["kind"] for f in end["failures"]]
    assert end["cell_not_measurable"]


def test_a_boundary_change_during_a_unit_is_recorded_and_stops_the_run(wired: SimpleNamespace,
                                                                       monkeypatch) -> None:
    """P-9: checked inside the lock, before END; recorded as BOUNDARY_DISCREPANCY."""
    calls = [0]

    def boundary(*_a: Any, **_k: Any) -> list[str]:
        calls[0] += 1
        return [] if calls[0] == 1 else ["accepted evidence changed: reports/w8/x.json"]   # clean at the start

    monkeypatch.setattr(X, "boundary_problems", boundary)
    _run(wired, _begin(wired))
    end = _entries(wired)[-1]
    assert "boundary_discrepancy" in [f["kind"] for f in end["failures"]] and end["stops_run"]
    assert end["boundary_problems"] == ["accepted evidence changed: reports/w8/x.json"]


def test_end_digests_the_result_file_and_the_heartbeat_stops_before_end(wired: SimpleNamespace) -> None:
    """P-2: END's files include the result file. X-1: ``before_end`` (the heartbeat stop) runs before END."""
    unit = R.Unit.parse("cell:VERIFY:LLM:held_out")
    start = _begin(wired, unit.name)
    seen: list[str] = []

    def harness_run(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {"items": [{"item_id": "i1", "value": "x"}], "run_id": "r1"}

    def before_end() -> None:
        seen.append(_entries(wired)[-1]["kind"])

    R.run_model_pass(unit, paths=wired.paths, anchors=wired.anchors, arm=None, items=[{"item_id": "i1"}],
                     dataset_identity="d", supplied=L.SuppliedAnchors(start, wired.prev_end),
                     first_attempt_of_run=False, harness_run=harness_run, before_end=before_end)
    end = _entries(wired)[-1]
    assert seen == ["START"] and end["kind"] == "END"                      # stopped before END was written
    assert end["files"]["result"] == L.file_state(wired.paths.result(unit, 1)).to_json()


def test_the_heartbeat_stop_joins_the_thread_and_nothing_beats_after_it(tmp_path: Path) -> None:
    path = tmp_path / "hb.jsonl"
    with R.heartbeat(path, interval=0.01) as stop:
        stop()
        lines = path.read_text(encoding="utf-8").splitlines()
        stop()                                                               # idempotent
    assert path.read_text(encoding="utf-8").splitlines() == lines and lines


def _git(repo: Path, *args: str, stdin: str | None = None) -> str:
    # bytes, not text mode: on Windows text mode would turn "\n" into "\r\n" inside mktree's entry names
    return subprocess.run(["git", "-C", str(repo), *args], input=stdin.encode() if stdin is not None else None,
                          capture_output=True, check=True).stdout.decode().strip()


def _commit(repo: Path, anchors_text: str, parent: str | None, rel: str) -> str:
    """A commit holding only the anchors file, built with plumbing (no hooks, no working-tree change)."""
    blob = _git(repo, "hash-object", "-w", "--stdin", stdin=anchors_text)
    tree = blob
    parts = rel.split("/")
    for i in range(len(parts) - 1, -1, -1):
        mode, kind = ("100644", "blob") if i == len(parts) - 1 else ("040000", "tree")
        tree = _git(repo, "mktree", stdin=f"{mode} {kind} {tree}\t{parts[i]}\n")
    args = ["-c", "user.name=t", "-c", "user.email=t@example.org", "commit-tree", tree, "-m", "anchor"]
    if parent:
        args += ["-p", parent]
    return _git(repo, *args)


def test_an_anchor_commit_must_be_an_ancestor_of_the_final_gate_branch(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    rel = "reports/groupd/w8_reproduction/ledger_anchors.jsonl"
    row1 = json.dumps({"entries": 1, "head_sha256": "a" * 64, "last_kind": "START"}) + "\n"
    row2 = row1 + json.dumps({"entries": 2, "head_sha256": "b" * 64, "last_kind": "END"}) + "\n"
    on_branch = _commit(repo, row1, None, rel)
    _git(repo, "update-ref", f"refs/heads/{X.BRANCH}", on_branch)
    off_branch = _commit(repo, row2, on_branch, rel)           # recorded, but never on p2/final-gate
    monkeypatch.setattr(X, "REPO", repo)
    monkeypatch.setattr(X, "ANCHORS", repo / rel)
    X.verify_anchor_commits(L.SuppliedAnchors(L.Anchor(on_branch, "a" * 64, 1, "START"), None))
    with pytest.raises(L.LedgerBroken, match="not an ancestor"):
        X.verify_anchor_commits(L.SuppliedAnchors(L.Anchor(off_branch, "b" * 64, 2, "END"), None))


# --------------------------------------------------------------------------- L-6 guard gaps, N-8 logging


@pytest.fixture()
def guard() -> None:
    G.install()


def test_legacy_dns_lookups_trip(guard: None) -> None:
    for lookup in (socket.gethostbyname, socket.gethostbyname_ex, socket.gethostbyaddr):
        with G.expect_trip(), pytest.raises(G.GuardTrip):
            lookup("example.com")
    with G.expect_trip(), pytest.raises(G.GuardTrip):                      # reverse DNS of a literal queries DNS
        socket.gethostbyaddr("192.0.2.1")
    with G.expect_trip(), pytest.raises(G.GuardTrip):                      # getfqdn goes through gethostbyaddr
        socket.getfqdn("192.0.2.1")
    assert socket.gethostbyname("127.0.0.1") == "127.0.0.1"


def test_a_datagram_to_a_non_loopback_address_trips(guard: None) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with G.expect_trip(), pytest.raises(G.GuardTrip):
            s.sendto(b"x", ("192.0.2.1", 53))                  # TEST-NET-1: never routed
    finally:
        s.close()


def test_a_grpc_channel_to_a_non_loopback_host_trips(guard: None) -> None:
    grpc = pytest.importorskip("grpc")
    for target in ("example.com:6334", "dns:///example.com:6334", "ipv4:192.0.2.1:6334"):
        with G.expect_trip(), pytest.raises(G.GuardTrip):
            grpc.insecure_channel(target)
    grpc.insecure_channel("localhost:6334").close()            # loopback: constructed lazily, never connected
    grpc.insecure_channel("unix:/tmp/w8-guard-test.sock").close()   # local IPC socket: not network egress


def test_logging_lockdown_drops_records_from_every_logger(capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.w8_repro.envrecord import LOCKED_LOGGERS, lock_down_logging

    root = logging.getLogger()
    saved_root, saved_last = list(root.handlers), logging.lastResort
    saved = {n: (logging.getLogger(n).propagate, list(logging.getLogger(n).handlers)) for n in LOCKED_LOGGERS}
    try:
        lock_down_logging()
        for name in ("qdrant_client", "sentence_transformers", "scripts.w7s1_common", "some.other.library"):
            logging.getLogger(name).warning("QUERY TEXT %s", "secret question")
        assert "QUERY TEXT" not in capsys.readouterr().err
        assert logging.lastResort is None and all(isinstance(h, logging.NullHandler) for h in root.handlers)
    finally:
        root.handlers[:] = saved_root
        logging.lastResort = saved_last
        for n, (propagate, handlers) in saved.items():
            logging.getLogger(n).propagate = propagate
            logging.getLogger(n).handlers[:] = handlers


# --------------------------------------------------------------------------- owner direction: Q-1, Q-2, Q-3, Q-5


def test_escaped_run_stop_conditions_keep_their_run_stopping_class() -> None:
    """Q-1: an egress-policy refusal and a (wrapped) ceiling refusal escaping a started unit stop the run; an
    infrastructure exception escaping it is a runtime defect, never resumable."""
    import groq as groq_sdk
    from mao.providers.llm.local_hf import LocalEgressRefused
    from mao.trust.egress.gateway import EgressRefused

    from scripts.w8_repro.failures import CeilingRefused, outcome

    def wrapped(inner: BaseException) -> RuntimeError:
        try:
            raise inner
        except BaseException as exc:  # noqa: BLE001
            try:
                raise RuntimeError("wrapper") from exc
            except RuntimeError as outer:
                return outer

    request = httpx.Request("POST", "https://provider.invalid/v1")
    cases = {
        "egress": (EgressRefused("flow refused"), "egress_refused"),
        "egress wrapped": (wrapped(LocalEgressRefused("hub reachable")), "egress_refused"),
        "ceiling wrapped": (wrapped(CeilingRefused("ceiling")), "ceiling"),
        "rate limit": (groq_sdk.RateLimitError("429", response=httpx.Response(429, request=request), body=None),
                       "runtime_defect"),
        "plain": (ValueError("x"), "runtime_defect"),
    }
    for name, (exc, want) in cases.items():
        kind = X._kind_of_exception(exc)
        assert kind.value == want, name
        assert outcome(kind).level == 1 and not outcome(kind).consumes_resumption, name
    assert outcome(X._kind_of_exception(cases["egress"][0])).stops_run
    assert outcome(X._kind_of_exception(cases["ceiling wrapped"][0])).stops_run


def test_an_escaped_egress_refusal_writes_a_run_stopping_end(wired: SimpleNamespace, monkeypatch) -> None:
    from mao.trust.egress.gateway import EgressRefused

    def refuse(_unit: Any) -> Any:
        raise EgressRefused("flow refused")

    monkeypatch.setattr(X, "cell_items", refuse)
    with pytest.raises(EgressRefused):
        _run(wired, _begin(wired))
    end = _entries(wired)[-1]
    assert [f["kind"] for f in end["failures"]] == ["egress_refused"] and end["stops_run"]


def test_scoring_never_consumes_a_result_that_differs_from_its_end_digest(wired: SimpleNamespace,
                                                                          monkeypatch) -> None:
    """Q-3: the digest is verified where scoring reads the result; a mismatch stops the run, nothing is scored."""
    cell = R.Unit.parse(HOSTED_UNIT)
    _begin(wired, "guard:open:LLM")
    _end_unit(wired, "guard:open:LLM", "completed")
    _begin(wired, "preflight:LLM")
    _end_unit(wired, "preflight:LLM", "completed", preflight={"comparable": True})
    _begin(wired)
    result = wired.paths.result(cell, 1)
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps({"items": [{"item_id": f"q{i}"} for i in range(26)]}), encoding="utf-8")
    wired.prev_end = R.end(L.Ledger(wired.paths.ledger), wired.anchors, cell, outcome_label="completed",
                           failures=[], files={"raw": wired.paths.raw(cell), "result": result},
                           totals={"local_cpu_wall_hours": 0.0}, extra={"attempt": 1})
    result.write_text(json.dumps({"items": [{"item_id": f"x{i}"} for i in range(26)]}), encoding="utf-8")
    scored: list[Any] = []
    import scripts.w8_repro.rewrite_scoring as RS

    monkeypatch.setattr(RS, "run_pass", lambda *a, **k: scored.append(1))
    _run(wired, _begin(wired, "scoring:LLM"), "scoring:LLM")
    end = _entries(wired)[-1]
    assert [f["kind"] for f in end["failures"]] == ["ledger_discrepancy"] and end["stops_run"]
    assert "differs from the digest" in end["refusal"] and scored == []


def test_release_never_deletes_another_process_lock(tmp_path: Path) -> None:
    """Q-2: if the lock file is not ours when we release, it is left in place."""
    lock = tmp_path / "locks" / "x.lock"
    with R.serial_lock(lock):
        lock.write_text(json.dumps({"pid": _dead_pid(), "created": 1.0, "time": 1.0}), encoding="utf-8")
    assert lock.exists()


def test_no_recovery_while_another_runner_process_exists(tmp_path: Path, monkeypatch) -> None:
    """Q-2: the single-executor restriction is enforced at recovery."""
    lock = tmp_path / "locks" / "x.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": _dead_pid(), "created": 1.0, "time": 1.0}), encoding="utf-8")
    monkeypatch.setattr(R, "other_runner_processes", lambda: [4242])
    with pytest.raises(R.Refused, match="another runner process is running"):
        with R.serial_lock(lock, recover_stale=True):
            pass


def test_a_guard_units_exception_end_charges_its_elapsed_time() -> None:
    """Q-5: conservative accounting for guard execution time."""
    assert X._uses_local_cpu(R.Unit.parse("guard:open:LLM"))
    assert not X._uses_local_cpu(R.Unit.parse("cell:ROUTE:LLM:held_out"))


def test_the_runner_scan_excludes_its_own_launcher_and_matches_the_module_argument() -> None:
    """R-1: the venv launcher parent and a shell wrapper carry the same command line; they are this process."""
    me, launcher, shell, other = 200, 100, 50, 300
    cmd = ["python.exe", "-m", "scripts.w8_repro.runner", "run", "--unit", "cell:ROUTE:LLM:held_out"]
    processes = [(me, cmd), (launcher, cmd), (shell, ["bash", "-c", " ".join(cmd)]), (other, cmd),
                 (400, ["python", "scripts/other.py", "scripts.w8_repro.runner"]),   # mention, not -m
                 (500, ["python", "-m", "scripts.w8_repro.runner_x"])]
    assert _REAL_SCAN(processes, own=[me, launcher, shell]) == [other]
    assert _REAL_SCAN(processes[:3], own=[me, launcher, shell]) == []
    assert R.runs_the_runner(cmd) and not R.runs_the_runner(["bash", "-c", " ".join(cmd)])


def test_the_real_scan_does_not_report_this_process_or_its_ancestors() -> None:
    """R-1 on the host: this interpreter and whatever launched it are never "another runner"."""
    import os

    import psutil

    lineage = [os.getpid(), *(p.pid for p in psutil.Process().parents())]
    fake = [(pid, ["python", "-m", "scripts.w8_repro.runner"]) for pid in lineage]
    assert _REAL_SCAN(fake) == []                      # own lineage computed by the real function
