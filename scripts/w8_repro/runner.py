"""W8 fresh-reproduction runner (protocol 1.2.8 Execution order; contract MAO-P2-W8R@1.0.1).

Every model-bearing step is two invocations, so the owner sees each anchor before the work it covers:

    python -m scripts.w8_repro.runner begin --unit cell:ROUTE:LLM:held_out      # START entry + START anchor
    python -m scripts.w8_repro.runner run --unit ... --start-anchor C:H:N [--prev-end-anchor C:H:N]

``run`` refuses unless (1) a tracked execution authorization naming the runner commit exists, (2) the supplied
anchors match the ledger, (3) the serial lock is free, (4) the environment, loaded modules and the read-only
boundary verify. ``reconcile`` handles an interrupted attempt (never repairing anything); ``evaluate`` compares a
completed cell with its canonical record without any model-bearing operation.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from scripts.w8_repro import ledger as L
from scripts.w8_repro.failures import FailureKind, outcome

REPO = Path(__file__).resolve().parents[2]
PIN = "92ee54d4ec6744fa06aa8fe495ebed8056da5967"
PROTOCOL = "reports/groupd/W8_REPRODUCTION_PROTOCOL.md"
TRACKED = REPO / "reports" / "groupd" / "w8_reproduction"
AUTHORIZATION = TRACKED / "EXECUTION_AUTHORIZATION.md"
ANCHORS = TRACKED / "ledger_anchors.jsonl"
RANKING_CACHE_SHA256 = "33882c78f8a2aa1e0080dc6fd709503c4938bc92eed98ed9ab0907fa8c022e8b"
MAX_RESUMPTIONS = 2
ANCHOR_EVERY_ITEMS = 50
ANCHOR_EVERY_SECONDS = 30 * 60
HEARTBEAT_SECONDS = 60.0
# eb603ba (p3/launch, 2026-12-13) took a Windows user path out of reports/w5/dense/dense_benchmark.json and re-pinned
# the five Lab records that pin that file's digest (owner ruling on the tuning, 2026-12-18, point 3). They are
# accepted at exactly these blobs; any other change, or a later change to them, is still a boundary problem.
ACCEPTED_REPINS = MappingProxyType({
    "reports/w9/lab/arenas.json": "7cb7c6e98e992e3565f6148b4010b1fd3cb23d3d",
    "reports/w9/lab/history.json": "4e5f01a7c68deefa68cc371b8e8748a4f8676944",
    "reports/w9/lab/import_manifest.json": "d64760e374b81836b15199281b4b02432d3c605c",
    "reports/w9/lab/imported/run_reports.json": "ee9be3c1e4d5ee50f3948e1bb7446290fdbd05af",
    "reports/w9/lab/imported/w5/comparisons/reports__w5__dense__dense_benchmark.json.json":
        "443c69383d3fe2813acbcb68b42c33f753c1854d",
})


class Refused(RuntimeError):
    """A precondition does not hold; nothing model-bearing was started."""


# --------------------------------------------------------------------------- units and paths


@dataclass(frozen=True)
class Unit:
    kind: str                 # cell | preflight | scoring | guard
    role: str = ""
    arm: str = ""
    split: str = ""
    which: str = ""           # guard: open | close

    @property
    def name(self) -> str:
        if self.kind == "cell":
            return f"cell:{self.role}:{self.arm}:{self.split}"
        if self.kind in ("preflight", "scoring"):
            return f"{self.kind}:{self.arm}"
        return f"guard:{self.which}:{self.arm}"

    @property
    def charged_cell(self) -> str:
        """The pending cell a failure of this unit is charged to (never another arm)."""
        if self.kind == "cell":
            return self.name
        return f"cell:REWRITE:{self.arm}:held_out"

    @staticmethod
    def parse(text: str) -> Unit:
        parts = text.split(":")
        if parts[0] == "cell" and len(parts) == 4:
            return Unit("cell", parts[1], parts[2], parts[3])
        if parts[0] in ("preflight", "scoring") and len(parts) == 2:
            return Unit(parts[0], "REWRITE", parts[1], "held_out")
        if parts[0] == "guard" and len(parts) == 3 and parts[1] in ("open", "close"):
            return Unit("guard", "REWRITE", parts[2], "held_out", parts[1])
        raise ValueError(f"unknown unit {text!r}")


@dataclass(frozen=True)
class Paths:
    root: Path                # <cache>/w8/reproduction

    @property
    def ledger(self) -> Path:
        return self.root / "ATTEMPTS.jsonl"

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def rankings(self) -> Path:
        return self.root / "downstream_rankings.jsonl"

    @property
    def lock(self) -> Path:
        """Outside the append-only namespace (N-3): a stale lock can be recovered without touching evidence."""
        return self.root.parent / "locks" / "w8_reproduction_MODEL_BEARING.lock"

    def capture(self, unit: Unit) -> Path:
        return self.root / "capture" / f"{unit.name.replace(':', '__')}.jsonl"

    def heartbeat(self, unit: Unit, attempt: int) -> Path:
        return self.root / "heartbeats" / f"{unit.name.replace(':', '__')}-{attempt}.jsonl"

    def raw(self, unit: Unit) -> Path:
        return self.raw_dir / unit.role.lower() / unit.arm.lower() / f"{unit.split}.jsonl"

    def result(self, unit: Unit, attempt: int) -> Path:
        return self.root / "results" / f"{unit.name.replace(':', '__')}-{attempt}.json"

    def unit_files(self, unit: Unit, run_file: Path | None = None) -> dict[str, Path]:
        files: dict[str, Path] = {"capture": self.capture(unit)}
        if unit.kind == "cell":
            files["raw"] = self.raw(unit)
        if unit.kind in ("preflight", "scoring"):
            files["rankings"] = self.rankings
        if run_file is not None:
            files["run"] = run_file
        return files


SHARED_FILES = ("rankings",)


def default_paths() -> Paths:
    from mao.artifacts.resolve import artifact_cache_root

    return Paths(artifact_cache_root() / "w8" / "reproduction")


# --------------------------------------------------------------------------- authorization, lock, boundary


def runner_commit() -> str:
    """The commit that last changed the reproduction modules (their pin)."""
    return _git("log", "-1", "--format=%H", "--", "scripts/w8_repro")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def require_execution_authorization(path: Path = AUTHORIZATION, commit: str | None = None) -> None:
    """Model-bearing work needs a tracked owner execution authorization naming the reviewed runner commit."""
    commit = commit or runner_commit()
    if not path.is_file():
        raise Refused("no execution authorization: model-bearing work is not authorized")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path.relative_to(REPO))], cwd=REPO,
                             capture_output=True, text=True)
    if tracked.returncode != 0:
        raise Refused("the execution authorization is not committed")
    if commit not in path.read_text(encoding="utf-8"):
        raise Refused("the execution authorization does not name the runner commit")


def _process_identity(pid: int) -> float | None:
    """The creation time of a live process ``pid`` (None when no such process runs)."""
    import psutil  # type: ignore[import-untyped]

    try:
        return float(psutil.Process(pid).create_time())
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return None


def _lock_holder(path: Path) -> dict[str, Any] | None:
    try:
        holder = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return holder if isinstance(holder, dict) and isinstance(holder.get("pid"), int) else None


def _create_lock(path: Path) -> None:
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "created": _process_identity(os.getpid()),
                                 "time": time.time()}).encode())
    finally:
        os.close(fd)


@contextlib.contextmanager
def serial_lock(path: Path, *, recover_stale: bool = False) -> Iterator[dict[str, Any] | None]:
    """At most one model-bearing process at a time. The lock lives OUTSIDE the evidence namespace (N-3). A left-over
    lock is recovered only on explicit request, and only when its holder is provably gone: no process with the
    recorded pid AND creation time runs (an unreadable lock, or a live or reused pid, is never broken). A recovery
    is appended to a durable record beside the lock and yielded, so the caller records it in its ledger entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    recovered: dict[str, Any] | None = None
    try:
        _create_lock(path)
    except FileExistsError as exc:
        holder = _lock_holder(path)
        if not recover_stale:
            raise Refused("another model-bearing process holds the serial lock (a stale lock is recovered only "
                          "with --recover-stale-lock)") from exc
        if holder is None:
            raise Refused("the serial lock is unreadable: it is not recovered automatically (owner review)") from exc
        others = other_runner_processes()
        if others:  # Q-2 (single-executor restriction): no recovery while any other runner process exists
            raise Refused(f"another runner process is running (pid {', '.join(map(str, others))}): a stale lock "
                          "is recovered only by the single executor with no other runner process") from exc
        alive = _process_identity(int(holder["pid"]))
        created = holder.get("created")
        if alive is not None and (created is None or abs(alive - float(created)) <= LOCK_CREATED_TOLERANCE_S):
            raise Refused("the serial lock's holder is still running (or cannot be told apart from it)") from exc
        recovered = _retire_stale_lock(path, holder)
    try:
        yield recovered
    finally:
        held = _lock_holder(path)
        if held is not None and held.get("pid") == os.getpid():  # Q-2: never delete another process's lock
            path.unlink(missing_ok=True)


RUNNER_MODULE = "scripts.w8_repro.runner"


def runs_the_runner(cmdline: Sequence[str]) -> bool:
    """True iff a command line runs the runner module (``... -m scripts.w8_repro.runner ...``)."""
    args = list(cmdline)
    return any(a == "-m" and i + 1 < len(args) and args[i + 1] == RUNNER_MODULE for i, a in enumerate(args))


def other_runner_processes(processes: Sequence[tuple[int, Sequence[str]]] | None = None,
                           own: Sequence[int] | None = None) -> list[int]:
    """Pids of OTHER live processes running the runner module. This process and its ancestors are excluded
    (R-1: on Windows the venv ``python.exe`` is a launcher whose child has the same command line, and a shell
    wrapper may carry it too). ``processes``/``own`` are injectable for deterministic tests."""
    import psutil  # type: ignore[import-untyped]

    if own is None:
        me = psutil.Process()
        own = [me.pid, *(p.pid for p in me.parents())]
    if processes is None:
        processes = []
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                processes.append((int(proc.info["pid"]), list(proc.info.get("cmdline") or [])))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    excluded = set(own)
    return [pid for pid, cmdline in processes if pid not in excluded and runs_the_runner(cmdline)]


#: A live process whose creation time is within this of the recorded one is treated as the holder (P-6).
LOCK_CREATED_TOLERANCE_S = 2.0


def _retire_stale_lock(path: Path, holder: Mapping[str, Any]) -> dict[str, Any]:
    """Atomically move the stale lock aside and verify that what was moved IS the holder judged stale (P-6): when two
    recoveries race, the second one moves the first one's fresh lock, sees a different holder, puts it back with a
    create-if-absent link, and refuses. Then the lock is created with O_EXCL."""
    from scripts.w8_repro.capture import DurableLog

    tombstone = path.with_name(f"{path.name}.stale-{os.getpid()}-{time.time_ns()}")
    try:
        os.replace(path, tombstone)
    except FileNotFoundError as gone:
        raise Refused("the stale lock disappeared during recovery (another recovery?)") from gone
    moved = _lock_holder(tombstone)
    if moved != dict(holder):
        try:
            os.link(tombstone, path)  # restore only if nobody created a lock meanwhile
        except FileExistsError:
            pass
        raise Refused("the serial lock changed during recovery: another process holds it (owner review)")
    try:
        _create_lock(path)
    except FileExistsError as again:
        raise Refused("another process took the serial lock during recovery") from again
    recovered = {"stale_holder": dict(holder), "recovered_at": time.time(), "recovered_by_pid": os.getpid(),
                 "holder_running": False, "tombstone": tombstone.name}
    DurableLog(path.with_name(path.name + ".recoveries.jsonl")).append(recovered)
    return recovered


def accepted_rewrite(path: str, blob: str) -> bool:
    """A change to accepted evidence that the record allows: one of the declared re-pins, at its declared blob."""
    return ACCEPTED_REPINS.get(path) == blob


def boundary_problems(cache_root: Path | None = None) -> list[str]:
    """Read-only boundary: accepted evidence at 92ee54d unchanged; historical raw outputs and the ranking cache
    unchanged (sha256 vs the recorded fingerprints)."""
    import hashlib

    problems: list[str] = []
    changed = _git("diff", "--name-only", PIN, "--", "reports/w8", "reports/w9", "reports/groupd").splitlines()
    existing = set(_git("ls-tree", "-r", "--name-only", PIN, "--", "reports/w8", "reports/w9",
                        "reports/groupd").splitlines())
    rewritten = [p for p in changed if p in existing and p != PROTOCOL
                 and not ((REPO / p).is_file() and accepted_rewrite(p, _git("hash-object", "--", p)))]
    problems.extend(f"accepted evidence changed: {p}" for p in rewritten)
    if _git("status", "--porcelain", "--untracked-files=no", "--", "reports/w8", "reports/w9", "reports/groupd"):
        problems.append("uncommitted changes under reports/")
    if cache_root is not None:
        recompute = json.loads((REPO / "reports" / "groupd" / "w8_recompute.json").read_text(encoding="utf-8"))
        for cell in recompute["coverage_matrix"]:
            raw = cell["raw_output"]
            path = cache_root / raw["path"].replace("<cache>/", "")
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != raw["sha256"]:
                problems.append(f"historical raw output changed or missing: {raw['path']}")
        ranking = cache_root / "w8" / "downstream_rankings.jsonl"
        if not ranking.is_file() or hashlib.sha256(ranking.read_bytes()).hexdigest() != RANKING_CACHE_SHA256:
            problems.append("historical ranking cache changed or missing")
    return problems


# --------------------------------------------------------------------------- begin / run / end


def attempt_number(ledger: L.Ledger, unit: Unit) -> int:
    return 1 + sum(1 for e in ledger.entries() if e["kind"] == "START" and e.get("unit") == unit.name)


def open_attempt(ledger: L.Ledger, unit: Unit) -> dict[str, Any] | None:
    """The unit's START without a matching END (an interrupted attempt), if any."""
    current: dict[str, Any] | None = None
    for e in ledger.entries():
        if e.get("unit") != unit.name:
            continue
        if e["kind"] == "START":
            current = e
        elif e["kind"] == "END":
            current = None
    return current


def resumptions_used(ledger: L.Ledger, unit: Unit) -> int:
    """Infrastructure resumptions charged to ``unit.charged_cell`` (shared by a REWRITE cell's units)."""
    return sum(1 for e in ledger.entries() if e["kind"] == "END" and e.get("charged_cell") == unit.charged_cell
               and e.get("consumes_resumption"))


def last_end_files(ledger: L.Ledger, unit: Unit) -> dict[str, Any]:
    """The baseline a START must match: the unit's own last END for its own files; for a file several units
    append to (the reproduction ranking file), the latest END of ANY unit that recorded it, compared by prefix."""
    entries = ledger.entries()
    own = [e for e in entries if e["kind"] == "END" and e.get("unit") == unit.name]
    files = dict(own[-1].get("files", {})) if own else {}
    for name in SHARED_FILES:
        recorded = [e for e in entries if e["kind"] == "END" and name in e.get("files", {})]
        if recorded:
            files[name] = recorded[-1]["files"][name]
        else:
            files.pop(name, None)
    return files


def run_stop(ledger: L.Ledger) -> str | None:
    """The reason the whole run stopped, if any END recorded a run-stopping failure."""
    for e in ledger.entries():
        if e["kind"] == "END" and e.get("stops_run"):
            kinds = [f["kind"] for f in e.get("failures", []) if f.get("stops_run")]
            return f"{e.get('unit')}: {', '.join(kinds) or 'run stop'}"
    return None


def cell_not_measurable(ledger: L.Ledger, unit: Unit) -> bool:
    return any(e["kind"] == "END" and e.get("charged_cell") == unit.charged_cell and e.get("cell_not_measurable")
               for e in ledger.entries())


REFUSED = "refused_before_work"
#: Consecutive pre-work refusals of one unit after which ``begin`` refuses and the owner is asked (N-1).
MAX_CONSECUTIVE_REFUSALS = 3


def unit_ends(ledger: L.Ledger, name: str) -> list[dict[str, Any]]:
    return [e for e in ledger.entries() if e["kind"] == "END" and e.get("unit") == name]


def last_work_end(ledger: L.Ledger, name: str) -> dict[str, Any] | None:
    """The unit's last END of an attempt that did work (pre-work refusals are not passes)."""
    work = [e for e in unit_ends(ledger, name) if e.get("outcome") != REFUSED]
    return work[-1] if work else None


def is_clean_completion(end_entry: Mapping[str, Any] | None) -> bool:
    return end_entry is not None and end_entry.get("outcome") == "completed" and not end_entry.get("failures")


def open_units(ledger: L.Ledger) -> list[str]:
    """Every unit with a START and no END after it."""
    open_: dict[str, bool] = {}
    for e in ledger.entries():
        if e["kind"] in ("START", "END") and e.get("unit"):
            open_[e["unit"]] = e["kind"] == "START"
    return [u for u, is_open in open_.items() if is_open]


def graph_identity_failed(ledger: L.Ledger) -> str | None:
    """The unit whose graph-identity check failed, if any (it blocks every later preflight and scoring, P-3)."""
    for e in ledger.entries():
        if e["kind"] == "END" and any(f.get("kind") == FailureKind.GRAPH_IDENTITY.value for f in e.get("failures", [])):
            return str(e.get("unit"))
    return None


def begin(unit: Unit, paths: Paths, anchors: L.Anchors, cause_of_previous: str | None = None,
          lock_recovered: Mapping[str, Any] | None = None) -> L.Anchor:
    """Write the START entry (with the file baseline) and anchor it. Nothing model-bearing happens here."""
    ledger = L.Ledger(paths.ledger)
    if open_attempt(ledger, unit) is not None:
        raise Refused("the previous attempt of this unit is interrupted: reconcile it first")
    others = [u for u in open_units(ledger) if u != unit.name]
    if others:  # P-5: an attempt's END is anchored before any other attempt of any unit starts
        raise Refused(f"another unit's attempt is open ({', '.join(others)}): finish or reconcile it first")
    graph = graph_identity_failed(ledger)
    if graph is not None and unit.kind in ("preflight", "scoring"):
        raise Refused(f"the graph identity failed in {graph}: no preflight or scoring is started after it")
    stopped = run_stop(ledger)
    if stopped is not None:
        raise Refused(f"the run has stopped ({stopped}); only the owner can decide what follows")
    if cell_not_measurable(ledger, unit):
        raise Refused(f"{unit.charged_cell} is already NOT_MEASURABLE; it is not re-run")
    n = attempt_number(ledger, unit)
    ends = unit_ends(ledger, unit.name)
    work = [e for e in ends if e.get("outcome") != REFUSED]
    if is_clean_completion(last_work_end(ledger, unit.name)):
        raise Refused("this unit has completed: one pass per cell (a completed unit is never repeated)")
    if len(work) > MAX_RESUMPTIONS:  # the first execution plus at most MAX_RESUMPTIONS resumptions
        raise Refused("the unit's passes are exhausted (first execution plus resumptions)")
    trailing = 0
    for e in reversed(ends):
        if e.get("outcome") != REFUSED:
            break
        trailing += 1
    if trailing >= MAX_CONSECUTIVE_REFUSALS:
        raise Refused(f"{trailing} consecutive refusals before work: escalate to the owner before another attempt")
    if resumptions_used(ledger, unit) > MAX_RESUMPTIONS:  # attempts refused before any work consume none
        raise Refused("the cell's resumption budget is exhausted (F10)")
    files = {k: v for k, v in paths.unit_files(unit).items() if k != "run"}
    baseline = last_end_files(ledger, unit)
    if n == 1 and unit.kind == "cell" and paths.raw(unit).exists():
        raise Refused("a first attempt must start from an empty reproduction raw file")
    L.verify_start_baseline(baseline, files, SHARED_FILES)
    ledger.append("START", {"unit": unit.name, "attempt": n, "time": time.time(),
                            "cause_of_previous": cause_of_previous,
                            **({"lock_recovered": dict(lock_recovered)} if lock_recovered else {}),
                            "files": {k: (L.prefix_state(p, int(baseline[k]["lines"])) if k in SHARED_FILES and k
                                          in baseline else L.file_state(p)).to_json() for k, p in files.items()}})
    return anchors.anchor(ledger)


def parse_anchor(text: str) -> L.Anchor:
    commit, head, entries = text.split(":")
    return L.Anchor(commit, head, int(entries), "")


@dataclass
class ItemCheckpointer:
    """The harness ``on_item`` callback: one CHECKPOINT per item, periodic anchors, accounting checks."""

    ledger: L.Ledger
    anchors: L.Anchors
    unit: Unit
    files: Callable[[], dict[str, Path]]
    item_ids: Sequence[str]
    on_item_extra: Callable[[str], dict[str, Any]] = lambda _item: {}
    clock: Callable[[], float] = time.time
    last_anchor_time: float = field(default_factory=time.time)
    since_anchor: int = 0
    supplied: dict[str, Any] = field(default_factory=dict)
    first: bool = True

    def __call__(self, n: int, total: int) -> None:
        item = self.item_ids[n - 1]
        payload: dict[str, Any] = {"unit": self.unit.name, "index": n, "item_id": item,
                                   "files": {k: L.file_state(p).to_json() for k, p in self.files().items()},
                                   **self.on_item_extra(item)}
        if self.first:
            payload["supplied_anchors"] = self.supplied  # W-5: recorded in the attempt's first CHECKPOINT
            self.first = False
        self.ledger.append("CHECKPOINT", payload)
        self.since_anchor += 1
        now = self.clock()
        if self.since_anchor >= ANCHOR_EVERY_ITEMS or now - self.last_anchor_time >= ANCHOR_EVERY_SECONDS:
            self.anchors.anchor(self.ledger)
            self.since_anchor, self.last_anchor_time = 0, now


@contextlib.contextmanager
def heartbeat(path: Path, interval: float = HEARTBEAT_SECONDS) -> Iterator[Callable[[], None]]:
    """Content-free timestamps from a separate thread. Yields an idempotent ``stop`` that stops and joins the thread;
    the caller calls it immediately before writing END (X-1: "stopped and joined before the unit's END is written"),
    and it is called again on exit."""
    from scripts.w8_repro.capture import DurableLog

    log = DurableLog(path)
    stop = threading.Event()

    def beat() -> None:
        while not stop.is_set():
            log.append({"t": time.time()})
            stop.wait(interval)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()

    def stop_and_join() -> None:
        stop.set()
        if thread.is_alive():
            thread.join()

    try:
        yield stop_and_join
    finally:
        stop_and_join()


def end(ledger: L.Ledger, anchors: L.Anchors, unit: Unit, *, outcome_label: str, failures: Sequence[FailureKind],
        files: Mapping[str, Path], totals: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> L.Anchor:
    """The END entry: one governing outcome per failure (Failure precedence); anchored before anything else."""
    outcomes = [outcome(k) for k in failures]
    level1 = [o for o in outcomes if o.level == 1]
    consumes = bool(outcomes) and not level1 and any(o.consumes_resumption for o in outcomes)
    ledger.append("END", {"unit": unit.name, "time": time.time(), "outcome": outcome_label,
                          "failures": [{"kind": o.kind.value, "level": o.level, "f_class": o.f_class,
                                        "stops_run": o.stops_run} for o in outcomes],
                          "charged_cell": unit.charged_cell, "consumes_resumption": consumes,
                          "cell_not_measurable": bool(level1), "stops_run": any(o.stops_run for o in level1),
                          "files": {k: L.file_state(p).to_json() for k, p in files.items()},
                          "totals": dict(totals), **dict(extra or {})})
    return anchors.anchor(ledger)


def reconcile_unit(unit: Unit, paths: Paths, anchors: L.Anchors, detected_time: float,
                   run_file: Path | None = None, lock_recovered: Mapping[str, Any] | None = None) -> L.Anchor:
    """Reconcile an interrupted attempt; on success RECONCILE + END(interrupted) are written and anchored."""
    from scripts.w8_repro.accounting import cpu_hours_for_interrupted

    ledger = L.Ledger(paths.ledger)
    start = open_attempt(ledger, unit)
    if start is None:
        raise Refused("no interrupted attempt for this unit")
    recorded = anchors.recorded()
    anchored = int(recorded[-1]["entries"]) if recorded else 0
    files = paths.unit_files(unit, run_file)
    result = L.reconcile(ledger, unit.name, files, anchored, SHARED_FILES)
    if not result.ok:
        raise L.LedgerBroken("reconciliation failed: " + "; ".join(result.problems))
    hb_path = paths.heartbeat(unit, int(start["attempt"]))
    beats = [json.loads(x)["t"] for x in hb_path.read_text(encoding="utf-8").splitlines()] if hb_path.exists() \
        else []
    hours = cpu_hours_for_interrupted(float(start["time"]), detected_time, beats)
    ledger.append("RECONCILE", {"unit": unit.name, "in_progress": result.in_progress,
                                "unmatched_capture_attempts": len(result.unmatched_attempts),
                                "heartbeat_file": L.file_state(hb_path).to_json(),
                                "heartbeat_time_used": max([b for b in beats if b >= float(start["time"])],
                                                           default=None),
                                "local_cpu_hours_charged": hours,
                                **({"lock_recovered": dict(lock_recovered)} if lock_recovered else {})})
    return end(ledger, anchors, unit, outcome_label="interrupted", failures=[FailureKind.PROCESS_CRASH],
               files=files, totals={"local_cpu_wall_hours": hours},
               extra={"unmatched_capture_attempts": result.unmatched_attempts, "attempt": int(start["attempt"]),
                      "run_files": [run_file.name] if run_file is not None else []})


# --------------------------------------------------------------------------- the model pass of a cell


def cell_items(unit: Unit) -> list[dict[str, Any]]:
    """The cell's items: exactly the recorded item ids, in recorded order, as gold items."""
    from mao.benchmarks.static_router import gold as G

    from scripts.w8_repro.compare import canonical_record

    ids = [r["item_id"] for r in canonical_record(unit.role, unit.arm, unit.split)]
    items, _ = G.load(unit.role)
    by_id = {i["item_id"]: i for i in items}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise Refused(f"recorded items missing from the frozen gold: {missing[:3]}")
    return [by_id[i] for i in ids]


def context_model_arm(base: Any, context: Any) -> Any:
    """A ModelArm whose predict first names the item for the capture; behaviour otherwise identical."""
    from mao.benchmarks.static_router.arms import ModelArm

    class ContextModelArm(ModelArm):
        def predict(self, item: Mapping[str, Any]) -> Any:
            context.item_id = str(item["item_id"])
            return super().predict(item)

    return ContextModelArm(base.role, base.arm_id, base.model_identity, base.caller)


def run_model_pass(unit: Unit, *, paths: Paths, anchors: L.Anchors, arm: Any, items: Sequence[Mapping[str, Any]],
                   dataset_identity: str, supplied: L.SuppliedAnchors, first_attempt_of_run: bool,
                   harness_run: Callable[..., dict[str, Any]], torch_threads: int | None = None,
                   on_item_extra: Callable[[str], dict[str, Any]] = lambda _i: {},
                   classify: Callable[[BaseException], FailureKind | None] | None = None,
                   call_failures: Callable[[], list[FailureKind]] = list,
                   totals: Callable[[], dict[str, Any]] = dict,
                   end_extra: Callable[[], dict[str, Any]] = dict,
                   post_failures: Callable[[], list[FailureKind]] = list,
                   before_end: Callable[[], None] = lambda: None) -> dict[str, Any]:
    """One attempt of a cell's model pass through the pinned ``harness.run_arm`` (reproduction namespace only).
    ``before_end`` runs immediately before END is written (it stops the heartbeat)."""
    ledger = L.Ledger(paths.ledger)
    L.require_reported_anchors(supplied, ledger, unit.name, first_attempt_of_run)
    start = open_attempt(ledger, unit)
    if start is None:
        raise Refused("no open START for this unit (run `begin` first)")
    attempt = int(start["attempt"])
    try:  # verified again immediately before the harness is invoked; a difference is a ledger discrepancy (N-2)
        L.verify_start_baseline(dict(start["files"]),
                                {k: v for k, v in paths.unit_files(unit).items() if k != "run"}, SHARED_FILES)
    except L.LedgerBroken as exc:
        before_end()
        end(ledger, anchors, unit, outcome_label=REFUSED, failures=[FailureKind.LEDGER_DISCREPANCY],
            files=paths.unit_files(unit), totals=totals(),  # P-12: the hours already spent (e.g. a model load)
            extra={"refusal": f"START baseline: {exc}", "attempt": attempt})
        return {"refused": str(exc)}
    ids = [str(i["item_id"]) for i in items]
    run_files: list[Path] = []

    def files() -> dict[str, Path]:
        latest = sorted((paths.runs_dir / unit.role.lower() / unit.arm.lower() / unit.split).glob("*.jsonl"),
                        key=lambda p: p.stat().st_mtime)
        if latest and (not run_files or run_files[-1] != latest[-1]):
            run_files.append(latest[-1])
        return paths.unit_files(unit, run_files[-1] if run_files else None)

    checkpoint = ItemCheckpointer(ledger, anchors, unit, files, ids, on_item_extra,
                                  supplied={"start": supplied.start.commit, "start_head": supplied.start.head_sha256,
                                            "previous_end": supplied.previous_end.commit
                                            if supplied.previous_end else None})
    failures: list[FailureKind] = []
    label = "completed"
    result: dict[str, Any] = {}
    try:
        result = harness_run(unit.role, arm, list(items), unit.split, dataset_identity=dataset_identity,
                             runs_dir=paths.runs_dir, raw_dir=paths.raw_dir, torch_threads=torch_threads,
                             on_item=checkpoint)
    except Exception as exc:  # ArmAborted, CeilingRefused raised from on_item, ...
        label = "failed"
        kind = classify(exc) if classify is not None else FailureKind.RUNTIME_DEFECT
        if kind is not None:  # None: a consequence (e.g. ArmAborted) of failures classified below
            failures.append(kind)
    # ModelArm.predict catches every provider exception, so failed calls are classified from the
    # failure-capturing caller's records, not from what the harness raised.
    failures.extend(call_failures())
    if label == "failed" and not failures:  # P-8: a pass failure nothing classified is level 1 (precedence 3)
        failures.append(FailureKind.UNCLASSIFIABLE)
    try:
        failures.extend(post_failures())  # e.g. loaded-module identity after the pass, a closed capture
    except Exception:  # noqa: BLE001 - END is always written; a check that cannot run fails closed
        failures.append(FailureKind.RUNTIME_DEFECT)
    if failures and label == "completed":
        label = "completed_with_failures"
    result_file = paths.result(unit, attempt)
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps({"items": result.get("items", []), "run_id": result.get("run_id")},
                                      sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    before_end()
    # P-2: the result file (the verdict's input) is digested by END, so the hash chain and the anchors cover it
    end(ledger, anchors, unit, outcome_label=label, failures=failures, files={**files(), "result": result_file},
        totals=totals(), extra={"run_files": [p.name for p in run_files], "attempt": attempt, **end_extra()})
    return result


__all__ = ["MAX_CONSECUTIVE_REFUSALS", "MAX_RESUMPTIONS", "REFUSED", "Paths", "Refused", "Unit", "begin",
           "boundary_problems", "cell_items", "context_model_arm", "default_paths", "end", "heartbeat",
           "graph_identity_failed", "other_runner_processes","is_clean_completion", "last_work_end", "open_attempt", "open_units",
           "reconcile_unit",
           "require_execution_authorization", "resumptions_used", "run_model_pass", "serial_lock", "unit_ends"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    assess_cmd = sub.add_parser("assess", help="the coverage report and verdicts (no model-bearing operation)")
    assess_cmd.add_argument("--out", help="write the report here instead of stdout")
    for name in ("begin", "run", "reconcile"):
        p = sub.add_parser(name)
        p.add_argument("--unit", required=True)
        p.add_argument("--start-anchor", help="COMMIT:HEAD_SHA256:ENTRIES of the attempt's START anchor")
        p.add_argument("--prev-end-anchor", help="COMMIT:HEAD_SHA256:ENTRIES of the preceding END anchor")
        p.add_argument("--first-attempt-of-run", action="store_true")
        p.add_argument("--cause-of-previous")
        p.add_argument("--recover-stale-lock", action="store_true",
                       help="recover a serial lock whose holder process is provably gone (recorded in the ledger)")
    args = parser.parse_args(argv)
    if args.cmd == "status":
        paths = default_paths()
        print(json.dumps({"authorized": AUTHORIZATION.is_file(), "ledger": str(paths.ledger.name),
                          "entries": len(L.Ledger(paths.ledger).entries())}, indent=1))
        return 0
    if args.cmd == "assess":  # reads evidence only; never model-bearing, so not behind the execution gate
        from scripts.w8_repro.assess import assess

        text = json.dumps(assess(default_paths(), ANCHORS), indent=1, sort_keys=True) + "\n"
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8", newline="\n")
        else:
            print(text, end="")
        return 0
    # begin / run / reconcile all lead to model-bearing work: the authorization gate comes first.
    require_execution_authorization()
    from scripts.w8_repro import execute

    paths = default_paths()
    unit = Unit.parse(args.unit)
    anchors = L.Anchors(ANCHORS, execute.git_committer)
    if args.cmd == "begin":
        execute.preconditions(paths, local=False)
        with serial_lock(paths.lock, recover_stale=args.recover_stale_lock) as recovered:
            anchor = begin(unit, paths, anchors, cause_of_previous=args.cause_of_previous,
                           lock_recovered=recovered)
        print(json.dumps({"start_anchor": f"{anchor.commit}:{anchor.head_sha256}:{anchor.entries}",
                          "report_to_owner_before": "run"}, indent=1))
        return 0
    if args.cmd == "reconcile":
        execute.preconditions(paths, local=False)
        open_start = open_attempt(L.Ledger(paths.ledger), unit) or {}
        since = float(open_start.get("time", 0.0))
        runs = sorted((p for p in (paths.runs_dir / unit.role.lower() / unit.arm.lower() / unit.split).glob("*.jsonl")
                       if p.stat().st_mtime >= since), key=lambda p: p.stat().st_mtime) if unit.kind == "cell" else []
        if len(runs) > 1:
            raise Refused("more than one run file was created by the interrupted attempt")
        with serial_lock(paths.lock, recover_stale=args.recover_stale_lock) as recovered:
            anchor = reconcile_unit(unit, paths, anchors, detected_time=time.time(),
                                    run_file=runs[0] if runs else None, lock_recovered=recovered)
        print(json.dumps({"end_anchor": f"{anchor.commit}:{anchor.head_sha256}:{anchor.entries}"}, indent=1))
        return 0
    if not args.start_anchor:
        raise Refused("run needs --start-anchor (reported to the owner first)")
    supplied = L.SuppliedAnchors(parse_anchor(args.start_anchor),
                                 parse_anchor(args.prev_end_anchor) if args.prev_end_anchor else None)
    execute.dispatch(unit, supplied, first_attempt_of_run=args.first_attempt_of_run, paths=paths,
                     recover_stale_lock=args.recover_stale_lock)
    recorded = anchors.recorded()
    print(json.dumps({"end_anchor_head": recorded[-1] if recorded else None,
                      "end_anchor_commit": _git("rev-parse", "HEAD"),
                      "report_to_owner_before": "the next model-bearing operation"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
