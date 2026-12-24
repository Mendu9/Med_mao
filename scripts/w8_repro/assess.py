"""The evaluation and verdict stage (Gate-1 L-11; protocol 1.2.8 Criteria, Freshness, Failure precedence, Coverage
report). No model-bearing operation: it reads the ledger, the anchors, the reproduction files and the committed
canonical records, and computes each pending cell's verdict and the 35-cell coverage report.

Order per cell: ledger integrity (chain, anchors) -> the cell's attempts (refusals, level-1 failures, run stop,
interruption, incompleteness, exhausted resumptions) -> freshness -> provider findings -> measures and TOST. Any
condition before the measures that does not hold makes the cell NOT_MEASURABLE and NO measure is computed for it:
nothing is inferred, no missing value is filled, and the historical record is only ever read. The result file
that decides a verdict must match the digest its END recorded. Accounting is rebuilt
from the durable capture files and each END's own-unit hours; ``totals.aggregate_after_unit`` snapshots are never
summed.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.w8_repro import ledger as L
from scripts.w8_repro.evaluate import capture_rows, coverage, provider_findings, response_ids, verdict
from scripts.w8_repro.freshness import check_cell
from scripts.w8_repro.runner import (
    MAX_RESUMPTIONS,
    REFUSED,
    REPO,
    Paths,
    Unit,
    is_clean_completion,
    last_work_end,
    resumptions_used,
    run_stop,
)

SCHEMA = "mao.groupd.w8_repro_coverage/1.0.0"
RECOMPUTE = REPO / "reports" / "groupd" / "w8_recompute.json"
REWRITE_DOWNSTREAM = REPO / "reports" / "w8" / "downstream" / "rewrite.json"
HOSTED_MODELS = {"SLM_HOSTED_QWEN": "qwen/qwen3.8-27b", "SLM_HOSTED_OSS20B": "openai/gpt-oss-20b",
                 "LLM": "openai/gpt-oss-120b"}
NOT_MEASURABLE = "NOT_MEASURABLE"


@dataclass(frozen=True)
class Cell:
    role: str
    arm: str
    split: str
    n: int

    @property
    def unit(self) -> Unit:
        return Unit("cell", self.role, self.arm, self.split)

    @property
    def name(self) -> str:
        return self.unit.name

    @property
    def hosted(self) -> bool:
        return self.arm in HOSTED_MODELS

    @property
    def hosted_rewrite(self) -> bool:
        return self.hosted and self.role == "REWRITE"


def matrix(path: Path = RECOMPUTE) -> tuple[list[Cell], list[Cell]]:
    """(pending, verified) cells of the committed coverage matrix, in its order."""
    rows = json.loads(path.read_text(encoding="utf-8"))["coverage_matrix"]
    pending = [Cell(r["role"], r["arm"], r["split"], int(r["n"])) for r in rows if r["status"] != "VERIFIED"]
    verified = [Cell(r["role"], r["arm"], r["split"], int(r["n"])) for r in rows if r["status"] == "VERIFIED"]
    return pending, verified


# --------------------------------------------------------------------------- ledger integrity and attempts


def ledger_integrity(ledger: L.Ledger, recorded_anchors: Sequence[Mapping[str, Any]]) -> list[str]:
    """The chain verifies, every recorded anchor matches the ledger and extends the previous one, and the ledger's
    last END is covered by an anchor. (Anchor commits and ancestry are verified by the runner at each start and by
    the independent assessment against the owner's reports.)"""
    try:
        entries = ledger.entries()
        L.verify_anchor_chain(ledger, recorded_anchors)
    except L.LedgerBroken as exc:
        return [f"ledger: {exc}"]
    ends = [i + 1 for i, e in enumerate(entries) if e["kind"] == "END"]
    anchored = max((int(a["entries"]) for a in recorded_anchors), default=0)
    if ends and anchored < ends[-1]:
        return [f"the last END (entry {ends[-1]}) is not anchored (last anchor covers {anchored})"]
    return []


def attempts(entries: Sequence[Mapping[str, Any]], name: str) -> list[dict[str, Any]]:
    """The unit's attempts in NUMERIC attempt order (N-1), each with its START, CHECKPOINTs and END (or None)."""
    out: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for e in entries:
        if e.get("unit") != name:
            continue
        if e["kind"] == "START":
            current = {"attempt": int(e["attempt"]), "start": e, "checkpoints": [], "end": None}
            out.append(current)
        elif current is not None and e["kind"] == "CHECKPOINT":
            current["checkpoints"].append(e)
        elif current is not None and e["kind"] == "END":
            current["end"] = e
            current = None
    return sorted(out, key=lambda a: a["attempt"])


def _attempt_summary(a: Mapping[str, Any]) -> dict[str, Any]:
    end = a["end"] or {}
    return {"attempt": a["attempt"], "outcome": end.get("outcome", "open (no END)"),
            "failures": [f["kind"] for f in end.get("failures", [])],
            "consumes_resumption": bool(end.get("consumes_resumption")), "run_files": end.get("run_files", []),
            "refusal": end.get("refusal"), "cause_of_previous": a["start"].get("cause_of_previous")}


def _charged_ends(entries: Sequence[Mapping[str, Any]], cell: Cell) -> list[Mapping[str, Any]]:
    return [e for e in entries if e["kind"] == "END" and e.get("charged_cell") == cell.name]


def _unit_blockers(ledger: L.Ledger, entries: Sequence[Mapping[str, Any]], name: str, cell: Cell,
                   stopped: str | None, what: str) -> list[str]:
    """Why ``name`` (a unit of ``cell``) has no clean completed pass; [] when it has one."""
    atts = attempts(entries, name)
    if atts and atts[-1]["end"] is None:
        return [f"{what}: an interrupted attempt was not reconciled"]
    last = last_work_end(ledger, name)
    if is_clean_completion(last):
        return []
    if resumptions_used(ledger, cell.unit) > MAX_RESUMPTIONS or \
            len([a for a in atts if (a["end"] or {}).get("outcome") != REFUSED]) > MAX_RESUMPTIONS:
        return [f"{what}: resumption budget exhausted (F10)"]
    if stopped is not None:
        return [f"run stopped: {stopped}"]
    if last is None:
        refused = [a for a in atts if (a["end"] or {}).get("outcome") == REFUSED]
        return [f"{what}: not run" + (f" ({len(refused)} attempt(s) refused before work)" if refused else "")]
    return [f"{what}: incomplete (last pass {last.get('outcome')}: "
            f"{', '.join(f['kind'] for f in last.get('failures', [])) or 'no failure recorded'})"]


def blockers(ledger: L.Ledger, cell: Cell, stopped: str | None) -> list[str]:
    """Every reason the cell is NOT_MEASURABLE before any measure is computed (Failure precedence)."""
    entries = ledger.entries()
    reasons: list[str] = []
    for e in _charged_ends(entries, cell):
        level1 = [f["kind"] for f in e.get("failures", []) if f.get("level") == 1]
        if level1:
            reasons.append(f"level 1 in {e.get('unit')}: {', '.join(level1)}")
        elif e.get("cell_not_measurable"):
            reasons.append(f"{e.get('unit')}: preflight not comparable" if e.get("preflight")
                           else f"{e.get('unit')}: NOT_MEASURABLE")
    reasons.extend(_unit_blockers(ledger, entries, cell.name, cell, stopped, "model pass"))
    if cell.hosted_rewrite:
        for kind, what in (("guard:open", "opening package guard"), ("preflight", "preflight"),
                           ("scoring", "scoring pass"), ("guard:close", "closing package guard")):
            name = f"{kind}:{cell.arm}"
            reasons.extend(r for r in _unit_blockers(ledger, entries, name, cell, stopped, what) if r not in reasons)
        reasons.extend(_bracket_problems(ledger, cell))
        reasons.extend(_graph_scope(entries, cell))
    return reasons


def _graph_scope(entries: Sequence[Mapping[str, Any]], cell: Cell) -> list[str]:
    """P-3 (Failure precedence 1): a graph-identity failure makes NOT_MEASURABLE every hosted REWRITE cell whose
    preflight or scoring had not completed (cleanly) before it, in any arm."""
    for i, e in enumerate(entries):
        if e["kind"] != "END" or not any(f.get("kind") == "graph_identity" for f in e.get("failures", [])):
            continue

        def done(name: str, before: int = i) -> bool:
            return any(x["kind"] == "END" and x.get("unit") == name and is_clean_completion(x)
                       for x in entries[:before])

        if not (done(f"preflight:{cell.arm}") and done(f"scoring:{cell.arm}")):
            return [f"graph identity failed in {e.get('unit')} before this cell's preflight and scoring completed"]
    return []


def _bracket_problems(ledger: L.Ledger, cell: Cell) -> list[str]:
    """The closing guard must follow the scoring pass it closes; the scoring END must hold all 26 questions."""
    entries = ledger.entries()

    def last_work_index(name: str) -> int | None:
        found = [i for i, e in enumerate(entries)
                 if e["kind"] == "END" and e.get("unit") == name and e.get("outcome") != REFUSED]
        return found[-1] if found else None

    scoring = last_work_end(ledger, f"scoring:{cell.arm}")
    at_scoring, at_close = last_work_index(f"scoring:{cell.arm}"), last_work_index(f"guard:close:{cell.arm}")
    problems: list[str] = []
    if at_scoring is not None and at_close is not None and at_close < at_scoring:
        problems.append("the closing package guard precedes the scoring pass")
    if is_clean_completion(scoring) and len((scoring or {}).get("per_question") or {}) != cell.n:
        problems.append("the scoring pass does not hold every question")
    return problems


# --------------------------------------------------------------------------- the cell's evidence


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() \
        else []


def _latest_ok_text(path: Path) -> dict[str, str]:
    """Item -> raw text of its latest provider-successful row (read only)."""
    out: dict[str, str] = {}
    for row in _jsonl(path):
        if (row.get("record") or {}).get("provider_ok", True):
            out[str(row["item_id"])] = str(row.get("raw", ""))
    return out


def _run_files(paths: Paths, ledger: L.Ledger, cell: Cell) -> tuple[list[Path], set[str], list[str]]:
    """The cell's run files in numeric attempt order, the run ids of processes that verified weights first, and
    problems (a recorded run file that is missing)."""
    directory = paths.runs_dir / cell.role.lower() / cell.arm.lower() / cell.split
    files: list[Path] = []
    verified: set[str] = set()
    problems: list[str] = []
    for a in attempts(ledger.entries(), cell.name):
        names = (a["end"] or {}).get("run_files", [])
        weights = any(cp.get("weights_verified") for cp in a["checkpoints"])
        for name in names:
            path = directory / name
            if not path.is_file():
                problems.append(f"recorded run file missing: {name}")
                continue
            files.append(path)
            if weights:
                header = _jsonl(path)[:1]
                if header:
                    verified.add(str(header[0].get("run_id")))
    return files, verified, problems


def _result_integrity(paths: Paths, ledger: L.Ledger, cell: Cell) -> list[str]:
    """P-2: the result file that decides the verdict must equal the digest its END recorded (hash chain, anchors)."""
    last = last_work_end(ledger, cell.name) or {}
    want = (last.get("files") or {}).get("result")
    if want is None:
        return ["ledger integrity: the model pass's END does not digest its result file"]
    if L.file_state(paths.result(cell.unit, int(last["attempt"]))).to_json() != want:
        return ["ledger integrity: the result file differs from the digest its END recorded"]
    return []


def _fresh(paths: Paths, ledger: L.Ledger, cell: Cell) -> list[dict[str, Any]]:
    last = last_work_end(ledger, cell.name) or {}
    path = paths.result(cell.unit, int(last["attempt"]))
    return list(json.loads(path.read_text(encoding="utf-8"))["items"])


def _rewrite_metrics(ledger: L.Ledger, cell: Cell) -> tuple[dict[str, float], dict[str, float]]:
    per_q = json.loads(REWRITE_DOWNSTREAM.read_text(encoding="utf-8"))["arms"][cell.arm]["per_question"]
    recorded = {q: float(m["hop_recall_at_10"]) for q, m in per_q.items()}
    scoring = last_work_end(ledger, f"scoring:{cell.arm}") or {}
    fresh = {q: float(m["hop_recall_at_10"]) for q, m in (scoring.get("per_question") or {}).items()}
    return recorded, fresh


def assess_cell(paths: Paths, ledger: L.Ledger, cell: Cell, *, stopped: str | None,
                all_ids: Counter[str]) -> dict[str, Any]:
    from mao.benchmarks.static_router import gold as G

    atts = [_attempt_summary(a) for a in attempts(ledger.entries(), cell.name)]
    base: dict[str, Any] = {"cell": cell.name, "n": cell.n, "hosted": cell.hosted, "attempts": atts,
                            "resumptions_used": resumptions_used(ledger, cell.unit)}
    reasons = blockers(ledger, cell, stopped) or _result_integrity(paths, ledger, cell)
    if reasons:
        return {**base, "verdict": NOT_MEASURABLE, "reasons": reasons, "measures": None}
    fresh = _fresh(paths, ledger, cell)
    run_files, verified_runs, run_problems = _run_files(paths, ledger, cell)
    rows = capture_rows(paths.capture(cell.unit)) if cell.hosted else []
    ids = response_ids(rows)
    historical_raw = paths.root.parent / "raw" / cell.role.lower() / cell.arm.lower() / f"{cell.split}.jsonl"
    fr = check_cell(run_files=run_files, raw_file=paths.raw(cell.unit), item_ids=[r["item_id"] for r in fresh],
                    floor_ids=[r["item_id"] for r in fresh if r.get("floor") is not None], hosted=cell.hosted,
                    response_ids=ids, all_response_ids=[i for i in ids.values() if i],
                    weights_verified_runs=verified_runs, historical_raw=historical_raw)
    provider = provider_findings(rows, HOSTED_MODELS[cell.arm], all_ids) if cell.hosted else None
    rewrite_recorded, rewrite_fresh = _rewrite_metrics(ledger, cell) if cell.hosted_rewrite else (None, None)
    # W8's own mapping (scripts/w8_arms.py ``_gold_by_id``): item id -> its ``gold`` value, as harness.payloads expects
    gold_by_id = {i["item_id"]: i.get("gold") for i in G.load(cell.role)[0]}
    try:
        out = verdict(role=cell.role, arm=cell.arm, split=cell.split, hosted=cell.hosted, fresh=fresh,
                      freshness_problems=run_problems + fr.problems, provider=provider, gold_by_id=gold_by_id,
                      rewrite_recorded=rewrite_recorded, rewrite_fresh=rewrite_fresh,
                      recorded_text=_latest_ok_text(historical_raw), fresh_text=_latest_ok_text(paths.raw(cell.unit)))
    except (ValueError, KeyError) as exc:  # e.g. fresh items not the recorded items in order: never coerced
        return {**base, "verdict": NOT_MEASURABLE, "reasons": [f"evidence does not match the record: {exc}"],
                "measures": None}
    return {**base, **out}


# --------------------------------------------------------------------------- the run


def preflight_report(ledger: L.Ledger) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in HOSTED_MODELS:
        last = last_work_end(ledger, f"preflight:{arm}")
        out[arm] = None if last is None else {"outcome": last.get("outcome"), **(last.get("preflight") or {})}
    return out


def accounting(paths: Paths) -> dict[str, Any]:
    """Observed and bounded-unknown usage, separately, rebuilt from the capture files; local hours from each END's
    OWN totals (``aggregate_after_unit`` is a snapshot and is never summed)."""
    from scripts.w8_repro.accounting import CEILINGS
    from scripts.w8_repro.execute import accountant_from_captures

    try:
        acct = accountant_from_captures(paths)
    except L.LedgerBroken as exc:  # the local hours come from the ledger: never estimated around a broken chain
        return {"unavailable": f"ledger integrity: {exc}", "ceilings": dict(CEILINGS)}
    return {**acct.totals(), "ceilings": dict(CEILINGS), "unverified_input_bounds": acct.unverified_models(),
            "basis": "capture files (observed / bounded-unknown) and END own-unit local hours"}


def all_response_ids(paths: Paths, cells: Sequence[Cell]) -> Counter[str]:
    ids: Counter[str] = Counter()
    for cell in cells:
        if cell.hosted:
            ids.update(r["id"] for r in capture_rows(paths.capture(cell.unit))
                       if r.get("record") == "outcome" and r.get("status") == 200 and r.get("id"))
    return ids


def assess(paths: Paths, anchors_file: Path, *, recompute: Path = RECOMPUTE) -> dict[str, Any]:
    """The coverage report of the whole reproduction (35 cells)."""
    pending, verified = matrix(recompute)
    ledger = L.Ledger(paths.ledger)
    recorded = [json.loads(x) for x in anchors_file.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if anchors_file.exists() else []
    integrity = ledger_integrity(ledger, recorded)
    verdicts: dict[str, Mapping[str, Any]] = {}
    stopped: str | None = None
    if integrity:
        for cell in pending:
            verdicts[cell.name] = {"cell": cell.name, "verdict": NOT_MEASURABLE,
                                   "reasons": [f"ledger integrity: {p}" for p in integrity], "measures": None}
    else:
        stopped = run_stop(ledger)
        ids = all_response_ids(paths, pending)
        for cell in pending:
            verdicts[cell.name] = assess_cell(paths, ledger, cell, stopped=stopped, all_ids=ids)
    report = coverage(verdicts, [c.name for c in pending], [c.name for c in verified], stopped_by=stopped)
    return {"schema": SCHEMA, **report,
            "ledger": {"entries": len(ledger.entries()) if not integrity else None, "integrity_problems": integrity,
                       "anchors": recorded},
            "run_stop": stopped, "preflight": preflight_report(ledger) if not integrity else None,
            "accounting": accounting(paths),
            "quota_waits": "the runner records none: waits between invocations are reported by the executor",
            "counts": dict(Counter(str(v["verdict"]) for v in report["cells"].values()))}


__all__ = ["Cell", "accounting", "assess", "assess_cell", "attempts", "blockers", "ledger_integrity", "matrix"]
