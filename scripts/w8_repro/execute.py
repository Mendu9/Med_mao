"""Execution entry points (all model-bearing; each refuses without the separate execution authorization).

Wires the pinned W8 code to the reproduction modules exactly as protocol 1.2.8 requires: hosted cells through a
capturing copy of the Groq client with forward-looking ceiling checks; local cells after weight verification;
REWRITE guard / preflight / scoring units under scoped retrieval observation. Accounting is rebuilt from the
durable capture files and the ledger at the start of every process, so the ceilings hold across processes. The
reported anchors (and their anchor commits) are verified before anything is loaded.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.w8_repro import ledger as L
from scripts.w8_repro.accounting import Accountant, UnknownAttempt, historical_per_call_input, price, request_caps
from scripts.w8_repro.failures import INFRASTRUCTURE, CeilingRefused, FailureKind, NoDefensibleBound
from scripts.w8_repro.runner import (
    ANCHORS,
    REPO,
    Paths,
    Refused,
    Unit,
    boundary_problems,
    cell_items,
    context_model_arm,
    cell_not_measurable,
    end,
    heartbeat,
    REFUSED,
    SHARED_FILES,
    is_clean_completion,
    last_work_end,
    open_attempt,
    require_execution_authorization,
    run_model_pass,
    run_stop,
    runner_commit,
    serial_lock,
)

HOSTED = {"SLM_HOSTED_QWEN": "qwen/qwen3.8-27b", "SLM_HOSTED_OSS20B": "openai/gpt-oss-20b",
          "LLM": "openai/gpt-oss-120b"}
BRANCH = "p2/final-gate"
REWRITE_N = 26


# --------------------------------------------------------------------------- shared preconditions


def git_committer(paths: Sequence[Path], message: str) -> str:
    """Commit only the given tracked record files on p2/final-gate (never --amend, never force, hooks run)."""
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=REPO, capture_output=True, text=True,
                            check=True).stdout.strip()
    if branch != BRANCH:
        raise Refused(f"anchors are committed only on {BRANCH}, not {branch!r}")
    rels = [str(p.relative_to(REPO)) for p in paths]
    subprocess.run(["git", "add", "--", *rels], cwd=REPO, check=True)
    subprocess.run(["git", "commit", "-q", "-m", message, "--", *rels], cwd=REPO, check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout.strip()


def preconditions(paths: Paths, *, local: bool) -> None:
    from scripts.w8_repro.envrecord import lock_down_logging

    require_execution_authorization()
    if local:
        os.environ["HF_HUB_OFFLINE"] = "1"  # before transformers / huggingface_hub are imported
    if os.environ.get("GROQ_LOG"):
        raise Refused("GROQ_LOG must be unset")
    problems = boundary_problems(paths.root.parent.parent)
    if problems:
        raise Refused("read-only boundary: " + "; ".join(problems))
    lock_down_logging()


def verify_anchor_commits(supplied: L.SuppliedAnchors) -> None:
    """Each supplied anchor must be recorded, with that head, in the anchors file of the commit it names, and that
    commit must be an ancestor of ``p2/final-gate`` (L-9: every anchor commit is an ancestor of the final tip)."""
    rel = ANCHORS.relative_to(REPO).as_posix()
    for anchor in (supplied.start, supplied.previous_end):
        if anchor is None:
            continue
        ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", anchor.commit, f"refs/heads/{BRANCH}"],
                                  cwd=REPO, capture_output=True, text=True)
        if ancestry.returncode != 0:
            raise L.LedgerBroken(f"anchor commit {anchor.commit[:12]} is not an ancestor of {BRANCH}")
        shown = subprocess.run(["git", "show", f"{anchor.commit}:{rel}"], cwd=REPO, capture_output=True, text=True)
        rows = [json.loads(x) for x in shown.stdout.splitlines() if x.strip()] if shown.returncode == 0 else []
        if not any(r.get("entries") == anchor.entries and r.get("head_sha256") == anchor.head_sha256 for r in rows):
            raise L.LedgerBroken(f"anchor commit {anchor.commit[:12]} does not record head {anchor.entries}")


def module_failures(record_sink: dict[str, Any]) -> list[FailureKind]:
    """Loaded-module identity AFTER the pass (every module the unit actually loaded), recorded in END."""
    from scripts.w8_repro.envrecord import loaded_repo_modules, module_identity

    record, problems = module_identity(loaded_repo_modules(), repro_commit=runner_commit())
    record_sink["modules"] = record
    record_sink["module_problems"] = problems
    return [FailureKind.PIN_MISMATCH] if problems else []


def environment_or_refuse(**kwargs: Any) -> dict[str, Any]:
    from scripts.w8_repro.envrecord import environment_problems, environment_record

    record = environment_record(**kwargs)
    problems = environment_problems(record)
    if problems:
        raise Refused("environment: " + "; ".join(problems))
    return record


def _files_state(paths: Paths, unit: Unit) -> dict[str, Any]:
    return {k: L.file_state(p).to_json() for k, p in paths.unit_files(unit).items()}


# --------------------------------------------------------------------------- accounting from durable records


def accountant_from_captures(paths: Paths) -> Accountant:
    """Rebuild observed and bounded-unknown usage from every capture file and the ledger's local CPU hours."""
    from scripts.w8_repro.compare import ARMS

    acct = Accountant()
    for arm, model in HOSTED.items():
        acct.prices[model] = price(model)
        for role in ("ROUTE", "REWRITE", "EXTRACT", "EVIDENCE", "VERIFY"):
            acct.caps[(role, model)] = request_caps(role, model)
            body = json.loads((ARMS / role.lower() / f"{arm.lower()}.json").read_text(encoding="utf-8"))
            for item, value in historical_per_call_input(body).items():
                acct.historical_input[(model, role, item)] = value
    capture_dir = paths.root / "capture"
    for path in sorted(capture_dir.glob("cell__*.jsonl")) if capture_dir.is_dir() else []:
        _, role, arm, _split = path.stem.split("__")
        hosted_model = HOSTED.get(arm)
        if hosted_model is None:
            continue
        model = hosted_model
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for i, row in enumerate(rows):
            if row.get("record") != "attempt":
                continue
            nxt = rows[i + 1] if i + 1 < len(rows) else None
            matched = nxt is not None and nxt.get("record") == "outcome" and \
                (nxt.get("item_id"), nxt.get("attempt_index")) == (row.get("item_id"), row.get("attempt_index"))
            usage = (nxt or {}).get("usage") if matched else None
            if usage and "prompt_tokens" in usage and "completion_tokens" in usage:
                acct.record_success(model, role, row["item_id"], usage["prompt_tokens"], usage["completion_tokens"])
            else:
                acct.record_unknown(UnknownAttempt(model, role, row["item_id"], row.get("request_max_tokens")))
    for entry in L.Ledger(paths.ledger).entries():
        if entry["kind"] == "END":
            acct.add_local_cpu_hours(float(entry.get("totals", {}).get("local_cpu_wall_hours", 0.0) or 0.0))
    return acct


# --------------------------------------------------------------------------- cells


def _classify_model_pass(exc: BaseException) -> FailureKind | None:
    from mao.benchmarks.static_router.harness import ArmAborted

    from scripts.w8_repro.failures import classify_hosted

    if isinstance(exc, ArmAborted):
        return None  # a consequence; the failed calls themselves are classified
    return classify_hosted(exc)


class _EndWritten(Exception):  # noqa: N818 - control flow: an END was written, the unit returns this result
    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__("END written")
        self.result = result


def _start_checks(unit: Unit, paths: Paths, supplied: L.SuppliedAnchors, first_attempt_of_run: bool,
                  anchors: L.Anchors, lock_recovered: Mapping[str, Any] | None = None
                  ) -> tuple[L.Ledger, dict[str, Any]]:
    """Under the serial lock, before anything is loaded. Returns the ledger and the open START, or raises:

    * ``Refused`` (no END) for an operator error: no open START, the run stopped, the cell NOT_MEASURABLE, supplied
      anchors that do not match the report (re-run with the reported anchors; never reconcile), or an attempt that
      already began work in an earlier process (N-6: reconcile it);
    * ``_EndWritten`` after writing END(LEDGER_DISCREPANCY), which stops the run, when the recorded anchors do not
      match the ledger or a START baseline file differs (N-2).
    On success the attempt's first CHECKPOINT is written: process start, the supplied anchors (L-9) and the files."""
    ledger = L.Ledger(paths.ledger)
    start = open_attempt(ledger, unit)
    if start is None:
        raise Refused("no open START for this unit (run `begin` first)")
    stopped = run_stop(ledger)
    if stopped is not None:
        raise Refused(f"the run has stopped ({stopped})")
    if cell_not_measurable(ledger, unit):
        raise Refused(f"{unit.charged_cell} is already NOT_MEASURABLE")
    try:
        L.verify_anchor_chain(ledger, anchors.recorded())
    except L.LedgerBroken as exc:
        raise _EndWritten(_refused_end(ledger, anchors, unit, paths, f"recorded anchors: {exc}",
                                       FailureKind.LEDGER_DISCREPANCY)) from exc
    try:
        L.require_reported_anchors(supplied, ledger, unit.name, first_attempt_of_run)
        verify_anchor_commits(supplied)
    except L.LedgerBroken as exc:
        raise Refused(f"supplied anchors do not verify ({exc}): re-run with the reported anchors; never "
                      "reconcile") from exc
    entries = ledger.entries()
    at = max(i for i, e in enumerate(entries) if e["kind"] == "START" and e.get("unit") == unit.name)
    if any(e["kind"] == "CHECKPOINT" and e.get("unit") == unit.name for e in entries[at:]):
        raise Refused("this attempt already began work in an earlier process: reconcile it (N-6)")
    try:
        L.verify_start_baseline(dict(start["files"]),
                                {k: v for k, v in paths.unit_files(unit).items() if k != "run"}, SHARED_FILES)
    except L.LedgerBroken as exc:
        raise _EndWritten(_refused_end(ledger, anchors, unit, paths, f"START baseline: {exc}",
                                       FailureKind.LEDGER_DISCREPANCY)) from exc
    ledger.append("CHECKPOINT", {
        "unit": unit.name, "index": 0, "phase": "process_started", "pid": os.getpid(), "time": time.time(),
        "supplied_anchors": {"start": supplied.start.commit, "start_head": supplied.start.head_sha256,
                             "start_entries": supplied.start.entries,
                             "previous_end": supplied.previous_end.commit if supplied.previous_end else None,
                             "previous_end_head": supplied.previous_end.head_sha256 if supplied.previous_end
                             else None},
        "files": _files_state(paths, unit),
        **({"lock_recovered": dict(lock_recovered)} if lock_recovered else {})})
    return ledger, start


def _refused_end(ledger: L.Ledger, anchors: L.Anchors, unit: Unit, paths: Paths, reason: str,
                 kind: FailureKind | None = None, hours: float = 0.0) -> dict[str, Any]:
    """A refusal AFTER START but BEFORE any model-bearing work: END written with its own outcome (a level-1 kind
    when the cause is the cell's, none for an operator precondition), never left to look like a process crash.
    ``hours``: local CPU time already spent (e.g. a weight verification), charged to the ceiling (P-12)."""
    end(ledger, anchors, unit, outcome_label=REFUSED, failures=[kind] if kind else [],
        files=paths.unit_files(unit), totals={"local_cpu_wall_hours": hours}, extra={"refusal": reason})
    return {"refused": reason}


def _kind_of_exception(exc: BaseException) -> FailureKind:
    """The failure an exception escaping a started unit is (P-1): never a process crash, which is a process that
    died without running Python's exception path."""
    from scripts.w8_repro.failures import _chain, classify_hosted, classify_hosted_record, describe

    links = _chain(exc)
    if any(isinstance(link, L.LedgerBroken) for link in links):
        return FailureKind.LEDGER_DISCREPANCY
    # Q-1: the protocol's own classes, searched along the whole chain (a ceiling refusal, an unbounded attempt and a
    # capture failure are found there by classify_hosted; an egress-policy refusal is looked for in every link), so
    # a mandatory run stop is never recorded as a non-stopping runtime defect
    kind = classify_hosted(exc)
    if kind not in (FailureKind.CEILING, FailureKind.NO_DEFENSIBLE_BOUND, FailureKind.LEDGER_DISCREPANCY) and any(
            classify_hosted_record(describe(link)) is FailureKind.EGRESS_REFUSED for link in links):
        kind = FailureKind.EGRESS_REFUSED
    # an escaped exception is never resumable: an infrastructure class here is a defect of the runner's handling
    return FailureKind.RUNTIME_DEFECT if kind in INFRASTRUCTURE else kind


def _end_after_exception(unit: Unit, paths: Paths, anchors: L.Anchors, exc: Exception, hours: float) -> None:
    """END(failed) for an exception that escaped a started unit, unless the unit already wrote its END."""
    ledger = L.Ledger(paths.ledger)
    if open_attempt(ledger, unit) is None:
        return
    end(ledger, anchors, unit, outcome_label="failed", failures=[_kind_of_exception(exc)],
        files=paths.unit_files(unit), totals={"local_cpu_wall_hours": hours},
        extra={"exception_class": type(exc).__name__})  # the class only: content-free


def _boundary_failures(paths: Paths, sink: dict[str, Any]) -> list[FailureKind]:
    """P-9: the read-only boundary re-checked BEFORE END, so a change is recorded in the ledger (run stop)."""
    problems = boundary_problems(paths.root.parent.parent)
    if problems:
        sink["boundary_problems"] = problems
        return [FailureKind.BOUNDARY_DISCREPANCY]
    return []


def _post_checks(*checks: Callable[[], list[FailureKind]]) -> list[FailureKind]:
    """Run every after-pass check; one that cannot run fails closed and never hides the others."""
    kinds: list[FailureKind] = []
    for check in checks:
        try:
            kinds.extend(check())
        except Exception:  # noqa: BLE001 - END is always written; a check that cannot run fails closed
            kinds.append(FailureKind.RUNTIME_DEFECT)
    return kinds


def _uses_local_cpu(unit: Unit) -> bool:
    from mao.benchmarks.static_router.spec import LOCAL_ARMS

    # Q-5: a guard unit's elapsed time is charged too (conservative; a normal guard END records it as well)
    return unit.kind in ("preflight", "scoring", "guard") or (unit.kind == "cell" and unit.arm in LOCAL_ARMS)


def run_cell(unit: Unit, supplied: L.SuppliedAnchors, *, first_attempt_of_run: bool, paths: Paths,
             committer: Callable[[Sequence[Path], str], str] = git_committer,
             recover_stale_lock: bool = False) -> dict[str, Any]:
    """A cell's model pass. The serial lock is taken before any attempt evidence is written (N-3); an exception
    after the attempt started is recorded with END before it propagates (P-1)."""
    from mao.benchmarks.static_router.spec import LOCAL_ARMS

    preconditions(paths, local=unit.arm in LOCAL_ARMS)
    anchors = L.Anchors(ANCHORS, committer)
    with serial_lock(paths.lock, recover_stale=recover_stale_lock) as recovered:
        try:
            ledger, start = _start_checks(unit, paths, supplied, first_attempt_of_run, anchors, recovered)
        except _EndWritten as done:
            return done.result
        started = time.time()
        try:
            return _run_cell_locked(unit, supplied, ledger, start, anchors, paths,
                                    first_attempt_of_run=first_attempt_of_run)
        except Exception as exc:
            _end_after_exception(unit, paths, anchors, exc,
                                 (time.time() - started) / 3600.0 if _uses_local_cpu(unit) else 0.0)
            raise


def _run_cell_locked(unit: Unit, supplied: L.SuppliedAnchors, ledger: L.Ledger, start: Mapping[str, Any],
                     anchors: L.Anchors, paths: Paths, *, first_attempt_of_run: bool) -> dict[str, Any]:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router.arms import ModelArm, hosted_caller, local_caller
    from mao.benchmarks.static_router.candidates import all_records, identity, local_model_dir
    from mao.benchmarks.static_router.spec import ARM_MODEL, LOCAL_ARMS, LOCAL_DTYPE, LOCAL_TORCH_THREADS

    from scripts.w8_repro.capture import (
        CaptureContext,
        CapturingTransport,
        DurableLog,
        FailureSink,
        failure_capturing_caller,
        install_capturing_client,
    )
    from scripts.w8_repro.failures import classify_hosted
    from scripts.w8_repro.weights import verify_candidate

    local = unit.arm in LOCAL_ARMS
    attempt = int(start["attempt"])
    items = cell_items(unit)
    _, dataset = G.load(unit.role)
    model = ARM_MODEL[unit.arm]
    context = CaptureContext(unit=unit.name)
    sink = FailureSink()
    acct = accountant_from_captures(paths)
    try:
        acct.check_local()
    except CeilingRefused:
        return _refused_end(ledger, anchors, unit, paths, "local CPU ceiling reached", FailureKind.CEILING)
    started = time.time()
    end_record: dict[str, Any] = {}
    if local:
        def hours() -> float:
            return (time.time() - started) / 3600.0

        # P-12: the heartbeat covers the weight verification and the model load too; it is stopped before END
        with heartbeat(paths.heartbeat(unit, attempt)) as stop_heartbeat:
            try:
                end_record["environment"] = environment_or_refuse(torch_threads=LOCAL_TORCH_THREADS,
                                                                  cache_root="<cache>", dtype=LOCAL_DTYPE)
            except Refused as exc:
                stop_heartbeat()
                return _refused_end(ledger, anchors, unit, paths, str(exc), hours=hours())
            record = all_records()[model]
            mdir = local_model_dir(record)
            problems = verify_candidate(record.model_id, mdir, record.weights_revision)
            if problems:
                stop_heartbeat()
                return _refused_end(ledger, anchors, unit, paths, "weight identity: " + "; ".join(problems),
                                    FailureKind.WEIGHT_MISMATCH, hours=hours())
            ledger.append("CHECKPOINT", {"unit": unit.name, "index": 0, "phase": "weights_verified",
                                         "weights_verified": True,
                                         "time": time.time(), "files": _files_state(paths, unit)})
            from mao.providers.llm.local_hf import LocalHFChatProvider

            provider = LocalHFChatProvider(model_id=record.model_id, revision=record.weights_revision,
                                           model_dir=mdir, torch_threads=LOCAL_TORCH_THREADS, dtype=LOCAL_DTYPE)
            provider.load()
            caller = failure_capturing_caller(local_caller(provider), sink, lambda: context.item_id)
            arm = context_model_arm(ModelArm(unit.role, unit.arm, identity(model), caller), context)

            def local_extra(_item: str) -> dict[str, Any]:
                acct.check_local(hours())  # CeilingRefused stops the run (F10)
                return {"local_cpu_wall_hours_so_far": hours()}

            result = run_model_pass(
                unit, paths=paths, anchors=anchors, arm=arm, items=items, dataset_identity=dataset[unit.split],
                supplied=supplied, first_attempt_of_run=first_attempt_of_run, harness_run=harness.run_arm,
                torch_threads=LOCAL_TORCH_THREADS, classify=_classify_model_pass, on_item_extra=local_extra,
                call_failures=lambda: [classify_hosted(r["_exc"]) for r in sink.records],
                totals=lambda: {"local_cpu_wall_hours": hours()},
                end_extra=lambda: dict(end_record),
                post_failures=lambda: _post_checks(lambda: module_failures(end_record),
                                                   lambda: _boundary_failures(paths, end_record)),
                before_end=stop_heartbeat)
    else:
        pending: list[BaseException] = []

        def on_outcome(o: Mapping[str, Any]) -> None:
            usage = o.get("usage") or {}
            try:
                if "prompt_tokens" in usage and "completion_tokens" in usage:
                    acct.record_success(model, unit.role, str(o["item_id"]), usage["prompt_tokens"],
                                        usage["completion_tokens"])
                else:
                    acct.record_unknown(UnknownAttempt(model, unit.role, str(o["item_id"]),
                                                       o.get("request_max_tokens")))
            except NoDefensibleBound as exc:  # never raised mid-response: held for the next check
                pending.append(exc)

        def ceiling(ctx: Any, max_tokens: int | None) -> None:
            if pending:
                raise pending[0]
            try:
                acct.check_before_attempt(model, unit.role, ctx.item_id, max_tokens)
            except NoDefensibleBound as exc:
                pending.append(exc)
                raise

        def item_extra(item_id: str) -> dict[str, Any]:
            if pending:
                raise pending[0]          # NoDefensibleBound out of the harness: the run stops
            acct.check_after_item()       # CeilingRefused out of the harness: the run stops (F10)
            return {"response_ids": [o.get("id") for o in capture.attempts
                                     if o.get("item_id") == item_id and o.get("id")],
                    "usage": acct.totals()}

        def factory(inner: Any) -> CapturingTransport:
            return CapturingTransport(inner, DurableLog(paths.capture(unit)), context, ceiling,
                                      on_outcome=on_outcome)

        caller = failure_capturing_caller(hosted_caller(model, unit.role), sink, lambda: context.item_id)
        arm = context_model_arm(ModelArm(unit.role, unit.arm, identity(model), caller), context)
        with install_capturing_client(factory) as (capture, settings):
            try:
                end_record["environment"] = environment_or_refuse(
                    cache_root="<cache>",
                    capture_settings={"timeout": str(settings.timeout), "max_retries": settings.max_retries,
                                      "base_url": settings.base_url})
            except Refused as exc:
                return _refused_end(ledger, anchors, unit, paths, str(exc))

            def hosted_post() -> list[FailureKind]:
                # the closed capture first (N-5): a failing module check must never hide the run stop
                kinds = [FailureKind.LEDGER_DISCREPANCY] if capture.closed else []
                end_record["capture_closed"] = capture.closed
                return kinds + _post_checks(lambda: module_failures(end_record),
                                            lambda: _boundary_failures(paths, end_record))

            result = run_model_pass(
                unit, paths=paths, anchors=anchors, arm=arm, items=items, dataset_identity=dataset[unit.split],
                supplied=supplied, first_attempt_of_run=first_attempt_of_run, harness_run=harness.run_arm,
                classify=_classify_model_pass,
                call_failures=lambda: [classify_hosted(r["_exc"]) for r in sink.records],
                on_item_extra=item_extra,
                # END records THIS unit's own local hours (none for a hosted cell); the aggregate is kept apart
                totals=lambda: {"local_cpu_wall_hours": 0.0, "aggregate_after_unit": acct.totals()},
                end_extra=lambda: dict(end_record),
                post_failures=hosted_post)
    return result


# --------------------------------------------------------------------------- REWRITE units


def _verified_question_results(ledger: L.Ledger, unit: Unit) -> dict[str, dict[str, Any]]:
    """Per-question results recorded in verified CHECKPOINTs of earlier attempts of this unit."""
    out: dict[str, dict[str, Any]] = {}
    for e in ledger.entries():
        if e["kind"] == "CHECKPOINT" and e.get("unit") == unit.name and "metrics" in e:
            out[e["qid"]] = e
    return out


def _retrieval_failures(failed: Mapping[str, Sequence[str]], observer: Any) -> list[FailureKind]:
    kinds: list[FailureKind] = []
    by_qid = {o.qid: o for o in observer.queries}
    for qid in failed:
        obs = by_qid.get(qid)
        cause = obs.failure_cause() if obs is not None else None
        if cause is None:
            guard = [c for c in observer.guard_calls if not c.get("ok")]
            cause = FailureKind(guard[-1]["kind"]) if guard else FailureKind.UNCLASSIFIABLE
        kinds.append(cause if cause in INFRASTRUCTURE else FailureKind.UNCLASSIFIABLE)
    return kinds


def _last_end(ledger: L.Ledger, name: str) -> dict[str, Any] | None:
    ends = [e for e in ledger.entries() if e["kind"] == "END" and e.get("unit") == name]
    return ends[-1] if ends else None


def _require_order(ledger: L.Ledger, unit: Unit, paths: Paths) -> None:
    """Opening guard before preflight; a comparable preflight and a CLEANLY completed model pass with a full result
    file before scoring; the cell's raw file equal to the model pass's last END before scoring (W-6). Pre-work
    refusals are never passes (N-1). A raw-file difference raises ``LedgerBroken`` (a ledger discrepancy)."""
    if unit.kind == "preflight":
        if not is_clean_completion(last_work_end(ledger, f"guard:open:{unit.arm}")):
            raise Refused("the opening package guard has not verified")
    if unit.kind == "guard" and unit.which == "close":  # P-4: the closing guard closes a CLEAN scoring pass
        if not is_clean_completion(last_work_end(ledger, f"scoring:{unit.arm}")):
            raise Refused("the closing package guard runs only after the arm's scoring pass completed")
    if unit.kind == "scoring":
        pre = last_work_end(ledger, f"preflight:{unit.arm}")
        if pre is None or not (pre.get("preflight") or {}).get("comparable"):
            raise Refused("the scoring path is not comparable (preflight)")
        cell = Unit("cell", "REWRITE", unit.arm, "held_out")
        model = last_work_end(ledger, cell.name)
        if model is None or model.get("cell_not_measurable") or not is_clean_completion(model):
            raise Refused("the hosted REWRITE cell has no completed model pass")
        want = model.get("files", {}).get("raw")
        got = L.file_state(paths.raw(cell)).to_json()
        if want is None or got != want:
            raise L.LedgerBroken("the cell's raw file differs from its model pass's last END")
        if len(_fresh_records(paths, cell, ledger)) != REWRITE_N:
            raise Refused("the model pass's result does not hold all 26 questions")


def run_rewrite_unit(unit: Unit, supplied: L.SuppliedAnchors, *, first_attempt_of_run: bool, paths: Paths,
                     committer: Callable[[Sequence[Path], str], str] = git_committer,
                     recover_stale_lock: bool = False) -> dict[str, Any]:
    """A guard check, a preflight unit or a scoring pass of one hosted REWRITE arm. The serial lock is taken before
    any attempt evidence is written (N-3)."""
    preconditions(paths, local=False)
    anchors = L.Anchors(ANCHORS, committer)
    with serial_lock(paths.lock, recover_stale=recover_stale_lock) as recovered:
        try:
            ledger, start = _start_checks(unit, paths, supplied, first_attempt_of_run, anchors, recovered)
        except _EndWritten as done:
            return done.result
        started = time.time()
        try:
            return _run_rewrite_locked(unit, ledger, start, anchors, paths)
        except Exception as exc:  # P-1: recorded with END before it propagates; never a resumable crash
            _end_after_exception(unit, paths, anchors, exc,
                                 (time.time() - started) / 3600.0 if _uses_local_cpu(unit) else 0.0)
            raise


def _run_rewrite_locked(unit: Unit, ledger: L.Ledger, start: Mapping[str, Any], anchors: L.Anchors,
                        paths: Paths) -> dict[str, Any]:
    from mao.benchmarks.static_router import gold as G

    from scripts.w8_repro.capture import DurableLog
    from scripts.w8_repro.compare import canonical_record
    from scripts.w8_repro.retrieval_obs import Observer, check_graph_identity, observe
    from scripts.w8_repro.rewrite_scoring import (
        QuestionResult,
        compare_preflight,
        guarded_package_state,
        query_for,
        read_cache,
        run_pass,
    )

    try:
        _require_order(ledger, unit, paths)
    except Refused as exc:
        return _refused_end(ledger, anchors, unit, paths, str(exc))
    except L.LedgerBroken as exc:  # N-2: a discrepancy is recorded with END and stops the run
        return _refused_end(ledger, anchors, unit, paths, str(exc), FailureKind.LEDGER_DISCREPANCY)
    acct = accountant_from_captures(paths)
    try:
        acct.check_local()
    except CeilingRefused:
        return _refused_end(ledger, anchors, unit, paths, "local CPU ceiling reached", FailureKind.CEILING)
    extra: dict[str, Any] = {"attempt": int(start["attempt"])}
    if unit.kind != "guard":
        # N-4: the environment is checked before observation, the heartbeat or any retrieval work starts
        import torch

        try:
            extra["environment"] = environment_or_refuse(torch_threads=int(torch.get_num_threads()),
                                                         cache_root="<cache>")
        except Refused as exc:
            return _refused_end(ledger, anchors, unit, paths, str(exc))
    files = paths.unit_files(unit)
    observer = Observer()
    failures: list[FailureKind] = []
    started = time.time()

    def checkpoint(payload: Mapping[str, Any]) -> None:
        ledger.append("CHECKPOINT", {"unit": unit.name, **payload, "files": _files_state(paths, unit)})
        acct.check_local((time.time() - started) / 3600.0)  # CeilingRefused: the encoder counts (L-8)

    with heartbeat(paths.heartbeat(unit, int(start["attempt"]))), observe(observer):
        try:
            if unit.kind == "guard":
                _state, problem = guarded_package_state(observer)
                if problem == "mismatch":
                    failures.append(FailureKind.PACKAGE_GUARD_MISMATCH)
                elif problem:
                    cause = problem.split(":", 1)[1]
                    kind = FailureKind(cause) if cause in {k.value for k in FailureKind} else \
                        FailureKind.UNCLASSIFIABLE
                    failures.append(kind if kind in INFRASTRUCTURE else FailureKind.UNCLASSIFIABLE)
            else:
                graph = check_graph_identity()
                if graph:
                    failures.append(FailureKind.GRAPH_IDENTITY)
                    extra["graph_problems"] = graph
                else:
                    from scripts.w7s1_common import control_retriever, load_judgments, metrics

                    items, _ = G.load("REWRITE")
                    question = {i["item_id"]: i["question"] for i in items}
                    evalset = {q["question_id"]: q for q in json.loads(G.W7S1_EVALSET.read_text(
                        encoding="utf-8"))["questions"]}
                    judgments = load_judgments()
                    package, run = control_retriever()
                    cell = Unit("cell", "REWRITE", unit.arm, "held_out")
                    if unit.kind == "preflight":
                        raw_path = paths.root.parent / "raw" / "rewrite" / unit.arm.lower() / "held_out.jsonl"
                        records = canonical_record("REWRITE", unit.arm, "held_out")
                    else:
                        raw_path = paths.raw(cell)
                        records = _fresh_records(paths, cell, ledger)
                    raw = _latest_rows(raw_path)
                    queries = {r["item_id"]: query_for(r, raw.get(r["item_id"], {}).get("raw", ""),
                                                       question[r["item_id"]]) for r in records}
                    done = _verified_question_results(ledger, unit)
                    todo = [q for q in queries if q not in done]
                    rankings = DurableLog(paths.rankings)
                    # verified again immediately before the scoring code is invoked (N-2; protocol START entry)
                    L.verify_start_baseline(dict(start["files"]),
                                            {k: v for k, v in files.items() if k != "run"}, SHARED_FILES)
                    result = run_pass(
                        todo, queries, package_digest=package.digest,
                        retrieve=lambda q: run(q, "")[0],
                        score=lambda ranking, qid: metrics(ranking, evalset[qid], judgments), observer=observer,
                        append_ranking=lambda key, docs: rankings.append({"key": key, "docs": docs}),
                        checkpoint=lambda qid, payload: checkpoint(payload))
                    failures.extend(_retrieval_failures(result.failed, observer))
                    results = {**{q: QuestionResult.from_checkpoint(e) for q, e in done.items()}, **result.results}
                    extra["questions_completed"] = len(results)
                    if unit.kind == "preflight" and len(results) == len(queries):
                        hist = read_cache(paths.root.parent / "downstream_rankings.jsonl")
                        per_q = json.loads((REPO / "reports" / "w8" / "downstream" / "rewrite.json").read_text(
                            encoding="utf-8"))["arms"][unit.arm]["per_question"]
                        pf = compare_preflight(results, hist, per_q)
                        extra["preflight"] = {"comparable": pf.comparable, "mismatched_top10": pf.mismatched_top10,
                                              "mismatched_primary": pf.mismatched_primary,
                                              "divergences_beyond_top10": pf.divergences_beyond_top10,
                                              "divergences_other_metrics": pf.divergences_other_metrics}
                        if not pf.comparable:  # a result, not a failure: this arm's REWRITE cell is NOT_MEASURABLE
                            extra["cell_not_measurable"] = True
                    elif unit.kind == "scoring" and len(results) == len(queries):
                        extra["per_question"] = {q: r.metrics for q, r in results.items()}
        except CeilingRefused:
            failures.append(FailureKind.CEILING)
        except L.LedgerBroken as exc:
            failures.append(FailureKind.LEDGER_DISCREPANCY)
            extra["discrepancy"] = str(exc)
        except Refused as exc:  # every precondition was checked before work: a refusal now is a runner defect
            failures.append(FailureKind.RUNTIME_DEFECT)
            extra["refusal"] = str(exc)
        failures.extend(_post_checks(lambda: module_failures(extra), lambda: _boundary_failures(paths, extra)))
    label = "completed" if not failures else "failed"
    end(L.Ledger(paths.ledger), anchors, unit, outcome_label=label, failures=failures, files=dict(files),
        totals={"local_cpu_wall_hours": (time.time() - started) / 3600.0}, extra=extra)
    return extra


def _latest_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["item_id"]] = row
    return rows


def _fresh_records(paths: Paths, cell: Unit, ledger: L.Ledger) -> list[dict[str, Any]]:
    """The fresh per-item records of the cell's last CLEANLY completed model pass, chosen by the integer attempt
    that END records (N-1: never by sorting file names, where attempt 10 sorts before attempt 3)."""
    model = last_work_end(ledger, cell.name)
    if model is None or not is_clean_completion(model) or "attempt" not in model:
        raise Refused("the cell has no completed model pass")
    path = paths.result(cell, int(model["attempt"]))
    if not path.is_file():
        raise Refused("the completed model pass has no result file")
    # Q-3: the result is consumed only if it equals the digest its END recorded (P-2); otherwise a ledger
    # discrepancy, which stops the run before any scoring
    want = (model.get("files") or {}).get("result")
    data = path.read_bytes()
    got = L.FileState(L.sha256_bytes(data), data.count(b"\n")).to_json()
    if want is None or got != want:
        raise L.LedgerBroken("the model pass's result file differs from the digest its END recorded")
    return list(json.loads(data.decode("utf-8"))["items"])


def dispatch(unit: Unit, supplied: L.SuppliedAnchors, *, first_attempt_of_run: bool,
             paths: Paths, recover_stale_lock: bool = False) -> dict[str, Any]:
    if unit.kind == "cell":
        return run_cell(unit, supplied, first_attempt_of_run=first_attempt_of_run, paths=paths,
                        recover_stale_lock=recover_stale_lock)
    return run_rewrite_unit(unit, supplied, first_attempt_of_run=first_attempt_of_run, paths=paths,
                            recover_stale_lock=recover_stale_lock)


__all__ = ["HOSTED", "accountant_from_captures", "dispatch", "git_committer", "module_failures", "preconditions",
           "run_cell", "run_rewrite_unit", "verify_anchor_commits"]
