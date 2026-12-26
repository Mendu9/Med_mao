"""RE-1 compatibility extension 1.0.0 for NON-REQUEST runs written before RE-1 had one validator (owner ruling E-GD-1).

W8 and W9 wrote their benchmark/evaluation runs through private writers before the Group-D Join; W10's validator
(:mod:`mao.observability.validate`) refuses them. This module does NOT relax that validator - request runs and every
run it accepts today are untouched. It reads a legacy run file and produces a normalized :class:`CompatRun`:

* the original file is only read: its bytes, sha256, path and original run id are kept as provenance;
* a run id that is not canonical RE-1 (W9's bare 32-hex) is mapped one-to-one to ``run_<hex>``
  (:func:`canonical_run_id`; collisions are refused by :func:`normalise_set`);
* the header and every event are checked by W10's own strict checks (:func:`validate_header`, ``check_attrs``,
  :func:`check_event_order`) on the RE-1 attributes; additional attributes are admitted ONLY when the key is in the
  enumerated :data:`ALLOWED_EXTRAS` for that event type and its value passes that key's declared check - unknown
  keys, free text and identifiers outside the run's frozen public benchmark are refused;
* item/question identifiers must belong to the frozen public benchmark the header names (:func:`known_datasets`,
  digests recomputed from the committed files); a run on any other dataset is refused;
* enumerated legacy omissions only: a W8 benchmark ``run.completed`` without ``latency_ms`` (S1: latency only in the
  Join window) and a ``run.completed`` whose ``latency_ms`` is a placeholder flagged ``timing_valid: false`` are
  represented as ``latency_status = NOT_MEASURED`` - never zero, never estimated; W9's ``expansion.applied`` without
  ``kind`` and ``evidence.selected`` without ``n_items`` are recorded as ``NOT_RECORDED``. Nothing is inferred.

Request runs are refused outright (``kind == "request"``). Nothing here is imported by the request path.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from mao.observability.run_event import (
    EVENT_ATTRS,
    REQUIRED_CORE_ATTRS,
    SCHEMA_ID,
    Event,
    Run,
    RunEventError,
    _check_typed,
    check_attrs,
    check_string,
    is_rfc3339_utc,
    is_run_id,
    is_token,
)
from mao.observability.validate import check_event_order, validate_header

COMPAT_SCHEMA = "mao.observability.run_event_compat/1.0.0"
NON_REQUEST_KINDS = frozenset({"benchmark", "evaluation", "experiment", "replay"})
NOT_MEASURED = "NOT_MEASURED"
NOT_RECORDED = "NOT_RECORDED"
REPO_ROOT = Path(__file__).resolve().parents[2]
_HEX32 = re.compile(r"\A[0-9a-f]{32}\Z")
_DOC_ID = re.compile(r"\APMC[0-9]{1,10}\Z")  # Corpus V1 documents are PubMed Central ids

ROLES = frozenset({"ROUTE", "REWRITE", "EXTRACT", "EVIDENCE", "VERIFY"})
ARMS = frozenset({"CONST", "RANDOM", "RULE", "CLF", "SLM_LOCAL_QWEN06", "SLM_LOCAL_MINICPM", "SLM_HOSTED_QWEN",
                  "SLM_HOSTED_OSS20B", "LLM", "ESCALATE_LOCAL", "ESCALATE_HOSTED"})
SPLITS = frozenset({"tuning", "held_out"})
DATASET_SPLITS = SPLITS | {"all"}  # the Phase-1 corpora are registered with one split, "all"
ROUTE_FLOORS = frozenset({"none", "chitchat", "clinical"})
DECISIONS = frozenset({"PROMOTE", "RETAIN_INCUMBENT", "REJECT", "HOLD", "INCONCLUSIVE", "NOT_MEASURABLE"})
SUITES = frozenset({"tests/trust", "tests/guardrails", "tests/safety"})
RETRIEVERS = frozenset({"served"})
SCORE_SCALES = frozenset({"arm_score"})

#: (event type, attribute) pairs a legacy run may omit; recorded as NOT_RECORDED, never filled in.
LEGACY_OMISSIONS = frozenset({("expansion.applied", "kind"), ("evidence.selected", "n_items")})


class CompatError(RunEventError):
    """A legacy run that the compatibility extension refuses."""


# --------------------------------------------------------------------------- the frozen public benchmarks


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class KnownDataset:
    identity: str  # IDENT-1 without split
    item_ids: frozenset[str]


@lru_cache(maxsize=1)
def known_datasets() -> Mapping[str, KnownDataset]:
    """Every public benchmark a non-request run may name, keyed by IDENT-1 (no split); digests recomputed."""
    out: dict[str, KnownDataset] = {}
    gold = REPO_ROOT / "reports" / "w8" / "gold"
    digests = json.loads((gold / "DIGESTS.json").read_text(encoding="utf-8"))["sets"]
    for entry in digests.values():
        if not entry["file"].startswith("reports/w8/gold/"):
            continue  # REWRITE is scored on the W7-S1 evaluation set, registered below
        items = json.loads((REPO_ROOT / entry["file"]).read_text(encoding="utf-8"))["items"]
        sha = hashlib.sha256(_canonical(sorted(items, key=lambda i: i["item_id"])).encode("utf-8")).hexdigest()
        if sha != entry["canonical_sha256"]:
            raise CompatError(f"{entry['file']}: items hash to {sha[:12]}, frozen {entry['canonical_sha256'][:12]}")
        out[entry["dataset_identity"]] = KnownDataset(entry["dataset_identity"], frozenset(i["item_id"] for i in items))
    registry = REPO_ROOT / "reports" / "w9" / "lab" / "datasets"
    for name, path in (("w7s1-evalset@1.0.0", "reports/w7s1/evalset/evalset.json"),
                       ("w9-evalset@1.0.0", "reports/w9/evalset/evalset.json")):
        record = json.loads((registry / f"{name}.json").read_text(encoding="utf-8"))
        body = json.loads((REPO_ROOT / path).read_text(encoding="utf-8"))
        digest = hashlib.sha256(_canonical({k: v for k, v in body.items() if k != "evalset_sha256"}).encode("utf-8"))
        if digest.hexdigest() != record["sha256"] or body["evalset_sha256"] != record["sha256"]:
            raise CompatError(f"{path}: does not hash to its registered digest {record['sha256'][:12]}")
        out[record["identity"]] = KnownDataset(record["identity"], frozenset(q["question_id"] for q in body["questions"]))
    for name in ("phase1-privacy-corpus@1.0.0", "phase1-safety-corpus@1.0.0", "phase1-injection-corpus@1.0.0"):
        record = json.loads((registry / f"{name}.json").read_text(encoding="utf-8"))
        out[record["identity"]] = KnownDataset(record["identity"], frozenset())
    return out


# --------------------------------------------------------------------------- the enumerated extras

Check = Callable[[Any, KnownDataset], bool]


def _int(value: Any, _: KnownDataset) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _bool(value: Any, _: KnownDataset) -> bool:
    return isinstance(value, bool)


def _one_of(values: frozenset[str]) -> Check:
    return lambda value, _: isinstance(value, str) and value in values


def _benchmark_item(value: Any, dataset: KnownDataset) -> bool:
    return isinstance(value, str) and is_token(value) and value in dataset.item_ids


def _results(value: Any, _: KnownDataset) -> bool:
    if not isinstance(value, list) or len(value) > 200:
        return False
    for entry in value:
        if not isinstance(entry, dict) or set(entry) != {"doc_id", "rank", "score_scale"}:
            return False
        if not (isinstance(entry["doc_id"], str) and _DOC_ID.match(entry["doc_id"]) and _int(entry["rank"], _)
                and entry["score_scale"] in SCORE_SCALES):
            return False
    return True


#: event type -> {extra attribute -> check}. Nothing outside this table is admitted.
ALLOWED_EXTRAS: Mapping[str, Mapping[str, Check]] = {
    "run.started": {"role": _one_of(ROLES), "arm": _one_of(ARMS), "split": _one_of(SPLITS), "n_items": _int},
    "run.completed": {"n_items": _int, "timing_valid": _bool},
    "model.called": {"item_id": _benchmark_item, "calls": _int, "provider_ok": _bool, "resumed": _bool},
    "route.selected": {"item_id": _benchmark_item, "floor": _one_of(ROUTE_FLOORS)},
    "rewrite.produced": {"item_id": _benchmark_item},
    "evidence.selected": {"item_id": _benchmark_item, "question_id": _benchmark_item, "n_results": _int,
                          "retriever_id": _one_of(RETRIEVERS), "results": _results},
    "verification.completed": {"item_id": _benchmark_item, "decision": _one_of(DECISIONS), "n_errors": _int,
                               "n_failed": _int, "n_passed": _int, "n_skipped": _int, "n_tests": _int,
                               "pytest_exit_code": _int, "suite": _one_of(SUITES),
                               "suite_unchanged_vs_baseline": _bool},
    "expansion.applied": {"question_id": _benchmark_item, "n_expanded": _int, "n_seeds": _int},
    "retrieval.completed": {"question_id": _benchmark_item},
}


# --------------------------------------------------------------------------- normalization


def canonical_run_id(original: str) -> str:
    """Canonical RE-1 run id for a legacy one: canonical ids are kept, a bare 32-hex id gets the ``run_`` prefix."""
    if is_run_id(original):
        return original
    if isinstance(original, str) and _HEX32.match(original):
        return f"run_{original}"
    raise CompatError(f"{original!r} is neither an RE-1 run id nor a legacy 32-hex id")


@dataclass(frozen=True)
class CompatRun:
    run: Run  # RE-1 header and events with RE-1 attributes only; run_id canonical
    source: Mapping[str, Any]  # path, sha256, original_run_id, profile
    extras: Mapping[int, Mapping[str, Any]] = field(default_factory=dict)  # seq -> admitted extra attributes
    latency_status: str = "MEASURED"
    latency_reason: str | None = None
    omissions: tuple[tuple[int, str, str], ...] = ()  # (seq, event type, attribute) recorded NOT_RECORDED

    @property
    def run_id(self) -> str:
        return self.run.run_id


def _split_attrs(event_type: str, attrs: Mapping[str, Any], dataset: KnownDataset, where: str
                 ) -> tuple[dict[str, Any], dict[str, Any]]:
    core = {k: v for k, v in attrs.items() if k in EVENT_ATTRS[event_type]}
    extras = {k: v for k, v in attrs.items() if k not in EVENT_ATTRS[event_type]}
    allowed = ALLOWED_EXTRAS.get(event_type, {})
    for key, value in extras.items():
        if key not in allowed:
            raise CompatError(f"{where}: {key!r} is not an enumerated compatibility attribute of {event_type}")
        if not allowed[key](value, dataset):
            raise CompatError(f"{where}.{key}: value refused by its declared check")
    return core, extras


def _check_core(event_type: str, core: dict[str, Any], kind: str, where: str) -> tuple[str, ...]:
    """W10's strict attribute check; only an enumerated legacy omission may be missing. Returns the omissions."""
    try:
        check_attrs(event_type, core, request=False, where=where)
        return ()
    except RunEventError as exc:
        missing = tuple(k for k in REQUIRED_CORE_ATTRS.get(event_type, ()) if k not in core)
        tolerable = all((event_type, k) in LEGACY_OMISSIONS or
                        (event_type, k) == ("run.completed", "latency_ms") for k in missing)
        if not missing or not tolerable or str(exc) != f"{where}: {event_type} requires {list(missing)}":
            raise CompatError(str(exc)) from exc
        if ("run.completed", "latency_ms") in {(event_type, k) for k in missing} and kind != "benchmark":
            raise CompatError(f"{where}: only a benchmark run may lack run.completed.latency_ms") from exc
        # the event-specific typed clause of an omitted attribute (expansion.applied.kind) cannot hold; every
        # generic typed check still runs
        _check_typed("" if ("expansion.applied", "kind") in {(event_type, k) for k in missing} else event_type,
                     core, where)
        return missing


def normalise_lines(lines: Sequence[Mapping[str, Any]], source: Mapping[str, Any]) -> CompatRun:
    if not lines:
        raise CompatError("an empty run has no header")
    header = dict(lines[0])
    kind = header.get("kind")
    if kind not in NON_REQUEST_KINDS:
        raise CompatError(f"kind {kind!r}: the compatibility extension reads non-request runs only")
    original = str(header.get("run_id"))
    canonical = canonical_run_id(original)
    checked = validate_header({**header, "run_id": canonical})
    if checked.schema != SCHEMA_ID:             # no legacy run was written under 1.1.0
        raise CompatError(f"schema must be {SCHEMA_ID!r} for the compatibility extension")
    dataset_identity = str(header.get("identities", {}).get("dataset", "")).rsplit("/", 1)
    base = dataset_identity[0] if len(dataset_identity) == 2 and dataset_identity[1] in DATASET_SPLITS else \
        str(header.get("identities", {}).get("dataset", ""))
    dataset = known_datasets().get(base)
    if dataset is None:
        raise CompatError(f"dataset {base!r} is not a frozen public benchmark known to {COMPAT_SCHEMA}")
    events: list[Event] = []
    extras: dict[int, dict[str, Any]] = {}
    omissions: list[tuple[int, str, str]] = []
    latency_status, latency_reason = "MEASURED", None
    for expected, raw in enumerate(lines[1:], start=1):
        if raw.get("run_id") != original or raw.get("seq") != expected:
            raise CompatError(f"event {expected}: run id or seq does not continue the run")
        event_type = str(raw.get("type"))
        if event_type not in EVENT_ATTRS:
            raise CompatError(f"event {expected}: {event_type!r} is not in the RE-1 vocabulary")
        unknown = sorted(set(raw) - {"run_id", "seq", "ts", "type", "stage_id", "attrs"})
        if unknown:
            raise CompatError(f"event {expected}: carries {unknown}")
        # W10's own event-level checks (validate_event): an RFC 3339 timestamp and a token stage id - free text is
        # refused here exactly as in a strict run
        if not is_rfc3339_utc(raw.get("ts")):
            raise CompatError(f"event {expected}: ts is RFC 3339 UTC")
        if "stage_id" in raw:
            if not is_token(raw["stage_id"]):
                raise CompatError(f"event {expected}: stage_id is a token")
            check_string(raw["stage_id"], f"event {expected}: stage_id", request=False)
        where = f"event {expected} ({event_type}).attrs"
        core, extra = _split_attrs(event_type, raw.get("attrs") or {}, dataset, where)
        if event_type == "run.completed" and extra.get("timing_valid") is False and "latency_ms" in core:
            core = {k: v for k, v in core.items() if k != "latency_ms"}  # a flagged placeholder is not a measurement
            latency_status, latency_reason = NOT_MEASURED, "timing_valid=false placeholder in the source run"
            missing = _check_core_without_latency(core, where)
        else:
            missing = _check_core(event_type, core, kind, where)
        for key in missing:
            if (event_type, key) == ("run.completed", "latency_ms"):
                latency_status = NOT_MEASURED
                latency_reason = "not recorded by the source benchmark (S1: latency only in the Join window)"
            else:
                omissions.append((expected, event_type, key))
        if extra:
            extras[expected] = extra
        events.append(Event(run_id=canonical, seq=expected, ts=raw["ts"], type=event_type,
                            stage_id=raw.get("stage_id"), attrs=core))
    check_event_order(events)
    completed = [e for e in events if e.type == "run.completed"]
    if latency_status == "MEASURED" and not (completed and "latency_ms" in completed[-1].attrs):
        latency_status = NOT_MEASURED
        latency_reason = "the run has no run.completed (it ended run.failed or was interrupted)"
    return CompatRun(run=Run(header=checked, events=tuple(events)),
                     source={**source, "original_run_id": original, "profile": COMPAT_SCHEMA},
                     extras=extras, latency_status=latency_status, latency_reason=latency_reason,
                     omissions=tuple(omissions))


def _check_core_without_latency(core: dict[str, Any], where: str) -> tuple[str, ...]:
    try:
        check_attrs("run.completed", core, request=False, where=where)
    except RunEventError as exc:
        if str(exc) != f"{where}: run.completed requires ['latency_ms']":
            raise CompatError(str(exc)) from exc
        _check_typed("run.completed", core, where)
    return ()


def normalise_file(path: Path, root: Path = REPO_ROOT) -> CompatRun:
    data = path.read_bytes()
    lines = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    source = {"path": path.resolve().relative_to(root.resolve()).as_posix(), "sha256": hashlib.sha256(data).hexdigest()}
    return normalise_lines(lines, source)


def normalise_set(paths: Iterable[Path], root: Path = REPO_ROOT) -> list[CompatRun]:
    """Normalize every file; refuse two files mapping to one canonical id or one id mapped two ways."""
    runs = [normalise_file(p, root) for p in sorted(paths)]
    canonical: dict[str, str] = {}
    for r in runs:
        original = r.source["original_run_id"]
        if r.run_id in canonical and canonical[r.run_id] != r.source["path"]:
            raise CompatError(f"{r.run_id} is claimed by {canonical[r.run_id]} and {r.source['path']}")
        canonical[r.run_id] = r.source["path"]
        if original != r.run_id and original in canonical:
            raise CompatError(f"legacy id {original} collides with a canonical id")
    return runs


#: The tracked non-request runs the extension reads (W8, W9 and the Join's own measurement runs).
TRACKED_RUN_DIRS = ("reports/w8/runs", "reports/w9/runs", "reports/groupd/runs")


def tracked_runs(root: Path = REPO_ROOT) -> list[CompatRun]:
    return normalise_set([p for d in TRACKED_RUN_DIRS for p in (root / d).rglob("*.jsonl")], root)


def run_id_map(runs: Iterable[CompatRun]) -> dict[str, dict[str, str]]:
    """original run id -> {canonical, path, sha256}: the persistent, one-to-one audit mapping."""
    return {r.source["original_run_id"]: {"canonical": r.run_id, "path": r.source["path"], "sha256": r.source["sha256"]}
            for r in sorted(runs, key=lambda r: r.source["original_run_id"])}


__all__ = ["ALLOWED_EXTRAS", "COMPAT_SCHEMA", "LEGACY_OMISSIONS", "NON_REQUEST_KINDS", "NOT_MEASURED",
           "NOT_RECORDED", "CompatError", "CompatRun", "canonical_run_id", "known_datasets", "normalise_file",
           "normalise_lines", "normalise_set", "run_id_map", "tracked_runs"]
