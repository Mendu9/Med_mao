"""Private RE-1 run-file and EXP-1 experiment-record writer (data-level conformance).

MAO-P2-GD@1.0.0 freezes both schemas; W10 owns ``mao.observability`` (RE-1) and
W9 owns ``mao.evallab`` (EXP-1). W8 must not import either before the Join
(resolution R3), so this module writes JSON that conforms to the frozen field
lists and is checked by its own conformance test. At the Join the W10 validator
and the W9 importer must accept these files unchanged.

The RE-1 writer is content-free BY CONSTRUCTION: every string attribute must be
a token (``[A-Za-z0-9_.:@/+-]{1,200}``) or an IDENT-1 identity. Free text (a
query, a passage, a model answer) raises :class:`FreeTextRefused` before
anything is written.
"""
from __future__ import annotations

import json
import platform
import re
import secrets
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mao.benchmarks.static_router.identity import IdentityError, is_identity

RE1_SCHEMA = "mao.observability.run_event/1.0.0"
EXP1_SCHEMA = "mao.evallab.experiment/1.0.0"

RUN_KINDS = frozenset({"request", "benchmark", "experiment", "evaluation", "replay"})
HEADER_REQUIRED = ("schema", "run_id", "kind", "workflow", "started_at", "code", "environment", "identities")
HEADER_OPTIONAL = ("parent_run_id", "contract_ref", "experiment_id")
ENVIRONMENT_REQUIRED = ("device", "omp_num_threads", "torch_num_threads", "python", "platform", "host_class")
EVENT_REQUIRED = ("run_id", "seq", "ts", "type")
EVENT_TYPES = frozenset({
    "run.started", "route.selected", "rewrite.produced", "model.called", "tool.called",
    "retrieval.started", "retrieval.completed", "fusion.completed", "expansion.applied",
    "rerank.completed", "evidence.selected", "cache.hit", "cache.miss", "retry", "fallback",
    "repair", "verification.completed", "checkpoint.written", "cost.updated", "run.completed",
    "run.failed", "run.cancelled",
})
TERMINAL_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "NEEDS_HUMAN"})
EXP1_REQUIRED = (
    "experiment_id", "arena", "question", "dataset", "candidates", "manifests", "code_sha",
    "environment", "metrics", "latency_resources_cost", "decision", "rationale", "limitations",
    "residual_destination", "run_refs", "selection_rule_declared_at",
)
EXP1_DECISIONS = frozenset({"PROMOTE", "RETAIN_INCUMBENT", "REJECT", "HOLD", "INCONCLUSIVE", "NOT_MEASURABLE"})

_TOKEN = re.compile(r"^[A-Za-z0-9_.:@/+-]{1,200}$")
_RUN_ID = re.compile(r"^run_(?:[0-9A-HJKMNP-TV-Z]{26}|[0-9a-f]{32})$")
_WORKFLOW = re.compile(r"^[a-z0-9_]{1,64}$")
_STAGE = re.compile(r"^[a-z0-9_.]{1,64}$")


class FreeTextRefused(ValueError):
    """An RE-1 attribute carried a string that is neither a token nor an IDENT-1 identity."""


class ConformanceError(ValueError):
    """A record does not conform to the frozen MAO-P2-GD field lists."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_run_id() -> str:
    return "run_" + secrets.token_hex(16)


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _check_scalar(value: Any, where: str) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        return
    if isinstance(value, str):
        if _TOKEN.match(value) or is_identity(value):
            return
        raise FreeTextRefused(f"{where}: free text refused (not a token or IDENT-1 identity)")
    raise FreeTextRefused(f"{where}: unsupported attribute type {type(value).__name__}")


def check_attrs(attrs: Mapping[str, Any]) -> None:
    """Raise unless *attrs* is flat and content-free (RE-1 content_rule)."""
    for key, value in attrs.items():
        if not _TOKEN.match(key):
            raise FreeTextRefused(f"attribute name {key!r} is not a token")
        if isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, Mapping):
                    for k2, v2 in item.items():
                        if not _TOKEN.match(k2):
                            raise FreeTextRefused(f"{key}[{i}]: key {k2!r} is not a token")
                        if isinstance(v2, list):
                            for j, x in enumerate(v2):
                                _check_scalar(x, f"{key}[{i}].{k2}[{j}]")
                        else:
                            _check_scalar(v2, f"{key}[{i}].{k2}")
                else:
                    _check_scalar(item, f"{key}[{i}]")
        elif isinstance(value, Mapping):
            raise FreeTextRefused(f"{key}: nested maps are not flat attributes")
        else:
            _check_scalar(value, key)


def git_code() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip())
    return {"git_sha": sha, "dirty": dirty}


def environment(torch_threads: int | None = None) -> dict[str, Any]:
    import os

    if torch_threads is None:
        try:
            import torch

            torch_threads = int(torch.get_num_threads())
        except Exception:  # pragma: no cover - torch is installed in this project
            torch_threads = 0
    return {
        "device": "cpu",
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "torch_num_threads": int(torch_threads),
        "python": platform.python_version(),
        "platform": sys.platform,
        "host_class": "dev-workstation-12c-cpu",
    }


def validate_header(header: Mapping[str, Any]) -> None:
    missing = [k for k in HEADER_REQUIRED if k not in header]
    if missing:
        raise ConformanceError(f"RunHeader missing {missing}")
    extra = set(header) - set(HEADER_REQUIRED) - set(HEADER_OPTIONAL)
    if extra:
        raise ConformanceError(f"RunHeader has undeclared fields {sorted(extra)}")
    if header["schema"] != RE1_SCHEMA:
        raise ConformanceError("RunHeader schema mismatch")
    if not _RUN_ID.match(str(header["run_id"])):
        raise ConformanceError("run_id must be 'run_' + 26-char ULID or 32-hex")
    if header["kind"] not in RUN_KINDS:
        raise ConformanceError(f"kind {header['kind']!r} not in {sorted(RUN_KINDS)}")
    if not _WORKFLOW.match(str(header["workflow"])):
        raise ConformanceError("workflow must be a token")
    code = header["code"]
    if not (isinstance(code, Mapping) and re.fullmatch(r"[0-9a-f]{40}", str(code.get("git_sha", "")))
            and isinstance(code.get("dirty"), bool)):
        raise ConformanceError("code must be {git_sha: 40-hex, dirty: bool}")
    env = header["environment"]
    if not isinstance(env, Mapping) or any(k not in env for k in ENVIRONMENT_REQUIRED):
        raise ConformanceError(f"environment must carry {ENVIRONMENT_REQUIRED}")
    ids = header["identities"]
    if not isinstance(ids, Mapping):
        raise ConformanceError("identities must be a map")
    for key, value in ids.items():
        values = value if isinstance(value, list) else [value]
        for v in values:
            if not (isinstance(v, str) and is_identity(v)):
                raise ConformanceError(f"identities.{key}: {v!r} is not an IDENT-1 identity")
    if "experiment_id" in header and not is_identity(str(header["experiment_id"])):
        raise ConformanceError("experiment_id must be an IDENT-1 experiment identity")


def validate_event(event: Mapping[str, Any], run_id: str, expected_seq: int) -> None:
    missing = [k for k in EVENT_REQUIRED if k not in event]
    if missing:
        raise ConformanceError(f"Event missing {missing}")
    extra = set(event) - {"run_id", "seq", "ts", "type", "stage_id", "attrs"}
    if extra:
        raise ConformanceError(f"Event has undeclared fields {sorted(extra)}")
    if event["run_id"] != run_id:
        raise ConformanceError("event run_id differs from its header")
    if event["seq"] != expected_seq:
        raise ConformanceError(f"seq must be {expected_seq} (strictly increasing, no gaps)")
    if event["type"] not in EVENT_TYPES:
        raise ConformanceError(f"event type {event['type']!r} is outside the closed vocabulary")
    if "stage_id" in event and not _STAGE.match(str(event["stage_id"])):
        raise ConformanceError("stage_id must be a token")
    check_attrs(event.get("attrs", {}))
    if event["type"] == "run.completed" and event.get("attrs", {}).get("terminal_state") not in TERMINAL_STATES:
        raise ConformanceError("run.completed needs attrs.terminal_state")


class RunWriter:
    """Append-only RE-1 JSONL writer: line 1 RunHeader, then Events ordered by seq."""

    def __init__(self, path: Path, header: Mapping[str, Any]) -> None:
        validate_header(header)
        self.path = path
        self.run_id = str(header["run_id"])
        self._seq = 0
        self._closed = False
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise ConformanceError(f"run file exists (append-only, never rewritten): {path}")
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(canonical(dict(header)) + "\n")

    def emit(self, type_: str, attrs: Mapping[str, Any] | None = None, stage_id: str | None = None) -> None:
        if self._closed:
            raise ConformanceError("run already terminated")
        event: dict[str, Any] = {"run_id": self.run_id, "seq": self._seq + 1, "ts": utc_now(), "type": type_}
        if stage_id is not None:
            event["stage_id"] = stage_id
        if attrs:
            event["attrs"] = dict(attrs)
        validate_event(event, self.run_id, self._seq + 1)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(canonical(event) + "\n")
        self._seq += 1
        if type_ in ("run.completed", "run.failed", "run.cancelled"):
            self._closed = True


def make_header(*, workflow: str, identities: Mapping[str, Any], contract_ref: str | None = None,
                experiment_id: str | None = None, kind: str = "benchmark",
                torch_threads: int | None = None, run_id: str | None = None) -> dict[str, Any]:
    header: dict[str, Any] = {
        "schema": RE1_SCHEMA,
        "run_id": run_id or new_run_id(),
        "kind": kind,
        "workflow": workflow,
        "started_at": utc_now(),
        "code": git_code(),
        "environment": environment(torch_threads),
        "identities": dict(identities),
    }
    if contract_ref:
        header["contract_ref"] = contract_ref
    if experiment_id:
        header["experiment_id"] = experiment_id
    return header


def validate_run_file(path: Path) -> dict[str, Any]:
    """Re-read a run file and check every line. Returns the header."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ConformanceError("empty run file")
    header = json.loads(lines[0])
    validate_header(header)
    for n, line in enumerate(lines[1:], start=1):
        if canonical(json.loads(line)) != line:
            raise ConformanceError(f"line {n + 1} is not canonical JSON")
        validate_event(json.loads(line), header["run_id"], n)
    return header


def validate_experiment(record: Mapping[str, Any]) -> None:
    missing = [k for k in EXP1_REQUIRED if k not in record]
    if missing:
        raise ConformanceError(f"EXP-1 record missing {missing}")
    if record.get("schema") != EXP1_SCHEMA:
        raise ConformanceError("EXP-1 schema mismatch")
    if record["decision"] not in EXP1_DECISIONS:
        raise ConformanceError(f"decision {record['decision']!r} not in {sorted(EXP1_DECISIONS)}")
    for key in ("experiment_id", "dataset"):
        if not is_identity(str(record[key])):
            raise ConformanceError(f"{key} must be an IDENT-1 identity")
    if "/" not in str(record["dataset"]).split("#", 1)[-1]:
        raise ConformanceError("dataset identity must include its split")
    candidates = record["candidates"]
    if not isinstance(candidates, Sequence) or not candidates:
        raise ConformanceError("candidates must be a non-empty IDENT-1 list (incumbent first)")
    for c in candidates:
        if not is_identity(str(c)):
            raise ConformanceError(f"candidate {c!r} is not an IDENT-1 identity")
    for ref in record["run_refs"]:
        if not (isinstance(ref, str) and ref.startswith("run:") and is_identity(ref)):
            raise ConformanceError(f"run_ref {ref!r} is not an IDENT-1 run identity")
    if not re.fullmatch(r"[0-9a-f]{40}", str(record["code_sha"])):
        raise ConformanceError("code_sha must be 40-hex")
    if not isinstance(record["metrics"], Mapping):
        raise ConformanceError("metrics must be a map (per candidate, per split)")


def write_experiment(path: Path, record: Mapping[str, Any]) -> None:
    body = {"schema": EXP1_SCHEMA, **record}
    validate_experiment(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                    newline="\n")


__all__ = [
    "EXP1_SCHEMA", "RE1_SCHEMA", "ConformanceError", "FreeTextRefused", "IdentityError", "RunWriter",
    "canonical", "check_attrs", "environment", "git_code", "make_header", "new_run_id", "utc_now",
    "validate_event", "validate_experiment", "validate_header", "validate_run_file", "write_experiment",
]
