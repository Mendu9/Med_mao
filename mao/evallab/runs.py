"""A private RE-1 conformance writer (resolution R4): W9's run files, written at the DATA level.

RE-1 (``mao.observability.run_event/1.0.0``) is implemented by W10; until the Group-D Join, W9 does
not import it. This module writes the same JSONL shape - line 1 the RunHeader, then Event lines in
``seq`` order, canonical JSON (sort_keys, compact), UTF-8, append-only - so the W10 reader loads the
files unchanged. It enforces the parts of the frozen spec a writer is responsible for:

* the closed event vocabulary and the required header/event fields;
* ``seq`` from 1, strictly increasing, no gaps;
* the **content rule**: every string value is a token (``[A-Za-z0-9_.:@/+-]{1,200}``) or an IDENT-1
  identity. Free text - a question, a passage, an answer - cannot be written; the writer raises.
"""
from __future__ import annotations

import json
import os
import platform
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mao.evallab.canonical import canonical_json
from mao.evallab.identity import is_identity

RE1_SCHEMA = "mao.observability.run_event/1.0.0"
RUN_KINDS = frozenset({"request", "benchmark", "experiment", "evaluation", "replay"})
EVENT_TYPES = frozenset({
    "run.started", "route.selected", "rewrite.produced", "model.called", "tool.called", "retrieval.started",
    "retrieval.completed", "fusion.completed", "expansion.applied", "rerank.completed", "evidence.selected",
    "cache.hit", "cache.miss", "retry", "fallback", "repair", "verification.completed", "checkpoint.written",
    "cost.updated", "run.completed", "run.failed", "run.cancelled",
})
TERMINAL_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "NEEDS_HUMAN"})
HEADER_REQUIRED = ("schema", "run_id", "kind", "workflow", "started_at", "code", "environment", "identities")
ENVIRONMENT_REQUIRED = ("device", "omp_num_threads", "torch_num_threads", "python", "platform", "host_class")
_TOKEN = re.compile(r"\A[A-Za-z0-9_.:@/+-]{1,200}\Z")
_RUN_ID = re.compile(r"\A(run_[0-9A-HJKMNP-TV-Z]{26}|[0-9a-f]{32})\Z")
_SHA40 = re.compile(r"\A[0-9a-f]{40}\Z")


class ContentRuleError(ValueError):
    """An attribute value is free text (not a token, not an IDENT-1 identity) or not a permitted type."""


class RunFileError(ValueError):
    """A run file does not conform to RE-1."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_run_id() -> str:
    return uuid.uuid4().hex


def _check_scalar(value: object, where: str) -> None:
    if isinstance(value, bool) or value is None:
        if value is None:
            raise ContentRuleError(f"{where}: null is not a permitted attribute value")
        return
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value != value:
            raise ContentRuleError(f"{where}: NaN is not a permitted attribute value")
        return
    if isinstance(value, str):
        if _TOKEN.match(value) or is_identity(value):
            return
        raise ContentRuleError(f"{where}: {value[:40]!r} is free text, not a token or IDENT-1 identity")
    raise ContentRuleError(f"{where}: {type(value).__name__} is not a permitted attribute type")


def check_attrs(attrs: Mapping[str, object]) -> None:
    """Enforce the RE-1 content rule on one event's attrs (flat map; lists of scalars or flat maps)."""
    for key, value in attrs.items():
        if not _TOKEN.match(str(key)):
            raise ContentRuleError(f"attribute key {key!r} is not a token")
        if isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, Mapping):
                    for k, v in item.items():
                        if not _TOKEN.match(str(k)):
                            raise ContentRuleError(f"{key}[{i}] key {k!r} is not a token")
                        _check_scalar(v, f"{key}[{i}].{k}")
                else:
                    _check_scalar(item, f"{key}[{i}]")
        else:
            _check_scalar(value, key)


def environment(host_class: str = "win-cpu-12c") -> dict[str, Any]:
    """The RunHeader environment block; thread counts are always present (W7-R5)."""
    try:
        import torch

        torch_threads = int(torch.get_num_threads())
    except Exception:  # pragma: no cover - torch is a runtime dependency here
        torch_threads = 0
    return {
        "device": "cpu", "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "torch_num_threads": torch_threads, "python": platform.python_version(),
        "platform": sys.platform, "host_class": host_class,
    }


class RunWriter:
    """Append-only writer of one RE-1 run file."""

    def __init__(self, path: Path, *, kind: str, workflow: str, git_sha: str, dirty: bool,
                 identities: Mapping[str, object], environment_block: Mapping[str, Any],
                 run_id: str | None = None, parent_run_id: str | None = None, contract_ref: str | None = None,
                 experiment_id: str | None = None, started_at: str | None = None) -> None:
        self.run_id = run_id or new_run_id()
        if not _RUN_ID.match(self.run_id):
            raise RunFileError(f"run_id {self.run_id!r} is not 'run_'+ULID or 32 hex")
        if kind not in RUN_KINDS:
            raise RunFileError(f"run kind {kind!r} is not one of {sorted(RUN_KINDS)}")
        if not _SHA40.match(git_sha):
            raise RunFileError("code.git_sha must be 40 hex")
        missing = [k for k in ENVIRONMENT_REQUIRED if k not in environment_block]
        if missing:
            raise RunFileError(f"environment lacks {missing}")
        for name, value in identities.items():
            values = value if isinstance(value, list) else [value]
            for v in values:
                if not is_identity(v):
                    raise RunFileError(f"identities.{name}: {v!r} is not an IDENT-1 identity")
        if experiment_id is not None and not is_identity(experiment_id):
            raise RunFileError(f"experiment_id {experiment_id!r} is not an IDENT-1 identity")
        self.path = path
        self._seq = 0
        header: dict[str, Any] = {
            "schema": RE1_SCHEMA, "run_id": self.run_id, "kind": kind, "workflow": workflow,
            "started_at": started_at or utc_now(), "code": {"git_sha": git_sha, "dirty": bool(dirty)},
            "environment": dict(environment_block), "identities": dict(identities),
        }
        if not _TOKEN.match(workflow):
            raise RunFileError(f"workflow {workflow!r} is not a token")
        for key, value in (("parent_run_id", parent_run_id), ("contract_ref", contract_ref),
                           ("experiment_id", experiment_id)):
            if value is not None:
                header[key] = value
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise RunFileError(f"{path} exists; run files are append-only and never overwritten")
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(canonical_json(header) + "\n")
        self.event("run.started", {})

    def event(self, type_: str, attrs: Mapping[str, object], *, stage_id: str | None = None,
              ts: str | None = None) -> int:
        if type_ not in EVENT_TYPES:
            raise RunFileError(f"event type {type_!r} is not in the RE-1 vocabulary")
        check_attrs(attrs)
        if stage_id is not None and not _TOKEN.match(stage_id):
            raise ContentRuleError(f"stage_id {stage_id!r} is not a token")
        self._seq += 1
        line: dict[str, Any] = {"run_id": self.run_id, "seq": self._seq, "ts": ts or utc_now(), "type": type_,
                                "attrs": dict(attrs)}
        if stage_id is not None:
            line["stage_id"] = stage_id
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(canonical_json(line) + "\n")
        return self._seq

    def complete(self, terminal_state: str = "SUCCEEDED", latency_ms: float = 0.0, *,
                 timing_valid: bool = False) -> str:
        """Close the run. Wall time outside the Join's serial measurement window is recorded with
        ``timing_valid: false`` (S1): it is a trace of what happened, never a citable latency."""
        if terminal_state not in TERMINAL_STATES:
            raise RunFileError(f"terminal_state {terminal_state!r} is not one of {sorted(TERMINAL_STATES)}")
        self.event("run.completed", {"terminal_state": terminal_state, "latency_ms": float(latency_ms),
                                     "timing_valid": bool(timing_valid)})
        return f"run:{self.run_id}"


def read_run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and validate one run file (header + events)."""
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise RunFileError(f"{path} is empty")
    header, events = lines[0], lines[1:]
    missing = [k for k in HEADER_REQUIRED if k not in header]
    if missing or header.get("schema") != RE1_SCHEMA:
        raise RunFileError(f"{path}: header missing {missing} or wrong schema")
    for expected, event in enumerate(events, start=1):
        if event.get("seq") != expected or event.get("run_id") != header["run_id"]:
            raise RunFileError(f"{path}: event seq {event.get('seq')} (expected {expected}) or run_id mismatch")
        if event.get("type") not in EVENT_TYPES:
            raise RunFileError(f"{path}: event type {event.get('type')!r} outside the vocabulary")
        check_attrs(event.get("attrs") or {})
    return header, events


def ranked_results(doc_ids: Sequence[str], scores: Sequence[float] | None = None, *, k: int = 10,
                   scale: str = "arm_score") -> list[dict[str, object]]:
    """A ``results`` attribute for retrieval/rerank events: doc_id, rank, raw_score, score_scale."""
    out: list[dict[str, object]] = []
    for i, doc in enumerate(list(doc_ids)[:k]):
        item: dict[str, object] = {"doc_id": doc, "rank": i + 1, "score_scale": scale}
        if scores is not None:
            item["raw_score"] = float(scores[i])
        out.append(item)
    return out


__all__ = [
    "EVENT_TYPES",
    "RE1_SCHEMA",
    "RUN_KINDS",
    "ContentRuleError",
    "RunFileError",
    "RunWriter",
    "check_attrs",
    "environment",
    "new_run_id",
    "ranked_results",
    "read_run",
    "utc_now",
]
