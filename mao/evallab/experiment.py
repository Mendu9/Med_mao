"""EXP-1: the experiment record / Evaluation Lab result manifest (``mao.evallab.experiment/1.0.0``).

Every experiment the Lab runs or imports is one of these records. :func:`validate` refuses a record
that lacks a required field, carries an identity that is not IDENT-1, reports a metric without its
uncertainty, or decides PROMOTE without the Promotion rules' evidence (02_IMPLEMENTATION_PLAN
"Promotion rules"): held-out evidence against the incumbent (a BETTER held-out verdict and no
WORSE), a Pareto analysis with the candidate on the front, a rollback path, and the retained
trust/safety regression green. Newer, larger or more complex is never a reason, and in W9 a PROMOTE
is only ever a *proposal*: ``promotion.state`` must be ``PROPOSED`` and it is applied, if at all, by
the Group-D Join after control-plane authorization.

Imported records (``origin: import``) come from history that predates EXP-1; a field the source
never recorded is written as the explicit sentinel ``NOT_IN_SOURCE`` - never guessed - and the
record carries the pinned source it was parsed from.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from mao.evallab.identity import (
    IdentityError,
    parse,
    parse_component,
    parse_dataset,
    parse_decision,
    parse_experiment,
    parse_run,
)

EXPERIMENT_SCHEMA = "mao.evallab.experiment/1.0.0"
DECISIONS = frozenset({"PROMOTE", "RETAIN_INCUMBENT", "REJECT", "HOLD", "INCONCLUSIVE", "NOT_MEASURABLE"})
REQUIRED = (
    "experiment_id", "arena", "question", "dataset", "candidates", "manifests", "code_sha", "environment",
    "metrics", "latency_resources_cost", "decision", "rationale", "limitations", "residual_destination",
    "run_refs", "selection_rule_declared_at",
)
NOT_IN_SOURCE = "NOT_IN_SOURCE"
IMPORT_MAY_BE_ABSENT = frozenset({"code_sha", "environment", "run_refs", "selection_rule_declared_at", "manifests",
                                  "latency_resources_cost", "dataset", "question"})
ENVIRONMENT_KEYS = ("device", "omp_num_threads", "torch_num_threads", "python", "platform", "host_class")
PROMOTION_STATE_IN_WAVE = "PROPOSED"
_SHA40 = re.compile(r"\A[0-9a-f]{40}\Z")
_SHA64 = re.compile(r"\A[0-9a-f]{64}\Z")
_RFC3339 = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})\Z")


class ExperimentError(ValueError):
    """An EXP-1 record is refused."""


def _absent(value: object) -> bool:
    return value == NOT_IN_SOURCE


def _problems_identity(value: object, where: str, parser: Any = parse) -> list[str]:
    try:
        parser(value)
    except IdentityError as exc:
        return [f"{where}: {exc}"]
    return []


def _metric_problems(metrics: object, origin: str) -> list[str]:
    if not isinstance(metrics, Mapping) or not metrics:
        return ["metrics must be a non-empty mapping candidate -> split -> metric"]
    problems: list[str] = []
    for cand, splits in metrics.items():
        if not isinstance(splits, Mapping):
            problems.append(f"metrics[{cand}] must map split -> metrics")
            continue
        for split, values in splits.items():
            if not isinstance(values, Mapping):
                problems.append(f"metrics[{cand}][{split}] must map metric -> value")
                continue
            if origin == "native":
                for name, v in values.items():
                    if not (isinstance(v, Mapping) and ("ci95" in v or "interval" in v) and "n" in v):
                        problems.append(f"metrics[{cand}][{split}][{name}] lacks its uncertainty (ci95 and n)")
    return problems


def _promotion_problems(record: Mapping[str, Any]) -> list[str]:
    promo = record.get("promotion")
    if not isinstance(promo, Mapping):
        return ["PROMOTE without a promotion block (held-out evidence, Pareto, rollback, trust regression)"]
    problems: list[str] = []
    if promo.get("state") != PROMOTION_STATE_IN_WAVE:
        problems.append(f"promotion.state must be {PROMOTION_STATE_IN_WAVE!r}: a wave proposes, the Join applies")
    held = promo.get("held_out_evidence")
    verdicts = [str(d.get("verdict")) for d in held] if isinstance(held, list) else []
    if not verdicts or "better" not in verdicts:
        problems.append("PROMOTE needs held-out evidence with a BETTER verdict vs the incumbent")
    if "worse" in verdicts:
        problems.append("PROMOTE with a held-out WORSE verdict is refused")
    if isinstance(held, list) and any(str(d.get("split")) != "held_out" for d in held):
        problems.append("held_out_evidence must be held-out deltas only")
    front = (promo.get("pareto") or {}).get("front") if isinstance(promo.get("pareto"), Mapping) else None
    candidates = record.get("candidates") or []
    if not front:
        problems.append("PROMOTE needs a Pareto analysis")
    elif len(candidates) > 1 and candidates[1] not in front and promo.get("candidate") not in front:
        problems.append("the promoted candidate is not on the Pareto front")
    rollback = promo.get("rollback")
    if not rollback or (isinstance(rollback, str) and _problems_identity(rollback, "promotion.rollback")):
        problems.append("PROMOTE needs a rollback identity (the incumbent)")
    if promo.get("trust_safety_regression_green") is not True:
        problems.append("PROMOTE needs the retained trust/safety regression green")
    if promo.get("replicated") is not True:
        problems.append("PROMOTE needs the declared replication to hold")
    return problems


def problems(record: Mapping[str, Any]) -> list[str]:
    """Every reason *record* is not a valid EXP-1 record (empty = valid)."""
    out: list[str] = []
    if record.get("schema") != EXPERIMENT_SCHEMA:
        out.append(f"schema must be {EXPERIMENT_SCHEMA}")
    origin = record.get("origin", "native")
    if origin not in ("native", "import"):
        out.append("origin must be 'native' or 'import'")
    for field in REQUIRED:
        if field not in record or record[field] is None or record[field] == "" or record[field] == []:
            if not (field in ("limitations", "run_refs") and origin == "import" and field in record):
                out.append(f"missing required field {field!r}")
    if out:
        return out
    if origin == "native":
        absent = [f for f in REQUIRED if _absent(record[f])]
        if absent:
            out.append(f"a native record cannot mark {absent} {NOT_IN_SOURCE}")
    else:
        bad = [f for f in REQUIRED if _absent(record[f]) and f not in IMPORT_MAY_BE_ABSENT]
        if bad:
            out.append(f"an imported record cannot mark {bad} {NOT_IN_SOURCE}")
        if not record.get("sources"):
            out.append("an imported record must carry its pinned sources")
    exp = None
    try:
        exp = parse_experiment(record["experiment_id"])
    except IdentityError as exc:
        out.append(f"experiment_id: {exc}")
    if exp is not None and exp.arena != record["arena"]:
        out.append(f"experiment arena {exp.arena!r} != record arena {record['arena']!r}")
    if not _absent(record["dataset"]):
        dataset_problems = _problems_identity(record["dataset"], "dataset", parse_dataset)
        out += dataset_problems
        if not dataset_problems and origin == "native" and parse_dataset(record["dataset"]).split is None:
            out.append("dataset must name the deciding split (IDENT-1 '/<split>')")
    cands = record["candidates"]
    if not isinstance(cands, list) or not cands:
        out.append("candidates must be a non-empty list, incumbent first")
    elif origin == "native":
        for i, c in enumerate(cands):
            out += _problems_identity(c, f"candidates[{i}]")
    if not _absent(record["manifests"]):
        if not isinstance(record["manifests"], Mapping):
            out.append("manifests must map name -> IDENT-1 identity or C6 sha256")
        else:
            for name, value in record["manifests"].items():
                if not (isinstance(value, str) and (_SHA64.match(value) or not _problems_identity(value, name))):
                    out.append(f"manifests.{name}: {value!r} is neither IDENT-1 nor a 64-hex checksum")
    if not _absent(record["code_sha"]) and not _SHA40.match(str(record["code_sha"])):
        out.append("code_sha must be 40 hex")
    if not _absent(record["environment"]):
        env = record["environment"]
        if not isinstance(env, Mapping) or [k for k in ENVIRONMENT_KEYS if k not in env]:
            out.append(f"environment must carry {list(ENVIRONMENT_KEYS)}")
    out += _metric_problems(record["metrics"], origin)
    if not _absent(record["latency_resources_cost"]) and not isinstance(record["latency_resources_cost"], Mapping):
        out.append("latency_resources_cost must be a mapping (or a declared deferral)")
    if record["decision"] not in DECISIONS:
        out.append(f"decision {record['decision']!r} is not one of {sorted(DECISIONS)}")
    if not str(record["rationale"]).strip():
        out.append("rationale is empty")
    if not isinstance(record["limitations"], list) or (origin == "native" and not record["limitations"]):
        out.append("limitations must be a non-empty list")
    if not str(record["residual_destination"]).strip():
        out.append("residual_destination is empty")
    if not _absent(record["run_refs"]):
        refs = record["run_refs"]
        if not isinstance(refs, list) or (origin == "native" and not refs):
            out.append("run_refs must list the RE-1 runs")
        else:
            for i, r in enumerate(refs):
                out += _problems_identity(r, f"run_refs[{i}]", parse_run)
    declared = str(record["selection_rule_declared_at"])
    if not _absent(declared) and not (_SHA40.match(declared) or _RFC3339.match(declared)):
        out.append("selection_rule_declared_at must be a 40-hex git sha or an RFC 3339 timestamp")
    if record["decision"] == "PROMOTE":
        out += _promotion_problems(record)
    for ref in record.get("decision_refs") or []:
        out += _problems_identity(ref, "decision_refs", parse_decision)
    return out


def validate(record: Mapping[str, Any]) -> Mapping[str, Any]:
    found = problems(record)
    if found:
        raise ExperimentError(f"EXP-1 record {record.get('experiment_id')!r} refused: " + "; ".join(found))
    return record


def incumbent_package_identity(record: Mapping[str, Any]) -> str:
    """The first candidate, checked to be the promoted retrieval package (retrieval arenas)."""
    first = record["candidates"][0]
    parse_component(first)
    return str(first)


__all__ = [
    "DECISIONS",
    "EXPERIMENT_SCHEMA",
    "IMPORT_MAY_BE_ABSENT",
    "NOT_IN_SOURCE",
    "PROMOTION_STATE_IN_WAVE",
    "REQUIRED",
    "ExperimentError",
    "incumbent_package_identity",
    "problems",
    "validate",
]
