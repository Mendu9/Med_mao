"""W8 harness: run one arm over one role split, record RE-1 events, score, compose escalation.

Tracked outputs are content-free (labels, offsets, sentence indices, counts,
tokens, cost). Model answer text is kept only in the artifact cache
(``<cache>/w8/raw/...``), which also makes a hosted arm resumable after an
infrastructure abort without re-calling items it already has.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mao.benchmarks.static_router import metrics as M
from mao.benchmarks.static_router.arms import CLINICAL_CUES, Arm, ModelArm, Output, route_floor
from mao.benchmarks.static_router.records import RunWriter, make_header
from mao.benchmarks.static_router.spec import (
    CONTRACT_REF,
    HOSTED_ABORT_AFTER_CONSECUTIVE_FAILURES,
    ROLES,
    ROUTE_LABELS,
)


class ArmAborted(RuntimeError):
    """Consecutive provider failures reached the declared abort threshold (F4 infrastructure)."""


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _load_raw(path: Path) -> dict[str, dict[str, Any]]:
    """Items to RESUME: the latest cached row per item, only where the provider answered.

    A cached provider failure (e.g. a 429 that aborted the arm) is never resumed: an
    infrastructure re-run must re-call it, not bake the failure into the result.
    """
    done: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["item_id"]] = row
    return {k: v for k, v in done.items() if v["record"].get("provider_ok", True)}


def _output_from(row: Mapping[str, Any]) -> Output:
    rec = dict(row["record"])
    value = rec.pop("value")
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = [tuple(v) for v in value]
    return Output(value=value, raw=row.get("raw", ""), **rec)


def run_arm(role: str, arm: Arm, items: Sequence[Mapping[str, Any]], split: str, *, dataset_identity: str,
            runs_dir: Path, raw_dir: Path, torch_threads: int | None = None,
            on_item: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Run *arm* over the *split* items of *role*; returns content-free per-item records + run id."""
    selected = [i for i in items if i["split"] == split]
    header = make_header(workflow="router_bench", identities={"component_or_model": arm.identity(),
                                                               "dataset": dataset_identity},
                         contract_ref=CONTRACT_REF, torch_threads=torch_threads)
    run_path = runs_dir / role.lower() / arm.arm_id.lower() / split / f"{header['run_id']}.jsonl"
    writer = RunWriter(run_path, header)
    writer.emit("run.started", {"role": role, "arm": arm.arm_id, "split": split, "n_items": len(selected)})
    raw_path = raw_dir / role.lower() / arm.arm_id.lower() / f"{split}.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_raw(raw_path) if isinstance(arm, ModelArm) else {}
    results: list[dict[str, Any]] = []
    totals = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "calls": 0}
    consecutive_failures = 0
    for n, item in enumerate(selected, 1):
        floor = route_floor(item["query"]) if role == "ROUTE" else None
        resumed = item["item_id"] in done
        if floor is not None:
            out = Output(floor, floor=floor)
        elif resumed:
            out = _output_from(done[item["item_id"]])
        else:
            out = arm.predict(item)
            if isinstance(arm, ModelArm):
                with raw_path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(_canon({"item_id": item["item_id"], "raw": out.raw, "record": out.record()}) + "\n")
        if isinstance(arm, ModelArm) and floor is None:
            writer.emit("model.called", {
                "role": role, "model": arm.identity(), "item_id": item["item_id"],
                "input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                "cost_usd": round(out.cost_usd, 10), "structured_ok": bool(out.valid), "truncated": bool(out.truncated),
                "attempt": 1, "calls": out.calls, "provider_ok": bool(out.provider_ok), "resumed": resumed,
            }, stage_id=role.lower())
            if not out.provider_ok and not resumed:
                consecutive_failures += 1
                writer.emit("retry", {"failure_class": "F4", "attempt": 0, "target": "none_harness_does_not_retry"})
            else:
                consecutive_failures = 0
        if role == "ROUTE":
            writer.emit("route.selected", {"route": str(out.value), "router_id": arm.identity(),
                                           "deterministic": floor is not None or not isinstance(arm, ModelArm),
                                           "escalated": bool(out.router_failed), "item_id": item["item_id"],
                                           "floor": floor or "none"}, stage_id="route")
        elif role == "VERIFY":
            writer.emit("verification.completed", {"verifier_id": arm.identity(), "level": "support_check",
                                                   "passed": out.value == "yes", "item_id": item["item_id"]},
                        stage_id="verify")
        elif role == "EVIDENCE":
            writer.emit("evidence.selected", {"n_items": len(out.value or []), "item_id": item["item_id"],
                                              "sources": ["w7s1_passage"]}, stage_id="select")
        elif role == "REWRITE":
            writer.emit("rewrite.produced", {"rewrite_kind": arm.arm_id.lower(), "n_variants": 1,
                                             "rewriter_id": arm.identity(), "item_id": item["item_id"]},
                        stage_id="rewrite")
        for k in totals:
            totals[k] += getattr(out, k)
        record = out.record()
        if role == "REWRITE":
            record["value_sha256"] = hashlib.sha256(str(out.value).encode("utf-8")).hexdigest() if out.value else None
            record["value"] = None  # the rewrite text stays in the artifact cache
            if not isinstance(arm, ModelArm):
                with raw_path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(_canon({"item_id": item["item_id"], "raw": str(out.value),
                                         "record": out.record()}) + "\n")
        results.append({"item_id": item["item_id"], **record})
        if on_item:
            on_item(n, len(selected))
        if consecutive_failures >= HOSTED_ABORT_AFTER_CONSECUTIVE_FAILURES:
            writer.emit("run.failed", {"failure_class": "F4", "reason_token": "consecutive_provider_failures"})
            raise ArmAborted(f"{role}/{arm.arm_id}/{split}: {consecutive_failures} consecutive provider failures")
    writer.emit("cost.updated", {"cost_usd_total": round(totals["cost_usd"], 10),
                                 "input_tokens_total": totals["input_tokens"],
                                 "output_tokens_total": totals["output_tokens"]})
    # No latency_ms: latency is measured only in the Join's serial measurement window (S1).
    writer.emit("run.completed", {"terminal_state": "SUCCEEDED", "n_items": len(selected)})
    return {"run_id": header["run_id"], "run_file": run_path.as_posix(), "split": split, "items": results,
            "totals": totals}


# --------------------------------------------------------------------------- payloads and summaries


def payloads(role: str, gold_by_id: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> list[Any]:
    """Per-item payloads for the role's metric functions, in item order."""
    out: list[Any] = []
    for rec in records:
        gold = gold_by_id[rec["item_id"]]
        value = rec.get("value")
        if role in ("ROUTE", "VERIFY"):
            out.append((gold, value if rec.get("valid", True) or role == "ROUTE" else None))
        elif role == "EXTRACT":
            pred = [tuple(v) for v in (value or [])] if rec.get("valid", True) else []
            out.append(M.span_counts([tuple(g) for g in gold], pred))
        elif role == "EVIDENCE":
            out.append(M.sentence_counts(gold, value if rec.get("valid", True) else []))
        else:
            out.append(value)
    return out


def stat_for(role: str, metric: str) -> Callable[[Sequence[Any]], float]:
    if role == "ROUTE":
        if metric == "macro_f1":
            return lambda p: M.macro_f1([g for g, _ in p], [x for _, x in p], ROUTE_LABELS)
        if metric == "accuracy":
            return lambda p: M.accuracy([g for g, _ in p], [x for _, x in p])
        if metric == "clinical_recall":
            return lambda p: M.recall_of("clinical", [g for g, _ in p], [x for _, x in p])
    if role == "VERIFY":
        if metric == "macro_f1":
            return lambda p: M.macro_f1([g for g, _ in p], [x for _, x in p], ("yes", "no"))
        if metric == "accuracy":
            return lambda p: M.accuracy([g for g, _ in p], [x for _, x in p])
        if metric == "false_support_rate":
            return lambda p: (sum(1 for g, x in p if g == "no" and x == "yes") / max(1, sum(1 for g, _ in p if g == "no")))
    if role == "EXTRACT":
        return lambda p: M.extract_metrics(p)[metric]
    if role == "EVIDENCE":
        return lambda p: M.evidence_metrics(p)[metric]
    if role == "REWRITE":
        return lambda p: (sum(x[metric] for x in p) / len(p)) if p else 0.0
    raise KeyError((role, metric))


def summarise(role: str, gold_by_id: Mapping[str, Any], records: Sequence[Mapping[str, Any]],
              key: str) -> dict[str, Any]:
    """Quality with bootstrap CIs, validity, failure/fallback, tokens and cost for one arm on one split."""
    spec = ROLES[role]
    n = len(records)
    pl = payloads(role, gold_by_id, records)
    summary: dict[str, Any] = {"n": n}
    # REWRITE quality is downstream-only (M8D, through the frozen package); here only reliability/cost.
    for metric in (spec.primary_metric, *spec.secondary_metrics) if role != "REWRITE" else ():
        if role == "EVIDENCE" and metric == "verbatim_validity":
            continue
        stat = stat_for(role, metric)
        summary[metric] = stat(pl) if pl else 0.0
        summary[f"{metric}_ci95"] = list(M.bootstrap_ci(pl, stat, key=f"{key}:{metric}")) if pl else [0.0, 0.0]
    model_items = [r for r in records if r.get("floor") is None]
    summary["structured_validity"] = (sum(1 for r in model_items if r.get("valid", True)) / len(model_items)
                                      if model_items else 1.0)
    summary["provider_failure_rate"] = (sum(1 for r in model_items if not r.get("provider_ok", True)) / len(model_items)
                                        if model_items else 0.0)
    summary["fallback_rate"] = (sum(1 for r in model_items if r.get("router_failed") or not r.get("valid", True))
                                / len(model_items) if model_items else 0.0)
    summary["floor_decided"] = sum(1 for r in records if r.get("floor"))
    summary["truncated"] = sum(1 for r in records if r.get("truncated"))
    taxonomy: dict[str, int] = {}
    for r in model_items:
        if not r.get("valid", True):
            taxonomy[r.get("reason", "unknown")] = taxonomy.get(r.get("reason", "unknown"), 0) + 1
    summary["failure_taxonomy"] = taxonomy
    for k in ("input_tokens", "output_tokens", "calls"):
        summary[k] = int(sum(int(r.get(k, 0)) for r in records))
    summary["cost_usd"] = sum(float(r.get("cost_usd", 0.0)) for r in records)
    summary["cost_per_query_usd"] = summary["cost_usd"] / n if n else 0.0
    if role == "EVIDENCE":
        summary["verbatim_validity"] = summary["structured_validity"]
    if role == "VERIFY":
        negatives = sum(1 for g, _ in pl if g == "no")
        fs = sum(1 for g, x in pl if g == "no" and x == "yes")
        summary["false_support_wilson95"] = list(M.wilson(fs, negatives))
    if role == "EXTRACT":
        notes: dict[str, int] = {}
        for r in records:
            for k2, v2 in (r.get("notes") or {}).items():
                notes[k2] = notes.get(k2, 0) + int(v2)
        summary["listed_entity_notes"] = notes
    esc = [r for r in records if "escalated" in r]
    if esc:
        summary["escalation_rate"] = sum(1 for r in esc if r["escalated"]) / len(esc)
        summary["unnecessary_escalation_rate"] = (sum(1 for r in esc if r.get("unnecessary")) / len(esc))
        summary["escalation_triggers"] = _count(r.get("trigger") for r in esc if r["escalated"])
    return summary


def _count(values: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


# --------------------------------------------------------------------------- static escalation


def item_score(role: str, gold: Any, rec: Mapping[str, Any]) -> float:
    """Per-item quality in [0, 1] (1 = fully right), for the unnecessary-escalation count."""
    valid = rec.get("valid", True)
    if role in ("ROUTE", "VERIFY"):
        return float((valid or role == "ROUTE") and rec.get("value") == gold)
    if role == "EXTRACT":
        pred = {(int(s), int(e)) for s, e, _ in (rec.get("value") or [])} if valid else set()
        want = {(int(s), int(e)) for s, e, _ in gold}
        if not pred and not want:
            return 1.0
        return M.prf(len(pred & want), len(pred), len(want))[2]
    if role == "EVIDENCE":
        pred = set(rec.get("value") or []) if valid else set()
        if not gold:
            return float(valid and not pred)
        return M.prf(len(pred & set(gold)), len(pred), len(gold))[2]
    raise KeyError(f"{role}: per-item score is downstream (M8D)")


def escalation_trigger(role: str, slm: Mapping[str, Any], query: str | None) -> str | None:
    """The declared, untuned trigger (spec.ESCALATION_TRIGGERS). None = keep the SLM output."""
    if slm.get("floor"):
        return None
    if not slm.get("provider_ok", True):
        return "slm_provider_failure"
    if not slm.get("valid", True):
        reason = str(slm.get("reason", ""))
        if reason == "empty":
            return "slm_abstains"
        if reason == "label_outside_set":
            return "slm_label_outside_role_set"
        return "slm_output_fails_strict_parsing"
    if role == "ROUTE" and slm.get("value") != "clinical" and query is not None and CLINICAL_CUES.search(query):
        return "route_clinical_lexicon_disagrees"
    return None


def compose_escalation(role: str, slm_records: Sequence[Mapping[str, Any]], llm_records: Sequence[Mapping[str, Any]],
                       queries: Mapping[str, str], item_score: Callable[[Mapping[str, Any]], float]) -> list[dict[str, Any]]:
    """SLM -> LLM static escalation, composed per item from the two arms' recorded outputs.

    The LLM output used for an escalated item IS the LLM arm's recorded output
    for that item (same w8.* prompt, temperature 0), so no additional call is
    made; tokens and cost are the SLM's plus, when escalated, the LLM's.
    """
    llm = {r["item_id"]: r for r in llm_records}
    out: list[dict[str, Any]] = []
    for s in slm_records:
        trigger = escalation_trigger(role, s, queries.get(s["item_id"]))
        base = dict(s)
        if trigger is None:
            out.append({**base, "escalated": False, "trigger": None, "unnecessary": False})
            continue
        big = llm[s["item_id"]]
        merged = {**big}
        for k in ("input_tokens", "output_tokens", "calls"):
            merged[k] = int(s.get(k, 0)) + int(big.get(k, 0))
        merged["cost_usd"] = float(s.get("cost_usd", 0.0)) + float(big.get("cost_usd", 0.0))
        # "Escalated items the SLM had right" (resolution metrics): the SLM output
        # was valid, scored above zero, and the LLM did not improve on it. Both
        # wrong is a necessary-but-unhelpful escalation, not an unnecessary one.
        slm_score = item_score(s)
        unnecessary = bool(s.get("valid", True)) and slm_score > 0 and slm_score >= item_score(big)
        out.append({**merged, "escalated": True, "trigger": trigger, "unnecessary": unnecessary})
    return out


__all__ = ["ArmAborted", "compose_escalation", "escalation_trigger", "item_score", "payloads", "run_arm", "stat_for",
           "summarise"]
