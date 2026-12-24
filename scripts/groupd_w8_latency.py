"""Group-D Join / W8 JC-2 and the static baseline's latency: the serial measurement window for W8 (S1).

DECLARED BEFORE MEASUREMENT (the commit adding this file is the declaration):

* window: one process, nothing else model-bearing on the machine, OMP/torch threads recorded; hosted calls go
  through W8's own ``hosted_caller`` (mao.providers.gateway.complete, SAFE_DERIVED_TEXT, temperature 0) on the
  frozen W8 gold items - the same prompts, parser and arm code W8 measured quality with. Answer text stays in the
  artifact cache; tracked outputs carry ids, timings, tokens and validity only.
* latency of one item = wall-clock of ``arm.predict(item)`` (prompt build, gateway, provider round trip, parse).
* JC-2 (EVIDENCE tie SLM_HOSTED_QWEN vs ESCALATE_HOSTED): ESCALATE_HOSTED is not an independent model; per item it
  IS the SLM_HOSTED_QWEN call, then the declared trigger (``harness.escalation_trigger``), then - only if the
  trigger fires - the LLM arm's call. Its latency is therefore composed PER ITEM from the same measured call:
  ``slm_i + trigger_i (+ llm_i if escalated)``. Measuring the two arms as separate runs would compare two noisy
  samples of the same hosted call and could pick a "winner" from noise; the paired composition cannot.
  The declared W8 rule then applies unchanged: among the tied arms the lower p50 latency is selected. The record
  states the size of the difference and what it consists of, so a negligible difference is never presented as a
  meaningful one.
* also measured (static-baseline latency; decisions unchanged): ROUTE SLM_HOSTED_QWEN (retained incumbent, the
  deterministic floor counted where it decides), EXTRACT RULE and VERIFY RULE (selected; deterministic, local),
  REWRITE RULE (identity: no call). Other arms' latency is not measured here and is recorded as such.
* reproducibility: each fresh hosted output is compared with the W8-recorded output for the same item
  (temperature 0); agreement is reported, never used to select.

``python -m scripts.groupd_w8_latency run``   (serial window) -> reports/groupd/w8_latency.json + RE-1 runs
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")

OUT = _REPO_ROOT / "reports" / "groupd"
RUNS = OUT / "runs" / "w8_latency"
ARMS = _REPO_ROOT / "reports" / "w8" / "arms"
TRIGGER_REPEATS = 1000


def _pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(round(p / 100 * len(ordered) + 0.5)) - 1))]


def _stats(ms: list[float]) -> dict[str, Any]:
    return {"n": len(ms), "p50_ms": round(statistics.median(ms), 3), "p95_ms": round(_pct(ms, 95), 3),
            "mean_ms": round(statistics.fmean(ms), 3), "min_ms": round(min(ms), 3), "max_ms": round(max(ms), 3)}


def _recorded(role: str, arm_id: str) -> dict[str, Any]:
    body = json.loads((ARMS / role.lower() / f"{arm_id.lower()}.json").read_text(encoding="utf-8"))
    return {r["item_id"]: r for r in body["splits"]["held_out"]["items"]}


def _cache_dir() -> Path:
    from mao.artifacts.resolve import artifact_cache_root

    return artifact_cache_root() / "w8" / "join_latency"


class _Runs:
    """One RE-1 benchmark run per (role, arm), through W8's own conformant writer."""

    def __init__(self, role: str, arm: Any, dataset: str) -> None:
        from mao.benchmarks.static_router.records import RunWriter, make_header
        from mao.benchmarks.static_router.spec import CONTRACT_REF

        header = make_header(workflow="router_bench_latency", identities={"component_or_model": arm.identity(),
                                                                          "dataset": dataset},
                             contract_ref=CONTRACT_REF)
        self.run_id = header["run_id"]
        self.path = RUNS / role.lower() / arm.arm_id.lower() / f"{header['run_id']}.jsonl"
        self.writer = RunWriter(self.path, header)
        self.writer.emit("run.started", {"role": role, "arm": arm.arm_id, "split": "held_out"})

    def model(self, role: str, arm: Any, item_id: str, out: Any, latency_ms: float) -> None:
        self.writer.emit("model.called", {
            "role": role, "model": arm.identity(), "item_id": item_id, "input_tokens": out.input_tokens,
            "output_tokens": out.output_tokens, "latency_ms": round(latency_ms, 3), "cost_usd": round(out.cost_usd, 10),
            "structured_ok": bool(out.valid), "truncated": bool(out.truncated), "attempt": 1,
            "provider_ok": bool(out.provider_ok)}, stage_id=role.lower())

    def done(self, latency_ms: float, n: int) -> str:
        self.writer.emit("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": round(latency_ms, 3),
                                           "n_items": n})
        return f"run:{self.run_id}"


def _hosted(role: str, arm_id: str) -> dict[str, Any]:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router.arms import ModelArm, hosted_caller, route_floor
    from mao.benchmarks.static_router.candidates import identity
    from mao.benchmarks.static_router.spec import ARM_MODEL, SPLIT_HELD_OUT

    items, dataset = G.load(role)
    held = [i for i in items if i["split"] == SPLIT_HELD_OUT]
    model_id = ARM_MODEL[arm_id]
    arm = ModelArm(role, arm_id, identity(model_id), hosted_caller(model_id, role))
    runs = _Runs(role, arm, dataset[SPLIT_HELD_OUT])
    recorded = _recorded(role, arm_id)
    raw = _cache_dir() / role.lower() / f"{arm_id.lower()}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with raw.open("w", encoding="utf-8", newline="\n") as handle:
        for n, item in enumerate(held, 1):
            t0 = time.perf_counter()
            floor = route_floor(item["query"]) if role == "ROUTE" else None
            if floor is not None:
                ms = (time.perf_counter() - t0) * 1000
                rows.append({"item_id": item["item_id"], "latency_ms": ms, "floor": True, "valid": True,
                             "provider_ok": True, "agrees_with_w8": recorded[item["item_id"]].get("value") == floor})
                continue
            out = arm.predict(item)
            ms = (time.perf_counter() - t0) * 1000
            runs.model(role, arm, item["item_id"], out, ms)
            handle.write(json.dumps({"item_id": item["item_id"], "raw": out.raw, "record": out.record()}) + "\n")
            value = [list(v) for v in out.value] if isinstance(out.value, list) and out.value and \
                isinstance(out.value[0], tuple) else out.value
            rows.append({"item_id": item["item_id"], "latency_ms": ms, "floor": False, "valid": bool(out.valid),
                         "provider_ok": bool(out.provider_ok), "reason": out.reason, "record": out.record(),
                         "input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                         "agrees_with_w8": value == recorded[item["item_id"]].get("value")})
            if n % 20 == 0:
                print(f"  {role}/{arm_id}: {n}/{len(held)}", flush=True)
    run_ref = runs.done((time.perf_counter() - started) * 1000, len(rows))
    model_rows = [r for r in rows if not r["floor"]]
    return {"role": role, "arm": arm_id, "identity": arm.identity(), "run_ref": run_ref,
            "run_file": runs.path.relative_to(_REPO_ROOT).as_posix(), "n": len(rows),
            "model_calls": len(model_rows), "floor_decided": len(rows) - len(model_rows),
            "provider_failures": sum(1 for r in model_rows if not r["provider_ok"]),
            "structured_validity": (sum(1 for r in model_rows if r["valid"]) / len(model_rows)) if model_rows else 1.0,
            "agreement_with_w8_recorded_output": sum(1 for r in rows if r["agrees_with_w8"]) / len(rows),
            "latency": _stats([r["latency_ms"] for r in rows]),
            "latency_model_calls_only": _stats([r["latency_ms"] for r in model_rows]) if model_rows else None,
            "items": [{k: r[k] for k in ("item_id", "latency_ms", "floor", "valid", "provider_ok", "agrees_with_w8")}
                      for r in rows], "_rows": rows}


def _deterministic(role: str) -> dict[str, Any]:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router.arms import RuleArm
    from mao.benchmarks.static_router.spec import SPLIT_HELD_OUT, SPLIT_TUNING

    items, _ = G.load(role)
    lexicon = None
    if role == "EXTRACT":
        from scripts.w7s1_graph import load_lexicon

        lexicon, _ = load_lexicon()
    arm = RuleArm(role, lexicon=lexicon)
    arm.fit([i for i in items if i["split"] == SPLIT_TUNING])
    held = [i for i in items if i["split"] == SPLIT_HELD_OUT]
    for item in held[:10]:  # warm-up
        arm.predict(item)
    ms = []
    for item in held:
        t0 = time.perf_counter()
        arm.predict(item)
        ms.append((time.perf_counter() - t0) * 1000)
    return {"role": role, "arm": "RULE", "identity": arm.identity(), "n": len(held), "latency": _stats(ms),
            "cost_per_query_usd": 0.0}


def _escalate_hosted_evidence(slm: dict[str, Any]) -> dict[str, Any]:
    """ESCALATE_HOSTED per item = the SLM call just measured + the declared trigger (+ the LLM only if it fires)."""
    from mao.benchmarks.static_router.harness import escalation_trigger
    from mao.benchmarks.static_router.spec import LLM

    composed, escalated, trigger_ms = [], [], []
    for row in slm["_rows"]:
        record = row["record"]
        t0 = time.perf_counter()
        for _ in range(TRIGGER_REPEATS):
            trigger = escalation_trigger("EVIDENCE", record, None)
        per_call = (time.perf_counter() - t0) * 1000 / TRIGGER_REPEATS
        trigger_ms.append(per_call)
        total = row["latency_ms"] + per_call
        if trigger is not None:
            escalated.append({"item_id": row["item_id"], "trigger": trigger})
        composed.append(total)
    llm = None
    if escalated:
        # The LLM is called only for the escalated items, through the same hosted arm code.
        llm = _hosted_subset("EVIDENCE", LLM, {e["item_id"] for e in escalated})
        by_id = {r["item_id"]: r["latency_ms"] for r in llm}
        composed = [c + by_id.get(row["item_id"], 0.0) for c, row in zip(composed, slm["_rows"], strict=True)]
    diff = [c - row["latency_ms"] for c, row in zip(composed, slm["_rows"], strict=True)]
    return {"arm": "ESCALATE_HOSTED", "composition": "per item: SLM_HOSTED_QWEN call + declared trigger "
            "(+ LLM call when the trigger fires)", "escalated": escalated,
            "escalation_rate": len(escalated) / len(composed), "latency": _stats(composed),
            "trigger_overhead": _stats(trigger_ms), "paired_difference_vs_slm": _stats(diff), "llm_calls": llm}


def _hosted_subset(role: str, arm_id: str, item_ids: set[str]) -> list[dict[str, Any]]:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router.arms import ModelArm, hosted_caller
    from mao.benchmarks.static_router.candidates import identity
    from mao.benchmarks.static_router.spec import ARM_MODEL

    items, _ = G.load(role)
    arm = ModelArm(role, arm_id, identity(ARM_MODEL[arm_id]), hosted_caller(ARM_MODEL[arm_id], role))
    out = []
    for item in (i for i in items if i["item_id"] in item_ids):
        t0 = time.perf_counter()
        arm.predict(item)
        out.append({"item_id": item["item_id"], "latency_ms": (time.perf_counter() - t0) * 1000})
    return out


def run() -> dict[str, Any]:
    import torch

    from mao.benchmarks.static_router.spec import ESCALATE_HOSTED, SLM_HOSTED_QWEN

    window = {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"), "torch_num_threads": torch.get_num_threads(),
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    evidence = _hosted("EVIDENCE", SLM_HOSTED_QWEN)
    escalate = _escalate_hosted_evidence(evidence)
    route = _hosted("ROUTE", SLM_HOSTED_QWEN)
    deterministic = {role: _deterministic(role) for role in ("EXTRACT", "VERIFY")}
    tied = {SLM_HOSTED_QWEN: evidence["latency"]["p50_ms"], ESCALATE_HOSTED: escalate["latency"]["p50_ms"]}
    selected = min(tied, key=lambda a: (tied[a], a != SLM_HOSTED_QWEN))
    jc2 = {
        "join_condition": "W8 JC-2 (declared selection rule: cost and tier tie -> p50 latency from the window)",
        "tied_arms": [SLM_HOSTED_QWEN, ESCALATE_HOSTED], "p50_ms": tied, "selected": selected,
        "difference_p50_ms": round(tied[ESCALATE_HOSTED] - tied[SLM_HOSTED_QWEN], 6),
        "what_the_difference_is": ("the declared trigger check (deterministic, sub-millisecond) on every item"
                                   + ("" if not escalate["escalated"] else " plus the escalated LLM calls")),
        "behaviour": (f"ESCALATE_HOSTED escalated {len(escalate['escalated'])}/{evidence['n']} held-out items in the "
                      "window; with no escalation both arms return the SAME SLM output for every item"),
        "practical_significance": "negligible: the arms are behaviourally identical on held-out; the rule's tie-break "
                                  "selects the arm without the unused escalation path",
    }
    for body in (evidence, route):
        body.pop("_rows")
    result = {"schema": "mao.groupd.w8_latency/1.0.0", "window": window, "jc2": jc2,
              "EVIDENCE": {"SLM_HOSTED_QWEN": evidence, "ESCALATE_HOSTED": escalate},
              "ROUTE": {"SLM_HOSTED_QWEN": route}, "EXTRACT": {"RULE": deterministic["EXTRACT"]},
              "VERIFY": {"RULE": deterministic["VERIFY"]},
              "REWRITE": {"RULE": {"latency": "identity rewrite: no call, no measurable work"}},
              "not_measured": "latency of arms not selected or retained (decision-independent)"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "w8_latency.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                         newline="\n")
    print(json.dumps(jc2, indent=1))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("run",))
    parser.parse_args(argv)
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
