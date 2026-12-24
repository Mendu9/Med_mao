"""Group-D Join / owner ruling E-GD-2: the explicit record of the W8 fresh model re-execution NOT yet done.

Derived from committed evidence only: the coverage matrix (reports/groupd/w8_recompute.json), the measured
resource use of the original W8 runs (RE-1 run files: wall time between header and last event; tokens of
non-resumed model calls) and the hosted quota. It is an exception RECORD for the owner and the Phase-2 final gate;
it neither waives the reproducibility requirement nor declares a tolerance.

``python -m scripts.groupd_e_gd2_exception run``  -> reports/groupd/E_GD_2_exception.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
GROUPD = _REPO_ROOT / "reports" / "groupd"
HOSTED_TOKENS_PER_DAY_PER_MODEL = 200_000  # Groq on_demand TPD observed in W8 (F4 2026-10-01)
LOCAL = ("slm_local_minicpm", "slm_local_qwen06")


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def original_resource_use() -> dict[str, Any]:
    """Per (arm, role, split): wall hours and tokens of the ORIGINAL W8 runs, incl. downstream extract-queries."""
    out: dict[str, dict[str, float]] = defaultdict(lambda: {"wall_h": 0.0, "tokens": 0})
    for path in (_REPO_ROOT / "reports" / "w8" / "runs").rglob("*.jsonl"):
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        downstream = "downstream" in path.parts
        role, arm, split = path.parts[-4], path.parts[-3], path.parts[-2]
        key = f"{arm}|{'downstream-' if downstream else ''}{role}|{split}"
        out[key]["wall_h"] += (_ts(lines[-1]["ts"]) - _ts(lines[0]["started_at"])).total_seconds() / 3600
        out[key]["tokens"] += sum(int(e["attrs"].get("input_tokens", 0)) + int(e["attrs"].get("output_tokens", 0))
                                  for e in lines[1:] if e["type"] == "model.called" and not e["attrs"].get("resumed"))
    return {k: {"wall_h": round(v["wall_h"], 3), "tokens": v["tokens"]} for k, v in sorted(out.items())}


def run() -> int:
    recompute = json.loads((GROUPD / "w8_recompute.json").read_text(encoding="utf-8"))
    use = original_resource_use()
    pending = [c for c in recompute["coverage_matrix"] if c["fresh_re_execution"] == "FRESH_REEXECUTION_PENDING"]
    local_h = 0.0
    hosted_tokens: dict[str, int] = defaultdict(int)
    for cell in pending:
        arm = cell["arm"].lower()
        for key, value in use.items():
            k_arm, k_role, k_split = key.split("|")
            if k_arm == arm and k_role.endswith(cell["role"].lower()) and k_split == cell["split"]:
                if arm in LOCAL:
                    local_h += value["wall_h"]
                else:
                    hosted_tokens[arm] += value["tokens"]
    days = {a: -(-t // HOSTED_TOKENS_PER_DAY_PER_MODEL) for a, t in hosted_tokens.items()}
    usd = 0.0
    for cell in pending:  # the original runs' recorded cost (registry token prices) for exactly these cells
        body = json.loads((_REPO_ROOT / "reports" / "w8" / "arms" / cell["role"].lower() / f"{cell['arm'].lower()}.json")
                          .read_text(encoding="utf-8"))
        usd += float(body["splits"][cell["split"]]["summary"].get("cost_usd", 0.0))
    body = {
        "schema": "mao.groupd.exception/1.0.0", "id": "GD-EXC-E-GD-2",
        "status": ("owner ruling E-GD-2 approved a conditional deferral of the fresh re-execution; it cannot satisfy "
                   "gd_w8_registered_reproducible without a successor contract (contract_conflict)"),
        "ruling": "E-GD-2: accept the demonstrated evidence as PARTIAL reproduction only; no retroactive tolerance; "
                  "not a waiver of the Phase-2 reproducibility requirement",
        "demonstrated": {
            "deterministic_arm_split_cells_fresh_rerun_exact": recompute["deterministic_arms_fresh_rerun"]["cells"],
            "hosted_route_evidence_outputs_fresh_exact": "244/244 (reports/groupd/w8_latency.json)",
            "model_cells_raw_output_recompute_exact": sum(1 for c in recompute["coverage_matrix"]
                                                          if c["raw_output_recompute"] == "EXACT"),
            "escalations_recomposed_exact": all(e["exact"] for e in recompute["escalations_recomposed"]),
            "downstream_rescored_exact": recompute["downstream_rescored"]["exact"],
            "selection_reapplied_exact": recompute["selection_reapplied"]["exact"],
        },
        "not_yet_verified": [{k: c[k] for k in ("role", "arm", "split", "n", "identity")} for c in pending],
        "not_yet_verified_count": len(pending),
        "estimated_cost_from_the_original_runs": {
            "local_cpu_wall_hours": round(local_h, 2),
            "hosted_tokens_by_arm": dict(hosted_tokens),
            "hosted_days_at_tpd_limit_by_arm": days,
            "hosted_wall_days_if_models_run_in_parallel": max(days.values()) if days else 0,
            "hosted_usd_at_registry_prices": round(usd, 4),
            "local_usd": 0.0,
            "basis": "wall time and non-resumed tokens of the original W8 RE-1 runs for exactly the pending cells; "
                     f"Groq on_demand {HOSTED_TOKENS_PER_DAY_PER_MODEL} tokens/day/model",
        },
        "bounded_plan": [
            "1. owner ratifies reports/groupd/W8_REPRODUCTION_PROTOCOL.md after its independent review (no inference before)",
            "2. pin: same model identities (weights revisions / provider snapshot ids), prompts (prompts.py sha256), "
            "temperature 0, max_tokens, gold digests, torch threads and dtype for the local SLMs",
            "3. run each pending cell once, serially, one model-bearing process at a time; hosted cells within the daily "
            "quota (infrastructure retries per the governing budget only)",
            "4. score with the protocol; a cell that does not reproduce is recorded and escalated - no re-tuning, no "
            "provider swap, no change of any W8 outcome or binding",
            "5. complete before Phase-2 final-gate acceptance; the result is recorded in the Lab and the reproduction matrix",
        ],
        "original_resource_use": use,
        "protocol": "reports/groupd/W8_REPRODUCTION_PROTOCOL.md (1.1.0 PROPOSED after independent review; awaiting owner ratification; not applied)",
        "contract_conflict": (
            "MAO-P2-GD@1.0.0 lists gd_w8_registered_reproducible ('every W8 experiment ... re-runs from its record to "
            "the same quality metrics (deterministic arms exactly; LLM arms within the recorded tolerance at "
            "temperature 0)') among the J4 success criteria with no exception clause; 00_RULES forbids weakening a "
            "success criterion without a versioned successor contract. The Join therefore cannot record this "
            "exception as satisfying the criterion: a successor contract (or explicit control-plane ratification "
            "of the contract change) is required."),
    }
    (GROUPD / "E_GD_2_exception.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n",
                                                  encoding="utf-8", newline="\n")
    print(json.dumps({k: body[k] for k in ("not_yet_verified_count", "estimated_cost_from_the_original_runs")},
                     indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("run",))
    parser.parse_args(argv)
    return run()


if __name__ == "__main__":
    sys.exit(main())
