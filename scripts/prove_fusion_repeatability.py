"""W60 (W4-J1-1): prove the production fusion list is repeatable across processes and hash seeds.

Runs the REAL ``retrieve()`` up to the fusion observation - the W4 ablation
harness's ``incumbent`` arm, reranker never loaded - once per PYTHONHASHSEED, each
in a fresh interpreter, then compares the per-query fusion document lists. Before
the W60 fix, two seeds agreed on 2/60 queries (W4 J1); the graph tail differed.

The runs read the SERVED collection (``mao_knowledge``, LEGACY_INCUMBENT /
READ_ONLY): query-only, nothing is written. The numbers here are ranking
identity, not quality or latency claims.

Usage (primary checkout, nothing else running)::

    python -m scripts.prove_fusion_repeatability --seeds 0 12345
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess  # noqa: S404 - runs this repository's own harness with a fixed argv
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

SCHEMA = "mao.reports.w6.fusion_repeatability/1.0.0"
DEFAULT_OUT = _REPO_ROOT / "reports" / "w6" / "w60" / "repeatability"


def read_checkpoint(path: Path) -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["query_id"]] = list(row["fusion_docs"])
    return rows


def compare_runs(runs: Mapping[str, Mapping[str, Sequence[str]]]) -> dict[str, Any]:
    """Per-query identity of fusion lists across every run (keyed by hash seed)."""
    seeds = list(runs)
    reference = runs[seeds[0]]
    query_ids = sorted(reference)
    divergent: list[str] = []
    for query_id in query_ids:
        lists = [list(runs[seed].get(query_id, ())) for seed in seeds]
        if any(other != lists[0] for other in lists[1:]):
            divergent.append(query_id)
    same_query_sets = all(sorted(runs[seed]) == query_ids for seed in seeds)
    return {
        "seeds": seeds,
        "n_queries": len(query_ids),
        "identical_lists": len(query_ids) - len(divergent),
        "divergent_query_ids": divergent,
        "same_query_sets": same_query_sets,
        "repeatable": same_query_sets and not divergent and bool(query_ids),
        "rankings_sha256": {
            seed: hashlib.sha256(json.dumps(runs[seed], sort_keys=True).encode("utf-8")).hexdigest()
            for seed in seeds
        },
    }


def _run(seed: str, out_dir: Path, subset: str, threads: int) -> Path:
    env = {k: v for k, v in os.environ.items() if k != "MAO_DISABLE_RERANKER"}
    env["PYTHONHASHSEED"] = seed
    argv = [sys.executable, "-m", "scripts.run_fusion_ablation", "--arms", "incumbent",
            "--subset", subset, "--threads", str(threads), "--out-dir", str(out_dir)]
    subprocess.run(argv, cwd=str(_REPO_ROOT), env=env, check=True)  # noqa: S603
    return out_dir / "incumbent.checkpoint.jsonl"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", default=["0", "12345"])
    parser.add_argument("--subset", default="44+16")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if len(set(args.seeds)) < 2:
        parser.error("at least two distinct hash seeds are needed to show anything")

    from scripts.run_baseline_benchmark import git_sha

    generated = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    runs: dict[str, dict[str, list[str]]] = {}
    records: dict[str, Any] = {}
    for seed in args.seeds:
        out_dir = args.out / f"hashseed_{seed}"
        runs[seed] = read_checkpoint(_run(seed, out_dir, args.subset, args.threads))
        ablation = out_dir / "ablation.json"
        records[seed] = {
            "PYTHONHASHSEED": seed,
            "ablation_record": ablation.relative_to(_REPO_ROOT).as_posix(),
            "ablation_record_sha256": hashlib.sha256(ablation.read_bytes()).hexdigest(),
        }
    report = {
        "schema": SCHEMA,
        "generated_utc": generated,
        "git_sha": git_sha(),
        "what": "production retrieve() fusion observation, incumbent arm, reranker never loaded, one fresh "
                "process per PYTHONHASHSEED",
        "collection": "mao_knowledge - LEGACY_INCUMBENT / READ_ONLY / NON_PROMOTABLE; read-only queries",
        "subset": args.subset,
        "runs": records,
        "comparison": compare_runs(runs),
        "before_fix": "W4 J1 (reports/w4/graph/ablation_noise_hashseed12345): 2/60 identical fusion lists",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "repeatability.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report["comparison"], indent=1))
    return 0 if report["comparison"]["repeatable"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
