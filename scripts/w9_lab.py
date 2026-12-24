"""W9 Evaluation Lab store builder.

``import``   import W4-W7S1 history into reports/w9/lab (records, import manifest, regression history)
``verify``   re-verify every stored record against its pinned source (tamper + re-derivation check)
``datasets`` register the maintained datasets (W7-S1 set, W9 set when frozen, Phase-1 corpora by reference)
``arenas``   build reports/w9/lab/arenas.json and benchmarks.json from the store
``phase1``   run each registered Phase-1 corpus through its unchanged CI suite -> RE-1 run + EXP-1 record (serial)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

LAB = _REPO_ROOT / "reports" / "w9" / "lab"


def do_import() -> dict:
    from mao.evallab.importers.pipeline import run_import

    return run_import(LAB)["reconciliation"]


def do_verify() -> dict:
    from mao.evallab.importers import verify

    counts = {"history_points": verify.reverify_history(json.loads((LAB / "history.json").read_text("utf-8")))}
    n_exp = n_dec = n_cmp = 0
    for path in sorted((LAB / "imported").rglob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows if isinstance(rows, list) else [rows]:
            schema = row.get("schema")
            if schema == "mao.evallab.experiment/1.0.0":
                verify.reverify_experiment(row)
                n_exp += 1
            elif schema == "mao.evallab.decision/1.0.0":
                verify.reverify_decision(row)
                n_dec += 1
            elif schema == "mao.evallab.imported_comparison/1.0.0":
                verify.reverify_comparison(row)
                n_cmp += 1
    counts.update(experiments=n_exp, decisions=n_dec, comparisons=n_cmp)
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("import", "verify", "datasets", "arenas", "phase1"))
    args = parser.parse_args(argv)
    if args.step == "import":
        out = do_import()
    elif args.step == "verify":
        out = do_verify()
    elif args.step == "phase1":
        from mao.evallab.arenas.regression import run_all

        out = run_all(LAB)
    elif args.step == "datasets":
        from mao.evallab.arenas.datasets import register_all

        out = register_all(LAB)
    else:
        from mao.evallab.arenas.build import build_arenas

        out = build_arenas(LAB)
    print(json.dumps(out, indent=1, sort_keys=True, default=str)[:6000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
