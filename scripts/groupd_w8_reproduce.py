"""Group-D Join / gd_w8_registered_reproducible: re-run every deterministic W8 arm from its record and compare.

The deterministic and learned arms (CONST, RANDOM, RULE, CLF) are re-built exactly as ``scripts.w8_arms
deterministic`` builds them (same gold, same tuning fit, same seeds) and run through W8's own ``harness.run_arm`` with
a TEMPORARY run/raw directory, so no W8 evidence file is touched. Each split's summary (``harness.summarise``, same
bootstrap keys) must equal the recorded one exactly. Model arms are not re-run here (see E-GD-2).

``python -m scripts.groupd_w8_reproduce run``  -> reports/groupd/w8_reproduction.json (exit 1 on any mismatch)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

ARMS = _REPO_ROOT / "reports" / "w8" / "arms"
OUT = _REPO_ROOT / "reports" / "groupd" / "w8_reproduction.json"


def _arm(role: str, arm_id: str, lexicon: Any, nlp: Any) -> Any:
    from mao.benchmarks.static_router.arms import ClfArm, ConstArm, RandomArm, RuleArm
    from mao.benchmarks.static_router.spec import CONST, RANDOM, RULE

    if arm_id in (CONST, RANDOM):
        return {CONST: ConstArm, RANDOM: RandomArm}[arm_id](role, arm_id)
    if arm_id == RULE:
        return RuleArm(role, lexicon=lexicon if role == "EXTRACT" else None)
    return ClfArm(role, nlp=nlp if role == "EXTRACT" else None)


def run() -> int:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router.spec import CLF, CONST, RANDOM, ROLES, RULE, SPLIT_HELD_OUT, SPLIT_TUNING

    lexicon = nlp = None
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for role, spec in ROLES.items():
            items, dataset = G.load(role)
            gold = {i["item_id"]: i.get("gold") for i in items}
            splits = {SPLIT_TUNING: [i for i in items if i["split"] == SPLIT_TUNING],
                      SPLIT_HELD_OUT: [i for i in items if i["split"] == SPLIT_HELD_OUT]}
            for arm_id in (CONST, RANDOM, RULE, CLF):
                if arm_id not in spec.arms:
                    continue
                if arm_id == RULE and role == "EXTRACT" and lexicon is None:
                    from scripts.w7s1_graph import load_lexicon

                    lexicon, _ = load_lexicon()
                if arm_id == CLF and role == "EXTRACT" and nlp is None:
                    from mao.rag.graph_w7s1.extract import ner_model

                    nlp = ner_model()
                arm = _arm(role, arm_id, lexicon, nlp)
                arm.fit(splits[SPLIT_TUNING])
                recorded = json.loads((ARMS / role.lower() / f"{arm_id.lower()}.json").read_text(encoding="utf-8"))
                for split, subset in splits.items():
                    res = harness.run_arm(role, arm, subset, split, dataset_identity=dataset[split],
                                          runs_dir=Path(tmp) / "runs", raw_dir=Path(tmp) / "raw")
                    summary = harness.summarise(role, gold, res["items"], key=f"{role}:{arm.arm_id}:{split}")
                    want = recorded["splits"][split]["summary"]
                    differing = sorted(k for k in set(want) | set(summary)
                                       if json.dumps(want.get(k), sort_keys=True) != json.dumps(summary.get(k),
                                                                                                 sort_keys=True))
                    identity_ok = arm.identity() == recorded["identity"]
                    rows.append({"role": role, "arm": arm_id, "split": split, "n": summary["n"],
                                 "identity": arm.identity(), "identity_identical": identity_ok,
                                 "identical": not differing and identity_ok, "differing_fields": differing})
                    print(f"{role}/{arm_id}/{split}: {'identical' if not differing else differing}", flush=True)
    ok = all(r["identical"] for r in rows)
    body = {"schema": "mao.groupd.w8_reproduction/1.0.0",
            "scope": "every deterministic/learned W8 arm (CONST, RANDOM, RULE, CLF) on every role and split",
            "method": "W8 harness.run_arm with a temporary run/raw directory; harness.summarise with W8's keys",
            "not_in_scope": "model arms (local SLMs, hosted SLM/LLM, escalation compositions): E-GD-2",
            "results": rows, "all_identical": ok}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"all_identical": ok, "compared": len(rows)}))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("run",))
    parser.parse_args(argv)
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
