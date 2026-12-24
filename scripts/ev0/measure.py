"""EV-0 measurement over the frozen hold-out (MAO-P3-EVAL@0.1.0). Usage:
``python -m scripts.ev0.measure <holdout.jsonl> <expected_sha256> <out.json>``"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from scripts.ev0 import grade as G
from scripts.ev0.systems import SYSTEMS, run


def main(holdout: str, expected: str, out: str) -> dict:
    body = Path(holdout).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(body).hexdigest()
    if digest != expected:
        raise SystemExit(f"hold-out digest {digest} != frozen {expected}: refusing to measure")
    cases = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
    results: dict = {"schema": "mao.ev0.results/1.0.0", "holdout_sha256": digest, "systems": {}}
    for system in SYSTEMS:
        graded = []
        for case in cases:
            output, refused = run(system, case["text"], case["structured"])
            graded.append(G.grade_case(case, output, refused=refused))
        by_stratum = {s: G.summarize([g for g in graded if g["stratum"] == s])
                      for s in sorted({g["stratum"] for g in graded})}
        results["systems"][system] = {"overall": G.summarize(graded), "by_stratum": by_stratum,
                                      "cases": graded}
    Path(out).write_text(json.dumps(results, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {s: v["overall"] for s, v in results["systems"].items()}


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:4]), indent=1))
