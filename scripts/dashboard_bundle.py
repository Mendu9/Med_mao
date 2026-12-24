"""Build or verify the public dashboard bundle (app/dashboard/data).

    python -m scripts.dashboard_bundle build  --commit <sha>   # extract, screen, write (refuses on any finding)
    python -m scripts.dashboard_bundle verify                  # rebuild from the recorded commit and compare
    python -m scripts.dashboard_bundle verify-public [--json out.json]
        # for readers without the internal history: which values re-derive from this checkout (app.dashboard.public_check)

Offline: reads git objects of this repository only. No network, model, vector store or cache access.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from app.dashboard import bundle as bundle_io  # noqa: E402
from app.dashboard import policy  # noqa: E402
from app.dashboard.build import Builder, GitSource, protected_shingles  # noqa: E402


def make(commit: str) -> tuple[dict, dict, list[policy.Finding]]:
    src = GitSource(REPO, commit)
    evidence = Builder(src).build()
    protected, subtracted = protected_shingles(src, evidence)
    findings = policy.screen(evidence, protected)
    screen = {"findings": len(findings), "strings": sum(1 for _ in policy.strings(evidence)),
              "protected_shingles": len(protected), "subtracted_published_shingles": subtracted,
              "rules": [r for r, _ in policy.FORBIDDEN],
              "max_string": policy.MAX_STRING, "shingle_words": policy.SHINGLE}
    return evidence, screen, findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--commit", required=True)
    sub.add_parser("verify")
    vp = sub.add_parser("verify-public")
    vp.add_argument("--json", type=Path, help="also write the full classification here")
    args = parser.parse_args(argv)

    if args.cmd == "verify-public":
        from app.dashboard.public_check import CLASSES, classify  # noqa: PLC0415

        report = classify(bundle_io.load(), REPO)
        for path, counts in report["sources"].items():
            print(f"{path}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        print("TOTAL " + ", ".join(f"{c}: {report['counts'].get(c, 0)}" for c in CLASSES))
        if args.json:
            args.json.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return 1 if report["counts"].get("mismatch") else 0

    if args.cmd == "build":
        evidence, screen, findings = make(args.commit)
        for f in findings:
            print(f"FINDING {f.rule} at {f.where}: {f.excerpt!r}")
        if findings:
            print(f"REFUSED: {len(findings)} policy finding(s); nothing written")
            return 1
        manifest = bundle_io.write(evidence, screen)
        print(f"wrote {bundle_io.DATA_DIR}: {manifest['files']}")
        return 0

    stored = bundle_io.load()
    evidence, screen, findings = make(stored["source"]["commit"])
    problems = [f"FINDING {f.rule} at {f.where}" for f in findings]
    if bundle_io.canonical(evidence) != bundle_io.canonical(stored):
        problems.append("the stored bundle differs from a rebuild at its recorded commit")
    for p in problems:
        print(p)
    print("VERIFY " + ("FAILED" if problems else f"PASS ({screen['strings']} strings screened)"))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
