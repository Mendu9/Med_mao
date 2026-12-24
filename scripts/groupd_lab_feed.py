"""Group-D Join: feed the W8 static model/router records and the Join's own EXP-1 records into the Evaluation Lab.

W8 wrote EXP-1 through its own private writer (MAO-P2-W8D2 resolution) and the Lab validator (W9) refuses those
files as NATIVE records on three counts: ``manifests`` name file paths (not IDENT-1 / 64-hex checksums), the
``environment`` block lacks the frozen fields (W8 keeps them per run in each RE-1 header), and the EXTRACT / VERIFY
records say ``PROMOTE`` for what W8 itself marks ``proposal_only`` without the Pareto / rollback / trust-safety block
EXP-1 requires of a promotion. The W8 files are never edited. This adapter imports them the way the Lab imports all
pre-Lab history (``origin: import``), losslessly:

* every source is pinned (path, git blob, sha256); ``verify`` re-derives the import from the pinned sources and
  fails on any difference;
* ``manifests`` -> each named file's sha256 (``candidate_model.<file>``, ``gold_digests``); the verbatim value is kept;
* ``environment`` -> ``NOT_IN_SOURCE`` with the verbatim value kept (the per-run environments are in the RE-1 headers);
* ``decision`` -> the Join's governed disposition (``reports/groupd/p2_14_w8_review.json``): a W8 ``PROMOTE``
  proposal is imported as ``HOLD`` with ``decision_verbatim`` and the review reference - never as a promotion;
* experiment ids, arena slug (``static_router``), candidates, metrics and run_refs are unchanged (one spelling per
  identity); the Lab's arena build places ``static_router`` in its "Static Model/Router" arena (``router``).

``python -m scripts.groupd_lab_feed feed``    write reports/w9/lab/imported/groupd/groupd_feed.experiments.json
``python -m scripts.groupd_lab_feed verify``  re-derive and compare (non-zero exit on any difference)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

SOURCES = sorted((_REPO_ROOT / "reports" / "w8" / "experiments").glob("w8-*.json"))
REVIEW = _REPO_ROOT / "reports" / "groupd" / "p2_14_w8_review.json"
TARGET = _REPO_ROOT / "reports" / "w9" / "lab" / "imported" / "groupd" / "groupd_feed.experiments.json"


def _rel(path: Path) -> str:
    return path.relative_to(_REPO_ROOT).as_posix()


def _blob(rel: str) -> bytes:
    return subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=_REPO_ROOT, capture_output=True, check=True).stdout


def _pin(rel: str) -> dict[str, Any]:
    """The Lab's own source pin (mao.evallab.canonical.pin_source: LF-normalised sha256, git blob, size)."""
    from mao.evallab.canonical import pin_source

    return pin_source(rel).as_dict()


def _manifests(value: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, paths in value.items():
        for rel in paths if isinstance(paths, list) else [paths]:
            key = f"candidate_model.{Path(rel).name}" if name == "candidate_models" else name
            # an IDENT-1 identity or a checksum is already pinned; only a repository path is resolved to its sha256
            out[key] = rel if (":" in rel or len(rel) == 64) else _pin(rel)["sha256"]
    return out


def import_record(source: Path, review: dict[str, Any]) -> dict[str, Any]:
    from mao.evallab.experiment import NOT_IN_SOURCE

    rel = _rel(source)
    record = json.loads(_blob(rel))
    role = record["experiment_id"].split("/w8-")[1].split("@")[0].upper()
    disposition = review["roles"][role]
    out = dict(record)
    out.update(
        origin="import",
        sources=[_pin(rel)],
        source_context={"contract": "MAO-P2-W8D2@1.0.0", "join": "MAO-P2-GD@1.0.0", "adapter": "scripts/groupd_lab_feed.py"},
        source_pointer="",
        manifests=_manifests(record["manifests"]),
        manifests_verbatim=record["manifests"],
        environment=NOT_IN_SOURCE,
        environment_verbatim=record["environment"],
        decision=disposition["lab_decision"],
        decision_verbatim=record["decision"],
        join_disposition={"review": _rel(REVIEW), "disposition": disposition["disposition"],
                          "production_binding_changed": False},
    )
    return out


#: The Join's own native EXP-1 records, registered in the Lab beside the W9 ones (copied with their pin).
JOIN_NATIVE = [_REPO_ROOT / "reports" / "groupd" / "bm25_fused" / "experiment.json"]


def join_record(source: Path) -> dict[str, Any]:
    rel = _rel(source)
    record = json.loads(_blob(rel))
    return {**record, "sources": [_pin(rel)], "source_pointer": "", "decision_verbatim": record["decision"]}


def build() -> list[dict[str, Any]]:
    from mao.evallab.experiment import validate

    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    records = [import_record(s, review) for s in SOURCES] + [join_record(s) for s in JOIN_NATIVE]
    for r in records:
        validate(r)
    return records


def _canonical(records: list[dict[str, Any]]) -> str:
    return json.dumps(records, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def feed() -> int:
    records = build()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(_canonical(records), encoding="utf-8", newline="\n")
    print(f"wrote {_rel(TARGET)}: {len(records)} records")
    return 0


def verify() -> int:
    want = _canonical(build())
    have = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
    ok = want == have
    print(json.dumps({"ok": ok, "records": len(SOURCES) + len(JOIN_NATIVE), "target": _rel(TARGET)}))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("feed", "verify"))
    args = parser.parse_args(argv)
    return feed() if args.step == "feed" else verify()


if __name__ == "__main__":
    raise SystemExit(main())
