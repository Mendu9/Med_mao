"""W8 / M8D: E-W8-2 owner ruling - downstream retrieval scoring is a Group-D JOIN CONDITION.

The served-store measurement cannot run from a linked worktree (R-52 collection isolation, not bypassed).
This script does NOT score and does NOT change the scorer (``scripts/w8_downstream.py``):

``python -m scripts.w8_join_condition record``  labels reports/w8/downstream/{rewrite,extract}.json
                                                NOT_MEASURABLE_IN_W8_WORKTREE / JOIN_CONDITION and freezes
                                                every input of the measurement (sha256) in JOIN_CONDITION.json
``python -m scripts.w8_join_condition verify``  run at the Join BEFORE scoring: every frozen input must hash
                                                to its recorded digest and the package pins must hold; any
                                                mismatch exits non-zero (keep the roles on HOLD and escalate)

At the Join (primary checkout, serial window): ``verify`` -> ``python -m scripts.w8_downstream score`` ->
``python -m scripts.w8_select``. The Join may resolve the HOLD only from that frozen measurement; it must not
retune W8 or add a candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

DOWN = _REPO_ROOT / "reports" / "w8" / "downstream"
MANIFEST = DOWN / "JOIN_CONDITION.json"
STATUS = "NOT_MEASURABLE_IN_W8_WORKTREE"
CLASSIFICATION = "JOIN_CONDITION"
RULING = ("E-W8-2 owner ruling 2026-10-02: accept downstream scoring as a Group-D Join condition; do not bypass "
          "R-52 or create/mutate a worktree Qdrant collection; execution-environment deferral, not a contract or "
          "success-criteria change")
COMMAND = ["python -m scripts.w8_join_condition verify", "python -m scripts.w8_downstream score",
           "python -m scripts.w8_select"]

#: Tracked inputs of the measurement (code, data, arm outputs, the package manifests).
TRACKED = [
    "scripts/w8_downstream.py", "scripts/w7s1_common.py", "scripts/w7s1_graph.py", "scripts/w7s1_evalset.py",
    "scripts/w8_select.py",
    "mao/benchmarks/static_router/gold.py", "mao/benchmarks/static_router/parsing.py",
    "mao/benchmarks/static_router/metrics.py", "mao/benchmarks/static_router/spec.py",
    "mao/benchmarks/static_router/selection.py", "mao/benchmarks/static_router/harness.py",
    "mao/rag/retrieval/hybrid.py", "mao/rag/retrieval/graph.py", "mao/rag/retrieval/pipeline.py",
    "mao/rag/retrieval_package.py", "mao/rag/graph_w7s1/lexicon.py", "mao/rag/graph_w7s1/extract.py",
    "manifests/retrieval_package.manifest.json",
    "reports/w7s1/evalset/evalset.json", "reports/w7s1/judgments/judgments.jsonl",
]
TRACKED_GLOBS = ["reports/w8/arms/rewrite/*.json", "reports/w8/arms/extract/*.json",
                 "reports/w8/downstream/extract_queries/*.json", "manifests/*.manifest.json"]


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_blob_sha(rel: str) -> str:
    """Content digest independent of line-ending checkout settings: sha256 of the committed blob."""
    blob = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=_REPO_ROOT, capture_output=True, check=True).stdout
    return hashlib.sha256(blob).hexdigest()


def _cache_files() -> dict[str, Path]:
    """Model rewrites (kept out of Git by the harness) the scorer reads from the artifact cache."""
    from mao.artifacts.resolve import artifact_cache_root

    root = artifact_cache_root() / "w8"
    files = {f"<cache>/w8/{p.relative_to(root).as_posix()}": p
             for p in sorted((root / "raw" / "rewrite").rglob("*.jsonl"))}
    w7s1 = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1"
    for name in ("primekg_nodes.tab", "mondo-v2026-09-01.obo"):
        files[f"<w7s1 cache>/{name}"] = w7s1 / name
    return files


def _tracked() -> list[str]:
    paths = set(TRACKED)
    for pattern in TRACKED_GLOBS:
        paths.update(p.relative_to(_REPO_ROOT).as_posix() for p in _REPO_ROOT.glob(pattern))
    return sorted(paths)


def record() -> None:
    from scripts.w8_downstream import COMBINED_CHECKSUM, PACKAGE_DIGEST, package_state

    dirty = subprocess.run(["git", "status", "--porcelain", "--", *_tracked()], cwd=_REPO_ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"commit the measurement inputs first:\n{dirty}")
    state = package_state()
    for role in ("rewrite", "extract"):
        path = DOWN / f"{role}.json"
        body = json.loads(path.read_text(encoding="utf-8"))
        body.update(status=STATUS, classification=CLASSIFICATION, ruling=RULING, join_condition=True,
                    criterion_m8d_downstream_measured_on_W7S1_evalset="NOT PASSED IN W8 (Join condition)",
                    join_command=COMMAND)
        path.write_text(json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                        newline="\n")
    manifest = {
        "schema": "mao.w8.join_condition/1.0.0", "status": STATUS, "classification": CLASSIFICATION,
        "ruling": RULING, "affected_roles": {"REWRITE": "HOLD (primary metric is downstream hop_recall_at_10)",
                                             "EXTRACT": "downstream is secondary; selection uses M8A mention F1"},
        "inputs_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True,
                                        check=True).stdout.strip(),
        "tracked_inputs_sha256_of_committed_blob": {rel: _git_blob_sha(rel) for rel in _tracked()},
        "cache_inputs_sha256": {k: _sha(p) for k, p in _cache_files().items()},
        "expected_package_state": {"package_digest": PACKAGE_DIGEST, "combined_manifest_checksum": COMBINED_CHECKSUM,
                                   "alias": "mao_retrieval", "alias_target": state["collection"],
                                   "promoted_policy_is_none": True},
        "observed_package_state_in_w8": state,
        "procedure": {"where": "primary checkout (unsuffixed workspace), Group-D Join serial measurement window",
                      "commands": COMMAND, "outputs": ["reports/w8/downstream/rewrite.json",
                                                       "reports/w8/downstream/extract.json",
                                                       "reports/w8/static_baseline.json", "reports/w8/experiments/*"],
                      "on_failure": "keep REWRITE on HOLD and escalate; never weaken the criterion, retune, or add "
                                    "a candidate"},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"recorded {len(manifest['tracked_inputs_sha256_of_committed_blob'])} tracked + "
          f"{len(manifest['cache_inputs_sha256'])} cache inputs")


def verify() -> int:
    from scripts.w8_downstream import package_state

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    problems = []
    for rel, sha in manifest["tracked_inputs_sha256_of_committed_blob"].items():
        path = _REPO_ROOT / rel
        if not path.exists():
            problems.append(f"missing {rel}")
            continue
        committed = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=_REPO_ROOT, capture_output=True).stdout
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=_REPO_ROOT).returncode
        if hashlib.sha256(committed).hexdigest() != sha or dirty:
            problems.append(f"changed {rel}")
    cache = _cache_files()
    for key, sha in manifest["cache_inputs_sha256"].items():
        path = cache.get(key)
        if path is None or not path.exists() or _sha(path) != sha:
            problems.append(f"cache input {key} missing or changed")
    state = package_state()
    for key, want in manifest["expected_package_state"].items():
        if state.get(key) != want:
            problems.append(f"package {key}: {state.get(key)!r} != {want!r}")
    print(json.dumps({"ok": not problems, "problems": problems}, indent=1))
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("record", "verify"))
    args = parser.parse_args(argv)
    if args.step == "record":
        record()
        return 0
    return verify()


if __name__ == "__main__":
    raise SystemExit(main())
