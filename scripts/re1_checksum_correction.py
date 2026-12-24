"""RE-1 checksum correction 1.1.0: the run-file checksums of the accepted Group D records, on canonical committed bytes.

    python -m scripts.re1_checksum_correction [--check]

The 1.0.0 records hashed the bytes of the working copy that produced them. On a Windows checkout with
``core.autocrlf=true`` that is the CRLF form for 102 of the 105 tracked runs, so their re-derivation passes only in a
checkout with that machine's line endings (owner ruling "Phase-3 privacy integration and evidence hygiene", RE-1).

This correction changes no accepted record. It adds one successor record that states, per run file: the canonical
checksum (sha256 of the committed bytes: the working bytes with CRLF line endings read as LF, which is what Git
stores for these ``i/lf`` text files), the Git blob id of those bytes, the checksum the 1.0.0 records carry, and which
basis that recorded value was taken on. Run ids, paths and the id mapping are not touched: ``canonical_run_id``
depends on the original id only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
GROUPD = _REPO_ROOT / "reports" / "groupd"
OUT = GROUPD / "re1_checksum_correction.v1.1.0.json"
SCHEMA = "mao.groupd.re1_checksum_correction/1.1.0"

#: The accepted 1.0.0 records that carry run-file checksums. They are retained unchanged.
CORRECTED = ("re1_compat_validation.json", "run_id_map.json", "w9_link_successors.json", "end_to_end_trace.json")


def canonical_bytes(data: bytes) -> bytes:
    """The committed form of an ``i/lf`` text file, whatever line endings the checkout wrote."""
    return data.replace(b"\r\n", b"\n")


def canonical_sha256(data: bytes) -> str:
    return hashlib.sha256(canonical_bytes(data)).hexdigest()


def git_blob(data: bytes) -> str:
    """Git's blob id of the canonical bytes, computed without Git (sha1 over ``blob <n>\\0`` + content)."""
    body = canonical_bytes(data)
    return hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest()


def _basis(recorded: str, data: bytes) -> str:
    body = canonical_bytes(data)
    if hashlib.sha256(body).hexdigest() == recorded:
        return "committed-bytes"
    if hashlib.sha256(body.replace(b"\n", b"\r\n")).hexdigest() == recorded:
        return "crlf-working-copy"
    return "unexplained"


def _citations(text: str, recorded: set[str]) -> int:
    return sum(1 for value in recorded if value in text)


def build(root: Path = _REPO_ROOT) -> dict[str, Any]:
    groupd = root / "reports" / "groupd"
    validation = json.loads((groupd / "re1_compat_validation.json").read_text(encoding="utf-8"))
    mapping = json.loads((groupd / "run_id_map.json").read_text(encoding="utf-8"))["mapping"]
    by_path = {entry["path"]: (original, entry["canonical"]) for original, entry in mapping.items()}
    runs = []
    for entry in sorted(validation["runs"], key=lambda r: r["path"]):
        data = (root / entry["path"]).read_bytes()
        original, canonical = by_path[entry["path"]]
        runs.append({"path": entry["path"], "original_run_id": original, "canonical": canonical,
                     "sha256_canonical": canonical_sha256(data), "git_blob": git_blob(data),
                     "sha256_recorded_1_0_0": entry["sha256"], "recorded_basis": _basis(entry["sha256"], data)})
    recorded = {r["sha256_recorded_1_0_0"] for r in runs}
    retained = {}
    for name in CORRECTED:
        data = (groupd / name).read_bytes()
        retained[f"reports/groupd/{name}"] = {"git_blob": git_blob(data),
                                              "cited_run_checksums": _citations(data.decode("utf-8"), recorded)}
    bases = [r["recorded_basis"] for r in runs]
    return {
        "schema": SCHEMA,
        "corrects": "the run-file checksum interpretation of mao.groupd.re1_compat_validation/1.0.0, "
                    "mao.groupd.run_id_map/1.0.0 and the records citing those checksums",
        "interpretation": "sha256_canonical = sha256 of the committed bytes (CRLF read as LF; Git's stored form of an "
                          "i/lf text file). sha256_recorded_1_0_0 is the value the 1.0.0 records carry; recorded_basis "
                          "says which bytes it hashed. Run ids, paths and the id mapping are unchanged.",
        "retained_records": retained,
        "counts": {"runs": len(runs), "committed-bytes": bases.count("committed-bytes"),
                   "crlf-working-copy": bases.count("crlf-working-copy"), "unexplained": bases.count("unexplained")},
        "runs": runs,
    }


def render(body: dict[str, Any]) -> str:
    return json.dumps(body, indent=1, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="exit 1 if the committed record does not re-derive")
    args = parser.parse_args(argv)
    text = render(build())
    if args.check:
        return 0 if OUT.exists() and canonical_bytes(OUT.read_bytes()).decode("utf-8") == text else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
