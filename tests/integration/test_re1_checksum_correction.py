"""RE-1 checksum correction 1.1.0 (owner ruling "Phase-3 privacy integration and evidence hygiene"): the accepted
1.0.0 records are retained unchanged, every checksum they carry is explained, no run identity changes, and the
corrected checksums are the same on an LF and a CRLF checkout."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from mao.observability.compat import canonical_run_id
from scripts.re1_checksum_correction import OUT, build, canonical_bytes, canonical_sha256, render

ROOT = Path(__file__).resolve().parents[2]
CORRECTION = json.loads(canonical_bytes(OUT.read_bytes()).decode("utf-8"))

#: The accepted 1.0.0 records, as accepted (blob ids at phase/3-integration 1835b9c; last written 30e3898, dae543f,
#: 9fbbd04). The correction must leave every one of them byte-identical.
ACCEPTED_BLOBS = {
    "reports/groupd/re1_compat_validation.json": "8b030ecc2387529c644a97b43a6359f190622842",
    "reports/groupd/run_id_map.json": "2f883ec511901303de767eab8e878fce7816e59c",
    "reports/groupd/w9_link_successors.json": "3c4b0f58d6b64e0af6501e8bd4b787fbbdbd4c01",
    "reports/groupd/end_to_end_trace.json": "7117be3b21581a4a400b152e78bc6a1477605c4f",
}


def test_the_correction_re_derives_from_the_run_files_on_any_checkout() -> None:
    assert render(build()) == canonical_bytes(OUT.read_bytes()).decode("utf-8")


def test_every_recorded_checksum_is_explained_by_its_basis() -> None:
    assert CORRECTION["counts"]["unexplained"] == 0
    assert CORRECTION["counts"]["runs"] == len(CORRECTION["runs"])
    for run in CORRECTION["runs"]:
        body = canonical_bytes((ROOT / run["path"]).read_bytes())
        expected = {"committed-bytes": hashlib.sha256(body).hexdigest(),
                    "crlf-working-copy": hashlib.sha256(body.replace(b"\n", b"\r\n")).hexdigest()}
        assert run["sha256_recorded_1_0_0"] == expected[run["recorded_basis"]], run["path"]


def test_the_accepted_records_are_retained_byte_identical() -> None:
    for path, blob in ACCEPTED_BLOBS.items():
        assert CORRECTION["retained_records"][path]["git_blob"] == blob, path
        data = canonical_bytes((ROOT / path).read_bytes())
        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == blob, path


def test_no_run_identity_changes() -> None:
    mapping = json.loads((ROOT / "reports" / "groupd" / "run_id_map.json").read_text(encoding="utf-8"))["mapping"]
    assert {(r["original_run_id"], r["canonical"], r["path"]) for r in CORRECTION["runs"]} == {
        (original, entry["canonical"], entry["path"]) for original, entry in mapping.items()}
    assert all(canonical_run_id(r["original_run_id"]) == r["canonical"] for r in CORRECTION["runs"])


def test_the_corrected_checksum_is_identical_for_the_lf_and_crlf_form_of_every_run() -> None:
    for run in CORRECTION["runs"]:
        lf = canonical_bytes((ROOT / run["path"]).read_bytes())
        assert canonical_sha256(lf) == canonical_sha256(lf.replace(b"\n", b"\r\n")) == run["sha256_canonical"]


def test_the_corrected_blob_is_the_one_git_stores() -> None:
    probe = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip("not a git checkout")
    for run in CORRECTION["runs"]:
        stored = subprocess.run(["git", "rev-parse", f"HEAD:{run['path']}"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
        assert stored == run["git_blob"], run["path"]
