"""The page only ever sees a bundle that matches its manifest; anything else is refused whole."""
import json

import pytest

from app.dashboard import bundle as bundle_io
from tests.dashboard.conftest import read_json


def test_committed_bundle_verifies_and_is_public(bundle):
    assert bundle["schema"] == "mao.dashboard.evidence/1"
    assert bundle["audience"] == "public"
    manifest = read_json(bundle_io.DATA_DIR / bundle_io.MANIFEST)
    assert manifest["allowlist"] == ["evidence.json"]
    assert manifest["screen"]["findings"] == 0
    assert manifest["screen"]["protected_shingles"] > 100_000, "the overlap screen must have had text to check"


def test_a_changed_byte_is_refused(bundle_copy):
    path = bundle_copy / "evidence.json"
    path.write_bytes(path.read_bytes().replace(b"REJECTED", b"PROMOTED", 1))
    with pytest.raises(bundle_io.BundleError, match="sha256"):
        bundle_io.load(bundle_copy)


def test_an_extra_file_is_refused(bundle_copy):
    (bundle_copy / "traces.json").write_text("{}", encoding="utf-8")
    with pytest.raises(bundle_io.BundleError, match="allowlist"):
        bundle_io.load(bundle_copy)


def test_a_missing_manifest_is_refused(bundle_copy):
    (bundle_copy / "MANIFEST.json").unlink()
    with pytest.raises(bundle_io.BundleError, match="MANIFEST"):
        bundle_io.load(bundle_copy)


@pytest.mark.parametrize("change", [{"audience": "operator"}, {"schema": "other/1"}])
def test_a_non_public_bundle_is_refused_even_with_a_matching_manifest(bundle_copy, change):
    evidence = read_json(bundle_copy / "evidence.json")
    evidence.update(change)
    bundle_io.write(evidence, {"findings": 0}, bundle_copy)
    with pytest.raises(bundle_io.BundleError, match="public evidence bundle"):
        bundle_io.load(bundle_copy)


def test_a_manifest_without_a_clean_screen_is_refused(bundle_copy):
    evidence = read_json(bundle_copy / "evidence.json")
    bundle_io.write(evidence, {"findings": 2}, bundle_copy)
    with pytest.raises(bundle_io.BundleError, match="clean policy screen"):
        bundle_io.load(bundle_copy)


def test_bundle_bytes_are_canonical(bundle):
    data = (bundle_io.DATA_DIR / "evidence.json").read_bytes()
    assert data == bundle_io.canonical(json.loads(data))
