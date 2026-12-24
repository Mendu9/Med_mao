"""verify-public: what a reader holding only the public lineage can re-derive, simulated from git archive."""
import io
import json
import tarfile

import pytest

from app.dashboard.public_check import classify
from app.dashboard.spec import PUBLIC_LINEAGE
from tests.dashboard.conftest import REPO, git


def test_this_checkout_classifies_consistently_and_nothing_disagrees(bundle):
    """Holds in any checkout: a file carrying its pinned blob reproduces, an absent one is internal, and no value
    disagrees (in the internal repository every pin reproduces; in a public tree some are copies or internal)."""
    report = classify(bundle, REPO)
    assert report["counts"].get("mismatch", 0) == 0
    for row in report["rows"]:
        here = REPO / row["path"]
        if not here.is_file():
            assert row["class"] == "internal record", row
        elif git("hash-object", "--", row["path"]).stdout.decode().strip() == row["blob"]:
            assert row["class"] == "reproduced", row


@pytest.fixture()
def public_tree(bundle, tmp_path):
    """The pinned paths as the public lineage holds them, and nothing else (no internal history)."""
    if git("cat-file", "-e", f"{PUBLIC_LINEAGE}^{{commit}}").returncode != 0:
        pytest.skip("public lineage commit not in this clone")
    paths = sorted({r["path"] for r in classify(bundle, REPO)["rows"]})
    present = [p for p in paths if git("cat-file", "-e", f"{PUBLIC_LINEAGE}:{p}").returncode == 0]
    archive = git("archive", "--format=tar", PUBLIC_LINEAGE, "--", *present).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:  # regular files only, no absolute or ".." paths
        for member in tar.getmembers():
            if member.isfile() and not member.name.startswith("/") and ".." not in member.name.split("/"):
                target = tmp_path / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
    return tmp_path


def test_a_public_reader_re_derives_most_values_and_no_value_disagrees(bundle, public_tree):
    report = classify(bundle, public_tree)
    assert report["counts"].get("mismatch", 0) == 0
    src = report["sources"]
    assert src["reports/w5/dense/dense_benchmark.json"] == {"equivalent copy": 4}   # path-sanitized copy
    assert src["reports/PHASE_2_REVIEW.md"] == {"equivalent copy": 6}               # same lines, older blob
    assert src["reports/groupd/phase2/PHASE2_FINAL_ACCEPTANCE_RECORD.md"] == {"internal record": 4}
    assert src["reports/REPORT_INDEX.json"] == {"internal record": 2}
    assert report["counts"]["reproduced"] >= 100


def test_a_changed_public_value_is_a_mismatch(bundle, public_tree):
    path = public_tree / "reports/w9/residuals/r-rerank/experiment.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["decision"] = "PROMOTE"
    path.write_text(json.dumps(doc), encoding="utf-8")
    report = classify(bundle, public_tree)
    assert report["sources"]["reports/w9/residuals/r-rerank/experiment.json"].get("mismatch")


def test_a_changed_fence_binding_is_a_mismatch_not_an_equivalent_copy(bundle, public_tree):
    """The fence pin points at a mapping the record carries under the same name: it must be compared, not skipped."""
    path = public_tree / "reports/groupd/phase2/FA4_PROMOTION_FENCE.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["legacy_bindings_unchanged"]["SAFETY_JUDGE"] = "some/other-model"
    path.write_text(json.dumps(doc), encoding="utf-8")
    rows = [r for r in classify(bundle, public_tree)["rows"] if r["where"] == "/w8/fence"]
    assert [r["class"] for r in rows] == ["mismatch"]


def test_an_identity_only_pin_never_counts_as_an_equivalent_copy(bundle, public_tree):
    path = public_tree / "reports/REPORT_INDEX.json"
    path.write_text('{"entries": []}', encoding="utf-8")
    rows = {r["where"]: r["class"] for r in classify(bundle, public_tree)["rows"]}
    assert rows["/reports"] == "internal record"


def test_a_pin_without_pointers_cannot_pass(bundle, public_tree):
    import copy

    probe = copy.deepcopy(bundle)
    probe["comparisons"][0]["source"]["pointers"] = {}
    rows = {r["where"]: r["class"] for r in classify(probe, public_tree)["rows"]}
    assert rows["/comparisons/0"] == "mismatch"
