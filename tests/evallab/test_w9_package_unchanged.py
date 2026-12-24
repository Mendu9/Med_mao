"""L9D: nothing in W9 changes the promoted package, its alias, the combined checksum or PROMOTED_POLICY."""
from __future__ import annotations

import json
import subprocess

from mao.evallab.canonical import REPO_ROOT
from mao.evallab.identity import PROMOTED_PACKAGE_DIGEST

BASELINE = "e653825035e5190fff950d3f82e276ac207753d5"
SHIPPED = ["manifests/retrieval_package.manifest.json", "manifests/chunk.manifest.json",
           "manifests/corpus.manifest.json", "manifests/graph.manifest.json", "manifests/index.manifest.json",
           "manifests/ontology.manifest.json", "manifests/sparse.manifest.json"]


def test_shipped_manifests_are_byte_identical_to_the_baseline() -> None:
    diff = subprocess.run(["git", "diff", "--quiet", BASELINE, "--", *SHIPPED], cwd=REPO_ROOT, check=False)
    assert diff.returncode == 0


def test_package_digest_alias_and_combined_checksum_unchanged() -> None:
    from mao.artifacts.index_manifest import combined_manifest_checksum

    package = json.loads((REPO_ROOT / SHIPPED[0]).read_text(encoding="utf-8"))
    assert package["package_digest"] == PROMOTED_PACKAGE_DIGEST
    assert package["version"] == "1.0.0" and package["components"]["serving"]["alias"] == "mao_retrieval"
    assert package["combined_manifest_checksum"] == combined_manifest_checksum()


def test_promoted_sufficiency_policy_is_still_none() -> None:
    from mao.agents import sufficiency

    assert sufficiency.PROMOTED_POLICY is None
    diff = subprocess.run(["git", "diff", "--quiet", BASELINE, "--", "mao/agents/sufficiency.py"], cwd=REPO_ROOT,
                          check=False)
    assert diff.returncode == 0


#: The accepted W9 candidate. From the Group-D Join on, the tree also carries W8, W10 and Join-owned
#: changes (each attested in reports/groupd/), so the W9 claim is checked on W9's own commits.
W9_ACCEPTED = "6fcca8d9ffc55dcc524981a086939967b76f416b"


def test_no_request_path_code_changed_in_the_wave() -> None:
    changed = subprocess.run(["git", "diff", "--name-only", BASELINE, W9_ACCEPTED, "--", "mao", "app/streamlit_app.py"],
                             cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.split()
    allowed = ("mao/evallab/", "mao/rag/graph_w9/")
    assert [p for p in changed if not p.startswith(allowed)] == []


def test_candidate_package_manifests_are_candidates_only() -> None:
    for path in sorted((REPO_ROOT / "manifests" / "candidates").glob("package.*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert "promoted" not in str(doc.get("status", "")).lower(), path.name
