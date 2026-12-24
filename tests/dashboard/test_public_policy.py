"""The public screen: forbidden content, unknown fields and withheld corpus/evaluation text are refused."""
import copy
import json

import pytest

from app.dashboard import policy
from app.dashboard.build import PUBLICATION_MANIFEST, GitSource, protected_shingles
from app.dashboard.spec import PUBLIC_LINEAGE
from tests.dashboard.conftest import REPO


@pytest.fixture(scope="module")
def protected(bundle, build_commit):
    shingles, subtracted = protected_shingles(GitSource(REPO, build_commit), bundle)
    assert subtracted >= 0
    return shingles


def _with(bundle, text, field="rationale"):
    probe = copy.deepcopy(bundle)
    probe["decisions"][0][field] = text
    return probe


def test_the_committed_bundle_is_clean(bundle, protected):
    assert policy.screen(bundle, protected) == []


@pytest.mark.parametrize("text,rule", [
    ("contact owner.name@example.org for access", "email"),
    (r"see C:\Users\someone\cache", "windows path"),
    ("stored under /home/someone/x", "home path"),
    ("plan in docs/ai-control/plans/x.yaml", "control-plane path"),
    ("key gsk_abcdefghijklmnop", "groq key"),
    ("hf_abcdefghijklmnopqrstuv", "hf token"),
    ("api_key = s3cr3tvalue", "credential assignment"),
    ("copy the .env file", "env file"),
    ("see PROJECT_STATE for status", "control-plane path"),
    ("written to /tmp/run", "home path"),
    (r"on \\fileserver\share", "unc path"),
    ("ghp_abcdefghijklmnopqrstuv", "github token"),
    ("AKIAABCDEFGHIJKLMNOP", "aws key"),
])
def test_forbidden_patterns_are_refused(bundle, text, rule):
    assert rule in {f.rule for f in policy.screen(_with(bundle, text), set())}


def test_version_pins_are_not_mistaken_for_addresses():
    assert not policy.FORBIDDEN[0][1].search("mao-retrieval@1.0.0 and MAO-P2-FA@1.0.0")


def test_long_strings_and_unknown_fields_are_refused(bundle):
    assert any("longer than" in f.rule for f in policy.screen(_with(bundle, "x " * 400), set()))
    probe = _with(bundle, "fine")
    probe["decisions"][0]["passage"] = "anything"
    assert any(f.rule == "key not allowed in decision" for f in policy.screen(probe, set()))
    probe = copy.deepcopy(bundle)
    probe["traces"] = []
    assert any(f.rule == "key not allowed in bundle" for f in policy.screen(probe, set()))
    probe = copy.deepcopy(bundle)
    probe["decisions"][0]["source"]["pointers"]["passage_text"] = "/x"
    probe["metrics"]["free_text"] = "anything"
    rules = {f.rule for f in policy.screen(probe, set())}
    assert {"pointer name not allowed", "metric not declared"} <= rules


def test_load_re_screens_even_when_the_manifest_claims_a_clean_screen(bundle_copy):
    from app.dashboard import bundle as bundle_io

    evidence = json.loads((bundle_copy / "evidence.json").read_text(encoding="utf-8"))
    evidence["decisions"][0]["rationale"] = "ask owner.name@example.org"
    bundle_io.write(evidence, {"findings": 0}, bundle_copy)
    with pytest.raises(bundle_io.BundleError, match="public screen"):
        bundle_io.load(bundle_copy)


def test_withheld_evaluation_text_is_refused(bundle, build_commit, protected):
    """Positive control: a sentence from a file the Phase-2 publication withheld must not pass."""
    src = GitSource(REPO, build_commit)
    manifest = json.loads(src.text(PUBLICATION_MANIFEST, PUBLIC_LINEAGE))
    withheld = {e["path"] for e in manifest["excluded"]}
    assert "reports/w9/evalset/evalset.json" in withheld
    sentences = [s for s in policy.text_leaves(src.text("reports/w9/evalset/evalset.json")) if len(s.split()) >= 20]
    assert sentences
    passage = sentences[len(sentences) // 2]
    findings = policy.screen(_with(bundle, passage[:500]), protected)
    assert any("overlap" in f.rule for f in findings)


def test_public_bundle_lists_only_closed_report_entries_and_content_free_runs(bundle):
    assert {e["integration_state"] for e in bundle["reports"]["entries"]} == {"historical"}
    assert sum(bundle["reports"]["withheld_counts"].values()) > 0
    assert set().union(*(r.keys() for r in bundle["runs"]["rows"])) == policy.ALLOWED_KEYS["run"]
