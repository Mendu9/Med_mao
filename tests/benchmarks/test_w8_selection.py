"""W8 / M8S + M8D: the decision is re-derived mechanically; floors, bindings and the package are unchanged."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
W8 = _REPO / "reports" / "w8"
BASELINE_SHA = "e653825035e5190fff950d3f82e276ac207753d5"
pytestmark = pytest.mark.skipif(not (W8 / "static_baseline.json").exists(), reason="selection not yet recorded")


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=_REPO, capture_output=True, text=True)


# --------------------------------------------------------------------------- m8s_selection_as_declared


def test_the_recorded_selection_is_re_derived_mechanically() -> None:
    from scripts.w8_select import select_all

    recorded = json.loads((W8 / "static_baseline.json").read_text(encoding="utf-8"))
    derived = select_all()
    assert derived["selection_rule"] == recorded["selection_rule"]
    for role, decision in recorded["roles"].items():
        again = derived["roles"][role]
        for key in ("outcome", "selected", "best", "eligible", "not_measurable", "exp1_decision"):
            assert again.get(key) == decision.get(key), (role, key)


def test_the_selection_rule_was_committed_before_any_arm_result() -> None:
    from scripts.w8_select import selection_rule_declared_at

    declared = selection_rule_declared_at()
    first_result = _git("log", "--diff-filter=A", "--format=%H", "--", "reports/w8/arms").stdout.split()[-1]
    gold_freeze = _git("log", "--diff-filter=A", "--format=%H", "--", "reports/w8/gold/DIGESTS.json").stdout.split()[-1]
    assert _git("merge-base", "--is-ancestor", declared, gold_freeze).returncode == 0
    assert _git("merge-base", "--is-ancestor", gold_freeze, first_result).returncode == 0
    assert declared != first_result and gold_freeze != first_result


@pytest.mark.parametrize("role", ["ROUTE", "REWRITE", "EXTRACT", "EVIDENCE", "VERIFY"])
def test_every_declared_arm_has_a_result_or_a_recorded_status(role: str) -> None:
    """E-W8-5 (owner-authorised successor repair, test only): coverage is checked against the authoritative
    on-disk arm/status records; the selection output lists only the arms that compete under the rule."""
    from mao.benchmarks.static_router.spec import ROLES

    spec = ROLES[role]
    status = json.loads((W8 / "static_baseline.json").read_text(encoding="utf-8"))["roles"][role]["arm_status"]
    assert set(status) == set(spec.arms)
    assert set(status.values()) <= {"MEASURED", "NOT_MEASURABLE"}
    downstream = W8 / "downstream" / f"{role.lower()}.json"
    composed = json.loads(downstream.read_text(encoding="utf-8"))["arms"] if role == "REWRITE" else {}
    for arm in (*spec.arms, *spec.not_applicable):
        path = W8 / "arms" / role.lower() / f"{arm.lower()}.json"
        recorded = json.loads(path.read_text(encoding="utf-8"))["status"] if path.exists() else composed[arm]["status"]
        assert recorded in {"MEASURED", "NOT_MEASURABLE", "NOT_APPLICABLE"}, (role, arm)
        if arm in spec.not_applicable:
            assert recorded == "NOT_APPLICABLE", (role, arm)


@pytest.mark.parametrize("role", ["ROUTE", "REWRITE", "EXTRACT", "EVIDENCE", "VERIFY"])
def test_each_role_has_a_conformant_exp1_record(role: str) -> None:
    from mao.benchmarks.static_router.records import validate_experiment

    record = json.loads((W8 / "experiments" / f"w8-{role.lower()}.json").read_text(encoding="utf-8"))
    validate_experiment(record)
    assert record["proposal_only"] is True and "DEFERRED" in record["latency_resources_cost"]["latency"]


def test_every_run_file_is_conformant_and_content_free() -> None:
    from mao.benchmarks.static_router.records import validate_run_file

    files = sorted((W8 / "runs").rglob("*.jsonl"))
    assert files
    for path in files:
        validate_run_file(path)


# --------------------------------------------------------------------------- m8s_trust_floors_deterministic / no drift


def test_floors_gateway_trust_and_bindings_are_unchanged_since_the_baseline() -> None:
    frozen = ["mao/agents", "mao/safety", "mao/trust", "mao/graph.py", "mao/providers/gateway.py",
              "mao/rag", "mao/core/state.py", "mao/prompts", "manifests/retrieval_package.manifest.json"]
    # W8's own claim, on the accepted W8 candidate: the joined tree also carries W9/W10 changes (attested at the Join).
    w8 = "1fcae8881992da2542077a86323d64fd5ea5f1e3"
    changed = _git("diff", "--name-only", BASELINE_SHA, w8, "--", *frozen).stdout.split()
    assert changed == []
    providers = _git("diff", "--name-only", BASELINE_SHA, w8, "--", "mao/providers").stdout.split()
    assert set(providers) <= {"mao/providers/registry.py", "mao/providers/llm/local_hf.py"}


def test_the_route_floors_are_the_production_predicates() -> None:
    from mao.benchmarks.static_router.arms import route_floor

    assert route_floor("hello") == "chitchat"
    assert route_floor("what is tau?") is None
    assert route_floor("what is tau?", {"attachment": {"kind": "report"}}) == "clinical"


# --------------------------------------------------------------------------- m8d_package_unchanged


@pytest.mark.parametrize("role", ["rewrite", "extract"])
def test_the_downstream_runs_saw_the_frozen_package_before_and_after(role: str) -> None:
    from scripts.w8_downstream import COMBINED_CHECKSUM, PACKAGE_DIGEST

    body = json.loads((W8 / "downstream" / f"{role}.json").read_text(encoding="utf-8"))
    for state in (body["package_state_before"], body["package_state_after"]):
        assert state["package_digest"] == PACKAGE_DIGEST
        assert state["combined_manifest_checksum"] == COMBINED_CHECKSUM
        assert state["alias_target"] == state["collection"] and state["promoted_policy_is_none"] is True


def test_the_package_pins_hold_in_this_checkout() -> None:
    from mao.agents.sufficiency import PROMOTED_POLICY
    from mao.artifacts.index_manifest import combined_manifest_checksum
    from mao.rag.retrieval_package import PROMOTED_PACKAGE_PATH, load_package, verify_against_shipped_manifests
    from scripts.w8_downstream import COMBINED_CHECKSUM, PACKAGE_DIGEST

    package = load_package(PROMOTED_PACKAGE_PATH)
    verify_against_shipped_manifests(package)
    assert package.digest == PACKAGE_DIGEST and combined_manifest_checksum() == COMBINED_CHECKSUM
    assert PROMOTED_POLICY is None
