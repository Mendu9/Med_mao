"""The public repository's quick tests: no secret, read-only rights, actions fixed by commit, and only parts that exist."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / "deploy" / "github" / "tests.yml").read_text(encoding="utf-8")
FLOW = yaml.safe_load(TEXT)
JOB = FLOW["jobs"]["test"]


def test_it_has_read_only_rights_and_no_secret() -> None:
    assert FLOW["permissions"] == {"contents": "read"} and "permissions" not in JOB
    assert "secrets" not in TEXT and "pull_request_target" not in TEXT
    assert JOB["steps"][0]["with"]["persist-credentials"] is False


def test_every_action_is_fixed_by_its_commit() -> None:
    used = [step["uses"] for step in JOB["steps"] if "uses" in step]
    assert len(used) == 2 and all(re.fullmatch(r"actions/[a-z-]+@[0-9a-f]{40}", name) for name in used), used


def test_it_ends_after_fifteen_minutes_and_installs_only_what_is_locked() -> None:
    assert JOB["timeout-minutes"] <= 15
    installs = re.findall(r"pip install [^\n]*", TEXT)
    assert installs and all("--require-hashes --only-binary :all:" in line for line in installs), installs


def test_every_named_part_exists_and_none_is_named_twice() -> None:
    paths = [path for part in JOB["strategy"]["matrix"]["include"] for path in part["paths"].split()]
    assert len(paths) == len(set(paths)) > 10
    missing = [path for path in paths if not list((ROOT / path).glob("**/test_*.py"))]
    assert not missing, f"the workflow names parts that this tree does not carry: {missing}"


def test_the_network_guard_is_on() -> None:
    (run,) = [step["run"] for step in JOB["steps"] if "pytest" in step.get("run", "") and "TEST_PATHS" in step["run"]]
    assert "-p scripts.w8_repro.pytest_guard" in run and "MAO_ALLOW_NETWORK_TESTS" not in TEXT
