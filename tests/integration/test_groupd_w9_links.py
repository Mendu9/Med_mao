"""GD-R2: the Join's append-only W9 link records re-derive from pinned W9 evidence and fail closed when mutated."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scripts.groupd_join import successor_links
from scripts.groupd_w9_links import CONTROL, OUT, arm_assignment, build

ROOT = Path(__file__).resolve().parents[2]


def _copy(tmp: Path, rel: str) -> None:
    (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / rel, tmp / rel)


@pytest.fixture
def tmp_root(tmp_path: Path) -> Path:
    body = json.loads(OUT.read_text(encoding="utf-8"))
    entries = [*body["links"], *(r for c in body["control_experiments"] for r in c["runs"])]
    for rel in {ev["source"]["path"] for e in entries for ev in e["evidence"]} | {"reports/groupd/w9_link_successors.json"}:
        if (ROOT / rel).exists():
            _copy(tmp_path, rel)
    return tmp_path


def test_the_committed_record_re_derives_from_the_w9_sources() -> None:
    """Byte-for-byte, except that each ``run_sha256`` is compared on the RE-1 1.1.0 checksum basis
    (reports/groupd/re1_checksum_correction.v1.1.0.json), so the record re-derives on an LF or a CRLF checkout."""
    from scripts.re1_checksum_correction import OUT as CORRECTION, canonical_bytes, canonical_sha256

    correction = {r["path"]: r for r in json.loads(canonical_bytes(CORRECTION.read_bytes()).decode("utf-8"))["runs"]}

    def rebased(node: object, recorded: bool) -> object:
        if isinstance(node, list):
            return [rebased(item, recorded) for item in node]
        if not isinstance(node, dict):
            return node
        out = {k: rebased(v, recorded) for k, v in node.items()}
        if "run_sha256" in node:
            path = node["run_file"]
            run = correction.get(path)
            out["run_sha256"] = ((run["sha256_canonical"] if run and run["sha256_recorded_1_0_0"] == node["run_sha256"]
                                  else f"UNEXPLAINED:{node['run_sha256']}") if recorded
                                 else canonical_sha256((ROOT / path).read_bytes()))
        return out

    committed = json.loads(OUT.read_text(encoding="utf-8"))
    assert rebased(json.loads(json.dumps(build())), recorded=False) == rebased(committed, recorded=True)
    assert json.dumps(committed, indent=1, sort_keys=True) + "\n" == canonical_bytes(OUT.read_bytes()).decode("utf-8")


def test_the_arm_assignment_is_the_w9_code_not_a_typed_table() -> None:
    assert arm_assignment() == {"A": CONTROL, "served": "exp:sufficiency/w9.r-suff@1", "C": "exp:ontology/w9.r-armc@1"}


def test_all_four_runs_resolve_and_nothing_is_unresolved() -> None:
    body = json.loads(OUT.read_text(encoding="utf-8"))
    assert body["unresolved"] == [] and len(body["links"]) == 2
    assert [c["experiment_id"] for c in body["control_experiments"]] == [CONTROL]
    control = body["control_experiments"][0]
    assert control["kind"] == "CONTROL_DIAGNOSTIC" and "metrics" not in control and "decision" not in control
    assert all(e["provenance"].startswith("JOIN_PROVENANCE_REPAIR") for e in body["links"])


def test_a_missing_record_resolves_nothing(tmp_path: Path) -> None:
    assert successor_links(tmp_path) == ({}, {}, [])


def test_tampered_evidence_is_a_problem(tmp_root: Path) -> None:
    pinned = tmp_root / "reports/w9/residuals/lists/w7s1.json"
    pinned.write_text(pinned.read_text(encoding="utf-8") + " ", encoding="utf-8")
    _, _, problems = successor_links(tmp_root)
    assert any("no longer matches its pin" in p for p in problems)


def test_a_duplicate_link_is_a_problem(tmp_root: Path) -> None:
    path = tmp_root / "reports/groupd/w9_link_successors.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["links"].append(body["links"][0])
    path.write_text(json.dumps(body), encoding="utf-8")
    assert any("duplicate link" in p for p in successor_links(tmp_root)[2])


def test_an_orphan_link_is_not_a_validated_run(tmp_root: Path) -> None:
    from mao.observability.compat import tracked_runs

    path = tmp_root / "reports/groupd/w9_link_successors.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["links"][0] = {**body["links"][0], "run": "run_" + "f" * 32}
    path.write_text(json.dumps(body), encoding="utf-8")
    resolved, _, _ = successor_links(tmp_root)
    assert "run_" + "f" * 32 in resolved and "run_" + "f" * 32 not in {r.run_id for r in tracked_runs()}


def test_the_committed_link_record_is_ok() -> None:
    record = json.loads((ROOT / "reports" / "groupd" / "lab_run_links.json").read_text(encoding="utf-8"))
    assert record["ok"] and record["dangling_runs"] == [] and record["runs_resolved_through_gd_r2_records"] == 4


def _links_with(monkeypatch: pytest.MonkeyPatch, records: tuple) -> int:
    import scripts.groupd_join as gj

    monkeypatch.setattr(gj, "successor_links", lambda root=ROOT: records)
    monkeypatch.setattr(gj, "_write", lambda name, body: None)
    return gj.links()


def test_without_the_records_the_link_gate_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _links_with(monkeypatch, ({}, {}, [])) == 1  # the four W9 runs dangle again


def test_an_orphan_link_fails_the_link_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.groupd_join import successor_links as real

    resolved, controls, problems = real(ROOT)
    resolved = {**resolved, "run_" + "f" * 32: {"exp:ontology/w9.r-armc@1"}}
    assert _links_with(monkeypatch, (resolved, controls, list(problems))) == 1


def test_the_committed_records_pass_the_link_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.groupd_join import successor_links as real

    assert _links_with(monkeypatch, real(ROOT)) == 0
