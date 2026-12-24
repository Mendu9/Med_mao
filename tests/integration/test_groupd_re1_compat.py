"""RE-1 compatibility extension 1.0.0 (owner ruling E-GD-1): narrow, enumerated, non-request only.

Positive: every tracked W8 / W9 / Join run normalizes (84 / 18 / 3), ids are canonical and one-to-one.
Negative / privacy: unknown keys, free text, identifiers outside the frozen benchmark, request runs, unknown
datasets, and a zero/estimated latency are refused or never produced. Tamper: an edited gold set or run is caught.
Backward compatibility: W10's strict validator is unchanged - it still refuses the legacy files and accepts every
strict run; the operator-only API boundary is untouched.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from mao.observability import compat
from mao.observability.compat import CompatError, normalise_file, normalise_lines, normalise_set, tracked_runs
from mao.observability.reader import parse_lines, read_run
from mao.observability.run_event import RunEventError

ROOT = Path(__file__).resolve().parents[2]
#: a W8 hosted-model run (model.called events with benchmark item ids), not a deterministic arm with no calls
W8_RUN = sorted((ROOT / "reports" / "w8" / "runs" / "evidence" / "slm_hosted_qwen").rglob("*.jsonl"))[0]
W9_RUN = sorted((ROOT / "reports" / "w9" / "runs").glob("*.jsonl"))[0]
SOURCE = {"path": "test", "sha256": "0" * 64}


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _first(lines: list[dict[str, Any]], event_type: str) -> dict[str, Any]:
    return next(e for e in lines[1:] if e["type"] == event_type)


class TestPositive:
    def test_every_tracked_run_normalizes_with_the_expected_counts(self) -> None:
        runs = tracked_runs()
        by_dir: dict[str, int] = {}
        for r in runs:
            by_dir[r.source["path"].split("/")[1]] = by_dir.get(r.source["path"].split("/")[1], 0) + 1
        assert by_dir == {"w8": 84, "w9": 18, "groupd": 3}

    def test_canonical_ids_are_unique_and_the_mapping_is_one_to_one(self) -> None:
        mapping = compat.run_id_map(tracked_runs())
        canonical = [v["canonical"] for v in mapping.values()]
        assert len(set(canonical)) == len(canonical) == len(mapping) == 105
        for original, entry in mapping.items():
            assert entry["canonical"] == (original if original.startswith("run_") else f"run_{original}")

    def test_original_files_are_only_read(self) -> None:
        before = W9_RUN.read_bytes()
        normalise_file(W9_RUN)
        assert W9_RUN.read_bytes() == before

    def test_normalization_is_idempotent_and_deterministic(self) -> None:
        a, b = normalise_file(W8_RUN), normalise_file(W8_RUN)
        assert a == b
        assert normalise_lines(_lines(W8_RUN), SOURCE).run == a.run

    def test_missing_w8_latency_is_not_measured_never_zero(self) -> None:
        for r in tracked_runs():
            done = [e for e in r.run.events if e.type == "run.completed"]
            if r.latency_status == compat.NOT_MEASURED:
                assert not done or "latency_ms" not in done[-1].attrs
                assert r.latency_reason
            else:
                assert done and done[-1].attrs["latency_ms"] > 0


class TestNegative:
    def test_an_unknown_extra_key_is_refused(self) -> None:
        lines = _lines(W8_RUN)
        _first(lines, "run.started").setdefault("attrs", {})["operator_note"] = "x"
        with pytest.raises(CompatError, match="not an enumerated compatibility attribute"):
            normalise_lines(lines, SOURCE)

    @pytest.mark.parametrize("value", ["Patient John Smith DOB 1950-01-01", "MRN-4471", "AB-A-99-not-in-benchmark"])
    def test_free_text_or_foreign_identifiers_are_refused(self, value: str) -> None:
        lines = _lines(W8_RUN)
        event = next(e for e in lines[1:] if "item_id" in (e.get("attrs") or {}))
        event["attrs"]["item_id"] = value
        with pytest.raises(CompatError):
            normalise_lines(lines, SOURCE)

    @pytest.mark.parametrize("field, value", [("stage_id", "Patient John Smith DOB 1950"), ("ts", "Patient John Smith"),
                                              ("ts", "not a time")])
    def test_free_text_in_event_fields_is_refused(self, field: str, value: str) -> None:
        lines = _lines(W8_RUN)
        _first(lines, "model.called")[field] = value
        with pytest.raises(CompatError):
            normalise_lines(lines, SOURCE)

    @pytest.mark.parametrize("doc_id", ["John.Smith:MRN-4471", "PMC123abc", "Smith_John_Hospital_Ward_7_bed_2_xxxxx"])
    def test_a_result_doc_id_outside_the_corpus_form_is_refused(self, doc_id: str) -> None:
        lines = _lines(next(p for p in sorted((ROOT / "reports" / "w9" / "runs").glob("w9__served__*.jsonl"))))
        event = next(e for e in lines[1:] if (e.get("attrs") or {}).get("results"))
        event["attrs"]["results"][0]["doc_id"] = doc_id
        with pytest.raises(CompatError):
            normalise_lines(lines, SOURCE)

    def test_a_wrongly_typed_extra_is_refused(self) -> None:
        lines = _lines(W8_RUN)
        _first(lines, "run.started")["attrs"]["n_items"] = "26"
        with pytest.raises(CompatError):
            normalise_lines(lines, SOURCE)

    def test_a_request_run_is_refused(self) -> None:
        lines = _lines(W8_RUN)
        lines[0]["kind"] = "request"
        with pytest.raises(CompatError, match="non-request runs only"):
            normalise_lines(lines, SOURCE)

    def test_an_unknown_dataset_is_refused(self) -> None:
        lines = _lines(W8_RUN)
        lines[0]["identities"]["dataset"] = "dataset:private-ward-notes@1.0.0#" + "a" * 64 + "/held_out"
        with pytest.raises(CompatError, match="not a frozen public benchmark"):
            normalise_lines(lines, SOURCE)

    def test_a_core_attribute_is_still_checked_strictly(self) -> None:
        lines = _lines(W8_RUN)
        _first(lines, "model.called")["attrs"]["input_tokens"] = -1
        with pytest.raises(RunEventError):
            normalise_lines(lines, SOURCE)

    def test_an_omission_outside_the_enumerated_set_is_refused(self) -> None:
        lines = _lines(W8_RUN)
        del _first(lines, "model.called")["attrs"]["role"]
        with pytest.raises(RunEventError):
            normalise_lines(lines, SOURCE)

    def test_a_non_benchmark_run_may_not_drop_its_latency(self) -> None:
        lines = _lines(W9_RUN)
        done = _first(lines, "run.completed")
        done["attrs"] = {"terminal_state": "SUCCEEDED"}
        with pytest.raises(CompatError, match="only a benchmark run"):
            normalise_lines(lines, SOURCE)


class TestCollisionAndTamper:
    def test_two_files_claiming_one_canonical_id_are_refused(self, tmp_path: Path) -> None:
        legacy = _lines(W9_RUN)
        hexid = legacy[0]["run_id"]
        prefixed = copy.deepcopy(legacy)
        for line in prefixed:
            line["run_id"] = f"run_{hexid}"
        a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
        a.write_text("\n".join(json.dumps(x) for x in legacy), encoding="utf-8")
        b.write_text("\n".join(json.dumps(x) for x in prefixed), encoding="utf-8")
        with pytest.raises(CompatError, match="claimed by"):
            normalise_set([a, b], root=tmp_path)

    def test_a_tampered_gold_set_stops_every_normalization(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        import shutil

        for rel in ("reports/w8/gold", "reports/w9/lab/datasets", "reports/w7s1/evalset", "reports/w9/evalset"):
            shutil.copytree(ROOT / rel, tmp_path / rel)
        gold = tmp_path / "reports/w8/gold/route.json"
        body = json.loads(gold.read_text(encoding="utf-8"))
        body["items"][0]["query"] = body["items"][0].get("query", "") + " edited"
        gold.write_text(json.dumps(body), encoding="utf-8")
        monkeypatch.setattr(compat, "REPO_ROOT", tmp_path)
        compat.known_datasets.cache_clear()
        try:
            with pytest.raises(CompatError, match="hash to"):
                compat.known_datasets()
        finally:
            compat.known_datasets.cache_clear()

    def test_a_tampered_run_byte_changes_its_recorded_digest(self, tmp_path: Path) -> None:
        copy_path = tmp_path / "run.jsonl"
        copy_path.write_bytes(W8_RUN.read_bytes() + b"\n")
        assert normalise_file(copy_path, root=tmp_path).source["sha256"] != normalise_file(W8_RUN).source["sha256"]


class TestBackwardCompatibility:
    def test_the_strict_w10_validator_still_refuses_the_legacy_files(self) -> None:
        with pytest.raises(RunEventError):
            read_run(W8_RUN)
        with pytest.raises(RunEventError):
            parse_lines(W9_RUN.read_text(encoding="utf-8"))

    def test_the_join_scoring_run_is_strict_re1(self) -> None:
        strict = sorted((ROOT / "reports" / "groupd" / "runs").glob("run_*.jsonl"))
        assert strict and all(read_run(p).run_id == p.stem for p in strict)

    def test_request_runs_are_not_widened(self) -> None:
        from mao.observability.run_event import check_attrs

        with pytest.raises(RunEventError):
            check_attrs("model.called", {"role": "x", "item_id": "AB-A-01"}, request=True)

    def test_the_operator_only_runs_api_is_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from fastapi.testclient import TestClient

        from mao.api.main import app

        monkeypatch.delenv("MAO_OPERATOR_API_KEY", raising=False)
        assert TestClient(app).get("/runs").status_code == 404


class TestCommittedRecordsMatchTheFiles:
    """The committed mapping and validation record are re-derived from the run files (drift fails CI)."""

    def test_run_id_map_and_validation_record_re_derive(self) -> None:
        """On the RE-1 1.1.0 checksum basis (reports/groupd/re1_checksum_correction.v1.1.0.json): the 1.0.0 value
        must be the one the correction explains, and the file's canonical checksum must be the corrected one. A
        content change or an unexplained recorded value still fails, on an LF or a CRLF checkout alike."""
        from scripts.re1_checksum_correction import OUT, canonical_bytes, canonical_sha256

        correction = {r["path"]: r for r in json.loads(canonical_bytes(OUT.read_bytes()).decode("utf-8"))["runs"]}

        def corrected(path: str, recorded: str) -> str:
            run = correction.get(path)
            return run["sha256_canonical"] if run and run["sha256_recorded_1_0_0"] == recorded else f"UNEXPLAINED:{recorded}"

        def on_disk(path: str) -> str:
            return canonical_sha256((ROOT / path).read_bytes())

        runs = tracked_runs()
        committed = json.loads((ROOT / "reports" / "groupd" / "run_id_map.json").read_text(encoding="utf-8"))
        derived = compat.run_id_map(runs)
        assert {k: {**v, "sha256": corrected(v["path"], v["sha256"])} for k, v in committed["mapping"].items()} == {
            k: {**v, "sha256": on_disk(v["path"])} for k, v in derived.items()}
        record = json.loads((ROOT / "reports" / "groupd" / "re1_compat_validation.json").read_text(encoding="utf-8"))
        assert {r["path"]: corrected(r["path"], r["sha256"]) for r in record["runs"]} == {
            r.source["path"]: on_disk(r.source["path"]) for r in runs}
