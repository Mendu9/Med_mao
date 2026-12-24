"""The frozen data is the data: every pinned file hashes to its frozen sha256, and its declared counts hold."""
from __future__ import annotations

import pytest

from tests.applicability import harness as H


@pytest.mark.parametrize("path", sorted(H.PINS), ids=lambda p: p.relative_to(H.ROOT).as_posix())
def test_each_frozen_file_has_its_pinned_sha256(path) -> None:
    assert H.sha256_of(path) == H.PINS[path]


@pytest.mark.parametrize("path", sorted(H.PINS), ids=lambda p: p.relative_to(H.ROOT).as_posix())
def test_each_pin_is_the_committed_blob(path) -> None:
    """The pin equals the sha256 of the blob git holds at HEAD, whatever the working copy's line endings."""
    import hashlib
    import subprocess

    rel = path.relative_to(H.ROOT).as_posix()
    blob = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=H.ROOT, capture_output=True, check=True).stdout
    assert hashlib.sha256(blob).hexdigest() == H.PINS[path]


def test_crlf_normalisation_is_what_makes_the_pin_platform_independent(tmp_path) -> None:
    lf = b'{\n "a": 1\n}'
    crlf = tmp_path / "crlf.json"
    crlf.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert H.committed_bytes(crlf) == lf


def test_the_gold_holds_413_counted_and_14_adversarial_pairs() -> None:
    gold = H.gold()
    assert gold["dataset"] == "ev3-applicability@0.2.0" and gold["rule_version"] == "0.2.0"
    assert len(H.counted_pairs()) == gold["total_pairs"] == 413
    assert len(H.adversarial_pairs()) == gold["adversarial_count"] == 14
    assert len({p["id"] for p in H.all_pairs()}) == 427


def test_the_probe_set_holds_172_input_bearing_probes_24_typed_errors_and_7_specifications() -> None:
    accounting = H.probes()["probe_accounting"]
    probes = H.input_probes()
    assert len(probes) == accounting["input_bearing"] == 172
    assert sum(1 for p in probes if p["expected_typed_error"]) == accounting["input_bearing_typed_error"] == 24
    assert len(H.specification_records()) == accounting["specification_records"] == 7
    assert accounting["total"] == 179


def test_the_gold_and_probes_cite_the_ratified_texts_and_the_pinned_map() -> None:
    for record in (H.gold(), H.probes()):
        assert record["contract"]["sha256"] == "67d4beef6422ff60f2fbfd1e6aa27942a97a84b18e6a5be200ae5dcf3c4fc67f"
        assert record["evaluation_plan"]["sha256"] == "42568fd1c71702fd6b81ba29d1438a786de465c64a169c362da51d4ba64a77cc"
        assert record["related_terms"]["sha256"] == H.PINS[H.EV3_020 / "related_terms_rule_0_2.json"]


def test_the_engine_pins_the_same_related_term_map() -> None:
    from mao.applicability import engine

    assert engine.RELATED_TERMS_SHA256 == H.PINS[H.EV3_020 / "related_terms_rule_0_2.json"]
    # SR-05: the engine reads the packaged copy, which must be the frozen bytes (tests/applicability/test_packaged_map.py)
    assert engine.RELATED_TERMS_RESOURCE.read_bytes() == (H.EV3_020 / "related_terms_rule_0_2.json").read_bytes()
