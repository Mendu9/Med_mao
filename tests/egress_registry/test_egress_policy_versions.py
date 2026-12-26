"""P2-1 review F7 (carried from Phase 1, closed in Phase 2 U-3): every egress policy version a trace can cite is
dereferenceable to the exact table it named, and the registry fails closed on anything else.

Lives outside tests/trust and tests/safety, which are registered Phase-1 corpora that must stay byte-identical."""
from __future__ import annotations

import pytest

from mao.trust.egress import policy as P
from mao.trust.egress.policy import Destination, EgressPurpose


def test_the_live_version_dereferences_to_the_live_table() -> None:
    assert P.EGRESS_POLICY_VERSION in P.policy_versions()
    assert P.table_for(P.EGRESS_POLICY_VERSION) == P._live_rows()


def test_every_recorded_version_reconstructs_its_documented_decision() -> None:
    """The deltas between versions are the decisions the history records, not merely different strings."""
    tables = {v: {(d, p): c for d, p, c in P.table_for(v)} for v in P.policy_versions()}
    assert P.policy_versions() == ["2026.09-1", "2026.09-2", "2026.09-3", "2026.09-4", "2026.09-5"]
    v1, v2, v3, v4, v5 = (tables[v] for v in P.policy_versions())
    assert ("model_provider", "image_analysis") in v1 and ("model_provider", "image_analysis") not in v2  # M-2
    assert ("external_memory", "memory_read") in v2 and ("external_memory", "memory_read") not in v1
    assert ("vector_store", "embedding") in v2 and ("vector_store", "embedding") not in v3  # AR17-5b
    assert v4[("scholarly_api", "corpus_acquisition")] == ("public_evidence",)  # P2-1-1
    assert ("scholarly_api", "corpus_acquisition") not in v3
    assert v5[("model_provider", "benchmark_judging")] == ("public_evidence",)  # P08-A2
    assert ("model_provider", "benchmark_judging") not in v4


@pytest.mark.parametrize("version", ["2026.09-6", "2026.08-1", "latest", "2026.09-5 "])
def test_an_unknown_version_is_refused_not_answered_with_the_current_table(version: str) -> None:
    with pytest.raises(KeyError, match="unknown egress policy version"):
        P.table_for(version)


@pytest.mark.parametrize("version", [None, "", "   ", 4, b"2026.09-4"])
def test_an_absent_or_malformed_version_is_refused(version: object) -> None:
    with pytest.raises(ValueError, match="malformed egress policy version"):
        P.table_for(version)


def test_a_row_change_without_a_version_bump_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    widened = dict(P._ALLOWED)
    widened[(Destination.ANALYTICS, EgressPurpose.ROUTING)] = frozenset()
    monkeypatch.setattr(P, "_ALLOWED", widened)
    with pytest.raises(ValueError, match="without a version bump"):
        P._validate_registered()


def test_a_bump_without_recording_the_table_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(P, "EGRESS_POLICY_VERSION", "2026.10-1")
    with pytest.raises(ValueError, match="not recorded in the version registry"):
        P._validate_registered()


def test_recorded_tables_never_admit_a_never_external_class() -> None:
    from mao.trust.classes import NEVER_EXTERNAL

    forbidden = {c.value for c in NEVER_EXTERNAL}
    for version in P.policy_versions():
        for destination, purpose, classes in P.table_for(version):
            assert not forbidden & set(classes), (version, destination, purpose)


def test_default_deny_is_unchanged() -> None:
    assert P.allowed_classes(Destination.ANALYTICS, EgressPurpose.ROUTING) == frozenset()
    assert not P.is_named(Destination.ANALYTICS, EgressPurpose.ROUTING)
    assert P.allowed_classes(Destination.MODEL_PROVIDER, EgressPurpose.IMAGE_ANALYSIS) == frozenset()


def test_the_gateway_cites_a_dereferenceable_version() -> None:
    from mao.trust.egress import gateway

    assert gateway.EGRESS_POLICY_VERSION == P.EGRESS_POLICY_VERSION
    assert P.table_for(gateway.EGRESS_POLICY_VERSION)
