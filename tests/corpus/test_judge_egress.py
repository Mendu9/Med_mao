"""P08-A2 A2.6: build-time benchmark judging is a named egress flow carrying public evidence only."""
from __future__ import annotations

import pytest

from mao.trust.classes import TrustClass
from mao.trust.egress import policy as P
from mao.trust.egress.gateway import EgressRefused, authorise
from mao.trust.egress.policy import Destination, EgressPurpose, allowed_classes, is_named

_FLOW = (Destination.MODEL_PROVIDER, EgressPurpose.BENCHMARK_JUDGING)


def test_benchmark_judging_is_its_own_named_purpose() -> None:
    assert EgressPurpose.BENCHMARK_JUDGING.value == "benchmark_judging"
    assert is_named(*_FLOW)


def test_benchmark_judging_admits_public_evidence_only() -> None:
    assert allowed_classes(*_FLOW) == frozenset({TrustClass.PUBLIC_EVIDENCE})


@pytest.mark.parametrize("borrowed", [TrustClass.SAFE_DERIVED_TEXT, TrustClass.SAFE_SYNTHESIS_CONTEXT,
                                      TrustClass.SAFE_EVIDENCE_QUERY])
def test_benchmark_judging_refuses_request_derived_classes(borrowed: TrustClass) -> None:
    with pytest.raises(EgressRefused):
        authorise(destination=_FLOW[0], purpose=_FLOW[1], trust_class=borrowed, texts=("t",))


def test_benchmark_judging_is_only_a_model_provider_flow() -> None:
    assert not is_named(Destination.WEB_SEARCH, EgressPurpose.BENCHMARK_JUDGING)
    assert not is_named(Destination.SCHOLARLY_API, EgressPurpose.BENCHMARK_JUDGING)


def test_policy_version_2026_09_5_is_recorded_with_the_judging_row() -> None:
    assert P.EGRESS_POLICY_VERSION == "2026.09-5"
    table = {(d, p): c for d, p, c in P.table_for("2026.09-5")}
    assert table[("model_provider", "benchmark_judging")] == ("public_evidence",)
    assert ("model_provider", "benchmark_judging") not in {(d, p) for d, p, _ in P.table_for("2026.09-4")}
