"""The four domains sit on the five planes exactly as W3_5_CONTRACT.yaml maps them."""
from __future__ import annotations

from types import MappingProxyType

import pytest

from mao.control.domains import (
    DOMAIN_OWNERSHIP,
    DOMAIN_PLANES,
    GraphDomain,
    Plane,
    PlaneBinding,
    bindings_from_contract,
    validate_domain_planes,
)
from mao.control.errors import ControlContractError

#: The contract's architectural_invariants.mapping, as the YAML states it. Kept
#: literal so that editing DOMAIN_PLANES alone turns this red.
CONTRACT_MAPPING = {
    "TASK": {
        "primary_planes": ["EXECUTION_OPTIMIZATION"],
        "supporting_planes": ["EVALUATION_OBSERVABILITY", "TRUST_CONTROL"],
    },
    "EVIDENCE": {
        "primary_planes": ["KNOWLEDGE_RETRIEVAL", "REASONING_APPLICATION"],
        "constrained_by": ["TRUST_CONTROL"],
        "observed_by": ["EVALUATION_OBSERVABILITY"],
    },
    "EXECUTION": {
        "primary_planes": ["EXECUTION_OPTIMIZATION", "EVALUATION_OBSERVABILITY"],
        "constrained_by": ["TRUST_CONTROL"],
    },
    "IMPROVEMENT": {
        "primary_planes": ["EVALUATION_OBSERVABILITY"],
        "supporting_planes": ["EXECUTION_OPTIMIZATION"],
        "constrained_by": ["TRUST_CONTROL"],
    },
}


def test_there_are_five_planes_and_four_domains() -> None:
    assert len(Plane) == 5
    assert len(GraphDomain) == 4


def test_the_declared_mapping_is_the_contract_mapping() -> None:
    assert dict(DOMAIN_PLANES) == bindings_from_contract(CONTRACT_MAPPING)
    for domain, binding in DOMAIN_PLANES.items():
        assert binding.as_dict() == {
            k: sorted(v) for k, v in CONTRACT_MAPPING[domain.value].items()
        }


def test_the_declared_mapping_validates() -> None:
    validate_domain_planes()


def test_every_domain_declares_what_it_must_not_own() -> None:
    assert set(DOMAIN_OWNERSHIP) == set(GraphDomain)
    assert all(owns.strip() and forbidden.strip() for owns, forbidden in DOMAIN_OWNERSHIP.values())


def test_a_domain_that_owns_trust_is_refused() -> None:
    bad = dict(DOMAIN_PLANES)
    bad[GraphDomain.TASK] = PlaneBinding(primary=frozenset({Plane.EXECUTION_OPTIMIZATION, Plane.TRUST_CONTROL}))
    with pytest.raises(ControlContractError, match="TRUST_CONTROL as a primary"):
        validate_domain_planes(MappingProxyType(bad))


def test_a_domain_free_of_trust_is_refused() -> None:
    bad = dict(DOMAIN_PLANES)
    bad[GraphDomain.EXECUTION] = PlaneBinding(
        primary=frozenset({Plane.EXECUTION_OPTIMIZATION, Plane.EVALUATION_OBSERVABILITY})
    )
    with pytest.raises(ControlContractError, match="not bound to TRUST_CONTROL"):
        validate_domain_planes(MappingProxyType(bad))


def test_an_orphaned_plane_is_refused() -> None:
    bad = dict(DOMAIN_PLANES)
    bad[GraphDomain.EVIDENCE] = PlaneBinding(
        primary=frozenset({Plane.KNOWLEDGE_RETRIEVAL}),
        constrained_by=frozenset({Plane.TRUST_CONTROL}),
    )
    with pytest.raises(ControlContractError, match="REASONING_APPLICATION"):
        validate_domain_planes(MappingProxyType(bad))


def test_a_dropped_domain_is_refused() -> None:
    bad = {k: v for k, v in DOMAIN_PLANES.items() if k is not GraphDomain.IMPROVEMENT}
    with pytest.raises(ControlContractError, match="IMPROVEMENT"):
        validate_domain_planes(bad)


def test_one_plane_cannot_hold_two_roles_in_a_binding() -> None:
    with pytest.raises(ControlContractError, match="two roles"):
        PlaneBinding(
            primary=frozenset({Plane.EXECUTION_OPTIMIZATION}),
            constrained_by=frozenset({Plane.EXECUTION_OPTIMIZATION, Plane.TRUST_CONTROL}),
        )


def test_an_unknown_binding_key_is_refused() -> None:
    with pytest.raises(ControlContractError, match="unknown binding key"):
        bindings_from_contract({"TASK": {"primary_planes": ["EXECUTION_OPTIMIZATION"], "owns": ["x"]}})
