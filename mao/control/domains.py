"""The four graph domains, and where they sit on the five planes.

Wave 3.5 names four semantic ownership domains — Task, Evidence, Execution and
Improvement — and maps them onto the five planes the accepted architecture is
built from. The domains are a statement about **who owns which truth**. They are
not four graph engines, four stores or four packages, and they do not replace
the planes: every plane still exists, and each domain is bound to planes by
role rather than by absorbing them.

The mapping below is the one ``W3_5_CONTRACT.yaml`` authorizes, copied as data so
that a drift between the two is a failing test rather than a difference of
opinion. Two properties are checked rather than trusted
(:func:`validate_domain_planes`):

* **Trust is never owned by a graph domain.** ``TRUST_CONTROL`` appears in every
  binding, but only as a constraint or a support — never as a primary plane. A
  domain that owned trust could relax it for its own convenience, which is the
  "Task Graph cannot bypass trust/privacy gates" rule stated as a type.
* **No plane is orphaned.** Each of the five planes is primary for at least one
  domain or constrains all of them, so mapping the domains on cannot quietly
  delete a plane.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from mao.control.errors import ControlContractError


class Plane(str, Enum):
    """The five planes of the accepted MAO architecture."""

    KNOWLEDGE_RETRIEVAL = "KNOWLEDGE_RETRIEVAL"
    REASONING_APPLICATION = "REASONING_APPLICATION"
    EXECUTION_OPTIMIZATION = "EXECUTION_OPTIMIZATION"
    EVALUATION_OBSERVABILITY = "EVALUATION_OBSERVABILITY"
    TRUST_CONTROL = "TRUST_CONTROL"


class GraphDomain(str, Enum):
    """The four semantic ownership domains. Orthogonal to the planes."""

    TASK = "TASK"
    EVIDENCE = "EVIDENCE"
    EXECUTION = "EXECUTION"
    IMPROVEMENT = "IMPROVEMENT"


@dataclass(frozen=True)
class PlaneBinding:
    """How one domain relates to the planes. Each plane appears in at most one role."""

    primary: frozenset[Plane]
    supporting: frozenset[Plane] = frozenset()
    constrained_by: frozenset[Plane] = frozenset()
    observed_by: frozenset[Plane] = frozenset()

    def __post_init__(self) -> None:
        if not self.primary:
            raise ControlContractError("a domain with no primary plane is not placed anywhere")
        roles = (self.primary, self.supporting, self.constrained_by, self.observed_by)
        seen: set[Plane] = set()
        for role in roles:
            overlap = seen & role
            if overlap:
                raise ControlContractError(
                    f"plane(s) {sorted(p.value for p in overlap)} hold two roles in one binding"
                )
            seen |= role

    @property
    def planes(self) -> frozenset[Plane]:
        return self.primary | self.supporting | self.constrained_by | self.observed_by

    def as_dict(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {"primary_planes": sorted(p.value for p in self.primary)}
        for key, role in (
            ("supporting_planes", self.supporting),
            ("constrained_by", self.constrained_by),
            ("observed_by", self.observed_by),
        ):
            if role:
                out[key] = sorted(p.value for p in role)
        return out


def _planes(*names: Plane) -> frozenset[Plane]:
    return frozenset(names)


#: The contract's ``architectural_invariants.mapping``, verbatim.
DOMAIN_PLANES: Mapping[GraphDomain, PlaneBinding] = MappingProxyType(
    {
        GraphDomain.TASK: PlaneBinding(
            primary=_planes(Plane.EXECUTION_OPTIMIZATION),
            supporting=_planes(Plane.EVALUATION_OBSERVABILITY, Plane.TRUST_CONTROL),
        ),
        GraphDomain.EVIDENCE: PlaneBinding(
            primary=_planes(Plane.KNOWLEDGE_RETRIEVAL, Plane.REASONING_APPLICATION),
            constrained_by=_planes(Plane.TRUST_CONTROL),
            observed_by=_planes(Plane.EVALUATION_OBSERVABILITY),
        ),
        GraphDomain.EXECUTION: PlaneBinding(
            primary=_planes(Plane.EXECUTION_OPTIMIZATION, Plane.EVALUATION_OBSERVABILITY),
            constrained_by=_planes(Plane.TRUST_CONTROL),
        ),
        GraphDomain.IMPROVEMENT: PlaneBinding(
            primary=_planes(Plane.EVALUATION_OBSERVABILITY),
            supporting=_planes(Plane.EXECUTION_OPTIMIZATION),
            constrained_by=_planes(Plane.TRUST_CONTROL),
        ),
    }
)

#: What each domain owns, and what it must never own. The second column is the
#: anti-corruption rule; ``tests/control/test_boundaries.py`` enforces the parts
#: of it that an import graph can express.
DOMAIN_OWNERSHIP: Mapping[GraphDomain, tuple[str, str]] = MappingProxyType(
    {
        GraphDomain.TASK: (
            "work, dependencies, success criteria, gates, budgets, context profiles",
            "biomedical evidence truth; trust policy",
        ),
        GraphDomain.EVIDENCE: (
            "evidence, provenance, support/contradiction, applicability (C1-C6)",
            "worker, retry or lifecycle state; unprovenanced execution assertions",
        ),
        GraphDomain.EXECUTION: (
            "runs, workers, attempts, failures, checkpoints, traces",
            "evidence truth; the success criteria of the task it executes",
        ),
        GraphDomain.IMPROVEMENT: (
            "failure observations, clusters, change proposals",
            "any direct mutation of production, evidence truth or policy",
        ),
    }
)


def validate_domain_planes(mapping: Mapping[GraphDomain, PlaneBinding] = DOMAIN_PLANES) -> None:
    """Refuse a mapping that drops a domain, orphans a plane, or hands trust to a domain."""
    missing = set(GraphDomain) - set(mapping)
    if missing:
        raise ControlContractError(f"domain(s) not mapped: {sorted(d.value for d in missing)}")
    for domain, binding in mapping.items():
        if Plane.TRUST_CONTROL in binding.primary:
            raise ControlContractError(
                f"{domain.value} lists TRUST_CONTROL as a primary plane; trust constrains the "
                "graph domains and is owned by none of them"
            )
        if Plane.TRUST_CONTROL not in binding.planes:
            raise ControlContractError(
                f"{domain.value} is not bound to TRUST_CONTROL at all; every domain is subject to it"
            )
    primary_somewhere = set().union(*(b.primary for b in mapping.values()))
    orphaned = set(Plane) - primary_somewhere - {Plane.TRUST_CONTROL}
    if orphaned:
        raise ControlContractError(
            f"plane(s) {sorted(p.value for p in orphaned)} are primary for no domain; mapping the "
            "domains on must not delete a plane"
        )


def bindings_from_contract(mapping: Mapping[str, Mapping[str, object]]) -> dict[GraphDomain, PlaneBinding]:
    """Parse the contract's ``architectural_invariants.mapping`` block."""
    known = {"primary_planes", "supporting_planes", "constrained_by", "observed_by"}
    out: dict[GraphDomain, PlaneBinding] = {}
    for raw_domain, raw in mapping.items():
        unknown = set(raw) - known
        if unknown:
            raise ControlContractError(f"{raw_domain}: unknown binding key(s) {sorted(unknown)}")
        out[GraphDomain(raw_domain)] = PlaneBinding(
            primary=_role(raw_domain, raw, "primary_planes"),
            supporting=_role(raw_domain, raw, "supporting_planes"),
            constrained_by=_role(raw_domain, raw, "constrained_by"),
            observed_by=_role(raw_domain, raw, "observed_by"),
        )
    return out


def _role(domain: str, raw: Mapping[str, object], key: str) -> frozenset[Plane]:
    values = raw.get(key) or []
    if not isinstance(values, (list, tuple)):
        raise ControlContractError(f"{domain}.{key} must be a list")
    return frozenset(Plane(str(v)) for v in values)


__all__ = [
    "DOMAIN_OWNERSHIP",
    "DOMAIN_PLANES",
    "GraphDomain",
    "Plane",
    "PlaneBinding",
    "bindings_from_contract",
    "validate_domain_planes",
]
