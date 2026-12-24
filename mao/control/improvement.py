"""Improvement domain, proposal stage only: observe, cluster, propose — never apply.

The Improvement Graph's path runs from failure to promotion::

    failure -> classification -> repeated-pattern cluster -> proposal
            -> offline evaluation -> regression evaluation -> promotion decision

Wave 3.5 builds the first four steps and stops. Evaluation, promotion and
release belong to the registry/promotion work of Waves 7-10, and this module
reaches none of them. It has no function that applies a proposal, writes a file,
or imports a registry, provider, prompt, store or artifact publisher —
``tests/control/test_boundaries.py`` checks that by reading this file's import
graph and calls, not by trusting this paragraph.

Observations are content-free: a component, a failure class and a short
signature such as a test node id or an exception type. They are how a repeated
pattern is recognised without a trace becoming a store of what was said.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from mao.control.errors import ControlContractError, require_text
from mao.control.lifecycle import FailureClass

#: The only status a proposal can have here. Promotion is a later wave's boundary.
PROPOSED = "proposed"

_MAX_SIGNATURE = 200


@dataclass(frozen=True)
class FailureObservation:
    """One classified failure, reduced to what a pattern needs and nothing more."""

    task_id: str
    component: str
    failure_class: FailureClass
    signature: str
    source_ref: str  # where the full evidence lives: a log path, a run note, a report

    def __post_init__(self) -> None:
        for name in ("task_id", "component", "signature", "source_ref"):
            require_text(getattr(self, name), name)
        if len(self.signature) > _MAX_SIGNATURE or "\n" in self.signature:
            raise ControlContractError(
                "a signature is a short single-line key (a test id, an error type), not a "
                "captured message; keep the content in the log source_ref points at"
            )

    @property
    def pattern(self) -> tuple[str, str, str]:
        return (self.component, self.failure_class.value, self.signature)


@dataclass(frozen=True)
class ChangeProposal:
    """A proposed persistent change and the evidence for it. Cannot be born promoted."""

    proposal_id: str
    target_component: str
    hypothesis: str
    observations: tuple[FailureObservation, ...]
    required_evaluations: tuple[str, ...]
    status: str = PROPOSED

    def __post_init__(self) -> None:
        for name in ("proposal_id", "target_component", "hypothesis"):
            require_text(getattr(self, name), name)
        object.__setattr__(self, "observations", tuple(self.observations))
        object.__setattr__(self, "required_evaluations", tuple(self.required_evaluations))
        if self.status != PROPOSED:
            raise ControlContractError(
                f"status {self.status!r}: this layer only proposes; evaluation and promotion "
                "happen behind a promotion boundary this module does not reach"
            )
        if not self.observations:
            raise ControlContractError("a proposal with no observed failure has no evidence")
        if not self.required_evaluations:
            raise ControlContractError(
                "a proposal must name the evaluations that would justify it, including the "
                "regression it must not cause"
            )


def cluster(observations: Iterable[FailureObservation]) -> Mapping[tuple[str, str, str], tuple[FailureObservation, ...]]:
    """Group observations by (component, class, signature), in first-seen order."""
    groups: dict[tuple[str, str, str], list[FailureObservation]] = {}
    for observation in observations:
        groups.setdefault(observation.pattern, []).append(observation)
    return {key: tuple(value) for key, value in groups.items()}


def propose(
    observations: Iterable[FailureObservation],
    *,
    required_evaluations: Sequence[str],
    min_repeats: int = 2,
) -> tuple[ChangeProposal, ...]:
    """One proposal per pattern seen at least *min_repeats* times. Deterministic ids."""
    if min_repeats < 2:
        raise ControlContractError("a single occurrence is an incident, not a repeated pattern")
    proposals = []
    for (component, failure, signature), members in cluster(observations).items():
        if len(members) < min_repeats:
            continue
        digest = hashlib.sha256(f"{component}\x00{failure}\x00{signature}".encode()).hexdigest()
        proposals.append(
            ChangeProposal(
                proposal_id=f"cp_{digest[:16]}",
                target_component=component,
                hypothesis=(
                    f"{len(members)} {failure} failures with signature {signature!r} in "
                    f"{component} share a cause worth a persistent change"
                ),
                observations=members,
                required_evaluations=tuple(required_evaluations),
            )
        )
    return tuple(proposals)


__all__ = ["PROPOSED", "ChangeProposal", "FailureObservation", "cluster", "propose"]
