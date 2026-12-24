"""The Wave-3.5 control layer: typed contracts between the four graph domains.

MAO keeps four semantic ownership domains — Task, Evidence, Execution and
Improvement — mapped onto its five planes (:mod:`mao.control.domains`). This
package is the typed boundary between them and nothing else:

=====================  =====================================================
module                 owns
=====================  =====================================================
``domains``            the four domains, the five planes, and their mapping
``task``               task contracts, the task graph, success and done-ness
``context``            deterministic context profiles and bounded expansion
``lifecycle``          lifecycle states, F1-F12 failures, bounded recovery
``worker``             capability-based, provider-independent worker contracts
``evidence``           the execution <-> evidence doors (refs onto C1-C6)
``trace``              summaries, stage observation, checkpoint and replay
``improvement``        failure observations and change *proposals*
=====================  =====================================================

What it deliberately is not: an orchestrator, a graph engine, a store, or a
second execution ledger. It keeps no state. Runtime evidence stays in the §5.4
run record and the stage-observer seam (:mod:`mao.control.trace` rides both),
C1-C6 stay the evidence contracts, and nothing on the request path imports this
package — adopting it changes no Wave-3 behaviour.
"""
from __future__ import annotations

from mao.control.context import PROFILES, ContextPack, ContextProfile, resolve
from mao.control.domains import DOMAIN_PLANES, GraphDomain, Plane, validate_domain_planes
from mao.control.errors import ControlContractError
from mao.control.evidence import EvidenceRef, EvidenceRequest
from mao.control.improvement import ChangeProposal, FailureObservation, propose
from mao.control.lifecycle import FailureClass, LifecycleState, RecoveryDecision, decide
from mao.control.task import (
    RecoveryBudget,
    SuccessCriterion,
    TaskContract,
    TaskGraph,
    VerificationLevel,
    VerificationResult,
    VerifierKind,
    definition_of_done,
)
from mao.control.trace import ExecutionSummary, observe_stages
from mao.control.worker import Capability, WorkerResult, WorkerSpec, WorkRequirement, assign

__all__ = [
    "DOMAIN_PLANES",
    "PROFILES",
    "Capability",
    "ChangeProposal",
    "ContextPack",
    "ContextProfile",
    "ControlContractError",
    "EvidenceRef",
    "EvidenceRequest",
    "ExecutionSummary",
    "FailureClass",
    "FailureObservation",
    "GraphDomain",
    "LifecycleState",
    "Plane",
    "RecoveryBudget",
    "RecoveryDecision",
    "SuccessCriterion",
    "TaskContract",
    "TaskGraph",
    "VerificationLevel",
    "VerificationResult",
    "VerifierKind",
    "WorkRequirement",
    "WorkerResult",
    "WorkerSpec",
    "assign",
    "decide",
    "definition_of_done",
    "observe_stages",
    "propose",
    "resolve",
    "validate_domain_planes",
]
