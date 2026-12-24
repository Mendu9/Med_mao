"""The W3.5 residuals owned by the first Wave-4 adopter of mao.control.

One section per residual, named by its review id, so the closure evidence for
each is one ``-k`` away: L3-4, L3R-1, L3R-2 (with the L3-2 residual), L3-1r and
L3-9r. Every test here failed at 55f37b7.
"""
from __future__ import annotations

import dataclasses
import threading
import time

import pytest

from mao.control.context import PROFILES, SOURCES, ContextPack, resolve
from mao.control.errors import ControlContractError
from mao.control.evidence import EvidenceRef
from mao.control.lifecycle import LifecycleState
from mao.control.task import (
    SuccessCriterion,
    TaskContract,
    VerificationLevel,
    VerificationResult,
    VerifierKind,
    definition_of_done,
    task_graph_from_contract,
)
from mao.control.trace import NOTE_PREFIX, ExecutionSummary, observe_stages
from mao.rag.retrieval import pipeline
from mao.schemas.evidence import Evidence
from tests.control.test_task import W3_5_SHAPE

GRAPH = task_graph_from_contract(W3_5_SHAPE)
REF = f"{GRAPH.graph_id}@{GRAPH.version}"


def _pass(cid: str, level: VerificationLevel = VerificationLevel.L1, kind: VerifierKind = VerifierKind.DETERMINISTIC,
          verifier: str = "pytest") -> VerificationResult:
    return VerificationResult(cid, level, True, kind, verifier, f"logs/{cid}.log")


def _succeeded(base: TaskContract, **overrides: object) -> ExecutionSummary:
    fields: dict[str, object] = {
        "task_id": base.task_id,
        "contract_ref": REF,
        "terminal_state": LifecycleState.SUCCEEDED,
        "failures": (),
        "verification": tuple(_pass(c.criterion_id) for c in base.success_criteria),
        "git_sha": "0" * 40,
        "task": base,
        "executor_id": "claude",
    }
    fields.update(overrides)
    return ExecutionSummary(**fields)  # type: ignore[arg-type]


@pytest.fixture()
def clean_observer():
    previous = pipeline.set_stage_observer(None)
    yield
    pipeline.set_stage_observer(previous)


# --- L3-4: observe_stages over the process-global seam ----------------------------------


def test_l3_4_a_second_thread_cannot_observe_while_one_is_observing(clean_observer) -> None:
    inside, release, errors = threading.Event(), threading.Event(), []

    def holder() -> None:
        with observe_stages("A", lambda o: None):
            inside.set()
            release.wait(5)

    thread = threading.Thread(target=holder)
    thread.start()
    assert inside.wait(5)
    try:
        with pytest.raises(ControlContractError, match="serial"):
            with observe_stages("B", lambda o: None):
                pass
    finally:
        release.set()
        thread.join(5)
    assert not errors
    assert pipeline.set_stage_observer(None) is None


def test_l3_4_non_lifo_exit_is_refused_and_leaves_the_inner_observer(clean_observer) -> None:
    seen_b: list[object] = []
    outer = observe_stages("A", lambda o: None)
    inner = observe_stages("B", seen_b.append)
    outer.__enter__()
    inner.__enter__()
    with pytest.raises(ControlContractError, match="out of order"):
        outer.__exit__(None, None, None)
    pipeline._observe("fusion", [1], time.perf_counter())
    assert len(seen_b) == 1  # B is still observing; A did not tear it down
    inner.__exit__(None, None, None)
    outer.__exit__(None, None, None)
    assert pipeline.set_stage_observer(None) is None


def test_l3_4_lifo_nesting_on_one_thread_still_chains(clean_observer) -> None:
    a: list[str] = []
    b: list[str] = []
    with observe_stages("A", lambda o: a.append(o.task_id)):
        with observe_stages("B", lambda o: b.append(o.task_id)):
            pipeline._observe("fusion", [], time.perf_counter())
    assert (a, b) == (["A"], ["B"])
    assert pipeline.set_stage_observer(None) is None


# --- L3R-1: the summary's task contract is bound to contract_ref ------------------------


def test_l3r_1_tasks_from_a_contract_carry_its_ref() -> None:
    assert {t.contract_ref for t in GRAPH.tasks} == {REF}


def test_l3r_1_a_caller_built_contract_cannot_make_success() -> None:
    real = GRAPH.get("M7")
    weakened = TaskContract(
        task_id="M7",
        purpose="weakened",
        success_criteria=(SuccessCriterion(real.success_criteria[0].criterion_id, "x", VerificationLevel.L0),),
    )
    with pytest.raises(ControlContractError, match="contract_ref"):
        _succeeded(weakened)
    _succeeded(real)  # the contract's own task is accepted


def test_l3r_1_a_contract_from_another_contract_version_is_refused() -> None:
    real = GRAPH.get("M7")
    with pytest.raises(ControlContractError, match="contract_ref"):
        _succeeded(real, contract_ref=f"{GRAPH.graph_id}@9.9.9")


def test_l3r_1_a_duck_typed_task_is_refused() -> None:
    real = GRAPH.get("M7")

    @dataclasses.dataclass(frozen=True)
    class Duck:
        task_id: str
        success_criteria: tuple
        contract_ref: str

    with pytest.raises(ControlContractError, match="TaskContract"):
        _succeeded(real, task=Duck("M7", real.success_criteria, REF))


def test_l3r_1_a_graph_refuses_a_task_stamped_for_another_contract() -> None:
    from mao.control.task import TaskGraph

    stray = dataclasses.replace(GRAPH.get("M0"), contract_ref="OTHER@1.0.0")
    with pytest.raises(ControlContractError, match="contract_ref"):
        TaskGraph(GRAPH.graph_id, GRAPH.version, (stray,))


# --- L3R-2 (+ L3-2 residual): executor and verifier identities are tokens --------------


@pytest.mark.parametrize("executor", [" claude", "claude ", "cl aude", 5])
def test_l3r_2_executor_id_must_be_a_token(executor: object) -> None:
    task = GRAPH.get("M7")
    with pytest.raises(ControlContractError):
        definition_of_done(task, (), executor_id=executor)  # type: ignore[arg-type]
    with pytest.raises(ControlContractError):
        _succeeded(task, executor_id=executor)


def test_l3r_2_verifier_id_must_be_a_token() -> None:
    with pytest.raises(ControlContractError, match="whitespace"):
        VerificationResult("c", VerificationLevel.L1, True, VerifierKind.REVIEW, " claude", "logs/x")


def test_l3r_2_the_note_names_the_executor_and_each_verifier() -> None:
    task = GRAPH.get("M7")
    note = _succeeded(task).as_note()
    assert note.startswith(f"{NOTE_PREFIX} ")
    assert NOTE_PREFIX == "mao.control/2"
    assert " executor=claude" in note
    first = task.success_criteria[0].criterion_id
    assert f"{first}@L1:pass:deterministic:pytest" in note


# --- L3-1r: a ContextPack is only what resolve()/expand() can produce -------------------


def test_l3_1r_a_hand_built_pack_with_foreign_sources_is_refused() -> None:
    profile = PROFILES["w3_5_control"]
    with pytest.raises(ControlContractError):
        ContextPack(profile=profile, sources=(SOURCES["graph_ref"],), expansion_limit=1)


def test_l3_1r_a_hand_built_pack_cannot_widen_its_expansion_limit() -> None:
    pack = resolve(PROFILES["w3_5_control"])
    with pytest.raises(ControlContractError, match="expansion_limit"):
        dataclasses.replace(pack, expansion_limit=99)


def test_l3_1r_a_pack_cannot_claim_an_expansion_it_did_not_make() -> None:
    pack = resolve(PROFILES["w3_5_control"])
    with pytest.raises(ControlContractError):
        dataclasses.replace(pack, expanded=("graph_ref",))
    with pytest.raises(ControlContractError):
        dataclasses.replace(pack, expansions_used=-1)


def test_l3_1r_resolve_and_expand_still_produce_valid_packs() -> None:
    pack = resolve(PROFILES["w3_5_control"]).expand(["run_record"])
    assert "run_record" in pack.source_ids and pack.expansions_used == 1


# --- L3-9r: an EvidenceRef exists only through its two provenance doors ----------------


def test_l3_9r_direct_construction_is_refused() -> None:
    with pytest.raises(ControlContractError, match="from_evidence"):
        EvidenceRef("e", "PMC1")


def test_l3_9r_replace_cannot_launder_a_ref_without_provenance() -> None:
    ref = EvidenceRef.from_evidence(Evidence(evidence_id="e", text="t", source_id="PMC1"))
    with pytest.raises(ControlContractError):
        dataclasses.replace(ref, source_id=" ")


def test_l3_9r_both_doors_still_open() -> None:
    from mao.rag.contracts import ChunkerId, ChunkRef

    chunk = ChunkRef.create(
        doc_id="PMC1", doc_sha256="a" * 64, span=(0, 5), chunker_id=ChunkerId.of("whole-document", "1.0.0"),
        doc_char_count=5,
    )
    assert EvidenceRef.from_chunk_ref(chunk).doc_id == "PMC1"
    assert EvidenceRef.from_evidence(Evidence(evidence_id="e", text="t", source_id="PMC1")).source_id == "PMC1"
