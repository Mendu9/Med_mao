"""Deterministic context profiles: what a task loads, may load once, and never loads.

The bridge's progressive-disclosure rule assembles context in five layers::

    CORE CONTRACT + TASK CONTRACT + RELEVANT SKILL + RELEVANT CURRENT STATE
    + TARGETED SUPPORTING CONTEXT

and the engineering core asks for declarative profiles *before* any LLM context
router. This module is that declaration and nothing more: a profile names
sources by id; :func:`resolve` turns a profile into an ordered
:class:`ContextPack`; and :meth:`ContextPack.expand` is the single bounded way
to pull a lazy source in. There is no routing, scoring or model call anywhere
here, so the same profile always yields the same pack.

Sources under ``docs/ai-control/`` are control-plane documents that are local-only
by rule and never tracked. They are marked ``local_only`` so that a checkout
without them still validates, and so that nothing here can mistake one for a
repository file.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from mao.control.errors import ControlContractError, require_text
from mao.control.task import RecoveryBudget

LOCAL_CONTROL_ROOT = "docs/ai-control/"


class ContextLayer(str, Enum):
    """The five layers, in the order a pack presents them."""

    CORE_CONTRACT = "core_contract"
    TASK_CONTRACT = "task_contract"
    SKILL = "skill"
    CURRENT_STATE = "current_state"
    TARGETED_SUPPORT = "targeted_support"

    @property
    def order(self) -> int:
        return list(ContextLayer).index(self)


@dataclass(frozen=True)
class ContextSource:
    source_id: str
    layer: ContextLayer
    path: str  # repository-relative, forward slashes
    local_only: bool = False

    def __post_init__(self) -> None:
        require_text(self.source_id, "source_id")
        require_text(self.path, "path")
        posix = PurePosixPath(self.path)
        if posix.is_absolute() or ".." in posix.parts or "\\" in self.path:
            raise ControlContractError(f"{self.source_id}: path must be repo-relative posix")
        if self.local_only != self.path.startswith(LOCAL_CONTROL_ROOT):
            raise ControlContractError(
                f"{self.source_id}: local_only must be exactly the sources under "
                f"{LOCAL_CONTROL_ROOT} (path {self.path!r}, local_only={self.local_only})"
            )


def _src(source_id: str, layer: ContextLayer, path: str) -> ContextSource:
    return ContextSource(source_id, layer, path, local_only=path.startswith(LOCAL_CONTROL_ROOT))


L = ContextLayer
_AC = LOCAL_CONTROL_ROOT

SOURCES: Mapping[str, ContextSource] = MappingProxyType(
    {
        s.source_id: s
        for s in (
            _src("rules", L.CORE_CONTRACT, _AC + "00_RULES.md"),
            _src("w3_5_contract", L.TASK_CONTRACT, _AC + "plans/W3_5_CONTRACT.yaml"),
            _src("w3_5_resolution", L.TASK_CONTRACT, _AC + "plans/W3_5_RESOLVED_EXECUTION.yaml"),
            _src("engineering_bridge", L.SKILL, _AC + "09_AGENT_GRAPH_ENGINEERING_BRIDGE.md"),
            _src("mao_engineering_ref", L.SKILL, _AC + "references/MAO_AGENT_ENGINEERING.md"),
            _src("agent_core_ref", L.SKILL, _AC + "references/AGENT_ENGINEERING_CORE.md"),
            _src("graph_ref", L.SKILL, _AC + "references/GRAPH_ENGINEERING_REFERENCE.md"),
            _src("project_state", L.CURRENT_STATE, _AC + "PROJECT_STATE.md"),
            _src("architecture", L.TARGETED_SUPPORT, _AC + "01_ARCHITECTURE.md"),
            _src("implementation_plan", L.TARGETED_SUPPORT, _AC + "02_IMPLEMENTATION_PLAN.md"),
            _src("wave3_final_state", L.TARGETED_SUPPORT, _AC + "reports/PROJECT_STATE_P2_WAVE_3_FINAL.md"),
            _src("retrieval_audit", L.TARGETED_SUPPORT, _AC + "reports/P2_2_RETRIEVAL_STACK_AUDIT.md"),
            _src("research_spec", L.TARGETED_SUPPORT, _AC + "03_RESEARCH_SPEC.md"),
            _src("learning_mcp_spec", L.TARGETED_SUPPORT, _AC + "04_LEARNING_MCP_SPEC.md"),
            _src("control_kernel", L.TARGETED_SUPPORT, "mao/control/__init__.py"),
            _src("run_record", L.TARGETED_SUPPORT, "mao/eval/run_record.py"),
            _src("stage_observer", L.TARGETED_SUPPORT, "mao/rag/retrieval/pipeline.py"),
            _src("chunk_result_contracts", L.TARGETED_SUPPORT, "mao/rag/contracts.py"),
            _src("evidence_contract", L.TARGETED_SUPPORT, "mao/schemas/evidence.py"),
            _src("trust_classes", L.TARGETED_SUPPORT, "mao/trust/classes.py"),
            _src("index_manifests", L.TARGETED_SUPPORT, "mao/artifacts/index_manifest.py"),
            _src("baseline_run_record", L.TARGETED_SUPPORT, "reports/baseline.json"),
            # Wave 4 (Group A). Added by the wave that uses them, not pre-built.
            _src("w4_contract", L.TASK_CONTRACT, _AC + "plans/W4_CONTRACT.yaml"),
            _src("w4_resolution", L.TASK_CONTRACT, _AC + "plans/W4_RESOLVED_EXECUTION.yaml"),
            _src("wave_plan", L.TARGETED_SUPPORT, _AC + "reports/P2_WAVE_3_10_EXECUTION_PLAN.md"),
            _src("comparison_protocol", L.TARGETED_SUPPORT, "mao/eval/comparison.py"),
            _src("benchmark_metrics", L.TARGETED_SUPPORT, "mao/eval/benchmark_metrics.py"),
            _src("baseline_runner", L.TARGETED_SUPPORT, "scripts/run_baseline_benchmark.py"),
            _src("corpus_source", L.TARGETED_SUPPORT, "mao/corpus/source.py"),
            _src("legacy_chunker", L.TARGETED_SUPPORT, "mao/rag/chunker.py"),
            _src("sparse_leg", L.TARGETED_SUPPORT, "mao/rag/retrieval/sparse.py"),
            _src("sparse_corpus", L.TARGETED_SUPPORT, "mao/rag/retrieval/sparse_corpus.py"),
            _src("graph_leg", L.TARGETED_SUPPORT, "mao/rag/retrieval/graph.py"),
            _src("graph_builder", L.TARGETED_SUPPORT, "mao/rag/graph_builder.py"),
            _src("ontology_loader", L.TARGETED_SUPPORT, "mao/rag/ontology_loader.py"),
            _src("kg_loader", L.TARGETED_SUPPORT, "mao/rag/kg_loader.py"),
            # Wave 5 (Group B). Added by the wave that uses them, not pre-built.
            _src("w5_contract", L.TASK_CONTRACT, _AC + "plans/W5_CONTRACT.yaml"),
            _src("w5_resolution", L.TASK_CONTRACT, _AC + "plans/W5_RESOLVED_EXECUTION.yaml"),
            _src("embedder", L.TARGETED_SUPPORT, "mao/rag/embedder.py"),
            _src("dense_index", L.TARGETED_SUPPORT, "mao/rag/dense_index.py"),
            _src("dense_leg", L.TARGETED_SUPPORT, "mao/rag/retrieval/dense.py"),
            _src("vector_store", L.TARGETED_SUPPORT, "mao/rag/vector_store.py"),
            _src("workspace", L.TARGETED_SUPPORT, "mao/core/workspace.py"),
            _src("chunking", L.TARGETED_SUPPORT, "mao/rag/chunking.py"),
            # Wave 6 (Group C). Added by the wave that uses them, not pre-built.
            _src("w6_contract", L.TASK_CONTRACT, _AC + "plans/W6_CONTRACT.yaml"),
            _src("w6_resolution", L.TASK_CONTRACT, _AC + "plans/W6_RESOLVED_EXECUTION.yaml"),
            _src("fusion_leg", L.TARGETED_SUPPORT, "mao/rag/retrieval/fusion.py"),
            _src("score_scales", L.TARGETED_SUPPORT, "mao/rag/retrieval/scales.py"),
            _src("reranker", L.TARGETED_SUPPORT, "mao/rag/reranker.py"),
            _src("reranker_registry", L.TARGETED_SUPPORT, "mao/rag/reranker_registry.py"),
            _src("embedding_registry", L.TARGETED_SUPPORT, "mao/rag/embedding_registry.py"),
            _src("vector_topology", L.TARGETED_SUPPORT, "mao/rag/vector_topology.py"),
            # Wave 7 (D1, P2-12). Added by the wave that uses them, not pre-built.
            _src("w7_contract", L.TASK_CONTRACT, _AC + "plans/W7_CONTRACT.yaml"),
            _src("w7_resolution", L.TASK_CONTRACT, _AC + "plans/W7_RESOLVED_EXECUTION.yaml"),
            _src("retrieval_package", L.TARGETED_SUPPORT, "mao/rag/retrieval_package.py"),
            _src("fusion_config", L.TARGETED_SUPPORT, "mao/rag/retrieval/fusion_config.py"),
            # Wave 7 successor S1 (MAO-P2-W7D1-S1).
            _src("w7s1_contract", L.TASK_CONTRACT, _AC + "plans/W7_S1_CONTRACT.yaml"),
            _src("w7s1_resolution", L.TASK_CONTRACT, _AC + "plans/W7_S1_RESOLVED_EXECUTION.yaml"),
            _src("hybrid_leg", L.TARGETED_SUPPORT, "mao/rag/retrieval/hybrid.py"),
            _src("graphrag_agent", L.TARGETED_SUPPORT, "mao/agents/graphrag_agent.py"),
            # Group D (Waves 8 / 9 / 10 and the Join). MAO-P2-GD makes this registry
            # Join-owned, so the waves' profiles are declared here at the Join.
            _src("gd_contract", L.TASK_CONTRACT, _AC + "plans/GROUP_D_CONTRACT.yaml"),
            _src("w8_contract", L.TASK_CONTRACT, _AC + "plans/W8_CONTRACT.yaml"),
            _src("w8_resolution", L.TASK_CONTRACT, _AC + "plans/W8_RESOLVED_EXECUTION.yaml"),
            _src("w9_contract", L.TASK_CONTRACT, _AC + "plans/W9_CONTRACT.yaml"),
            _src("w9_resolution", L.TASK_CONTRACT, _AC + "plans/W9_RESOLVED_EXECUTION.yaml"),
            _src("w10_contract", L.TASK_CONTRACT, _AC + "plans/W10_CONTRACT.yaml"),
            _src("w10_resolution", L.TASK_CONTRACT, _AC + "plans/W10_RESOLVED_EXECUTION.yaml"),
            _src("model_registry", L.TARGETED_SUPPORT, "mao/providers/registry.py"),
            _src("model_gateway", L.TARGETED_SUPPORT, "mao/providers/gateway.py"),
            _src("static_router_spec", L.TARGETED_SUPPORT, "mao/benchmarks/static_router/spec.py"),
            _src("static_router_selection", L.TARGETED_SUPPORT, "mao/benchmarks/static_router/selection.py"),
            _src("w8_acceptance", L.CURRENT_STATE, "reports/w8/W8_ACCEPTANCE_MANIFEST.json"),
            _src("evallab_identity", L.TARGETED_SUPPORT, "mao/evallab/identity.py"),
            _src("evallab_experiment", L.TARGETED_SUPPORT, "mao/evallab/experiment.py"),
            _src("evallab_promotion", L.TARGETED_SUPPORT, "mao/evallab/promotion.py"),
            _src("w9_acceptance", L.CURRENT_STATE, "reports/w9/acceptance_manifest.json"),
            _src("w9_decisions", L.TARGETED_SUPPORT, "reports/w9/DECISIONS.md"),
            _src("run_event", L.TARGETED_SUPPORT, "mao/observability/run_event.py"),
            _src("run_validator", L.TARGETED_SUPPORT, "mao/observability/validate.py"),
            _src("run_explorer", L.TARGETED_SUPPORT, "mao/observability/explorer.py"),
            _src("run_adapters", L.TARGETED_SUPPORT, "mao/observability/adapters.py"),
            _src("request_tracing", L.TARGETED_SUPPORT, "mao/api/tracing.py"),
            _src("w10_decisions", L.TARGETED_SUPPORT, "reports/w10/DECISIONS.md"),
            _src("groupd_join_record", L.CURRENT_STATE, "reports/groupd/GROUPD_JOIN_REPORT.md"),
        )
    }
)


@dataclass(frozen=True)
class ContextProfile:
    """A task class's declared context. ``load`` always; ``lazy`` on request; ``exclude`` never."""

    task_class: str
    load: tuple[str, ...]
    lazy: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    max_lazy_expansions: int = 1

    def __post_init__(self) -> None:
        require_text(self.task_class, "task_class")
        for name in ("load", "lazy", "exclude"):
            ids = tuple(getattr(self, name))
            object.__setattr__(self, name, ids)
            if len(set(ids)) != len(ids):
                raise ControlContractError(f"{self.task_class}: {name} repeats a source")
            unknown = set(ids) - set(SOURCES)
            if unknown:
                raise ControlContractError(f"{self.task_class}: unknown source(s) {sorted(unknown)}")
        for left, right in (("load", "lazy"), ("load", "exclude"), ("lazy", "exclude")):
            both = set(getattr(self, left)) & set(getattr(self, right))
            if both:
                raise ControlContractError(
                    f"{self.task_class}: {sorted(both)} in both {left} and {right}"
                )
        layers = {SOURCES[s].layer for s in self.load}
        for required in (ContextLayer.CORE_CONTRACT, ContextLayer.TASK_CONTRACT):
            if required not in layers:
                raise ControlContractError(
                    f"{self.task_class}: load has no {required.value} source; every pack starts "
                    "from the core contract and the task contract"
                )
        if self.max_lazy_expansions < 0:
            raise ControlContractError(f"{self.task_class}: max_lazy_expansions must be >= 0")


@dataclass(frozen=True)
class ContextPack:
    """The ordered result of resolving a profile. Immutable; expanding returns a new pack."""

    profile: ContextProfile
    sources: tuple[ContextSource, ...]
    expansions_used: int = 0
    expansion_limit: int = 1
    expanded: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Only a pack :func:`resolve` or :meth:`expand` could produce is a pack (L3-1r)."""
        if not isinstance(self.profile, ContextProfile):
            raise ControlContractError(f"profile must be a ContextProfile, got {type(self.profile).__name__}")
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "expanded", tuple(self.expanded))
        ceiling = min(self.profile.max_lazy_expansions, RecoveryBudget().lazy_context_expansion_max)
        for name, value in (("expansion_limit", self.expansion_limit), ("expansions_used", self.expansions_used)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ControlContractError(f"{name} must be a non-negative int, got {value!r}")
        if self.expansion_limit > ceiling:
            raise ControlContractError(
                f"{self.profile.task_class}: expansion_limit {self.expansion_limit} exceeds the "
                f"profile/contract bound {ceiling}"
            )
        if self.expansions_used > self.expansion_limit:
            raise ControlContractError(
                f"{self.profile.task_class}: {self.expansions_used} expansions used of {self.expansion_limit}"
            )
        undeclared = [sid for sid in self.expanded if sid not in self.profile.lazy]
        if undeclared or len(set(self.expanded)) != len(self.expanded):
            raise ControlContractError(
                f"{self.profile.task_class}: expanded {self.expanded} is not a set of its lazy sources"
            )
        if self.expanded and not self.expansions_used:
            raise ControlContractError(f"{self.profile.task_class}: expanded sources with no expansion used")
        expected = _ordered(self.profile, (*self.profile.load, *self.expanded))
        if self.sources != expected:
            raise ControlContractError(
                f"{self.profile.task_class}: sources {[s.source_id for s in self.sources]} are not "
                "the profile's load plus its recorded expansions; build packs with resolve()/expand()"
            )

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(s.source_id for s in self.sources)

    def expand(self, source_ids: Sequence[str]) -> ContextPack:
        """One lazy expansion. Refused past the limit, for non-lazy ids, or when empty."""
        if not source_ids:
            raise ControlContractError("an expansion must name at least one lazy source")
        if self.expansions_used >= self.expansion_limit:
            raise ControlContractError(
                f"{self.profile.task_class}: lazy expansion budget spent "
                f"({self.expansions_used}/{self.expansion_limit}); classify the gap as "
                "F8 and escalate rather than widening context again"
            )
        for sid in source_ids:
            if sid in self.profile.exclude:
                raise ControlContractError(f"{sid} is excluded by profile {self.profile.task_class}")
            if sid not in self.profile.lazy:
                raise ControlContractError(
                    f"{sid} is not a lazy source of profile {self.profile.task_class}"
                )
        added = [sid for sid in dict.fromkeys(source_ids) if sid not in self.source_ids]
        return ContextPack(
            profile=self.profile,
            sources=_ordered(self.profile, (*self.source_ids, *added)),
            expansions_used=self.expansions_used + 1,
            expansion_limit=self.expansion_limit,
            expanded=(*self.expanded, *added),
        )


def _ordered(profile: ContextProfile, ids: Sequence[str]) -> tuple[ContextSource, ...]:
    declared = (*profile.load, *profile.lazy)
    return tuple(
        sorted((SOURCES[i] for i in ids), key=lambda s: (s.layer.order, declared.index(s.source_id)))
    )


def resolve(profile: ContextProfile, budget: RecoveryBudget | None = None) -> ContextPack:
    """The pack for *profile*: its ``load`` sources in layer order, expandable within budget."""
    # The contract's budget always caps the profile, even when the caller passes
    # none: a profile can ask for less expansion than the contract allows, never more.
    limit = min(profile.max_lazy_expansions, (budget or RecoveryBudget()).lazy_context_expansion_max)
    return ContextPack(profile=profile, sources=_ordered(profile, profile.load), expansion_limit=limit)


def missing_tracked_sources(
    root: Path, sources: Collection[ContextSource] | None = None
) -> tuple[str, ...]:
    """Repository (non-local) sources that do not exist under *root*. Empty means all present."""
    pool = SOURCES.values() if sources is None else sources
    return tuple(sorted(s.path for s in pool if not s.local_only and not (root / s.path).is_file()))


PROFILES: Mapping[str, ContextProfile] = MappingProxyType(
    {
        p.task_class: p
        for p in (
            # The W3.5 implementer: contract and resolution first, the kernel as
            # the working surface, the code it touches only on request.
            ContextProfile(
                task_class="w3_5_control",
                load=(
                    "rules",
                    "w3_5_contract",
                    "w3_5_resolution",
                    "engineering_bridge",
                    "project_state",
                    "control_kernel",
                ),
                lazy=(
                    "mao_engineering_ref",
                    "agent_core_ref",
                    "run_record",
                    "stage_observer",
                    "evidence_contract",
                    "chunk_result_contracts",
                    "trust_classes",
                    "architecture",
                ),
                exclude=(
                    "graph_ref",
                    "research_spec",
                    "learning_mcp_spec",
                    "retrieval_audit",
                    "baseline_run_record",
                ),
            ),
            # An independent gate reviewer: the contract and the frozen evidence,
            # deliberately without the implementer's working references, so the
            # review does not inherit the implementation's framing.
            ContextProfile(
                task_class="w3_5_gate_review",
                load=("rules", "w3_5_contract", "w3_5_resolution", "project_state", "control_kernel"),
                lazy=("architecture", "evidence_contract", "trust_classes", "run_record", "stage_observer"),
                exclude=(
                    "mao_engineering_ref",
                    "agent_core_ref",
                    "graph_ref",
                    "research_spec",
                    "learning_mcp_spec",
                ),
            ),
            # --- Wave 4, Group A -------------------------------------------------
            # Shared foundation: the kernel and the run record it must not disturb.
            ContextProfile(
                task_class="w4_foundation",
                load=("rules", "w4_contract", "w4_resolution", "project_state", "control_kernel", "run_record"),
                lazy=("benchmark_metrics", "stage_observer", "baseline_runner", "evidence_contract",
                      "chunk_result_contracts", "architecture"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # A1: reads C1 text and writes C2 refs; the retrieval legs are not its surface.
            ContextProfile(
                task_class="w4_chunking",
                load=("rules", "w4_contract", "w4_resolution", "project_state", "chunk_result_contracts",
                      "corpus_source", "comparison_protocol"),
                lazy=("legacy_chunker", "index_manifests", "sparse_corpus", "benchmark_metrics", "wave_plan",
                      "implementation_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec", "graph_leg", "graph_builder"),
            ),
            # A2: the sparse leg and the corpus it is built from.
            ContextProfile(
                task_class="w4_sparse",
                load=("rules", "w4_contract", "w4_resolution", "project_state", "sparse_leg", "sparse_corpus",
                      "comparison_protocol"),
                lazy=("index_manifests", "chunk_result_contracts", "benchmark_metrics", "retrieval_audit",
                      "implementation_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec", "graph_leg", "graph_builder"),
            ),
            # A3: graph + ontology. The Wave-3 final state is lazy because it holds
            # the "accreted, not derived" reasoning A3 must read before building.
            ContextProfile(
                task_class="w4_graph_ontology",
                load=("rules", "w4_contract", "w4_resolution", "project_state", "graph_leg", "graph_builder",
                      "ontology_loader", "comparison_protocol"),
                lazy=("kg_loader", "wave3_final_state", "index_manifests", "stage_observer", "baseline_runner",
                      "graph_ref", "implementation_plan"),
                exclude=("research_spec", "learning_mcp_spec"),
            ),
            # Wave-4 gate reviewer: contract, protocol and frozen evidence; none of
            # the implementers' working references.
            ContextProfile(
                task_class="w4_gate_review",
                load=("rules", "w4_contract", "w4_resolution", "project_state", "comparison_protocol"),
                lazy=("architecture", "chunk_result_contracts", "index_manifests", "run_record", "stage_observer"),
                exclude=("mao_engineering_ref", "agent_core_ref", "graph_ref", "research_spec",
                         "learning_mcp_spec", "engineering_bridge"),
            ),
            # --- Wave 5, Group B -------------------------------------------------
            # W50: the artifact interface both workers read, and the R-49 pin.
            ContextProfile(
                task_class="w5_foundation",
                load=("rules", "w5_contract", "w5_resolution", "project_state", "control_kernel",
                      "dense_index", "embedder", "index_manifests"),
                lazy=("chunk_result_contracts", "chunking", "vector_store", "run_record", "wave_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # B1: models, chunk versions and the protocol; the vector store is not its surface.
            ContextProfile(
                task_class="w5_embeddings",
                load=("rules", "w5_contract", "w5_resolution", "project_state", "dense_index", "embedder",
                      "chunking", "corpus_source", "comparison_protocol"),
                lazy=("index_manifests", "chunk_result_contracts", "benchmark_metrics", "implementation_plan",
                      "dense_leg"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec", "graph_leg", "graph_builder",
                         "vector_store"),
            ),
            # B2: the collection, the write path and the isolation it must not weaken.
            ContextProfile(
                task_class="w5_vector_topology",
                load=("rules", "w5_contract", "w5_resolution", "project_state", "dense_index", "vector_store",
                      "workspace", "dense_leg", "comparison_protocol"),
                lazy=("index_manifests", "sparse_leg", "sparse_corpus", "retrieval_audit", "implementation_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec", "graph_builder", "embedder"),
            ),
            # J2: the join runs from the primary checkout against the shared cluster.
            ContextProfile(
                task_class="w5_join",
                load=("rules", "w5_contract", "w5_resolution", "project_state", "dense_index", "vector_store",
                      "workspace", "index_manifests", "comparison_protocol"),
                lazy=("embedder", "run_record", "baseline_run_record", "wave_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # Wave-5 gate reviewer: contract, protocol and frozen evidence only.
            ContextProfile(
                task_class="w5_gate_review",
                load=("rules", "w5_contract", "w5_resolution", "project_state", "comparison_protocol"),
                lazy=("architecture", "dense_index", "index_manifests", "vector_store", "embedder"),
                exclude=("mao_engineering_ref", "agent_core_ref", "graph_ref", "research_spec",
                         "learning_mcp_spec", "engineering_bridge"),
            ),
            # --- Wave 6, Group C (serial, S4) -----------------------------------
            # W60: the determinism fix, the fusion/rerank boundary and the reranker pin.
            ContextProfile(
                task_class="w6_foundation",
                load=("rules", "w6_contract", "w6_resolution", "project_state", "control_kernel",
                      "graph_builder", "fusion_leg", "score_scales", "reranker", "chunk_result_contracts"),
                lazy=("stage_observer", "dense_leg", "sparse_leg", "graph_leg", "vector_topology", "run_record"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # C1: fusion over one C2 identity; the reranker is deliberately not its surface.
            ContextProfile(
                task_class="w6_fusion",
                load=("rules", "w6_contract", "w6_resolution", "project_state", "fusion_leg", "score_scales",
                      "chunk_result_contracts", "comparison_protocol", "dense_index", "sparse_leg"),
                lazy=("benchmark_metrics", "sparse_corpus", "vector_topology", "graph_leg", "implementation_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec", "reranker", "reranker_registry"),
            ),
            # C2: rerankers against the FROZEN fusion candidate; fusion is read, never tuned.
            ContextProfile(
                task_class="w6_reranking",
                load=("rules", "w6_contract", "w6_resolution", "project_state", "reranker", "reranker_registry",
                      "fusion_leg", "comparison_protocol", "chunk_result_contracts"),
                lazy=("embedding_registry", "benchmark_metrics", "run_record", "implementation_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec", "graph_builder", "graph_leg"),
            ),
            # J6: the join from the primary checkout.
            ContextProfile(
                task_class="w6_join",
                load=("rules", "w6_contract", "w6_resolution", "project_state", "fusion_leg", "reranker",
                      "comparison_protocol"),
                lazy=("vector_topology", "run_record", "baseline_run_record", "wave_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # Wave-6 gate reviewer: contract, protocol and frozen evidence only.
            ContextProfile(
                task_class="w6_gate_review",
                load=("rules", "w6_contract", "w6_resolution", "project_state", "comparison_protocol"),
                lazy=("architecture", "fusion_leg", "reranker", "reranker_registry", "graph_builder"),
                exclude=("mao_engineering_ref", "agent_core_ref", "graph_ref", "research_spec",
                         "learning_mcp_spec", "engineering_bridge"),
            ),
            # --- Wave 7, D1 / P2-12 (serial) ------------------------------------
            # W70: residual fixes, the freshness pin and the package schema.
            ContextProfile(
                task_class="w7_foundation",
                load=("rules", "w7_contract", "w7_resolution", "project_state", "retrieval_package",
                      "index_manifests", "reranker_registry", "embedding_registry", "comparison_protocol"),
                lazy=("sparse_leg", "fusion_config", "dense_index", "implementation_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # E7: the package evaluation reads rules fixed in the contract, never the promotion code.
            ContextProfile(
                task_class="w7_evaluation",
                load=("rules", "w7_contract", "w7_resolution", "project_state", "fusion_config", "fusion_leg",
                      "comparison_protocol", "chunk_result_contracts", "dense_index", "sparse_leg", "reranker_registry"),
                lazy=("benchmark_metrics", "chunking", "vector_topology", "run_record", "stage_observer"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # P7: materialise the decided package on the request path.
            ContextProfile(
                task_class="w7_promotion",
                load=("rules", "w7_contract", "w7_resolution", "project_state", "retrieval_package",
                      "stage_observer", "dense_leg", "sparse_leg", "fusion_config", "vector_topology",
                      "vector_store", "index_manifests"),
                lazy=("reranker", "sparse_corpus", "workspace", "architecture"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # J7: the join from the primary checkout.
            ContextProfile(
                task_class="w7_join",
                load=("rules", "w7_contract", "w7_resolution", "project_state", "retrieval_package",
                      "comparison_protocol"),
                lazy=("vector_topology", "run_record", "stage_observer", "wave_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # --- Wave 7 successor S1 ------------------------------------------------
            ContextProfile(
                task_class="w7s1_foundation",
                load=("rules", "w7s1_contract", "w7s1_resolution", "project_state", "chunking", "dense_index",
                      "ontology_loader"),
                lazy=("index_manifests", "sparse_corpus", "implementation_plan"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # Evaluation (ablation, sufficiency, reranker): the frozen control and the protocol.
            ContextProfile(
                task_class="w7s1_evaluation",
                load=("rules", "w7s1_contract", "w7s1_resolution", "project_state", "retrieval_package",
                      "hybrid_leg", "comparison_protocol", "graphrag_agent"),
                lazy=("benchmark_metrics", "reranker_registry", "stage_observer"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec"),
            ),
            # The clean graph candidate.
            ContextProfile(
                task_class="w7s1_graph",
                load=("rules", "w7s1_contract", "w7s1_resolution", "project_state", "chunking",
                      "chunk_result_contracts", "ontology_loader"),
                lazy=("graph_builder", "kg_loader", "implementation_plan"),
                exclude=("research_spec", "learning_mcp_spec", "hybrid_leg"),
            ),
            ContextProfile(
                task_class="w7s1_gate_review",
                load=("rules", "w7s1_contract", "w7s1_resolution", "project_state", "comparison_protocol"),
                lazy=("architecture", "retrieval_package", "hybrid_leg", "graphrag_agent"),
                exclude=("mao_engineering_ref", "agent_core_ref", "graph_ref", "research_spec",
                         "learning_mcp_spec", "engineering_bridge"),
            ),
            # Wave-7 gate reviewer: contract, protocol and frozen evidence only.
            ContextProfile(
                task_class="w7_gate_review",
                load=("rules", "w7_contract", "w7_resolution", "project_state", "comparison_protocol"),
                lazy=("architecture", "retrieval_package", "stage_observer", "vector_topology", "fusion_config"),
                exclude=("mao_engineering_ref", "agent_core_ref", "graph_ref", "research_spec",
                         "learning_mcp_spec", "engineering_bridge"),
            ),
            # --- Group D (MAO-P2-GD): Waves 8 / 9 / 10 and the Join --------------
            # D2 / P2-13: models and routing through the registry and the gateway;
            # the observability and Evaluation Lab packages are data-level only (RE-1/EXP-1).
            ContextProfile(
                task_class="w8_models",
                load=("rules", "gd_contract", "w8_contract", "w8_resolution", "project_state", "model_registry",
                      "model_gateway", "static_router_spec", "comparison_protocol"),
                lazy=("static_router_selection", "trust_classes", "retrieval_package", "hybrid_leg"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec", "run_explorer", "evallab_promotion"),
            ),
            # D3 / P2-14: the Evaluation Lab and the residual decisions; the request path is read, never edited.
            ContextProfile(
                task_class="w9_evallab",
                load=("rules", "gd_contract", "w9_contract", "w9_resolution", "project_state", "evallab_identity",
                      "evallab_experiment", "comparison_protocol", "retrieval_package"),
                lazy=("evallab_promotion", "benchmark_metrics", "hybrid_leg", "sparse_leg", "ontology_loader"),
                exclude=("research_spec", "learning_mcp_spec", "model_gateway", "request_tracing"),
            ),
            # D4 / P2-15: the canonical run record and its explorer; the trace it projects is unchanged.
            ContextProfile(
                task_class="w10_runs",
                load=("rules", "gd_contract", "w10_contract", "w10_resolution", "project_state", "run_event",
                      "run_record", "stage_observer", "request_tracing"),
                lazy=("run_validator", "run_adapters", "hybrid_leg", "vector_store", "vector_topology"),
                exclude=("graph_ref", "research_spec", "learning_mcp_spec", "model_gateway", "evallab_promotion"),
            ),
            # The Group-D Join: the three acceptance records and the frozen interfaces it must not move.
            ContextProfile(
                task_class="groupd_join",
                load=("rules", "gd_contract", "project_state", "w8_acceptance", "w9_acceptance", "run_event",
                      "evallab_experiment", "retrieval_package", "comparison_protocol"),
                lazy=("w8_contract", "w8_resolution", "w9_contract", "w9_resolution", "w10_contract",
                      "w10_resolution", "w9_decisions", "w10_decisions", "static_router_selection",
                      "evallab_promotion", "request_tracing", "hybrid_leg", "sparse_leg"),
                exclude=("research_spec", "learning_mcp_spec", "graph_ref"),
            ),
            # Join gate reviewer: the contract, the Join record and the acceptance evidence;
            # none of the implementers' working references.
            ContextProfile(
                task_class="groupd_gate_review",
                load=("rules", "gd_contract", "project_state", "groupd_join_record", "w8_acceptance",
                      "w9_acceptance", "comparison_protocol"),
                lazy=("architecture", "w9_decisions", "w10_decisions", "run_event", "evallab_promotion",
                      "retrieval_package", "request_tracing"),
                exclude=("mao_engineering_ref", "agent_core_ref", "graph_ref", "research_spec",
                         "learning_mcp_spec", "engineering_bridge"),
            ),
        )
    }
)


__all__ = [
    "LOCAL_CONTROL_ROOT",
    "PROFILES",
    "SOURCES",
    "ContextLayer",
    "ContextPack",
    "ContextProfile",
    "ContextSource",
    "missing_tracked_sources",
    "resolve",
]
