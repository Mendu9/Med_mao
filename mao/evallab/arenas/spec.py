"""The declared arena set, the surface views, and the rules that place imported records in arenas.

The arena list is the resolution's ``arenas.required`` verbatim, keyed by the slug the store already
uses (``exp:<arena>/...`` and the regression history). ``sufficiency`` is an extra arena: the store
holds sufficiency experiments (G7-2 / S1-E1) and R_SUFF reports into it.

Imported decision rows and comparisons predate arenas, so they carry none. They are placed by the
ordered rules below (first match wins), tried on the row label, then the table heading, then the
whole row. A record no rule matches is REPORTED as unassigned in ``arenas.json`` - never guessed.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

PACKAGE_MANIFEST = "manifests/retrieval_package.manifest.json"


@dataclass(frozen=True)
class Arena:
    slug: str
    name: str  # the resolution's arena name, verbatim
    view: str  # the surface view that shows it
    incumbent_pointers: tuple[str, ...]  # RFC 6901 pointers into the promoted package manifest
    incumbent_note: str = ""


ARENAS: tuple[Arena, ...] = (
    Arena("corpus", "Corpus/Data Quality", "Corpus/KB", ("/components/corpus/revision",
                                                          "/components/corpus/documents_sha256")),
    Arena("chunking", "Chunking", "Chunking", ("/components/chunking/chunker_id",)),
    Arena("retrieval", "Retrieval", "Retrieval", ("/package_id", "/version", "/package_digest")),
    Arena("embeddings", "Embeddings", "Embeddings", ("/components/dense/model_id", "/components/dense/model_revision")),
    Arena("sparse", "Sparse/BM25", "Sparse/Hybrid", ("/components/sparse/manifest_id", "/components/sparse/k1",
                                                      "/components/sparse/b")),
    Arena("fusion", "Hybrid/Fusion", "Sparse/Hybrid", ("/components/fusion/config_digest",)),
    Arena("vector", "Vector/Qdrant", "Retrieval", ("/components/serving/alias", "/components/serving/collection")),
    Arena("reranking", "Reranking", "Reranking", ("/components/reranker",),
          "null: no reranker in mao-retrieval@1.0.0 (W7 RETIRE (none))"),
    Arena("ontology", "Ontology/Entity Linking", "Ontology/Graph", ("/components/ontology/query_expansion",)),
    Arena("graph", "Graph/GraphRAG", "Ontology/Graph", ("/components/graph",),
          "null: the graph is off the request path (W7 / W7-S1)"),
    Arena("router", "Static Model/Router (fed by W8 at the Join)", "Models/Routing", (),
          "fed by W8 at the Group-D Join; no router incumbent is recorded in W9"),
    Arena("privacy", "Privacy/Safe-Handoff regression", "Privacy", (),
          "the Phase-1 privacy gate (tests/trust), identified by its pinned corpus digest"),
    Arena("safety", "Safety/Injection regression", "Safety", (),
          "the Phase-1 safety and injection gate (tests/safety, tests/guardrails), identified by its corpus digests"),
    Arena("performance", "Latency/Cost/Resource", "Performance", ("/package_digest",),
          "latency/resource/cost evidence is cited only from the Join serial measurement window (S1)"),
    Arena("history", "Regression History", "Regression History", (),
          "no single incumbent: each history point names the incumbent of its arena at its stage"),
    Arena("sufficiency", "Sufficiency/Fallback (extra: G7-2, R_SUFF)", "Retrieval", (),
          "PROMOTED_POLICY = None in mao/agents/sufficiency.py (owner decision S1-E1): always fall back"),
)
ARENA_SLUGS: tuple[str, ...] = tuple(a.slug for a in ARENAS)
#: Experiment-id arena slugs another wave wrote, placed in the Lab arena that holds them (Group-D Join). The
#: experiment identities keep their own spelling; only the arena that shows them is resolved here.
ARENA_ALIASES: dict[str, str] = {"static_router": "router"}  # W8 EXP-1 (exp:static_router/w8-*@1)
REQUIRED_ARENA_NAMES: tuple[str, ...] = (
    "Corpus/Data Quality", "Chunking", "Retrieval", "Embeddings", "Sparse/BM25", "Hybrid/Fusion", "Vector/Qdrant",
    "Reranking", "Ontology/Entity Linking", "Graph/GraphRAG", "Static Model/Router (fed by W8 at the Join)",
    "Privacy/Safe-Handoff regression", "Safety/Injection regression", "Latency/Cost/Resource", "Regression History",
)
SURFACE_VIEWS: tuple[str, ...] = (
    "Overview", "Corpus/KB", "Chunking", "Retrieval", "Embeddings", "Sparse/Hybrid", "Reranking", "Ontology/Graph",
    "Models/Routing", "Privacy", "Safety", "Performance", "Cost", "Regression History", "Pareto / promotion rationale",
)

#: Tables placed by their heading before any row text is read (the whole table belongs to one arena).
HEADING_RULES: tuple[tuple[str, str], ...] = (
    (r"^Pareto$", "retrieval"),
    (r"^Reranker \(S1R\)$", "reranking"),  # rows are metric names (hop-recall@k ...) of the reranker arm
    (r"^G7-2 sufficiency", "sufficiency"),
)
#: Ordered (pattern, arena) rules for imported decision rows; first match wins.
DECISION_RULES: tuple[tuple[str, str], ...] = (
    (r"CONSTRUCTION\.md", "retrieval"),  # evaluation-set construction: the retrieval arena's dataset
    (r"TOPOLOGY_DECISION\.md", "vector"),
    (r"rerank|MedCPT|MiniLM|cross-encoder|\bW6-C2|\bW7-R2\b", "reranking"),
    (r"sufficiency|fallback|s_rel|\bG7-2\b|\bW7-R6\b|local-only", "sufficiency"),
    (r"ontology|\bNER\b|\bentit(y|ies)\b|linking|\barm C\b|annotator agreement|\bW5-B2", "ontology"),
    (r"(?<!no )graph|\bhop\b|1-hop|2-hop|\bedges?\b|path coverage|\bW4-A3", "graph"),
    (r"chunk|section-aware|passage|\bW7-R[13]\b", "chunking"),
    (r"embedding|encoder|\bdense\b|\bW5-B1", "embeddings"),
    (r"sparse|BM25|\bW4-A2", "sparse"),
    (r"fusion|DBSF|\bRRF\b|hybrid|\bW6-C1", "fusion"),
    (r"qdrant|topology|\bANN\b|alias|collection|\bindex\b|cluster|\bW5-R|\bW5-J2|\bW7-R(7|9|10)\b", "vector"),
    (r"latency|\bp50\b|\bp95\b|thread|\bW7-R5\b", "performance"),
    (r"corpus|exclusion|\bR7\b|baseline|\bW7-R4\b|\bW6-W60", "corpus"),
    (r"package|promot|manifest|registr|retrieval|\bW7-R8\b", "retrieval"),
)

#: Ordered (pattern on source path [+ '#' + candidate], arena) rules for imported comparisons.
COMPARISON_RULES: tuple[tuple[str, str], ...] = (
    (r"^reports/w4/graph/", "graph"),
    (r"^reports/w4/sparse/", "sparse"),
    (r"^reports/w4/chunking/", "chunking"),
    (r"^reports/w5/dense/", "embeddings"),
    (r"^reports/w6/fusion/", "fusion"),
    (r"^reports/w6/rerank/", "reranking"),
    (r"^reports/w7/eval/rerank_stage", "reranking"),
    (r"^reports/w7/eval/pareto", "retrieval"),
    (r"^reports/w7/promotion/server_equivalence", "vector"),
    (r"^reports/w7/promotion/", "retrieval"),
    (r"^reports/w7s1/ablation/.*#[BC]\b", "ontology"),
    (r"^reports/w7s1/ablation/.*#[DE]\b", "graph"),
    (r"^reports/w7s1/rerank/", "reranking"),
)


def classify(rules: Sequence[tuple[str, str]], text: str) -> str | None:
    for pattern, arena in rules:
        if re.search(pattern, text, re.IGNORECASE):
            return arena
    return None


def decision_arena(record: Mapping[str, Any]) -> str | None:
    """Arena of one imported decision record, or None (reported as unassigned)."""
    path = str((record.get("source") or {}).get("path", ""))
    by_path = classify(DECISION_RULES[:2], path)
    if by_path:
        return by_path
    if record.get("kind") == "owner_decision":
        return classify(DECISION_RULES, f"{record.get('record_id')} {record.get('text', '')}")
    table = record.get("table") or {}
    heading = str(table.get("heading") or "")
    by_heading = classify(HEADING_RULES, heading)
    if by_heading:
        return by_heading
    cells = record.get("cells") or {}
    header = list(table.get("header") or [])
    label = str(cells.get(header[0], "")) if header else ""  # stored cells are key-sorted; the label is column 0
    for text in (label, heading, " ".join(str(v) for v in cells.values())):
        found = classify(DECISION_RULES, text) if text.strip() else None
        if found:
            return found
    return None


def comparison_arena(record: Mapping[str, Any]) -> str | None:
    path = str((record.get("source") or {}).get("path", ""))
    return classify(COMPARISON_RULES, f"{path}#{record.get('candidate', '')}")


__all__ = ["ARENAS", "ARENA_SLUGS", "COMPARISON_RULES", "DECISION_RULES", "HEADING_RULES", "PACKAGE_MANIFEST",
           "REQUIRED_ARENA_NAMES", "SURFACE_VIEWS", "Arena", "classify", "comparison_arena", "decision_arena"]
