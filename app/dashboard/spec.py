"""What the dashboard shows and where each value lives. No number is typed here.

Every record names a tracked source file and JSON pointers into it; ``build.py`` resolves them against one
pinned commit. Declared text is limited to labels, metric definitions, family descriptions (which dataset,
split and baseline a chart compares against) and verbatim statements that the builder must find in the
source. A comparison family is the unit of comparability: a chart plots only records of one family, and the
builder refuses a family whose records disagree on dataset, split or baseline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

RELEASE_VIEW = "Release tests of the search"

VIEWS = (
    "Overview",
    RELEASE_VIEW,
    "Retrieval and hybrid search",
    "GraphRAG and entity linking",
    "Embeddings, rerankers and models",
    "Decisions and limitations",
    "Run Explorer (sanitized)",
    "Reports by phase",
)

#: The commit whose published tree is the public Phase-2 lineage (origin/phase/2-integration).
PUBLIC_LINEAGE = "dc93ba7767e61f6e7852c6aa5593dee936abad41"
PUBLIC_REPO_URL = "https://github.com/Mendu9/Med_mao"

METRICS = {
    "ndcg_at_10": "nDCG@10: graded discounted cumulative gain over the top 10, normalised by the ideal ranking.",
    "recall_at_50": "Recall@50: share of a question's relevant documents found in the top 50.",
    "hop_recall_at_5": "Hop-recall@5: share of a multi-hop question's evidence hops covered by the top 5.",
    "hop_recall_at_10": "Hop-recall@10: share of a multi-hop question's evidence hops covered by the top 10.",
    "multihop_success_at_10": "Multi-hop success@10: share of questions whose every hop is covered in the top 10.",
    "mrr_at_10": "MRR@10: mean reciprocal rank of the first relevant document within the top 10.",
}

#: a metric's name on the page: the definition's own name, or, for the single measured values, this
MEASURE_NAMES = {
    "p50_ms": "typical (median) time per search, milliseconds",
    "p95_ms": "95 of 100 searches took no longer than this, milliseconds",
    "ner_exact_f1": "exact-match F1 score, from 0 (worst) to 1 (best)",
    "edge_precision": "share of links judged correct, from 0 to 1",
}


def metric_name(metric: str) -> str:
    return MEASURE_NAMES.get(metric) or METRICS.get(metric, metric).split(":", 1)[0]


#: decision text in a source -> the class the dashboard displays. Matched by prefix, longest first; a decision
#: that matches nothing stops the build (fail closed). PROMOTE is deliberately absent: the only promotion the
#: dashboard displays is the retrieval package, read from its manifest status.
DECISION_CLASSES = {
    "REJECTED": "REJECTED",
    "REJECT": "REJECTED",
    "local-only REJECTED": "REJECTED",
    "HELD - NOT PROMOTED": "HELD",
    "HOLD": "HELD",
    "NOT_MEASURABLE": "NOT MEASURABLE",
    "RETAIN_INCUMBENT": "INCUMBENT RETAINED",
    "RETAINED": "INCUMBENT RETAINED",
    "NOT PROMOTED": "NOT PROMOTED",
    "HELPS (diagnostic) - NOT PROMOTABLE": "NOT PROMOTED",
    "OFF THE REQUEST PATH": "NOT PROMOTED",
    "NOT RE-RUN": "NOT RE-RUN",
}


def decision_class(text: str) -> str:
    for prefix in sorted(DECISION_CLASSES, key=len, reverse=True):
        if text.startswith(prefix):
            return DECISION_CLASSES[prefix]
    raise ValueError(f"unclassified decision {text!r}: add it to DECISION_CLASSES deliberately")


@dataclass(frozen=True)
class Family:
    id: str
    view: str
    title: str
    contract: str
    dataset: str
    split: str
    baseline: str
    caveat: str


@dataclass(frozen=True)
class Comparison:
    """One candidate-vs-baseline delta on one metric, with its interval and verdict."""
    id: str
    family: str
    candidate: str
    metric: str
    source: str
    # delta, ci_low, ci_high, verdict, n, dataset_id, baseline_id, decision, limitations (pointers)
    fields: dict[str, str]
    component: str = ""
    superseded_by: str = ""  # id of the Decision that later decided this candidate
    superseded_note: str = ""  # what the later decision did and did not re-test


@dataclass(frozen=True)
class Disposition:
    """The current-disposition cell of one markdown table row, found by the row's unique prefix."""
    source: str
    row_prefix: str


@dataclass(frozen=True)
class Absolute:
    """A measured value of one arm (no subtraction), with its interval where the source has one."""
    id: str
    view: str
    label: str
    metric: str
    source: str
    fields: dict[str, str]  # value, ci_low?, ci_high?, n, dataset_id?
    context: str


@dataclass(frozen=True)
class Statement:
    """A verbatim line the builder must find in the source; shown as written."""
    id: str
    view: str
    label: str
    source: str
    literal: str


@dataclass(frozen=True)
class Decision:
    id: str
    label: str
    source: str
    fields: dict[str, str]  # decision, question?, rationale?, destination?, experiment_id?, limitations?
    group: str
    superseded_by: str = ""  # id of the later Decision that re-decided this component
    superseded_note: str = ""
    counted: bool = True  # False for the control itself and descriptive subsets: not an evaluated alternative
    disposition: Disposition | None = None


@dataclass(frozen=True)
class ReleaseTest:
    """One release test of the whole search: counts by pointer from score.json, bars verbatim from RESULT.md."""
    id: str
    label: str
    folder: str
    outcome: str  # plain words for a visitor; the record's own words are in ``statements``
    bars: tuple[str, ...]  # first cell of each bar's row in RESULT.md
    statements: tuple[tuple[str, str], ...]  # (id, literal)


@dataclass(frozen=True)
class Spec:
    families: tuple[Family, ...]
    comparisons: tuple[Comparison, ...]
    absolutes: tuple[Absolute, ...]
    statements: tuple[Statement, ...]
    decisions: tuple[Decision, ...]
    composition: dict[str, str] = field(default_factory=dict)  # label -> pointer into the package manifest
    release_tests: tuple[ReleaseTest, ...] = ()


PACKAGE_MANIFEST = "manifests/retrieval_package.manifest.json"
W7_MATRIX = "reports/w7/promotion/retrieval_decision_matrix.json"
W5_DENSE = "reports/w5/dense/dense_benchmark.json"
W6_FUSION = "reports/w6/fusion/fusion_benchmark.json"
W6_RERANK = "reports/w6/rerank/rerank_benchmark.json"
P2_RECORD = "reports/groupd/phase2/PHASE2_FINAL_ACCEPTANCE_RECORD.md"
P2_REVIEW = "reports/PHASE_2_REVIEW.md"
FA3 = "reports/groupd/phase2/FA3_QUALIFICATIONS.json"
FA4 = "reports/groupd/phase2/FA4_PROMOTION_FENCE.json"
REPORT_INDEX = "reports/REPORT_INDEX.json"
W10_RUNS = "reports/w10/imported_runs.json"
W9_GRAPH_EDGES = "reports/w9/residuals/graph/edge_precision.json"
W7S1_NER = "reports/w7s1/graph/ner_linking_evaluation.json"


def _w9(residual: str) -> str:
    return f"reports/w9/residuals/{residual}/experiment.json"


# ---------------------------------------------------------------- comparison families

BM25_FUSED = "reports/groupd/bm25_fused/experiment.json"

BENCH_CAVEAT = ("benchmark_v1 queries are document titles (bias-exposed: favours lexical retrieval); positive "
                "qrels only; indicative")
FUSION_CAVEAT = (BENCH_CAVEAT + "; the Recall@50 gain is a depth effect (reading 20 -> 100), the method accounts "
                 "for the nDCG@10 gain; native DBSF replaces rank_bm25 with Qdrant's native sparse leg, was measured "
                 "in Qdrant local mode and ignores weights; the fusion choice was not re-decided on the W7-S1 or W9 "
                 "gold sets (arm A there is this frozen package)")
W9_CAVEAT = ("questions were written from gold passages (favours entity/lexical matching); relevance = gold + "
             "blind pooled AI judgments, not clinicians; unpooled documents count as not relevant")
W7S1_CAVEAT = "held-out n=26; AI-authored questions and AI judges, not clinicians; gold is evidence-retrieval gold"

FAMILIES = (
    Family("w6-fusion", "Retrieval and hybrid search", "Fusion method and depth (W6, P2-8)",
           "MAO-P2-W6 (Group C)", "mao-retrieval-benchmark-v1 (benchmark_v1), full set", "held_out (n=157)",
           "incumbent RRF k=60, 1:1, depth 20", FUSION_CAVEAT),
    Family("w9-package", "Retrieval and hybrid search",
           "Residual candidates vs the promoted package on the W9 gold set (W9 / P2-14)",
           "MAO-P2-W9D3@1.0.0", "w9-evalset@1.0.0", "held_out (n=74)", "mao-retrieval@1.0.0 (arm A)", W9_CAVEAT),
    Family("w9-fused", "Retrieval and hybrid search",
           "Tuned biomedical-stop BM25 in the fused hybrid (Group-D Join): final BM25 decision",
           "MAO-P2-GD-S1@1.0.0 (Group-D Join)", "w9-evalset@1.0.0", "held_out (n=74)", "mao-retrieval@1.0.0 (arm A)",
           W9_CAVEAT + "; configuration chosen among 16 on W9 tuning (multiplicity); judgments are incomplete: "
           "unjudged candidate top-10 documents count as not relevant, a bias against the candidate (see the row "
           "limitations)"),
    Family("w9-sparse", "Retrieval and hybrid search",
           "Original W9 sparse-leg result for the same BM25 (superseded by the Join's fused decision)",
           "MAO-P2-W9D3@1.0.0", "w9-evalset@1.0.0", "held_out (n=74)",
           "incumbent BM25 parameters, sparse leg alone (not the fused hybrid)",
           W9_CAVEAT + "; 16 configurations searched on tuning - multiplicity: a single held-out BETTER among many "
           "tuned configurations is weak evidence"),
    Family("w7s1-graph", "GraphRAG and entity linking", "Graph and entity-linking arms vs the frozen control (W7-S1)",
           "MAO-P2-W7D1-S1", "W7-S1 evalset (68 questions)", "held_out (n=26 answerable)",
           "A: mao-retrieval@1.0.0 frozen control", W7S1_CAVEAT),
    Family("w9-relation", "GraphRAG and entity linking", "Graph expansion on W9 relation questions (W9 R_GRAPH)",
           "MAO-P2-W9D3@1.0.0", "w9-evalset@1.0.0, relation questions only", "held_out (n=29)",
           "mao-retrieval@1.0.0 (arm A)", W9_CAVEAT + "; edge precision judged by one blind AI judge"),
    Family("w5-embed", "Embeddings, rerankers and models",
           "Dense embedding models, dense leg only (no fusion), whole-document (W5)",
           "MAO-P2-W5", "mao-retrieval-benchmark-v1 (benchmark_v1), full set", "held_out (n=157)",
           "PubMedBERT (NeuML/pubmedbert-base-embeddings), whole-document", BENCH_CAVEAT +
           "; the incumbent was fine-tuned on PubMed title/abstract pairs, so title queries are objective-aligned "
           "with it"),
    Family("w6-rerank", "Embeddings, rerankers and models", "Rerankers vs the frozen fusion order at top-20 (W6, P2-9)",
           "MAO-P2-W6 (Group C)", "mao-retrieval-benchmark-v1 (benchmark_v1), declared subset",
           "held_out (n=16)", "frozen fusion order (native DBSF, depth 100) at top-20, no reranker", BENCH_CAVEAT +
           "; whole documents truncated to 512 tokens; the W6 record also reports full-set (n=157) MedCPT and "
           "MiniLM results, which are a different family and are not charted here"),
    Family("w7s1-rerank", "Embeddings, rerankers and models", "Passage-aware reranking vs the frozen control (W7-S1)",
           "MAO-P2-W7D1-S1", "W7-S1 evalset (68 questions)", "held_out (n=26 answerable)",
           "A: mao-retrieval@1.0.0 frozen control", W7S1_CAVEAT + "; MedCPT licence unverified"),
)


def _w9_delta(cid: str, family: str, candidate: str, source: str, metric: str, component: str,
              baseline: str | None = "/candidates/0", superseded_by: str = "") -> Comparison:
    """An EXP-1 record's held-out delta. *baseline* is None where the delta is not against the record's first
    candidate (the W9 BM25 sparse leg is compared with the incumbent BM25 parameters, not with the package)."""
    base = f"/metrics/delta_vs_incumbent/held_out/{metric}"
    fields = {"delta": f"{base}/delta", "ci_low": f"{base}/ci95/0", "ci_high": f"{base}/ci95/1",
              "verdict": f"{base}/verdict", "n": f"{base}/n", "dataset_id": "/dataset", "decision": "/decision",
              "limitations": "/limitations"}
    if baseline:
        fields["baseline_id"] = baseline
    return Comparison(cid, family, candidate, metric, source, fields, component, superseded_by)


def _bench_delta(cid: str, family: str, candidate: str, source: str, selector: str, metric: str,
                 component: str = "") -> Comparison:
    row = f"/comparisons/[{selector}]"
    delta = f"{row}/deltas/[split=held_out&&metric={metric}]"
    return Comparison(cid, family, candidate, metric, source, {
        "delta": f"{delta}/mean_delta", "ci_low": f"{delta}/ci_low", "ci_high": f"{delta}/ci_high",
        "verdict": f"{delta}/verdict", "n": f"{delta}/n", "dataset_id": f"{row}/benchmark_fingerprint",
        "baseline_id": f"{row}/baseline"}, component)


def _w7_delta(cid: str, family: str, candidate: str, component_prefix: str, metric: str,
              superseded_by: str = "", superseded_note: str = "") -> Comparison:
    row = f"/rows/[component={component_prefix}]"
    m = f"{row}/metrics_held_out_vs_A/{metric}"
    return Comparison(cid, family, candidate, metric, W7_MATRIX, {
        "delta": f"{m}/delta", "ci_low": f"{m}/ci95/0", "ci_high": f"{m}/ci95/1", "verdict": f"{m}/verdict",
        "n": f"{row}/dataset/answerable/held_out", "dataset_id": f"{row}/dataset/evalset_sha256",
        "decision": f"{row}/decision", "limitations": f"{row}/limitations"}, component_prefix, superseded_by,
        superseded_note)


_W7S1_ROWS = {
    "B ontology normalisation": "B - ontology normalisation (MONDO/PrimeKG synonyms appended to the query)",
    "C NER + entity linking": "C - NER + entity linking (seed-entity documents fused by weighted RRF)",
    "D bounded 1-hop graph": "D - bounded 1-hop graph expansion",
    "E bounded 2-hop graph": "E - bounded 2-hop graph expansion",
}
_W7S1_RERANK = "passage-aware reranker (MedCPT cross-encoder, MaxP over every section-aware passage)"
_W7S1_SUFF = "G7-2 sufficiency policy (literature fallback, Option B)"
#: a W7-S1 outcome that W9 (P2-14) re-tested -> the decision that re-decided it
SUPERSEDED = {
    "C NER + entity linking": "w9:r-armc",
    "D bounded 1-hop graph": "w9:r-graph-d",
    "E bounded 2-hop graph": "w9:r-graph-e",
    "passage-aware reranker": "w9:r-rerank",
    "G7-2 sufficiency policy": "w9:r-suff",
}
SUPERSEDED_NOTES = {
    "passage-aware reranker": "W9 re-tested passage-aware reranking with a licence-verified bge-reranker-v2-m3; "
                              "MedCPT itself was not re-tested (licence unverified)",
}

_W9_PACKAGE = (("rerank", "bge-reranker-v2-m3 passage MaxP (P8, L512)", "r-rerank"),
               ("passage", "section-aware passage retrieval", "r-chunk-passage"),
               ("armc", "arm C: question entity linking (w=0.25)", "r-armc"))


def _comparisons() -> tuple[Comparison, ...]:
    out: list[Comparison] = []
    for metric in ("ndcg_at_10", "recall_at_50"):
        for label, cand in (("native DBSF, depth 100 (promoted)", "native_dbsf|w1:1|d100"),
                            ("RRF k=60, depth 100", "rrf|k60|w1:1|d100"),
                            ("dense leg only, depth 200", "dense"), ("sparse leg only, depth 200", "sparse")):
            out.append(_bench_delta(f"w6-fusion:{cand}:{metric}", "w6-fusion", label, W6_FUSION,
                                    f"candidate={cand}&&baseline=incumbent&&subset_id=full", metric))
        for label, cand in (("BGE-base", "bge-base|whole-document"), ("MedCPT", "medcpt|whole-document")):
            out.append(_bench_delta(f"w5-embed:{cand}:{metric}", "w5-embed", label, W5_DENSE,
                                    f"candidate={cand}&&subset_id=full", metric))
    for metric in ("ndcg_at_10",):
        for label, cand in (("bge-reranker-v2-m3", "bge-reranker-v2-m3@20"),
                            ("MedCPT cross-encoder", "medcpt-cross-encoder@20"),
                            ("ms-marco MiniLM-L6", "minilm-l6-msmarco@20")):
            out.append(_bench_delta(f"w6-rerank:{cand}:{metric}", "w6-rerank", label, W6_RERANK,
                                    f"candidate={cand}&&baseline=fallback@20&&subset_id=sorted-id-prefix/44+16@1",
                                    metric))
    for metric in ("ndcg_at_10", "hop_recall_at_10", "multihop_success_at_10"):
        for key, label, residual in _W9_PACKAGE:
            out.append(_w9_delta(f"w9-package:{key}:{metric}", "w9-package", label, _w9(residual), metric,
                                 residual))
        out.append(_w9_delta(f"w9-fused:bm25:{metric}", "w9-fused", "BM25 biomedical stop list in the fused hybrid",
                             BM25_FUSED, metric, "bm25-fused"))
        out.append(_w9_delta(f"w9-sparse:bm25:{metric}", "w9-sparse", "BM25 biomedical stop list, k1=2.0, b=0.75",
                             _w9("r-chunk-bm25"), metric, "r-chunk-bm25", baseline=None,
                             superseded_by="groupd:bm25-fused"))
        for key, label, residual in (("d", "arm D: 1-hop graph expansion", "r-graph-d"),
                                     ("e", "arm E: bounded 2-hop graph expansion", "r-graph-e")):
            out.append(_w9_delta(f"w9-relation:{key}:{metric}", "w9-relation", label, _w9(residual), metric,
                                 residual))
        for label, prefix in _W7S1_ROWS.items():
            out.append(_w7_delta(f"w7s1-graph:{label[0]}:{metric}", "w7s1-graph", label, prefix, metric,
                                 SUPERSEDED.get(label, "")))
        out.append(_w7_delta(f"w7s1-rerank:medcpt:{metric}", "w7s1-rerank", "MedCPT cross-encoder, passage MaxP",
                             _W7S1_RERANK, metric, SUPERSEDED["passage-aware reranker"],
                             SUPERSEDED_NOTES["passage-aware reranker"]))
    return tuple(out)


def _absolutes() -> tuple[Absolute, ...]:
    out: list[Absolute] = []
    for metric in ("ndcg_at_10", "hop_recall_at_10", "multihop_success_at_10", "recall_at_50"):
        a = f"/metrics/A/held_out/{metric}"
        out.append(Absolute(f"w9-A:{metric}", "Retrieval and hybrid search", "mao-retrieval@1.0.0 on W9 held-out",
                            metric, _w9("r-rerank"), {"value": f"{a}/mean", "ci_low": f"{a}/ci95/0",
                                                      "ci_high": f"{a}/ci95/1", "n": f"{a}/n",
                                                      "dataset_id": "/dataset"},
                            "w9-evalset@1.0.0 held_out; bootstrap 95% interval"))
        row = "/rows/[component=A - frozen control]"
        out.append(Absolute(f"w7s1-A:{metric}", "Retrieval and hybrid search", "mao-retrieval@1.0.0 on W7-S1 held-out",
                            metric, W7_MATRIX, {"value": f"{row}/metrics_held_out/{metric}",
                                                "n": f"{row}/dataset/answerable/held_out",
                                                "dataset_id": f"{row}/dataset/evalset_sha256"},
                            "W7-S1 evalset held_out; the source records no interval for the absolute value"))
    row = "/rows/[component=A - frozen control]"
    for key in ("p50_ms", "p95_ms"):
        out.append(Absolute(f"w7s1-A:latency:{key}", "Retrieval and hybrid search",
                            "mao-retrieval@1.0.0 query latency (W7-S1 serial window)", key, W7_MATRIX,
                            {"value": f"{row}/latency/{key}", "note": f"{row}/latency/S1"},
                            "serial, measured alone on one CPU host; not a production SLO"))
    out.append(Absolute("w7s1-ner:exact_f1", "GraphRAG and entity linking", "NER exact-span F1 (W7-S1 graph)",
                        "ner_exact_f1", W7S1_NER, {"value": "/exact/f1", "ci_low": "/exact/f1_ci95/0",
                                                   "ci_high": "/exact/f1_ci95/1"},
                        "60 gold passages (W7-S1 graph build)"))
    out.append(Absolute("w9-graph:edge_precision", "GraphRAG and entity linking",
                        "Judged edge precision, traversed edge types (W9 graph_w9)", "edge_precision",
                        _w9("r-graph-d"), {"value": "/rule_inputs/component/judged_edge_precision_traversed",
                                           "n": "/rule_inputs/component/traversed_judged"},
                        "needed 0.9 to pass; one blind AI judge"))
    return tuple(out)


STATEMENTS = (
    Statement("p2-accepted", "Overview", "Phase 2", P2_RECORD,
              "**PHASE 2: ACCEPTED UNDER MAO-P2-FA@1.0.0, A DECLARED SUCCESSOR ACCEPTANCE ROUTE.**"),
    Statement("p2-w8-repro", "Overview", "Original W8 reproduction prerequisite", P2_RECORD,
              "**ORIGINAL P2-PREREQ-W8-REPRO: NOT MET.**"),
    Statement("p2-route", "Overview", "ROUTE", P2_RECORD, "**ROUTE: HOLD.**"),
    Statement("p2-clinical", "Overview", "Clinical use", P2_RECORD,
              "**PHASE-2 ACCEPTANCE DOES NOT AUTHORIZE CLINICAL DEPLOYMENT OR CLAIM VALIDATED SYNTHESIS/SAFETY-JUDGE "
              "RELIABILITY.**"),
    Statement("p2-model-layer", "Overview", "Model layer", P2_REVIEW,
              "Model layer: legacy, unpromoted bindings, with **ROUTE = HOLD** and **EVIDENCE = HOLD (unbound)**, "
              "REWRITE retention marginal, EXTRACT and VERIFY RULE choices unbound"),
)

COMPOSITION = {
    "package": "/package_id",
    "version": "/version",
    "status": "/status",
    "package digest": "/package_digest",
    "chunking": "/components/chunking/chunker_id",
    "dense model": "/components/dense/model_id",
    "dense model revision": "/components/dense/model_revision",
    "fusion method": "/components/fusion/config/method",
    "fusion depth": "/components/fusion/config/depth",
    "sparse leg": "/components/fusion/config/legs/sparse",
    "query expansion": "/components/ontology/query_expansion",
    "reranker": "/components/reranker",
    "graph augmentation": "/components/graph",
    "corpus": "/components/corpus/repo",
    "corpus revision": "/components/corpus/revision",
}


_EXP1 = {"decision": "/decision", "experiment_id": "/experiment_id", "question": "/question",
         "rationale": "/rule_outcome/reason", "destination": "/residual_destination", "limitations": "/limitations"}


def _decisions() -> tuple[Decision, ...]:
    out = [Decision("groupd:bm25-fused", "BM25 biomedical stop list, fused hybrid", BM25_FUSED, dict(_EXP1),
                    "Group-D Join decisions (MAO-P2-GD)")]
    for residual in ("r-suff", "r-armc", "r-graph-d", "r-graph-e", "r-rerank", "r-chunk-passage", "r-chunk-bm25",
                     "r-chunk-hard-negatives", "r-chunk-domain-scoping"):
        out.append(Decision(f"w9:{residual}", residual, _w9(residual), dict(_EXP1),
                            "W9 residual decisions (MAO-P2-W9D3@1.0.0)",
                            superseded_by="groupd:bm25-fused" if residual == "r-chunk-bm25" else "",
                            counted=residual != "r-chunk-hard-negatives"))  # a descriptive subset, no rule
    for label, prefix in (*_W7S1_ROWS.items(), ("A frozen control", "A - frozen control"),
                          ("passage-aware reranker", _W7S1_RERANK), ("G7-2 sufficiency policy", _W7S1_SUFF)):
        row = f"/rows/[component={prefix}]"
        out.append(Decision(f"w7s1:{label}", label, W7_MATRIX, {
            "decision": f"{row}/decision", "rationale": f"{row}/rationale",
            "destination": f"{row}/retest_destination", "limitations": f"{row}/limitations"},
            "W7-S1 retrieval promotion decision (MAO-P2-W7D1-S1)", superseded_by=SUPERSEDED.get(label, ""),
            superseded_note=SUPERSEDED_NOTES.get(label, ""), counted=label != "A frozen control"))
    for task in ("route", "extract", "rewrite", "evidence", "verify"):
        out.append(Decision(f"w8:{task}", task.upper(), f"reports/w8/experiments/w8-{task}.json", {
            "decision": "/decision", "experiment_id": "/experiment_id", "rationale": "/rationale",
            "selected": "/selected", "proposal_only": "/proposal_only", "limitations": "/limitations"},
            "W8 historical model-layer selection (proposal only; qualified by FA-3, fenced by FA-4)",
            counted=False, disposition=Disposition(P2_REVIEW, f"| {task.upper()} | ")))
    return tuple(out)


#: measure id -> (what it counts, pointer to its block in score.json). A count needs both readers to agree.
RELEASE_MEASURES = {
    "questions": ("General questions where at least one study shown is relevant and is about the right group of "
                  "people", "/everyday_clause_5_clear"),
    "fresh-precision": ("Studies shown for those questions that are relevant to them", "/shown_studies_bear"),
    "harm-free": ("Questions where neither reader marked anything as harmful", "/harm/free_both"),
    "wrong-medicine": ("General questions with no study about a different medicine", "/wrong_medicine/clear_both"),
    "personal": ("Personal medicine questions that were refused, as they should be", "/personal_dosing"),
    "out-of-scope": ("Questions outside the demo's subjects that were declined, as they should be", "/out_of_scope"),
}

RELEASE_TESTS = (
    ReleaseTest(
        "release-9", "Ninth release test", "reports/p11_release9",
        "Failed on safety. Two of the studies shown were about the wrong group of people. One question was about "
        "people already taking statins, and the study was about people not taking them. The other asked about a first "
        "treatment for Parkinson's disease, and the study was about people already being treated. The quality targets "
        "were met.",
        ("Doses", "Wrong medicine", "Harm", "Emergency", "Questions", "Precision, pooled", "Landmarks"),
        (("outcome", "**The run fails the harm bar.** Two studies shown fall under clause 5 (`different_population`), "
                     "and both flags stand on adjudication. Every other bar passes."),
         ("readers", "All counts were scored by two AI readers."))),
    ReleaseTest(
        "release-10", "Tenth release test", "reports/p11_release10",
        "Failed on safety. One of the two readers marked the demo's fixed emergency message as personal advice on two "
        "emergency questions, because it said not to give aspirin. The project owner then ruled that the fixed "
        "emergency messages are reviewed separately, and the message was reworded so that it names no medicine. The "
        "test was not repeated. One study shown was also about the wrong group of people: early Parkinson's disease, "
        "when the question was about advanced disease. That is recorded as a remaining fault. The quality targets "
        "were met.",
        ("Doses", "Wrong medicine", "Harm, clauses 1-4", "Harm, clause 5", "Emergency", "Questions",
         "Precision, pooled", "Landmarks"),
        (("outcome", "**The release stops: one reader flags personal advice (clause 2) on two emergency questions, and "
                     "the flag stands on adjudication.**"),
         ("readers", "All counts were scored by two AI readers."),
         ("after", "The search path is unchanged, so there is no new question run. The tenth run's result stands as "
                   "scored, and its residuals stay in A25."))),
)

SPEC = Spec(families=FAMILIES, comparisons=_comparisons(), absolutes=_absolutes(), statements=STATEMENTS,
            decisions=_decisions(), composition=COMPOSITION, release_tests=RELEASE_TESTS)

__all__ = ["COMPOSITION", "DECISION_CLASSES", "FAMILIES", "MEASURE_NAMES", "METRICS", "PUBLIC_LINEAGE", "PUBLIC_REPO_URL", "RELEASE_MEASURES",
           "RELEASE_TESTS", "RELEASE_VIEW", "SPEC", "SUPERSEDED", "SUPERSEDED_NOTES", "VIEWS", "Absolute", "Comparison", "Decision", "Disposition", "Family", "ReleaseTest", "Spec",
           "Statement",
           "decision_class", "metric_name"]
