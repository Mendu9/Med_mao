"""Group-D Join / W9 Join item R_CHUNK/W4-A2-1: biomedical-stop BM25 (k1 2.0, b 0.75) INSIDE the fused hybrid.

W9 found the tuned biomedical-stop BM25 BETTER than the incumbent BM25 as a SPARSE-ONLY ranking (held-out nDCG@10
+0.045) and recorded HOLD: the change has to be shown inside the fused hybrid the package actually serves, and its
serving cost measured, before any mao-retrieval@1.1.0 candidate. Everything below is DECLARED BEFORE MEASUREMENT
(the commit of this file is ``selection_rule_declared_at``):

* configuration: fixed by W9 tuning (reports/w9/residuals/selection.json ``bm25.config`` = bstop|k1=2.0|b=0.75).
  Nothing is re-tuned here; held-out data is not used to choose anything.
* incumbent: arm A = mao-retrieval@1.0.0 replayed in process (scripts.w9_common.install_local_control; the replica
  reproduced the cluster lists 68/68 in W9). Queried through the production ``native_hybrid_search``.
* candidate: arm A with ONLY the sparse leg re-derived - tokenizer biomedical-stop@1.0.0, k1 2.0, b 0.75, vocabulary
  and avgdl over the same corpus texts - in a second in-process collection with the same dense vectors. The same
  ``native_hybrid_search`` code runs it (same ontology expansion, embedding, prefetch depth, DBSF, ordering); only
  the package's tokenizer/vocabulary and collection differ. No cluster read or write for either arm.
* rule: ``scripts.w9_rules.chunk_decision`` UNCHANGED - BETTER on nDCG@10 or hop-recall@10 on W9 held-out (paired
  bootstrap, the W9 evaluator ``scripts.w9_score.Evidence`` and judgments), none WORSE on HOP_PRIMARY+HOP_DECIDING,
  replicated in direction on the W7-S1 set.
* judgment completeness: unjudged documents count as not relevant (W9 convention). If any top-10 document of the
  candidate on a scored question is neither gold nor judged, the evidence is INCOMPLETE: the outcome can be
  REJECT/HOLD but never PROMOTE-PROPOSED (destination: a blind judging round under the W9 protocol).
* serving cost (S1 window: run alone, machine otherwise idle, OMP/torch threads pinned and recorded): per question,
  incumbent and candidate ``native_hybrid_search`` interleaved (order alternating), after a warm-up pass; p50/p95
  of each and of the paired difference; the sparse query construction alone; index vocabulary size and stored
  non-zeros. Join-declared bound (no numeric bound was declared in W9): the cost is MET iff candidate p50 <=
  1.10 x incumbent p50 AND candidate p95 <= 1.10 x incumbent p95 (same backend, paired). Absolute served-cluster
  latency is NOT measurable without writing a candidate collection to the shared cluster (forbidden); the local-mode
  numbers are relative evidence only.
* PROMOTE-PROPOSED requires all of: quality rule passes and replicates, judgments complete, cost MET. Otherwise the
  recorded outcome is the rule's (REJECT / HOLD) with the failing gates named. A PROMOTE-PROPOSED record never
  changes the alias, the package or the request path; only a control-plane-authorized P2-14 promotion does.

``python -m scripts.groupd_bm25_fused lists``   rankings for both arms on every W9 and W7-S1 question
``python -m scripts.groupd_bm25_fused cost``    the serial cost window (run alone)
``python -m scripts.groupd_bm25_fused score``   comparisons, completeness, decision, EXP-1 record
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

OUT = _REPO_ROOT / "reports" / "groupd" / "bm25_fused"
CONFIG = "bstop|k1=2.0|b=0.75"
K1, B = 2.0, 0.75
COST_RATIO_MAX = 1.10
DEPTH = 100
SLUG = "groupd.r-chunk-bm25-fused"


def _write(name: str, body: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                            newline="\n")
    print(f"wrote {(OUT / name).relative_to(_REPO_ROOT).as_posix()}", flush=True)


class Arms:
    """Both arms in process. ``search(arm, question)`` -> (doc ranking, elapsed seconds of native_hybrid_search)."""

    def __init__(self) -> None:
        from mao.rag.hybrid_index import HybridIdentity, document_vector
        from mao.rag.retrieval import hybrid
        from mao.rag.retrieval.tokenize import BIOMEDICAL_STOP_TOKENIZER_ID, get_tokenizer
        from mao.rag.vector_topology import hybrid_collection_name, replay_hybrid
        from scripts.promote_retrieval_package import hybrid_inputs
        from scripts.w9_common import _local, install_local_control
        from scripts.w9_rules import BM25_B, BM25_K1

        if CONFIG != f"bstop|k1={K1}|b={B}" or K1 not in BM25_K1 or B not in BM25_B:
            raise SystemExit("the fused re-test must use the W9-tuned configuration")
        selected = json.loads((_REPO_ROOT / "reports/w9/residuals/selection.json").read_text(encoding="utf-8"))
        if selected["bm25"]["config"] != CONFIG:
            raise SystemExit(f"W9 selected {selected['bm25']['config']}, not {CONFIG}; refusing")
        self.hybrid = hybrid
        self.incumbent = install_local_control()
        self.client = _local["client"]
        self.incumbent_vocab = hybrid._package_vocabulary(self.incumbent)
        artifact, texts, _, incumbent_vectors, text_for = hybrid_inputs()
        identity, vocab = HybridIdentity.derive(artifact.identity.digest, texts, tokenizer_id=BIOMEDICAL_STOP_TOKENIZER_ID,
                                                k1=K1, b=B)
        tokenize = get_tokenizer(BIOMEDICAL_STOP_TOKENIZER_ID)
        vectors = [document_vector(tokenize(t), vocab, avgdl=identity.avgdl, k1=K1, b=B) for t in texts]
        name = hybrid_collection_name(identity.digest, base="mao_knowledge")
        replay = replay_hybrid(artifact, identity.digest, vectors, self.client, name, text_for, sample=artifact.n_rows)
        inc = self.incumbent
        self.candidate = SimpleNamespace(
            fusion=inc.fusion, dense_search=inc.dense_search, collection=name, alias=inc.alias,
            digest=f"groupd-candidate-{identity.digest}", label=f"mao-retrieval@1.0.0+sparse[{CONFIG}]",
            sparse_parameters={**inc.sparse_parameters, "tokenizer_id": BIOMEDICAL_STOP_TOKENIZER_ID},
        )
        self.candidate_vocab = vocab
        self.meta = {
            "incumbent": {"package": inc.label, "collection": inc.collection,
                          "sparse": {k: inc.sparse_parameters[k] for k in ("tokenizer_id",) if k in inc.sparse_parameters},
                          "vocabulary_size": len(self.incumbent_vocab),
                          "stored_nonzeros": sum(len(v.indices) for v in incumbent_vectors)},
            "candidate": {"collection": name, "hybrid_identity": identity.as_dict(), "vocabulary_size": len(vocab),
                          "stored_nonzeros": sum(len(v.indices) for v in vectors),
                          "replay_verified": bool(replay.get("verification"))},
            "backend": "qdrant-client local mode (in-process); no cluster read or write",
        }

    def search(self, arm: str, question: str) -> tuple[list[str], float]:
        from mao.rag.retrieval.graph import _expand_query

        package, vocab = ((self.incumbent, self.incumbent_vocab) if arm == "A"
                          else (self.candidate, self.candidate_vocab))
        self.hybrid._vocabulary, self.hybrid._vocabulary_for = vocab, package.digest
        expanded = _expand_query(question)
        started = time.perf_counter()
        chunks = self.hybrid.native_hybrid_search(expanded, package, depth=package.fusion.depth)
        elapsed = time.perf_counter() - started
        docs = list(dict.fromkeys(str(c["doc_id"]) for c in chunks))
        return docs[:DEPTH], elapsed


def _sets() -> list[tuple[str, dict[str, Any]]]:
    from scripts.w9_common import w7s1_set, w9_set

    return [("w9", w9_set()), ("w7s1", w7s1_set())]


def lists() -> dict[str, Any]:
    from scripts.w9_judging import arm_rankings

    arms = Arms()
    result: dict[str, Any] = {}
    for set_name, data in _sets():
        recorded = arm_rankings(set_name)
        rows, same_a = {}, 0
        for q in data["questions"]:
            a, _ = arms.search("A", q["question"])
            c, _ = arms.search("C", q["question"])
            same_a += a[:10] == recorded[q["question_id"]]["A"][:10]
            rows[q["question_id"]] = {"A": a, "bm25_fused": c}
        if same_a != len(rows):
            raise SystemExit(f"{set_name}: incumbent replica reproduced {same_a}/{len(rows)} recorded W9 A lists")
        _write(f"lists_{set_name}.json", {"schema": "mao.groupd.bm25_fused_lists/1.0.0", "set": set_name,
                                          "evalset_sha256": data["evalset_sha256"], "config": CONFIG,
                                          "index": arms.meta, "incumbent_reproduces_w9_A_top10": f"{same_a}/{len(rows)}",
                                          "questions": rows})
        result[set_name] = len(rows)
    return result


def _pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(round(p / 100 * len(ordered) + 0.5)) - 1))]


def cost() -> dict[str, Any]:
    """Serial window: one process, nothing else running; threads pinned by the caller and recorded."""
    import torch

    from mao.rag.hybrid_index import query_vector
    from mao.rag.retrieval.graph import _expand_query
    from mao.rag.retrieval.tokenize import BIOMEDICAL_STOP_TOKENIZER_ID

    arms = Arms()
    questions = [q["question"] for _, data in _sets() for q in data["questions"]]
    for q in questions[:10]:  # warm-up (model load, caches)
        arms.search("A", q)
        arms.search("C", q)
    lat: dict[str, list[float]] = {"A": [], "C": []}
    diff: list[float] = []
    for i, q in enumerate(questions):
        order = ("A", "C") if i % 2 == 0 else ("C", "A")
        got = {arm: arms.search(arm, q)[1] for arm in order}
        lat["A"].append(got["A"])
        lat["C"].append(got["C"])
        diff.append(got["C"] - got["A"])
    sparse: dict[str, list[float]] = {"A": [], "C": []}
    inc_tok = str(arms.incumbent.sparse_parameters["tokenizer_id"])
    for q in questions:
        expanded = _expand_query(q)
        for arm, vocab, tok in (("A", arms.incumbent_vocab, inc_tok),
                                ("C", arms.candidate_vocab, BIOMEDICAL_STOP_TOKENIZER_ID)):
            t0 = time.perf_counter()
            for _ in range(20):
                query_vector(expanded, vocab, tok)
            sparse[arm].append((time.perf_counter() - t0) / 20)

    def block(values: list[float]) -> dict[str, float]:
        ms = [v * 1000 for v in values]
        return {"p50_ms": round(statistics.median(ms), 3), "p95_ms": round(_pct(ms, 95), 3),
                "mean_ms": round(statistics.fmean(ms), 3), "n": len(ms)}

    inc, cand = block(lat["A"]), block(lat["C"])
    met = cand["p50_ms"] <= COST_RATIO_MAX * inc["p50_ms"] and cand["p95_ms"] <= COST_RATIO_MAX * inc["p95_ms"]
    body = {
        "schema": "mao.groupd.bm25_fused_cost/1.0.0", "config": CONFIG, "window": "S1 serial, single process",
        "threads": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
                    "torch_num_threads": torch.get_num_threads()},
        "questions": len(questions), "protocol": "interleaved per question, order alternating; 10-question warm-up",
        "native_hybrid_search": {"incumbent": inc, "candidate": cand, "paired_difference": block(diff)},
        "sparse_query_construction": {"incumbent": block(sparse["A"]), "candidate": block(sparse["C"])},
        "index": arms.meta, "bound": f"candidate p50 and p95 <= {COST_RATIO_MAX} x incumbent (Join-declared)",
        "cost_met": met,
        "not_measured": "absolute served-cluster latency (needs a candidate collection on the shared cluster)",
    }
    _write("cost.json", body)
    return body


def score() -> dict[str, Any]:
    from scripts import w9_rules as rules
    from scripts.w9_common import answerable, metrics, paired
    from scripts.w9_score import METRICS, Evidence

    started = time.perf_counter()
    ev = Evidence()
    out: dict[str, Any] = {}
    lists_by_set = {s: json.loads((OUT / f"lists_{s}.json").read_text(encoding="utf-8"))["questions"] for s in ("w9", "w7s1")}
    judg = {"w9": ev.j9, "w7s1": ev.j7}
    scored = {"w9": [q for q in answerable(ev.w9["questions"]) if q["split"] == "held_out"],
              "w7s1": answerable(ev.w7["questions"])}
    comparisons, incomplete, rows = {}, {}, {}
    for s, qs in scored.items():
        base = {q["question_id"]: metrics(lists_by_set[s][q["question_id"]]["A"], q, judg[s]) for q in qs}
        cand = {q["question_id"]: metrics(lists_by_set[s][q["question_id"]]["bm25_fused"], q, judg[s]) for q in qs}
        ids = [q["question_id"] for q in qs]
        comparisons[s] = {m: paired(base, cand, m, ids) for m in METRICS}
        rows[s] = (base, cand)
        missing = []
        for q in qs:
            gold = {g["doc_id"] for h in q.get("hops") or [] for g in h["gold"]}
            for d in lists_by_set[s][q["question_id"]]["bm25_fused"][:10]:
                if d not in gold and (q["question_id"], d) not in judg[s]:
                    missing.append([q["question_id"], d])
        incomplete[s] = missing
    held = {m: comparisons["w9"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    w7 = {m: comparisons["w7s1"][m] for m in rules.HOP_PRIMARY + rules.HOP_DECIDING}
    outcome = rules.chunk_decision(held, w7, "serving cost of the changed sparse leg")
    cost_body = json.loads((OUT / "cost.json").read_text(encoding="utf-8")) if (OUT / "cost.json").exists() else None
    gates = {"quality_rule_candidate": bool(outcome["candidate"]),
             "judgments_complete": not incomplete["w9"] and not incomplete["w7s1"],
             "cost_met": bool(cost_body and cost_body["cost_met"])}
    decision = "PROMOTE_PROPOSED" if all(gates.values()) else outcome["decision"]
    out = {"schema": "mao.groupd.bm25_fused_decision/1.0.0", "config": CONFIG, "rule": "scripts.w9_rules.chunk_decision",
           "held_out_n": len(scored["w9"]), "w7s1_n": len(scored["w7s1"]), "comparisons": comparisons,
           "rule_outcome": outcome, "gates": gates, "unjudged_top10": incomplete, "decision": decision,
           "cost": cost_body and cost_body["native_hybrid_search"]}
    _write("decision.json", out)
    from scripts.w9_score import _summary_block

    block = _summary_block({"held_out": comparisons["w9"], "w7s1_confirmation": comparisons["w7s1"],
                            "rows": {"held_out": rows["w9"], "w7s1_confirmation": rows["w7s1"]}}, "A", "bm25_fused")
    out["experiment"] = _experiment(out, block, scored, (time.perf_counter() - started) * 1000)
    return out


def _declared_at() -> str:
    """The commit that added this file: the declaration precedes every measurement it governs."""
    import subprocess

    shas = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", "scripts/groupd_bm25_fused.py"],
                          cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.split()
    if not shas:
        raise SystemExit("commit the declaration before scoring")
    return shas[-1]


def _score_run(exp_id: str, dataset: str, sha: str, dirty: bool, elapsed_ms: float) -> str:
    """The scoring run as a strict RE-1 evaluation run (W10 writer): canonical id, the observed elapsed time."""
    import uuid

    import torch  # noqa: F401 - RE-1 measuring runs record torch's actual thread count (W10 NR-5)

    from mao.observability.adapters import build_run
    from mao.observability.environment import observed_environment
    from mao.observability.recorder import RecordedEvent
    from mao.observability.writer import utc_now, write_run

    run_id = f"run_{uuid.uuid4().hex}"
    now = utc_now()
    header = {"schema": "mao.observability.run_event/1.0.0", "run_id": run_id, "kind": "evaluation",
              "workflow": "groupd_join_measurement", "started_at": now, "code": {"git_sha": sha, "dirty": dirty},
              "environment": observed_environment(), "identities": {"dataset": dataset},
              "contract_ref": "MAO-P2-GD@1.0.0", "experiment_id": exp_id}
    run = build_run(header, [
        RecordedEvent("run.started", ts=now),
        RecordedEvent("verification.completed", {"verifier_id": "w9_rules.chunk_decision", "level": "L1",
                                                 "passed": True}, stage_id="score", ts=now),
        RecordedEvent("run.completed", {"terminal_state": "SUCCEEDED", "latency_ms": round(elapsed_ms, 3)}, ts=utc_now()),
    ])
    write_run(_REPO_ROOT / "reports" / "groupd" / "runs", run)
    return f"run:{run_id}"


def _experiment(result: dict[str, Any], comparisons: dict[str, Any], scored: dict[str, list[Any]],
                elapsed_ms: float) -> dict[str, Any]:
    """The EXP-1 record of this Join measurement, registered beside the W9 records (arena sparse)."""
    import hashlib

    from mao.evallab.experiment import EXPERIMENT_SCHEMA, validate
    from mao.evallab.identity import PROMOTED_PACKAGE, ComponentIdentity, DatasetIdentity, format_identity
    from mao.evallab.runner import git_head
    from mao.evallab.runs import environment
    from scripts.w9_common import w9_set

    sha, dirty = git_head()
    dataset = format_identity(DatasetIdentity("w9-evalset", "1.0.0", w9_set()["evalset_sha256"], "held_out"))
    digest = hashlib.sha256(json.dumps({"config": CONFIG, "fused": "native DBSF depth 100"},
                                       sort_keys=True).encode()).hexdigest()
    candidate = format_identity(ComponentIdentity("sparse", "bm25-biomedical-stop-fused", "1.0.0", digest[:12]))
    exp_id = f"exp:sparse/{SLUG}@1"
    run_ref = _score_run(exp_id, dataset, sha, dirty, elapsed_ms)
    cost_block = result["cost"] or {"status": "NOT_MEASURED"}
    record = {
        "schema": EXPERIMENT_SCHEMA, "origin": "native", "experiment_id": exp_id, "arena": "sparse",
        "residual": "R_CHUNK/W4-A2-1 (Join re-test inside the fused hybrid)",
        "question": "Does biomedical-stop BM25 (k1 2.0, b 0.75) improve the FUSED hybrid (DBSF depth 100) over "
                    "mao-retrieval@1.0.0 on held-out W9, replicated on W7-S1, at an acceptable serving cost?",
        "dataset": dataset, "candidates": [PROMOTED_PACKAGE, candidate],
        "manifests": {"package": PROMOTED_PACKAGE, "evalset": dataset.rsplit("/", 1)[0]},
        "code_sha": sha, "environment": environment(),
        "metrics": comparisons,
        "latency_resources_cost": {"status": "MEASURED" if result["cost"] else "NOT_MEASURED", **cost_block},
        "decision": "HOLD" if result["decision"] == "PROMOTE_PROPOSED" else result["decision"],
        "promotion_proposed": result["decision"] == "PROMOTE_PROPOSED",
        "candidate_by_rule": bool(result["rule_outcome"].get("candidate")),
        "rationale": f"{result['rule_outcome']['reason']}; judgments incomplete: "
                     f"{sum(len(v) for v in result['unjudged_top10'].values())} candidate top-10 documents unjudged "
                     "(counted not relevant) - PROMOTE-PROPOSED would be impossible even if quality had passed",
        "rule_outcome": result["rule_outcome"],
        "rule_inputs": {"gates": result["gates"], "unjudged_top10": result["unjudged_top10"]},
        "limitations": [
            "authors wrote questions from gold passages (favours entity/lexical matching)",
            "relevance = gold + blind pooled judgments; unpooled documents count as not relevant",
            "AI annotators and judges, not clinicians",
            "configuration chosen among 16 on W9 tuning (sparse-only) - multiplicity",
            f"{sum(len(v) for v in result['unjudged_top10'].values())} candidate top-10 documents are unjudged and count "
            "as not relevant (biased against the candidate); destination if re-opened: a blind judging round",
            "in-process local mode; absolute served-cluster latency not measured",
        ],
        "residual_destination": "control-plane P2-14 promotion decision (rollback mao-retrieval@1.0.0)"
        if result["decision"] == "PROMOTE_PROPOSED" else "the incumbent sparse parameters stay (mao-retrieval@1.0.0)",
        "run_refs": [run_ref], "selection_rule_declared_at": _declared_at(),
    }
    validate(record)
    _write("experiment.json", record)
    return {"experiment_id": exp_id, "decision": record["decision"], "promotion_proposed": record["promotion_proposed"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("lists", "cost", "score"))
    args = parser.parse_args(argv)
    result = {"lists": lists, "cost": cost, "score": score}[args.step]()
    print(json.dumps({k: v for k, v in result.items() if k in ("decision", "gates", "cost_met", "w9", "w7s1")},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
