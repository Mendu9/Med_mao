"""W9 / L9R: rankings of the frozen control and the R_ARMC / R_SUFF inputs, on the W9 set and the W7-S1 set.

``lists``  for every question of ``--set w9|w7s1``: arm A (frozen control, in-process, top 100), the served
           top-5 (``pipeline.retrieve``) with the five sufficiency signals, the question-text linker's seeds
           (graph_w7s1 linker on the QUESTION only - never gold), and arm C = weighted RRF of A with the
           entity expansion over graph_w7s1 for every declared w. Writes
           reports/w9/residuals/lists/<set>.json and one RE-1 run per arm (identifiers only).
           Selection of w happens in scoring, on W9 tuning with gold relevance only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w9_common import (  # noqa: E402
    CONTRACT_REF,
    DEPTH,
    OUT,
    RUNS,
    control_retriever,
    served_retrieve,
    w7s1_set,
    w9_set,
    write_json,
)
from scripts.w9_rules import ARMC_WEIGHTS  # noqa: E402


def run_writer(set_name: str, arm: str, dataset_identity: str, experiment_id: str) -> Any:
    from mao.evallab.runner import git_head
    from mao.evallab.runs import RunWriter, environment, new_run_id

    sha, dirty = git_head()
    run_id = new_run_id()
    return RunWriter(RUNS / f"{set_name}__{arm}__{run_id}.jsonl", kind="evaluation", workflow="w9_residual_lists",
                     git_sha=sha, dirty=dirty, run_id=run_id, identities={"dataset": dataset_identity},
                     environment_block=environment(), contract_ref=CONTRACT_REF, experiment_id=experiment_id)


def dataset_identity(set_name: str, data: dict[str, Any]) -> str:
    from mao.evallab.identity import DatasetIdentity, format_identity

    ds_id = "w9-evalset" if set_name == "w9" else "w7s1-evalset"
    return format_identity(DatasetIdentity(ds_id, "1.0.0", data["evalset_sha256"]))


def lists(set_name: str) -> dict[str, Any]:
    from mao.agents.sufficiency import signals
    from mao.evallab.runs import ranked_results
    from mao.rag.graph_w7s1.expand import expand, rrf_fuse
    from scripts.w7s1_ablation import _graph_index
    from scripts.w7s1_common import QuestionLinker

    data = w9_set() if set_name == "w9" else w7s1_set()
    ident = dataset_identity(set_name, data)
    package, control = control_retriever()
    retrieve = served_retrieve()
    linker = QuestionLinker()
    index, graph_manifest = _graph_index()
    writers = {arm: run_writer(set_name, arm, ident, exp) for arm, exp in
               (("A", "exp:retrieval/w9.control-lists@1"), ("served", "exp:sufficiency/w9.r-suff@1"),
                ("C", "exp:ontology/w9.r-armc@1"))}
    rows: dict[str, Any] = {}
    started = time.perf_counter()
    for q in data["questions"]:
        a_docs, a_scores, _ = control(q["question"])
        ranked = retrieve(q["question"])
        seeds = linker.link(q["question"])
        ex = expand(index, seeds, "entity")
        row: dict[str, Any] = {
            "A": a_docs[:DEPTH], "A_scores": [round(s, 6) for s in a_scores[:DEPTH]],
            "served_docs": [str(r.metadata.get("doc_id")) for r in ranked],
            "served_chunks": [str(r.metadata.get("chunk_id")) for r in ranked],
            "signals": signals(q["question"], [r.score for r in ranked], [r.text for r in ranked]),
            "seeds": seeds, "C_expansion": list(ex.documents),
        }
        for w in ARMC_WEIGHTS:
            row[f"C@{w}"] = rrf_fuse(a_docs[:DEPTH], ex.documents, weight=w)[:DEPTH]
        rows[q["question_id"]] = row
        qid = q["question_id"]
        writers["A"].event("retrieval.completed", {"question_id": qid, "retriever_id": "A", "n_results": len(a_docs),
                                                   "results": ranked_results(a_docs, a_scores)}, stage_id="A")
        writers["served"].event("evidence.selected", {"question_id": qid, "retriever_id": "served",
                                                      "n_results": len(ranked),
                                                      "results": ranked_results(row["served_docs"])}, stage_id="served")
        writers["C"].event("expansion.applied", {"question_id": qid, "n_seeds": len(seeds),
                                                 "n_expanded": len(ex.documents)}, stage_id="C")
    wall = 1000.0 * (time.perf_counter() - started)
    refs = {arm: w.complete("SUCCEEDED", wall) for arm, w in writers.items()}
    payload = {"schema": "mao.w9.residual_lists/1.0.0", "set": set_name, "evalset_sha256": data["evalset_sha256"],
               "dataset": ident, "package": package.label, "package_digest": package.digest,
               "control_backend": "in-process local-mode replica (reports/w9/residuals/control/reproduction.json)",
               "graph_identity": graph_manifest["identity"], "weights": list(ARMC_WEIGHTS), "run_refs": refs,
               "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "<unset>"), "questions": rows}
    write_json(OUT / "lists" / f"{set_name}.json", payload)
    return {"set": set_name, "questions": len(rows), "with_seeds": sum(1 for r in rows.values() if r["seeds"]),
            "run_refs": refs}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("lists",))
    parser.add_argument("--set", choices=("w9", "w7s1"), required=True)
    args = parser.parse_args(argv)
    print(json.dumps(lists(args.set), indent=1, sort_keys=True, default=str)[:4000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
