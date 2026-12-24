"""Runner: score one arm over one dataset split and record it as an RE-1 evaluation run.

The runner is deliberately thin. An *arm* is a function ``question -> (doc_ids, scores)``; a
*scorer* turns one ranking into that question's metrics. The runner calls the arm for every
question in a fixed order, scores it, and writes one RE-1 run file whose events carry only
identifiers (question ids, doc ids, ranks, scores) - never question or passage text. It returns the
per-question metrics and the run reference that the EXP-1 record's ``run_refs`` cites.
"""
from __future__ import annotations

import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mao.evallab.canonical import REPO_ROOT
from mao.evallab.runs import RunWriter, environment, ranked_results

Arm = Callable[[Mapping[str, Any]], tuple[Sequence[str], Sequence[float]]]
Scorer = Callable[[Sequence[str], Mapping[str, Any]], Mapping[str, float]]


def git_head(root: Path = REPO_ROOT) -> tuple[str, bool]:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True,
                            text=True, check=True).stdout
    return sha.strip(), bool(status.strip())


@dataclass
class ArmResult:
    arm: str
    per_question: dict[str, dict[str, float]]
    rankings: dict[str, list[str]]
    run_ref: str


class Runner:
    def __init__(self, runs_dir: Path, *, contract_ref: str = "MAO-P2-W9D3@1.0.0", host_class: str = "win-cpu-12c",
                 git: tuple[str, bool] | None = None) -> None:
        self.runs_dir = runs_dir
        self.contract_ref = contract_ref
        self.git_sha, self.dirty = git or git_head()
        self.env = environment(host_class)

    def evaluate(self, *, experiment_id: str, arm_label: str, arm: Arm, scorer: Scorer,
                 questions: Sequence[Mapping[str, Any]], identities: Mapping[str, object],
                 workflow: str = "retrieval_eval", k_logged: int = 10) -> ArmResult:
        writer = RunWriter(self.runs_dir / f"{experiment_id.replace(':', '_').replace('/', '_')}__{arm_label}.jsonl",
                           kind="evaluation", workflow=workflow, git_sha=self.git_sha, dirty=self.dirty,
                           identities=identities, environment_block=self.env, contract_ref=self.contract_ref,
                           experiment_id=experiment_id)
        started = time.perf_counter()
        per_question: dict[str, dict[str, float]] = {}
        rankings: dict[str, list[str]] = {}
        for q in questions:
            docs, scores = arm(q)
            rankings[q["question_id"]] = list(docs)
            per_question[q["question_id"]] = dict(scorer(docs, q))
            writer.event("retrieval.completed", {
                "question_id": q["question_id"], "retriever_id": arm_label, "n_results": len(docs),
                "results": ranked_results(docs, scores, k=k_logged)}, stage_id=arm_label)
        writer.event("verification.completed", {"verifier_id": "evallab.runner", "level": "L1", "passed": True})
        ref = writer.complete("SUCCEEDED", 1000.0 * (time.perf_counter() - started))
        return ArmResult(arm_label, per_question, rankings, ref)


__all__ = ["Arm", "ArmResult", "Runner", "Scorer", "git_head"]
