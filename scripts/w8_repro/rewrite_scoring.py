"""REWRITE scoring for the hosted REWRITE cells (protocol 1.2.8: REWRITE metric, package guard, scoring-path
comparability preflight, fresh namespace).

Query construction is that of ``scripts/w8_downstream.py score`` at 92ee54d for a model arm: the strictly parsed
rewrite when the recorded item is valid and its call succeeded and ``parse_rewrite`` is ok, otherwise the question;
no extra terms. Rankings come from the pinned ``scripts.w7s1_common.control_retriever`` and are scored by its
``metrics`` with the frozen judgments. ``w8_downstream.score`` and ``_Retriever`` (which append to the historical
ranking cache and rewrite ``reports/w8/downstream``) are never called; the historical cache is read only as
comparison data. Fresh rankings are appended only to the reproduction namespace.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.w8_repro.retrieval_obs import Observer, QueryObservation, observed_query

TOP_K = 10
PRIMARY = "hop_recall_at_10"


def query_for(record: Mapping[str, Any], raw_text: str, question: str) -> str:
    """One question's query, exactly as ``w8_downstream.score`` builds it for a model arm."""
    from mao.benchmarks.static_router.parsing import parse_rewrite

    ok = bool(record.get("valid", True)) and bool(record.get("provider_ok", True))
    if not ok:
        return question
    parsed = parse_rewrite(raw_text)
    return parsed.value if parsed.ok else question


def ranking_key(package_digest: str, query: str, extra: str = "") -> str:
    return hashlib.sha256(f"{package_digest}|{query}|{extra}".encode()).hexdigest()


def read_cache(path: Path) -> dict[str, list[str]]:
    """The historical ranking cache, read only."""
    out: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["key"]] = row["docs"]
    return out


@dataclass
class QuestionResult:
    qid: str
    key: str
    top10: list[str]
    ranking50: list[str]
    metrics: dict[str, float]
    observation: QueryObservation

    def to_json(self) -> dict[str, Any]:
        return {"qid": self.qid, "key": self.key, "top10": self.top10, "ranking50": self.ranking50,
                "metrics": self.metrics, "integrity": self.observation.to_json()}

    @staticmethod
    def from_checkpoint(entry: Mapping[str, Any]) -> QuestionResult:
        """A verified per-question result recorded in a CHECKPOINT (reused by a bounded resumption)."""
        return QuestionResult(entry["qid"], entry["key"], list(entry["top10"]), list(entry["ranking50"]),
                              dict(entry["metrics"]), QueryObservation(entry["qid"]))


@dataclass
class PassResult:
    """One preflight or scoring pass of an arm; failed questions are listed for a bounded resumption."""

    results: dict[str, QuestionResult] = field(default_factory=dict)
    failed: dict[str, list[str]] = field(default_factory=dict)
    raised: dict[str, str] = field(default_factory=dict)


def run_pass(qids: Sequence[str], queries: Mapping[str, str], *, package_digest: str,
             retrieve: Callable[[str], Sequence[str]], score: Callable[[Sequence[str], str], dict[str, float]],
             observer: Observer, append_ranking: Callable[[str, list[str]], None],
             checkpoint: Callable[[str, dict[str, Any]], None]) -> PassResult:
    """Retrieve and score each question once under observation; never reads a cached ranking."""
    out = PassResult()
    for qid in qids:
        query = queries[qid]
        try:
            def fetch(q: str = query) -> Sequence[str]:
                return retrieve(q)

            ranking, obs = observed_query(observer, qid, fetch)
        except Exception as exc:  # observed and classified by the wrappers; the pass is not scored
            out.raised[qid] = type(exc).__name__
            out.failed[qid] = ["retrieval raised"]
            checkpoint(qid, {"qid": qid, "failed": True})
            continue
        problems = obs.problems()
        key = ranking_key(package_digest, query)
        append_ranking(key, ranking[:50])
        if problems:
            out.failed[qid] = problems
            checkpoint(qid, {"qid": qid, "failed": True, "integrity": obs.to_json()})
            continue
        metrics = score(ranking, qid)
        out.results[qid] = QuestionResult(qid, key, ranking[:TOP_K], ranking[:50], metrics, obs)
        checkpoint(qid, out.results[qid].to_json())
    return out


@dataclass
class Preflight:
    comparable: bool
    mismatched_top10: list[str]
    mismatched_primary: list[str]
    divergences_beyond_top10: list[str]
    divergences_other_metrics: list[str]


def compare_preflight(results: Mapping[str, QuestionResult], historical_cache: Mapping[str, list[str]],
                      recorded_per_question: Mapping[str, Mapping[str, float]]) -> Preflight:
    """Exact ordered top-10 and exact per-question hop_recall_at_10 for every historical question; differences
    beyond rank 10 and in the other metrics are recorded, never a failure of this precondition."""
    top10, primary, beyond, other = [], [], [], []
    for qid, res in sorted(results.items()):
        hist = historical_cache.get(res.key)
        if hist is None or hist[:TOP_K] != res.top10:
            top10.append(qid)
        elif hist[:50] != res.ranking50:
            beyond.append(qid)
        if res.metrics.get(PRIMARY) != recorded_per_question[qid][PRIMARY]:
            primary.append(qid)
        if any(res.metrics.get(m) != v for m, v in recorded_per_question[qid].items() if m != PRIMARY):
            other.append(qid)
    for qid in sorted(set(recorded_per_question) - set(results)):
        top10.append(qid)
        primary.append(qid)
    return Preflight(not top10 and not primary and len(results) == len(recorded_per_question), top10, primary,
                     beyond, other)


def guarded_package_state(observer: Observer) -> tuple[dict[str, Any] | None, str | None]:
    """``w8_downstream.package_state`` + ``_assert_unchanged`` under observation. Returns (state, problem):
    problem is None (verified), ``"mismatch"`` (fail closed) or ``"unreadable:<kind>"`` (observed cause)."""
    from scripts.w8_downstream import _assert_unchanged, package_state

    start = len(observer.guard_calls)
    state = package_state()
    calls = observer.guard_calls[start:]
    if str(state.get("alias_target", "")).startswith("unreadable:"):
        kinds = [c.get("kind") for c in calls if not c.get("ok")]
        return state, f"unreadable:{kinds[0] if kinds else 'unclassifiable'}"
    try:
        _assert_unchanged(state)
    except SystemExit:
        return state, "mismatch"
    return state, None


__all__ = ["PRIMARY", "TOP_K", "PassResult", "Preflight", "QuestionResult", "compare_preflight",
           "guarded_package_state", "query_for", "ranking_key", "read_cache", "run_pass"]
