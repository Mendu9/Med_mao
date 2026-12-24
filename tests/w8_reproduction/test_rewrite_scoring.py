"""REWRITE scoring (protocol 1.2.8: REWRITE metric, preflight, fresh namespace)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.w8_repro.retrieval_obs import Observer, QueryObservation, observe
from scripts.w8_repro.rewrite_scoring import (
    PassResult,
    QuestionResult,
    compare_preflight,
    query_for,
    ranking_key,
    read_cache,
    run_pass,
)

REPO = Path(__file__).resolve().parents[2]
PACKAGE_DIGEST = "b00a8ef71ab0de664b2aab0c49f6d9e6d0ee3e8fdb7986207d55429f62f5af25"


def test_query_construction_follows_w8_downstream() -> None:
    raw_ok = '{"query": "asthma inhaled corticosteroids"}'
    from mao.benchmarks.static_router.parsing import parse_rewrite

    parsed = parse_rewrite(raw_ok)
    expected = parsed.value if parsed.ok else "Q?"
    assert query_for({"valid": True, "provider_ok": True}, raw_ok, "Q?") == expected
    assert query_for({"valid": False, "provider_ok": True}, raw_ok, "Q?") == "Q?"
    assert query_for({"valid": True, "provider_ok": False}, raw_ok, "Q?") == "Q?"
    assert query_for({"valid": True, "provider_ok": True}, "not parseable", "Q?") == "Q?"


def _cache_root() -> Path | None:
    try:
        from mao.artifacts.resolve import artifact_cache_root

        root = artifact_cache_root()
    except Exception:  # noqa: BLE001
        return None
    return root if (root / "w8" / "downstream_rankings.jsonl").is_file() else None


@pytest.mark.parametrize("arm", ["SLM_HOSTED_QWEN", "SLM_HOSTED_OSS20B", "LLM"])
def test_historical_queries_reproduce_the_historical_cache_keys(arm: str) -> None:
    """Fidelity of the replicated query construction: every historical question's key is in the cache (read only)."""
    root = _cache_root()
    if root is None:
        pytest.skip("artifact cache not available on this host")
    from mao.benchmarks.static_router import gold as G

    from scripts.w8_repro.compare import canonical_record

    items, _ = G.load("REWRITE")
    question = {i["item_id"]: i["question"] for i in items}
    raw: dict[str, dict] = {}
    for line in (root / "w8" / "raw" / "rewrite" / arm.lower() / "held_out.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            raw[row["item_id"]] = row
    cache = read_cache(root / "w8" / "downstream_rankings.jsonl")
    records = canonical_record("REWRITE", arm, "held_out")
    keys = [ranking_key(PACKAGE_DIGEST, query_for(r, raw.get(r["item_id"], {}).get("raw", ""),
                                                  question[r["item_id"]])) for r in records]
    assert len(keys) == 26 and all(k in cache for k in keys)


def _result(qid: str, top: list[str], hop: float) -> QuestionResult:
    return QuestionResult(qid, f"k-{qid}", top[:10], top[:50], {"hop_recall_at_10": hop, "ndcg_at_10": 0.5},
                          QueryObservation(qid))


def test_preflight_requires_exact_top10_and_exact_primary_and_reports_other_divergences() -> None:
    top = [f"D{i}" for i in range(50)]
    cache = {"k-a": top, "k-b": top[:10] + list(reversed(top[10:]))}
    recorded = {"a": {"hop_recall_at_10": 1.0, "ndcg_at_10": 0.5}, "b": {"hop_recall_at_10": 0.5, "ndcg_at_10": 0.9}}
    ok = compare_preflight({"a": _result("a", top, 1.0), "b": _result("b", top, 0.5)}, cache, recorded)
    assert ok.comparable
    assert ok.divergences_beyond_top10 == ["b"] and ok.divergences_other_metrics == ["b"]  # recorded, not failing
    bad = compare_preflight({"a": _result("a", top, 1.0), "b": _result("b", list(reversed(top)), 0.5)}, cache,
                            recorded)
    assert not bad.comparable and bad.mismatched_top10 == ["b"]
    missing = compare_preflight({"a": _result("a", top, 1.0)}, cache, recorded)
    assert not missing.comparable


def test_a_pass_scores_each_question_once_and_never_scores_a_failed_retrieval(tmp_path: Path, monkeypatch) -> None:
    from scripts.w8_repro import rewrite_scoring as R

    calls: list[str] = []
    appended: list[str] = []
    checkpoints: list[dict] = []

    def fake_observed(observer: Observer, qid: str, run):  # integrity decided by the fake per question
        ranking = list(run())
        obs = QueryObservation(qid, load_graph_calls=[3], synonym_map_sizes=[0],
                               query_points=[{"ok": qid != "bad", "points": len(ranking), "kind": "transport"}],
                               ranking_len=len(ranking))
        observer.queries.append(obs)
        return ranking, obs

    monkeypatch.setattr(R, "observed_query", fake_observed)

    def retrieve(q: str) -> list[str]:
        calls.append(q)
        return [] if q == "Q-bad" else ["D1", "D2"]

    observer = Observer()
    result: PassResult = run_pass(["good", "bad"], {"good": "Q-good", "bad": "Q-bad"}, package_digest="p",
                                  retrieve=retrieve, score=lambda ranking, qid: {"hop_recall_at_10": 1.0},
                                  observer=observer, append_ranking=lambda key, docs: appended.append(key),
                                  checkpoint=lambda qid, payload: checkpoints.append(payload))
    assert calls == ["Q-good", "Q-bad"]
    assert set(result.results) == {"good"} and set(result.failed) == {"bad"}
    assert len(appended) == 2 and len(checkpoints) == 2
    assert observer.queries[-1].failure_cause().value == "transport"


def test_observe_is_used_with_a_real_scope() -> None:
    observer = Observer()
    with observe(observer):
        pass
    assert observer.queries == []
