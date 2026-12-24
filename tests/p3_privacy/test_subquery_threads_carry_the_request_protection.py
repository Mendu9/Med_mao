"""P3-CTX-F1 regression (found by the independent re-gate of 2026-10-28, review item F4-2a; REPAIRED under the owner
directive "Close critical Phase-3 boundaries" s.2): graphrag's parallel sub-query retrieval ran `retrieve` in a bare
ThreadPoolExecutor, which does not copy ContextVars, so the request's `RequestProtection` was not bound in those
threads and every egress sink reached from them skipped the identifier assertion. Tasks now go through
`mao.core.context_pool.submit_in_context`; the wider repair tests are in test_request_context_reaches_every_worker.py.

Asserted at the seam that matters: what `current_protection()` is inside the worker that reaches the sink. Synthetic
data only."""
from __future__ import annotations

from mao.agents import graphrag_agent
from mao.trust.egress.gateway import RequestProtection, current_protection, protected_request


def test_every_parallel_sub_query_retrieval_runs_with_the_request_protection_bound(monkeypatch) -> None:
    seen: list[object] = []

    def recording_retrieve(query, top_k=5, domain=None):  # noqa: ANN001, ANN202
        seen.append(current_protection())
        return []

    monkeypatch.setattr(graphrag_agent, "retrieve", recording_retrieve)
    # hermetic: nothing after retrieval may reach a model or the web (the offline guard enforces it)
    monkeypatch.setattr(graphrag_agent, "_call_llm_from_messages", lambda *a, **k: "")
    monkeypatch.setattr(graphrag_agent, "_web_search", lambda *a, **k: "")
    protection = RequestProtection(trace_id="ctx-probe")
    state = {"user_query": "donepezil and bradycardia", "sub_queries": ["donepezil bradycardia", "donepezil dose"],
             "domain": "", "memory_context": ""}
    with protected_request(protection):
        try:
            graphrag_agent.graphrag_node(state)
        except Exception:  # noqa: BLE001 - only the retrieval seam is under test
            pass
    assert len(seen) == 2
    assert all(p is protection for p in seen), [type(p).__name__ for p in seen]
