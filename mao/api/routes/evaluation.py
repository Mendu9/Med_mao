"""Evaluation read-outs: RAGAS/feedback dashboard and retrieval metrics.

Evaluation is not a serving concern and does not belong under `api/` long term;
it lives here as its own module so the boundary is at least visible.

Every SQL statement is a static literal with no user-influenced input — the
query parameters select and regenerate, they never reach a query string.

Operator-only (owner ruling, 2026-10-29). These are legacy, unvalidated
diagnostics, and `/eval/retrieval` runs the retriever, can regenerate the golden
set through a provider, and writes its results. The gate is on the router itself,
so every app that mounts it inherits it: 404 while no operator key is configured,
401 on a missing or wrong `X-MAO-Operator-Key`, and nothing runs before the key
check. Unlisted, like the Run Explorer API.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from mao.agents.evidence_refusal import EVIDENCE_REFUSAL
from mao.api.executor import get_executor
from mao.api.operator_access import require_operator_key
from mao.db import get_db_session
from mao.eval.benchmark_contract import MissingGroundTruthError
from mao.rag.retrieval.hybrid import PackageUnavailable

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/eval", tags=["evaluation"], dependencies=[Depends(require_operator_key)],
                   include_in_schema=False)

#: The machine-readable discriminator a client matches on. A string constant
#: rather than a literal at the raise site, so the route test and the route
#: cannot drift apart into agreeing only about the prose.
MISSING_GROUND_TRUTH = "missing_ground_truth"

_METRICS_SQL = (
    "SELECT faithfulness, answer_relevancy, context_precision, context_recall,"
    " latency_ms, agent_used, created_at"
    " FROM response_metrics ORDER BY created_at DESC LIMIT 100"
)

# rating: 1 = helpful, -1 = not helpful
_FEEDBACK_SQL = "SELECT rating, COUNT(*) AS cnt FROM response_feedback GROUP BY rating"

_HISTORY_SQL = (
    "SELECT k, n_samples, mrr, mean_precision_at_k, mean_recall_at_k,"
    " mean_f1_at_k, created_at"
    " FROM retrieval_eval_results ORDER BY created_at DESC LIMIT 20"
)


@router.get("/dashboard")
async def eval_dashboard() -> dict[str, Any]:
    """RAGAS metrics and feedback summary, over the shared session factory."""
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(get_executor(), _query_dashboard)
    except Exception as exc:  # noqa: BLE001
        logger.error("Dashboard query failed: %s", exc)
        raise HTTPException(
            status_code=500, detail=f"Dashboard unavailable: {exc}"
        ) from exc


def _query_dashboard() -> dict[str, Any]:
    from sqlalchemy import text

    with get_db_session() as db:
        metrics_rows = db.execute(text(_METRICS_SQL)).fetchall()
        feedback_rows = db.execute(text(_FEEDBACK_SQL)).fetchall()

    metrics = [
        {
            "faithfulness": r.faithfulness,
            "answer_relevancy": r.answer_relevancy,
            "context_precision": r.context_precision,
            "context_recall": r.context_recall,
            "latency_ms": r.latency_ms,
            "agent_used": r.agent_used,
        }
        for r in metrics_rows
    ]
    # Mapped to True/False keys so the Streamlit tab can display 👍/👎.
    feedback = {
        ("True" if r.rating == 1 else "False"): int(r.cnt) for r in feedback_rows
    }
    return {"metrics": metrics, "feedback": feedback}


@router.get("/retrieval")
async def eval_retrieval(
    k: int = 5, regenerate: bool = False, samples: int = 50
) -> dict[str, Any]:
    """Retrieval evaluation metrics (MRR, P@K, R@K, F1@K).

    k          — Top-K cutoff
    regenerate — regenerate the golden dataset first
    samples    — golden sample count (only used when regenerate=true)

    W3.3/B3: the metric now RAISES when a query has no relevance judgments
    instead of scoring it zero, and this route is where that surfaces. A dataset
    with no ground truth is a **422 with a named error**, not a 500 with a stack
    trace and not a page of zeros: the request was well formed, the server
    understood it, and it cannot be answered because the ground truth the answer
    would be measured against does not exist.
    """
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            get_executor(), lambda: _run_retrieval_eval(k, regenerate, samples)
        )
    except MissingGroundTruthError as exc:
        logger.warning("Retrieval eval has no ground truth to measure against: %s", exc)
        raise HTTPException(
            status_code=422,
            detail={
                "error": MISSING_GROUND_TRUTH,
                "message": str(exc),
                "remedy": (
                    "Regenerate the golden dataset with ?regenerate=true, or evaluate "
                    "the graded C5 benchmark (mao/data/benchmark_v1.json), which "
                    "cannot hold an unjudged query."
                ),
            },
        ) from exc
    except PackageUnavailable as exc:
        # D-03 HA: an outage is not a score. The class only: the cause can carry the cluster's URL.
        logger.error("Retrieval eval refused: evidence package unavailable (%s)", exc.classification)
        raise HTTPException(status_code=503, detail={"error": EVIDENCE_REFUSAL}) from None
    except Exception as exc:  # noqa: BLE001
        logger.error("Retrieval eval failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _run_retrieval_eval(k: int, regenerate: bool, samples: int) -> dict[str, Any]:
    from mao.eval.retrieval_metrics import (
        generate_golden_dataset,
        load_golden_dataset,
        run_retrieval_eval,
    )

    if regenerate:
        generate_golden_dataset(n_samples=samples)

    dataset = load_golden_dataset()
    if not dataset:
        return {
            "status": "no_golden_dataset",
            "message": (
                "No golden dataset found. Call with ?regenerate=true&samples=50 "
                "to generate one (~2 min, costs ~50 provider calls)."
            ),
            "current": None,
            "history": [],
        }

    current = run_retrieval_eval(k=k)
    return {
        "status": "ok",
        "golden_dataset_size": len(dataset),
        "current": {kk: vv for kk, vv in current.items() if kk != "details"},
        "details": current.get("details", [])[:20],
        "history": _eval_history(),
    }


def _eval_history() -> list[dict[str, Any]]:
    """Past eval runs. A missing table degrades to an empty list, not a 500."""
    try:
        from sqlalchemy import text

        with get_db_session() as db:
            rows = db.execute(text(_HISTORY_SQL)).fetchall()
        return [
            {
                "k": r.k,
                "n_samples": r.n_samples,
                "mrr": r.mrr,
                "mean_precision_at_k": r.mean_precision_at_k,
                "mean_recall_at_k": r.mean_recall_at_k,
                "mean_f1_at_k": r.mean_f1_at_k,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load retrieval eval history: %s", exc)
        return []
