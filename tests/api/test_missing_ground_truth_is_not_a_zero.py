"""B3 at the transport: `GET /eval/retrieval` with no ground truth.

`compute_retrieval_metrics` now raises instead of returning 0.0 for every
metric, and `run_retrieval_eval` refuses a dataset with unjudged entries. That
change has a blast radius: `mao/api/routes/evaluation.py` exposes the runner
over HTTP, and before this task the route's only handler was a bare
`except Exception -> 500`. So the correct behaviour — "stop reporting zeros as a
result" — would have reached the caller as an opaque 500 with a stack trace in
the detail string, which is a second failure standing in for the first.

`00_RULES.md`: *"Unit tests are necessary but cannot substitute for route
tests."* The unit-level raise is pinned in `tests/eval/test_retrieval_metrics.py`;
this file pins what a caller actually receives.

What the route must do:

* **422, not 500.** The request was well formed and the server understood it. It
  cannot be answered because the ground truth the answer would be measured
  against does not exist. That is unprocessable content, not a server fault.
* **A named error a client can match on**, not prose it would have to grep.
* **No page of zeros**, which is the whole point of B3.
* **A genuine server fault must still be a 500**, or the new clause would have
  turned every eval failure into a polite 422.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mao.api.routes.evaluation import MISSING_GROUND_TRUTH
from mao.eval.benchmark_contract import MissingGroundTruthError

ROUTE = "/eval/retrieval"


@pytest.fixture
def client(monkeypatch):
    """An operator client: /eval/* is operator-only (tests/api/test_eval_routes_are_operator_only.py)."""
    from mao.api.main import app
    from mao.api.operator_access import OPERATOR_API_KEY_ENV, OPERATOR_KEY_HEADER

    monkeypatch.setenv(OPERATOR_API_KEY_ENV, "op-key")
    with TestClient(app, raise_server_exceptions=False, headers={OPERATOR_KEY_HEADER: "op-key"}) as test_client:
        yield test_client


@pytest.fixture
def unjudged(monkeypatch):
    """A golden dataset that exists but carries no judgments — the legacy shape
    audit §3.10 marks RETIRE, and the exact condition B3 names."""
    from mao.eval import retrieval_metrics

    monkeypatch.setattr(
        retrieval_metrics,
        "load_golden_dataset",
        lambda: [{"question": "what is the treatment", "relevant_chunk_ids": []}],
    )


class TestTheRouteSaysThereIsNoGroundTruth:
    def test_it_answers_422_not_500(self, client, unjudged) -> None:
        response = client.get(ROUTE, params={"k": 5})
        assert response.status_code == 422, response.text

    def test_the_body_carries_a_matchable_error_code(self, client, unjudged) -> None:
        detail = client.get(ROUTE, params={"k": 5}).json()["detail"]
        assert detail["error"] == MISSING_GROUND_TRUTH

    def test_the_body_says_what_to_do_about_it(self, client, unjudged) -> None:
        detail = client.get(ROUTE, params={"k": 5}).json()["detail"]
        assert "regenerate" in detail["remedy"].lower()
        assert "benchmark" in detail["remedy"].lower()

    def test_no_metric_numbers_are_reported(self, client, unjudged) -> None:
        """The failure mode in one assertion: the caller must not receive a
        scored-looking payload of zeros."""
        body = client.get(ROUTE, params={"k": 5}).json()
        assert "current" not in body
        assert "mrr" not in response_text(body)

    def test_the_caller_is_not_shown_a_traceback(self, client, unjudged) -> None:
        text = client.get(ROUTE, params={"k": 5}).text
        assert "Traceback" not in text
        assert "File \"" not in text


class TestTheRouteStillDistinguishesARealFailure:
    def test_an_ordinary_eval_failure_is_still_a_500(self, client, monkeypatch) -> None:
        """If this ever went 422 too, the new clause would have swallowed every
        eval fault into a polite "no ground truth"."""
        from mao.api.routes import evaluation

        def _broken(*args, **kwargs):
            raise RuntimeError("the index is on fire")

        monkeypatch.setattr(evaluation, "_run_retrieval_eval", _broken)
        response = client.get(ROUTE, params={"k": 5})
        assert response.status_code == 500

    def test_an_absent_dataset_is_still_the_documented_200(self, client, monkeypatch) -> None:
        """"There is no dataset" already had an answer and keeps it. Only
        "there is a dataset and it has no judgments" is new."""
        from mao.eval import retrieval_metrics

        monkeypatch.setattr(retrieval_metrics, "load_golden_dataset", list)
        body = client.get(ROUTE, params={"k": 5}).json()
        assert body["status"] == "no_golden_dataset"


class TestTheRouteHandlesTheErrorItsOwnModuleRaises:
    def test_the_handler_names_the_contract_exception(self) -> None:
        """Guards against the clause being re-pointed at a local exception that
        the runner no longer raises — which would restore the 500 silently."""
        import inspect

        from mao.api.routes import evaluation

        source = inspect.getsource(evaluation.eval_retrieval)
        assert MissingGroundTruthError.__name__ in source
        assert "422" in source


def response_text(body: object) -> str:
    import json

    return json.dumps(body)
