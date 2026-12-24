"""The legacy /eval/* diagnostics are operator-only on the server (owner ruling, 2026-10-29).

`/eval/retrieval` runs the retriever, can regenerate the golden set through a provider and writes its results;
`/eval/dashboard` reads the RAGAS and feedback tables. Neither may run for an anonymous caller, however the
request is shaped: no operator key configured -> 404 for everything; a key configured -> 401 unless the exact key
arrives in the X-MAO-Operator-Key header. In every refused case the handler body must not run.

The app here mounts the real route modules (``ALL_ROUTERS``) without the model warm-up of ``mao.api.main``; the
gate is a dependency of the evaluation router itself, so it holds in any app that includes it, and the last
test pins that ``mao.api.main`` mounts exactly that router.
"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mao.api.operator_access import OPERATOR_API_KEY_ENV, OPERATOR_KEY_HEADER, require_operator_key
from mao.api.routes import ALL_ROUTERS, evaluation

KEY = "op-key-123"
#: every shape a caller might try against the two routes, including the expensive and the malformed ones
CRAFTED = [
    ("GET", "/eval/dashboard", {}),
    ("GET", "/eval/retrieval", {}),
    ("GET", "/eval/retrieval", {"regenerate": "true", "samples": "200"}),
    ("GET", "/eval/retrieval", {"regenerate": "1", "k": "10"}),
    ("GET", "/eval/retrieval", {"k": "not-a-number"}),
    ("GET", "/eval/retrieval/", {"regenerate": "true"}),
    ("HEAD", "/eval/retrieval", {"regenerate": "true"}),
    ("POST", "/eval/retrieval", {"regenerate": "true"}),
    ("GET", "/eval/dashboard", {OPERATOR_KEY_HEADER: KEY}),  # the key as a query parameter is not the key
]


@pytest.fixture
def ran(monkeypatch):
    """Record any handler body that runs; nothing reaches a database, a model or a file."""
    calls: list[str] = []

    def record(name, result):
        def fake(*args, **kwargs):
            calls.append(name)
            return result
        return fake

    monkeypatch.setattr(evaluation, "_query_dashboard", record("dashboard", {"metrics": [], "feedback": {}}))
    monkeypatch.setattr(evaluation, "_run_retrieval_eval", record("retrieval", {"status": "ok"}))
    from mao.eval import retrieval_metrics

    for name in ("generate_golden_dataset", "run_retrieval_eval", "load_golden_dataset"):
        monkeypatch.setattr(retrieval_metrics, name, record(name, []))
    return calls


@pytest.fixture
def client():
    app = FastAPI()
    for router in ALL_ROUTERS:
        app.include_router(router)
    return TestClient(app, raise_server_exceptions=False)


def _send(client, method, path, params, headers=None, cookies=None):
    return client.request(method, path, params=params, headers=headers or {}, cookies=cookies or {},
                          follow_redirects=False)


@pytest.mark.parametrize(("method", "path", "params"), CRAFTED)
@pytest.mark.parametrize("headers", [None, {OPERATOR_KEY_HEADER: KEY}, {OPERATOR_KEY_HEADER: ""}])
def test_with_no_operator_key_configured_nothing_runs(monkeypatch, client, ran, method, path, params, headers):
    monkeypatch.delenv(OPERATOR_API_KEY_ENV, raising=False)
    response = _send(client, method, path, params, headers)
    assert response.status_code in (404, 405, 307), response.status_code
    assert ran == []


@pytest.mark.parametrize(("method", "path", "params"), CRAFTED)
@pytest.mark.parametrize(("headers", "cookies"), [
    (None, None),
    ({OPERATOR_KEY_HEADER: "wrong"}, None),
    ({OPERATOR_KEY_HEADER: KEY + " "}, None),
    ({OPERATOR_KEY_HEADER: KEY[:-1]}, None),
    ({"X-MAO-Operator": KEY}, None),
    ({"Authorization": f"Bearer {KEY}"}, None),
    (None, {OPERATOR_KEY_HEADER: KEY}),
])
def test_with_a_key_configured_an_anonymous_or_wrong_caller_is_refused(monkeypatch, client, ran, method, path,
                                                                      params, headers, cookies):
    monkeypatch.setenv(OPERATOR_API_KEY_ENV, KEY)
    response = _send(client, method, path, params, headers, cookies)
    assert response.status_code in (401, 405, 307), response.status_code
    assert ran == []


def test_a_non_ascii_key_is_refused_without_running_anything(monkeypatch, client, ran):
    monkeypatch.setenv(OPERATOR_API_KEY_ENV, KEY)
    response = client.get("/eval/retrieval", params={"regenerate": "true"},
                          headers={OPERATOR_KEY_HEADER: "op-kéy-123".encode()})
    assert response.status_code == 401 and ran == []


def test_the_operator_key_admits_the_operator(monkeypatch, client, ran):
    monkeypatch.setenv(OPERATOR_API_KEY_ENV, KEY)
    headers = {OPERATOR_KEY_HEADER: KEY}
    assert client.get("/eval/dashboard", headers=headers).status_code == 200
    assert client.get("/eval/retrieval", params={"k": 5}, headers=headers).status_code == 200
    assert ran == ["dashboard", "retrieval"]


def test_the_routes_are_unlisted(monkeypatch, client):
    monkeypatch.setenv(OPERATOR_API_KEY_ENV, KEY)
    assert not [p for p in client.get("/openapi.json").json()["paths"] if p.startswith("/eval")]


def test_the_gate_is_on_the_router_itself_and_main_mounts_that_router():
    assert any(d.dependency is require_operator_key for d in evaluation.router.dependencies)
    assert evaluation.router in ALL_ROUTERS
    source = (__import__("pathlib").Path(evaluation.__file__).parents[1] / "main.py").read_text(encoding="utf-8")
    assert "for _router in ALL_ROUTERS:" in source and "app.include_router(_router)" in source
