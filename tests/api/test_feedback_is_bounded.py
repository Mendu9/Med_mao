"""SR-13: `/feedback` is anonymous, so its input and its rate must be bounded.

It used to accept an unbounded `comment` from anyone who could guess or observe a session id, and
it was outside the rate limiter: an anonymous caller could write rows without limit. The bound is
on the model (so an over-long comment is a 422 before any handler code runs) and on the rate (the
same limiter as the chat routes, counted on the caller's address).

`/export/report/{session_id}` is a capability URL. It is not changed here: the UI never calls it
and the Space publishes only its one front-matter port, never the API's. The last two tests pin
that containment so it cannot drift silently.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mao.api.routes import records

MAX = records.MAX_COMMENT_CHARS
REPO = Path(__file__).resolve().parents[2]


def _front_matter() -> dict[str, str]:
    """The README's HuggingFace front matter: the only thing HF routes."""
    text = (REPO / "README.md").read_text(encoding="utf-8")
    block = text.split("---")[1]
    return {k.strip(): v.strip() for k, _, v in
            (ln.partition(":") for ln in block.splitlines() if ":" in ln)}


def _api_port() -> int:
    """`deploy/huggingface/space_entrypoint.py`'s API_PORT default, read from the source."""
    text = (REPO / "deploy" / "huggingface" / "space_entrypoint.py").read_text(encoding="utf-8")
    match = re.search(r'^API_PORT\s*=\s*int\(os\.getenv\("MAO_API_PORT",\s*"(\d+)"\)\)',
                      text, re.MULTILINE)
    assert match, "space_entrypoint.py must declare API_PORT with a literal default"
    return int(match.group(1))


def _is_the_space_image(dockerfile_text: str) -> bool:
    """True for the Space branch's root Dockerfile: one process, `streamlit run app.py`."""
    return bool(re.search(r'CMD\s*\[\s*(?:"streamlit"|"python"\s*,\s*"-m"\s*,\s*"app\.serve")\s*,\s*"run"\s*,\s*"app\.py"',
                          dockerfile_text))


@pytest.fixture
def client(monkeypatch):
    saved: list[dict] = []
    monkeypatch.setattr(records, "save_feedback",
                        lambda **kw: (saved.append(kw), True)[1])
    monkeypatch.setattr(records, "_feedback_allowed", lambda ip: True)
    app = FastAPI()
    app.include_router(records.router)
    client = TestClient(app)
    client.saved = saved
    return client


def test_a_comment_at_the_bound_is_accepted(client):
    r = client.post("/feedback", json={"session_id": "s1", "thumbs_up": True, "comment": "x" * MAX})
    assert r.status_code == 200
    assert len(client.saved) == 1


def test_an_over_long_comment_is_refused_before_the_handler_runs(client):
    r = client.post("/feedback", json={"session_id": "s1", "thumbs_up": True, "comment": "x" * (MAX + 1)})
    assert r.status_code == 422
    assert client.saved == []


def test_an_over_long_session_id_is_refused(client):
    r = client.post("/feedback", json={"session_id": "s" * 200, "thumbs_up": True})
    assert r.status_code == 422
    assert client.saved == []


def test_the_bound_is_small_enough_to_be_a_bound():
    assert 0 < MAX <= 2000


def test_the_rate_is_bounded_by_the_caller_address(monkeypatch):
    """The anonymous write path is counted, like the chat routes, and refused with 429."""
    refused: list[str | None] = []

    def _allowed(ip):
        refused.append(ip)
        return len(refused) <= 1

    monkeypatch.setattr(records, "save_feedback", lambda **kw: True)
    monkeypatch.setattr(records, "_feedback_allowed", _allowed)
    app = FastAPI()
    app.include_router(records.router)
    client = TestClient(app)
    body = {"session_id": "s1", "thumbs_up": True, "comment": "ok"}
    assert client.post("/feedback", json=body).status_code == 200
    assert client.post("/feedback", json=body).status_code == 429


def test_the_feedback_limit_uses_the_shared_limiter():
    """Not a second mechanism: the same limiter, so the global daily cap also covers this path."""
    import inspect

    source = inspect.getsource(records)
    assert "check_rate_limit" in source
    assert "effective_client_ip" in source


def test_the_export_capability_url_is_not_called_by_the_ui():
    """SR-13 containment, half one: nothing the Space serves ever asks for /export/report."""
    ui = (REPO / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "/export/report" not in ui


def test_the_space_publishes_its_front_matter_port_and_never_the_api_port():
    """SR-13 containment, half two (Tier B review HIGH-4).

    This test used to read the **root** `Dockerfile` as `space_image` and accept any EXPOSE in
    {"8501", "8080"}. On this branch the root Dockerfile is the self-hosted API-only image: it
    EXPOSEs 8080, which is exactly where `/export/report/{id}` is served with no auth and no rate
    limit. So the assertion passed on the one artifact that does **not** contain the capability
    URL, and certified nothing about the Space.

    The Space's containment rests on two facts instead, and both are asserted here:

    * the README front matter is the only thing HuggingFace routes, and it never names the API
      port -- the live Space branch (`publish/medmao-space-evals`) declares `sdk: docker` with
      `app_port: 8501`, and the `sdk: streamlit` lineage gets HF's default UI port;
    * `deploy/huggingface/space_entrypoint.py` binds `API_PORT` on a **thread of the UI's own
      process**, so nothing publishes it and no router can reach it.

    The root Dockerfile is used only to say which of the two things it is, never as evidence.
    """
    front_matter = _front_matter()
    api_port = _api_port()

    # Nothing in the front matter may name the API port, under any key.
    for key, value in front_matter.items():
        assert str(api_port) not in value, (
            f"README front matter {key}: {value!r} publishes the API port {api_port}"
        )

    served = front_matter.get("app_port")
    if served is not None:
        assert served.strip().isdigit(), f"app_port must be a port number, not {served!r}"
        assert int(served) != api_port

    # The API port is bound in-process, by a thread the UI's own entrypoint starts.
    entrypoint = (REPO / "deploy" / "huggingface" / "space_entrypoint.py").read_text(
        encoding="utf-8")
    assert "threading.Thread(target=_serve_api" in entrypoint, (
        "the API must be bound by a thread of the Streamlit process, not published as a service"
    )
    assert "port=API_PORT" in entrypoint

    # And the root Dockerfile may not quietly become a second published surface.
    root = (REPO / "Dockerfile").read_text(encoding="utf-8")
    exposed = {ln.split()[1] for ln in root.splitlines() if ln.startswith("EXPOSE ")}
    if _is_the_space_image(root):
        # The Space branch's root Dockerfile: one process, `streamlit run app.py`.
        assert served is not None, (
            "an sdk: docker Space whose root Dockerfile runs the UI must declare app_port, or "
            "HuggingFace routes nothing and the containment claim has no subject"
        )
        assert exposed == {served}, (
            f"the Space image must EXPOSE only app_port {served}, not {sorted(exposed)}"
        )
    else:
        # This branch's root Dockerfile: the API-only self-hosted image. Its EXPOSE is the API
        # port by design, and says nothing about Space containment -- which is the bug this
        # test replaced.
        assert "gunicorn" in root, "an API-only root Dockerfile must still be the gunicorn image"
        assert exposed == {str(api_port)}
