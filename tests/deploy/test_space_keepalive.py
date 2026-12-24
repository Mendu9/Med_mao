"""D-03 v1 item 3: the one Qdrant keep-alive is started on the live Space entry path, and it only reads.

Tier 1 of D-03 v1 is the cloud package with a bounded retry AND a keep-alive: the free cluster is
suspended after a period without traffic, and a suspended cluster is the outage the refusal exists
for. The keep-alive already exists (`deploy/huggingface/space_entrypoint.py::_qdrant_keepalive`,
one `get_collections()` every 23 h); nothing pinned that it is actually started on the path the
live Space runs, or that it never writes. This file pins both, and that there is exactly one.

The live path (deploy/README.md, "Which entrypoint is authoritative"): the Space branch's root
Dockerfile runs `streamlit run app.py`; `app.py` calls `space_entrypoint.main()`, which calls
`start_background_services()`, which starts the keep-alive thread.
"""
from __future__ import annotations

import ast
import dataclasses
import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load_entrypoint() -> Any:
    """By path: under pytest the name `deploy` can resolve to this test package, not the repo's."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_space_entrypoint_under_test",
                                                  REPO / "deploy" / "huggingface" / "space_entrypoint.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ep = _load_entrypoint()


class _Stop(Exception):
    """Ends the keep-alive's infinite loop inside a test."""


class _Thread:
    started: list[tuple[Any, str]] = []

    def __init__(self, *, target: Any, daemon: bool, name: str) -> None:
        self.target, self.daemon, self.name = target, daemon, name
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    def start(self) -> None:
        _Thread.started.append((self.target, self.name))


@pytest.fixture()
def threads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, str]]:
    _Thread.started = []
    clock = itertools.count(0, 1000)
    monkeypatch.setattr(ep, "threading", SimpleNamespace(Thread=_Thread))
    monkeypatch.setattr(ep, "time", SimpleNamespace(sleep=lambda seconds: None, monotonic=lambda: next(clock)))
    monkeypatch.setattr(ep, "port_in_use", lambda port: False)
    monkeypatch.setattr(ep, "_api_thread", None)
    monkeypatch.setattr(ep, "_keepalive_started", False)
    monkeypatch.setattr(ep, "_last_start", float("-inf"))
    return _Thread.started


def test_start_background_services_starts_the_keepalive(threads) -> None:
    assert ep.start_background_services() is True
    assert [(t.__name__, name) for t, name in threads] == [("_serve_api", "fastapi"),
                                                          ("_qdrant_keepalive", "qdrant-keepalive")]


def test_a_hot_reload_starts_no_second_keepalive(threads, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ep, "port_in_use", lambda port: True)
    assert ep.start_background_services() is False
    assert threads == []


def test_page_loads_during_warm_up_start_the_services_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every page load before the API binds sees a free port; 11 API threads were measured in one boot."""
    served, kept, begun, release = [], [], threading.Event(), threading.Event()

    def serve() -> None:
        served.append(threading.current_thread().name)
        begun.set()
        release.wait(30)

    monkeypatch.setattr(ep, "_api_thread", None)
    monkeypatch.setattr(ep, "_keepalive_started", False)
    monkeypatch.setattr(ep, "_last_start", float("-inf"))
    monkeypatch.setattr(ep, "port_in_use", lambda port: False)  # never binds: the whole test is warm-up
    monkeypatch.setattr(ep, "_API_BIND_GRACE_SECONDS", 0.05)
    monkeypatch.setattr(ep, "_serve_api", serve)
    monkeypatch.setattr(ep, "_qdrant_keepalive", lambda: kept.append(1))
    barrier = threading.Barrier(12)

    def page_load(_: int) -> bool:
        barrier.wait(timeout=10)
        return ep.start_background_services()

    with ThreadPoolExecutor(12) as pool:
        started = list(pool.map(page_load, range(12)))
    assert begun.wait(5)
    assert sum(started) == 1 and len(served) == 1 and len(kept) == 1
    assert ep.start_background_services() is False and len(served) == 1
    release.set()


def test_a_dead_api_is_started_again_once_and_the_keepalive_is_not(threads) -> None:
    assert ep.start_background_services() is True
    ep._api_thread.alive = False
    assert ep.start_background_services() is True
    assert ep.start_background_services() is False, "the restarted one is alive"
    assert [name for _, name in threads] == ["fastapi", "qdrant-keepalive", "fastapi"]


def test_an_api_that_keeps_dying_is_not_restarted_on_every_page_load(threads, monkeypatch) -> None:
    monkeypatch.setattr(ep, "time", SimpleNamespace(sleep=lambda seconds: None, monotonic=lambda: 100.0))
    assert ep.start_background_services() is True
    ep._api_thread.alive = False
    assert ep.start_background_services() is False


def test_a_dead_api_whose_port_is_still_bound_is_not_started_again(threads, monkeypatch: pytest.MonkeyPatch) -> None:
    assert ep.start_background_services() is True
    ep._api_thread.alive = False
    monkeypatch.setattr(ep, "port_in_use", lambda port: True)
    assert ep.start_background_services() is False
    assert [name for _, name in threads].count("fastapi") == 1


def test_app_py_reruns_share_one_entrypoint_module() -> None:
    """The once-guard is module state, so app.py must import the module, never re-execute it."""
    source = (REPO / "app.py").read_text(encoding="utf-8")
    assert "runpy" not in source and "reload" not in source and "exec(" not in source


def test_main_starts_the_services_before_the_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []
    monkeypatch.setattr(ep, "configure_environment", lambda: order.append("configure"))
    monkeypatch.setattr(ep, "start_background_services", lambda: order.append("services") or True)
    monkeypatch.setattr(ep.runpy, "run_module", lambda *a, **k: order.append("streamlit"))
    ep.main()
    assert order == ["configure", "services", "streamlit"]


def test_the_root_app_py_is_the_entry_that_calls_main() -> None:
    tree = ast.parse((REPO / "app.py").read_text(encoding="utf-8"))
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom)
               and n.module == "deploy.huggingface.space_entrypoint" and any(a.name == "main" for a in n.names)]
    calls = [n for n in tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
             and isinstance(n.value.func, ast.Name) and n.value.func.id == "main"]
    assert imports and calls


class _RecordingQdrant:
    """Records every attribute the keep-alive touches on its client. Only `get_collections` may be."""

    built: list[dict[str, Any]] = []
    touched: list[str] = []
    fail = False

    def __init__(self, **kwargs: Any) -> None:
        _RecordingQdrant.built.append(kwargs)

    def __getattr__(self, name: str) -> Any:
        _RecordingQdrant.touched.append(name)
        if name != "get_collections":
            raise AssertionError(f"the keep-alive touched {name!r}")

        def get_collections() -> Any:
            if _RecordingQdrant.fail:
                raise ConnectionError("suspended")
            return SimpleNamespace(collections=[object(), object()])

        return get_collections


def _run_keepalive(monkeypatch: pytest.MonkeyPatch, pings: int) -> list[float]:
    import qdrant_client

    from mao.core import config

    slept: list[float] = []

    def sleep(seconds: float) -> None:
        if len(slept) == pings:
            raise _Stop
        slept.append(seconds)

    _RecordingQdrant.built, _RecordingQdrant.touched = [], []
    monkeypatch.setattr(ep, "time", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(qdrant_client, "QdrantClient", _RecordingQdrant)
    monkeypatch.setattr(config, "cfg", dataclasses.replace(config.cfg, qdrant_url="https://cluster.invalid",
                                                           qdrant_api_key="not-a-key"))
    with pytest.raises(_Stop):
        ep._qdrant_keepalive()
    return slept


def test_the_keepalive_only_lists_collections(monkeypatch: pytest.MonkeyPatch) -> None:
    _RecordingQdrant.fail = False
    slept = _run_keepalive(monkeypatch, pings=2)
    assert slept == [ep._QDRANT_KEEPALIVE_SECONDS] * 2 == [23 * 3600] * 2
    assert _RecordingQdrant.touched == ["get_collections", "get_collections"]
    assert all(b["url"] == "https://cluster.invalid" for b in _RecordingQdrant.built)


def test_a_failed_ping_is_logged_by_type_only(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    """D-03 HA s.6: a transport exception's message names the cluster."""
    _RecordingQdrant.fail = True
    try:
        with caplog.at_level("WARNING"):
            _run_keepalive(monkeypatch, pings=1)
    finally:
        _RecordingQdrant.fail = False
    lines = [r.getMessage() for r in caplog.records if "keep-alive ping failed" in r.getMessage()]
    assert len(lines) == 1 and lines[0].endswith("Error") and "cluster is suspended" not in lines[0]


def test_a_failed_ping_never_ends_the_keepalive(monkeypatch: pytest.MonkeyPatch) -> None:
    _RecordingQdrant.fail = True
    try:
        slept = _run_keepalive(monkeypatch, pings=3)
    finally:
        _RecordingQdrant.fail = False
    assert len(slept) == 3 and _RecordingQdrant.touched == ["get_collections"] * 3


def test_there_is_exactly_one_keepalive() -> None:
    """Item 3: do not add a second one. Every `get_collections` loop outside `mao/` is this one."""
    defined = []
    for root in ("deploy", "app", "mao"):
        for path in (REPO / root).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            defined += [f"{path.relative_to(REPO).as_posix()}::{n.name}" for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef) and "keepalive" in n.name.replace("_", "").lower()]
    assert defined == ["deploy/huggingface/space_entrypoint.py::_qdrant_keepalive"]
