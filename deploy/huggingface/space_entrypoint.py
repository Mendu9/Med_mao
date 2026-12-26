"""HuggingFace Spaces entrypoint — deployment glue only.

This is the target-specific half of what used to live in the root ``app.py``:
free-tier feature toggles, cache locations, the in-process FastAPI thread and
the Qdrant keep-alive. It contains no application logic; everything it starts
comes from ``mao.*`` and ``app.streamlit_app`` unchanged, so no core behaviour
can diverge per deployment target (P1-16).

The root ``app.py`` is a shim that calls :func:`main` — HF Spaces reads
``app_file: app.py`` from the README front-matter and that must keep resolving.
"""
from __future__ import annotations

import logging
import os
import runpy
import socket
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]

API_PORT = int(os.getenv("MAO_API_PORT", "8080"))
_API_BIND_GRACE_SECONDS = 5
_QDRANT_KEEPALIVE_SECONDS = 23 * 3600

# Streamlit re-runs app.py for every page load, on its own thread, but this module is imported
# once per process: the port check alone lets every run before the API binds start another API.
_start_lock = threading.Lock()
_api_thread: threading.Thread | None = None
_keepalive_started = False
_last_start = float("-inf")
_RESTART_COOLDOWN_SECONDS = 30  # an API that dies at boot must not cost every page load the bind grace


def configure_environment() -> None:
    """Apply HF free-tier defaults. Every one is overridable via Space secrets."""
    # Heavy components that are unavailable or unaffordable on the free tier.
    os.environ.setdefault("MAO_DISABLE_MEM0", "1")      # Mem0 needs a local ChromaDB service
    os.environ.setdefault("MAO_DISABLE_GRAPH", "0")     # graph traversal enabled
    os.environ.setdefault("MAO_DISABLE_BM25", "1")      # 154K-doc scoring is 4+ min/query on free CPU
    os.environ.setdefault("MAO_DISABLE_RERANKER", "0")  # reranker enabled

    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_TORCH", "1")

    # SR-02 / D-04. This function is what creates the loopback hop: the FastAPI thread below
    # binds API_PORT inside this container, where only the README front matter's served port is
    # published (app_port 8501 on publish/medmao-space-evals), so its one reachable caller is the
    # Streamlit half of this same process, over loopback - and that is what forwards the
    # browser-facing X-Forwarded-For chain, unchanged, in X-MAO-Forwarded-For (the API alone
    # applies MAO_TRUSTED_PROXY_HOPS to it). The bind is 127.0.0.1, so that nothing outside the
    # container reaches it even on a network where its ports are not filtered. Without this setting the API keeps the
    # peer address, every caller on the Space shares the one `ip:127.0.0.1` bucket, and
    # MAX_PER_IP becomes a 60/min throttle on the whole Space.
    #
    # Who else may vouch for the hop: only an image that creates it, i.e. one whose CMD is the
    # single-process `streamlit run app.py`. The Space branch's root Dockerfile is such an image
    # and sets MAO_TRUST_LOOPBACK_CLIENT_IP=1 itself; this branch's root Dockerfile is the
    # API-only gunicorn image and must not. `test_only_an_image_that_creates_the_loopback_hop_
    # may_trust_it` in tests/deploy/test_deployment_manifests.py is that rule.
    os.environ.setdefault("MAO_TRUST_LOOPBACK_CLIENT_IP", "1")

    # The public demo's review models (P04E owner exception). Read by `mao.providers.registry`, which refuses
    # it off a Space, so it is set only on one. A Space secret MAO_REVIEW_MODELS=safeguard switches back.
    if any(marker in os.environ for marker in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE")):
        os.environ.setdefault("MAO_REVIEW_MODELS", "public-demo")

    # /tmp is the only reliably writable path on a Space.
    os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/tmp/hf_cache")
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", "/tmp/hf_cache/sentence_transformers")
    os.environ.setdefault("TORCH_HOME", "/tmp/hf_cache/torch")


def port_in_use(port: int) -> bool:
    """Return True if something is already listening on the given TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


#: How long a start may take and still be called starting: about three minutes in the image, with ample margin. Past
#: it a refused connection is the service error again, so a start wedged while loading is not hidden (review MEDIUM-1).
STARTING_SECONDS = 600


def api_starting() -> bool:
    """Whether the in-process API has been started and is still loading: its thread runs, its port is not open and it
    started less than `STARTING_SECONDS` ago. The page then says the demo is starting, not that something went wrong
    (in-image test ruling, 2026-12-19)."""
    thread = _api_thread
    return (thread is not None and thread.is_alive() and time.monotonic() - _last_start < STARTING_SECONDS
            and not port_in_use(API_PORT))


def _serve_api() -> None:
    import uvicorn

    from mao.api.main import app as fastapi_app

    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=API_PORT,
        log_level="warning",
        loop="asyncio",  # explicit loop — avoids uvloop import issues on HF
    )
    try:
        uvicorn.Server(config).run()
    finally:
        # uvicorn leaves by SystemExit, which a thread swallows: without this line a dead API would
        # be silent. The next page load starts it again.
        logger.critical("The in-process API has stopped; the next page load will start it again.")


def _qdrant_keepalive() -> None:
    """Ping Qdrant every 23 hours so the free cluster never goes idle."""
    while True:
        time.sleep(_QDRANT_KEEPALIVE_SECONDS)
        try:
            from qdrant_client import QdrantClient

            from mao.core.config import cfg

            if cfg.qdrant_url and cfg.qdrant_api_key:
                client = QdrantClient(
                    url=cfg.qdrant_url,
                    api_key=cfg.qdrant_api_key,
                    prefer_grpc=False,
                    timeout=10,
                )
                info = client.get_collections()
                logger.info("Qdrant keep-alive ping OK (%d collections)", len(info.collections))
        except Exception as exc:  # noqa: BLE001 - a keep-alive must never kill the Space
            logger.warning("Qdrant keep-alive ping failed (cluster may be suspended): %s", type(exc).__name__)


def start_background_services() -> bool:
    """Start the in-process FastAPI thread if none is alive, and the Qdrant keep-alive once per process.

    Returns True for a call that started the API: the first, and the first after the API has died.
    Never two at once: a live thread, or anything already listening on the port, means no start. A
    page load that arrives while another call is inside the bind grace waits for it, so every first
    page gets the same grace.
    """
    global _api_thread, _keepalive_started, _last_start
    with _start_lock:
        if _api_thread is not None and _api_thread.is_alive():
            return False
        if port_in_use(API_PORT):
            logger.info("FastAPI already running on port %d — skipping thread start.", API_PORT)
            return False
        if time.monotonic() - _last_start < _RESTART_COOLDOWN_SECONDS:
            return False
        if _api_thread is not None:
            logger.warning("The in-process API had stopped; starting it again.")
        _api_thread = threading.Thread(target=_serve_api, daemon=True, name="fastapi")
        _api_thread.start()
        _last_start = time.monotonic()
        if not _keepalive_started:
            _keepalive_started = True
            threading.Thread(target=_qdrant_keepalive, daemon=True, name="qdrant-keepalive").start()
        # Give the API a moment to bind before Streamlit starts making requests.
        time.sleep(_API_BIND_GRACE_SECONDS)
    return True


#: Imported whole on the page thread before the API thread starts (A33, must-fix 15). plotly reads pandas and numpy
#: from sys.modules without the import lock (_plotly_utils get_module(..., should_load=False)), so while the API
#: thread was importing pandas the first page after a restart got a half-loaded module and showed
#: "partially initialized module 'pandas' has no attribute 'Series'". Streamlit's tables use pyarrow.
PAGE_MODULES = ("numpy", "pandas", "pyarrow")


def import_page_modules() -> None:
    import importlib

    for name in PAGE_MODULES:
        importlib.import_module(name)


def main() -> None:
    """Boot the Space: FastAPI in a background thread, then Streamlit in-process."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from streamlit import runtime

    from app import serve

    if runtime.exists() and not serve.installed():
        runtime.get_instance().stop()  # not only the page: the server itself
        raise RuntimeError("Start this page with: python -m app.serve run app.py (see app/serve.py)")
    configure_environment()
    import_page_modules()  # before the API thread exists, so no page can see one half-imported
    start_background_services()
    runpy.run_module("app.streamlit_app", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
