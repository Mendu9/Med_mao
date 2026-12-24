"""Isolation for the reproduction tests (P2-G1-L3-4 P-10): the runner's ``lock_down_logging`` reconfigures process
logging (call-path loggers, the root handlers, ``logging.lastResort``); every test here restores it afterwards so no
later test in the session sees a locked-down logging configuration."""
from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    from scripts.w8_repro.envrecord import LOCKED_LOGGERS

    root = logging.getLogger()
    saved_root, saved_last = list(root.handlers), logging.lastResort
    saved = {n: (logging.getLogger(n).propagate, list(logging.getLogger(n).handlers)) for n in LOCKED_LOGGERS}
    try:
        yield
    finally:
        root.handlers[:] = saved_root
        logging.lastResort = saved_last
        for name, (propagate, handlers) in saved.items():
            logging.getLogger(name).propagate = propagate
            logging.getLogger(name).handlers[:] = handlers
