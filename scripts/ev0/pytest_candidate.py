"""pytest plugin: run a suite with an EV-0 candidate applied (``-p scripts.ev0.pytest_candidate``, env EV0_CANDIDATE).

Used only for the EV-0 floor "0 leak regressions on phase1-privacy-corpus@1.0.0": the protected corpus files are
executed unchanged against the candidate boundary. Applied at configure time, before test modules import the
boundary's functions by name.
"""
from __future__ import annotations

import os

_ctx = None


def pytest_configure(config):  # noqa: ANN001, ANN201
    global _ctx
    system = os.environ.get("EV0_CANDIDATE", "baseline")
    from scripts.ev0.systems import applied

    _ctx = applied(system)
    _ctx.__enter__()


def pytest_unconfigure(config):  # noqa: ANN001, ANN201
    if _ctx is not None:
        _ctx.__exit__(None, None, None)
