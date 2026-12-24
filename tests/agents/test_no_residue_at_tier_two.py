"""D-03 HA rule (d), T-42: the cloud fails and the replica serves: the report IS read, and nothing unresolved leaves.

The non-vacuity control is the carried line: it must be found at the provider by the same search.
"""
from __future__ import annotations

import logging

import pytest

from tests.agents.ha_residue import CARRIED, _find_everywhere, body, leaks, sinks
from tests.api.ha_app import ROUTES, ha_app


@pytest.mark.parametrize("route", ROUTES)
def test_the_extraction_runs_and_nothing_leaks(route: str, tmp_path, caplog, monkeypatch) -> None:
    runs = tmp_path / "runs"
    monkeypatch.setenv("MAO_RUN_DIR", str(runs))
    caplog.set_level(logging.DEBUG)
    with ha_app(tmp_path) as app:
        _, meta, response = app.ask(route, body())
        assert meta["evidence_tier"] == "replica" and app.replica.queried
        found = sinks(app, response, caplog, runs)
    assert leaks(found) == {}
    assert CARRIED in _find_everywhere(found["provider"], (CARRIED,)), "the report never reached the synthesis"
    assert found["memory"] == [] and found["redis"] == {}
    assert found["audit"] and found["logs"] and found["runs"]
