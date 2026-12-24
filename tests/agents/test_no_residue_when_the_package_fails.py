"""D-03 HA rule (d), T-41: both tiers failing AT THE CLIENT: the refusal comes first, and nothing of the patient leaves.

Nothing is stubbed on the retrieval path: the cluster's client raises and the replica's local store
raises. The seams are walked with the residue suite's own recursive search.
"""
from __future__ import annotations

import logging
from typing import Any

import pytest

from mao.agents.evidence_refusal import REFUSAL_MESSAGE
from mao.rag.retrieval import replica
from tests.agents.ha_residue import CARRIED, PATIENT, SECRETS, _find_everywhere, body, leaks, sinks
from tests.api.ha_app import ROUTES, ha_app
from tests.rag.test_ha_seam import Faulty


def _store_raises(app: Any) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"local store failed near {PATIENT}")  # an exception that quotes what it was given

    app.replica.opened[-1].client.query_points = broken


def _latched(app: Any) -> None:
    app.mp.setattr(replica, "_latched", True)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("replica_fails", [_store_raises, _latched], ids=lambda f: f.__name__.strip("_"))
def test_nothing_of_the_patient_reaches_any_seam(replica_fails, route: str, tmp_path, caplog, monkeypatch) -> None:
    runs = tmp_path / "runs"
    monkeypatch.setenv("MAO_RUN_DIR", str(runs))
    caplog.set_level(logging.DEBUG)
    with ha_app(tmp_path, client=Faulty(ConnectionError(f"refused near {PATIENT}"))) as app:
        app.replica.client.target = app.replica.package.collection
        replica_fails(app)
        text, meta, response = app.ask(route, body())
        assert text.split() == REFUSAL_MESSAGE.split() and meta["refusal"]
        # refused BEFORE the extraction: no provider call was made at all for this attachment route
        assert not {c.prompt_name for c in app.provider.calls} & {"clinical.extraction", "clinical.synthesis"}
        found = sinks(app, response, caplog, runs)
    assert leaks(found) == {}
    assert found["memory"] == [] and found["redis"] == {} and found["live-evidence"] == []
    assert found["audit"], "no audit row was written, so that seam was not exercised"
    assert found["logs"] and found["runs"], "nothing was logged or recorded, so those seams were not exercised"


def test_the_search_is_not_broken() -> None:
    assert _find_everywhere({"a": [{"b": f"x {PATIENT} y"}]}, SECRETS) and _find_everywhere([CARRIED], (CARRIED,))
