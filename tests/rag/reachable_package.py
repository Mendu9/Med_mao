"""A reachable, faked evidence package for tests that must exercise the REAL retrieval path.

D-03 v1 (SR-01): a package that cannot be queried is now a refusal, not an empty list. A test
that reaches `pipeline.retrieve` with no cluster therefore refuses before anything downstream
runs, and any assertion about what happens AFTER retrieval (the clinical extraction, the
provider payload, the response metadata) would pass for the wrong reason or not at all.

`reachable_package()` makes the package reachable without replacing any retrieval code: the
real `retrieve`, the real `native_hybrid_search`, the real `check_serving` and the real
egress authorisation all run. Only what sits behind the process boundary is faked: the Qdrant
client (`hybrid._read_client`), the query encoder (a local model the offline guard forbids),
the verified vocabulary (built from a corpus the test tree does not ship), and the promoted
package itself (a parsed test manifest, so no shipped manifest has to verify).

Fault tests inject at the CLIENT: pass a client whose `query_points` or `get_aliases` raises.
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from mao.eval import nli_checker
from mao.rag.retrieval import hybrid as hybrid_leg
from mao.rag.retrieval import pipeline
from mao.rag.retrieval_package import RetrievalPackage, parse_package
from tests.rag.test_promoted_retrieval import _FakeClient, _MissCache, _native_body


def fake_package() -> RetrievalPackage:
    """The parsed native-fusion test manifest (no reranker, so the deterministic passthrough runs)."""
    return parse_package(_native_body())


@contextlib.contextmanager
def reachable_package(client: Any | None = None, *, package: RetrievalPackage | None = None
                      ) -> Iterator[SimpleNamespace]:
    """Bind a reachable package for the duration of the block. Yields ``(package, client, cache, mp)``.

    Usable from fixtures of any scope (it does not take the function-scoped ``monkeypatch``).
    """
    package = package or fake_package()
    client = client if client is not None else _FakeClient(package.collection)
    cache = _MissCache()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline, "_package", package)
        mp.setattr(pipeline, "_cache", cache)
        mp.setattr(hybrid_leg, "_serving_checked_for", None)
        mp.setattr(hybrid_leg, "qualify_collection", lambda base: base)
        mp.setattr(hybrid_leg, "_package_vocabulary", lambda pkg: {"amyloid": 0, "donepezil": 1, "plaque": 2})
        mp.setattr(hybrid_leg, "embed_query", lambda q: [0.1, 0.2])
        mp.setattr(hybrid_leg, "_read_client", lambda: client)
        # With real evidence the verification node now has a premise, so the NLI checker would load
        # its cross-encoder - a model download, which the offline guard trips on. No encoder is the
        # checker's own documented degraded path (neutral, non-entailed results), the same outcome a
        # failed load produces; the provider-backed judge and the rest of the chain still run.
        mp.setattr(nli_checker, "_get_encoder", lambda: None)
        # `mp`: overrides made INSIDE the block must go through this, not the test's own
        # function-scoped `monkeypatch`, which would record the fakes above as the "original" values
        # and put them back at teardown - leaking a faked client into every later test.
        yield SimpleNamespace(package=package, client=client, cache=cache, mp=mp)
