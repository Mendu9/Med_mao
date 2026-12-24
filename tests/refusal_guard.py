"""D-03 v1 rule (d) guard: a test may reach the evidence refusal only if it means to.

Since D-03 v1 a package that cannot be queried answers with `mao.agents.evidence_refusal.refusal_state`
before any extraction, synthesis, verification, PubMed or web call. A trust or privacy test whose module
has no reachable package therefore passes on that short-circuit: its sink and identifier assertions are
then checked against the router prompts and a code-written refusal string only, and the guarantee the
test exists for goes unexercised while it stays green. That happened silently to four modules once.

So every call of `refusal_state` is counted per test (setup + call), and a test outside
:data:`D03_REFUSAL_MODULES` that reaches it fails, telling its author to give the module a reachable
package (``REACHABLE_PACKAGE_MODULES`` in ``tests/conftest.py``). Do not add a trust or privacy test to
the allowlist to silence this: that is exactly the hole the guard closes.

The counting wrapper is installed on the ``mao.agents.evidence_refusal`` module at configure time
(the module imports only ``logging``), so every agent's ``from ... import refusal_state`` binds the
wrapper; :func:`install` re-checks before each test in case a test reloaded a module.
"""
from __future__ import annotations

import functools
import sys
import threading

#: The tests that exercise the evidence refusal on purpose (repo-relative module paths).
D03_REFUSAL_MODULES = frozenset({
    "tests/agents/test_d03_v1_refusal.py",
    "tests/rag/test_d03_v1_package_seam.py",
    "tests/app/test_evidence_refusal_is_shown_as_a_refusal.py",
    "tests/observability/test_d03_v1_event_sequence.py",
    "tests/hermeticity/test_refusal_guard.py",
    # D-03 HA: tier 3 is this refusal when the replica cannot serve either.
    "tests/api/test_history_never_replays_the_refusal.py",
    "tests/agents/test_tier3_when_the_replica_refuses.py",
    "tests/agents/test_no_residue_when_the_package_fails.py",
})

_FLAG = "_d03_refusal_guard"
_lock = threading.Lock()
_hits = {"n": 0}


def _count() -> None:
    with _lock:
        _hits["n"] += 1


def install() -> None:
    """Wrap ``refusal_state`` (idempotent) and rebind every ``mao.*`` module holding the unwrapped one."""
    from mao.agents import evidence_refusal

    current = evidence_refusal.refusal_state
    if getattr(current, _FLAG, False):
        return
    original = current

    @functools.wraps(original)
    def counted(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        _count()
        return original(*args, **kwargs)

    setattr(counted, _FLAG, True)
    evidence_refusal.refusal_state = counted
    for name, module in list(sys.modules.items()):
        if name.startswith("mao.") and getattr(module, "refusal_state", None) is original:
            module.refusal_state = counted


def reset() -> None:
    with _lock:
        _hits["n"] = 0


def hits() -> int:
    return _hits["n"]


def verdict(rel: str, count: int) -> str | None:
    """The failure message for a test at *rel* that reached the refusal *count* times, or None."""
    if count == 0 or rel in D03_REFUSAL_MODULES:
        return None
    return (
        f"{rel} reached the D-03 v1 evidence refusal ({count} call(s) of refusal_state): it passed on the "
        "'evidence service unavailable' short-circuit, not on the path it exists to test. Give the module a "
        "reachable package - add it to REACHABLE_PACKAGE_MODULES in tests/conftest.py (and HERMETIC_MODULES "
        "if it is not already there). Only a test that exercises the refusal on purpose belongs in "
        "tests/refusal_guard.py::D03_REFUSAL_MODULES; never a trust or privacy test."
    )
