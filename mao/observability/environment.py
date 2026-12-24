"""What a RunHeader records about where it ran: code identity and environment (W7-R5).

W7-R5: served rankings reproduce the evaluated package exactly at the measured 4 threads; at 12
threads one query swaps two ranks from thread-dependent float rounding. A run that does not say
how many threads it ran on cannot be compared with one that does, so every header carries both
counts:

* ``omp_num_threads`` - the ``OMP_NUM_THREADS`` environment variable exactly as set, or
  ``"unset"``;
* ``torch_num_threads`` - ``torch.get_num_threads()`` when torch is ALREADY imported in this
  process. This module never imports torch to read it (on the request path that would load a
  multi-hundred-megabyte library to fill one field). When torch is not loaded the value is ``0``,
  which torch itself never reports, so it cannot be mistaken for a measurement (W10-D3).

Code identity is read once per process without a subprocess: ``MAO_GIT_SHA`` (and optionally
``MAO_GIT_DIRTY``) when a deployment sets them, else the checkout's ``.git`` metadata files. Only
the environment variable can assert a clean tree; a sha read from ``.git`` is recorded as
``dirty=True`` because this module does not scan the working tree (unverified is not clean).
"""
from __future__ import annotations

import os
import platform
import re
import sys
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

_HEX40 = re.compile(r"\A[0-9a-f]{40}\Z")
_TOKEN_UNSAFE = re.compile(r"[^A-Za-z0-9_.:@/+-]")
REPO_ROOT = Path(__file__).resolve().parents[2]


def torch_thread_count() -> int:
    """``torch.get_num_threads()`` if torch is already loaded, else 0. Never imports torch."""
    torch = sys.modules.get("torch")
    if torch is None:
        return 0
    try:
        return int(torch.get_num_threads())
    except Exception:  # noqa: BLE001 - a half-initialised torch is "not loaded" for this purpose
        return 0


def omp_thread_setting() -> str:
    value = os.environ.get("OMP_NUM_THREADS")
    if value is None or not value.strip():
        return "unset"
    return _TOKEN_UNSAFE.sub("_", value.strip())[:200]


def observed_environment(*, device: str | None = None, host_class: str | None = None) -> dict[str, object]:
    """The six RE-1 environment fields for this process, now."""
    chosen = device or os.environ.get("MAO_RUN_DEVICE") or _device()
    return {
        "device": chosen,
        "omp_num_threads": omp_thread_setting(),
        "torch_num_threads": torch_thread_count(),
        "python": platform.python_version(),
        "platform": _TOKEN_UNSAFE.sub("_", platform.platform())[:200],
        "host_class": _TOKEN_UNSAFE.sub("_", host_class or os.environ.get("MAO_HOST_CLASS") or "unclassified")[:200],
    }


def _device() -> str:
    torch = sys.modules.get("torch")
    try:
        if torch is not None and bool(torch.cuda.is_available()):
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def _read_git_sha(root: Path) -> str | None:
    git = root / ".git"
    try:
        if git.is_file():  # a worktree: ".git" names the real git dir
            line = git.read_text(encoding="utf-8").strip()
            if not line.startswith("gitdir:"):
                return None
            git = (root / line.split(":", 1)[1].strip()).resolve()
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if _HEX40.match(head):
            return head
        if not head.startswith("ref:"):
            return None
        ref = head.split(":", 1)[1].strip()
        common = git
        commondir = git / "commondir"
        if commondir.is_file():
            common = (git / commondir.read_text(encoding="utf-8").strip()).resolve()
        for base in (git, common):
            candidate = base / ref
            if candidate.is_file():
                value = candidate.read_text(encoding="utf-8").strip()
                return value if _HEX40.match(value) else None
        packed = common / "packed-refs"
        if packed.is_file():
            for row in packed.read_text(encoding="utf-8").splitlines():
                parts = row.split()
                if len(parts) == 2 and parts[1] == ref and _HEX40.match(parts[0]):
                    return parts[0]
    except OSError:
        return None
    return None


@lru_cache(maxsize=1)
def code_identity() -> Mapping[str, object] | None:
    """``{"git_sha", "dirty"}`` for the running code, or ``None`` when it cannot be established."""
    env_sha = (os.environ.get("MAO_GIT_SHA") or "").strip().lower()
    if _HEX40.match(env_sha):
        dirty_env = (os.environ.get("MAO_GIT_DIRTY") or "").strip().lower()
        return {"git_sha": env_sha, "dirty": dirty_env not in {"0", "false", "no"}}
    sha = _read_git_sha(REPO_ROOT)
    if sha is None:
        return None
    return {"git_sha": sha, "dirty": True}


__all__ = ["code_identity", "observed_environment", "omp_thread_setting", "torch_thread_count"]
