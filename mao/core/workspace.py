"""
mao/core/workspace.py
---------------------
Which *workspace* this process is running out of, and the names that must differ
between two workspaces sharing one set of services.

Why this module exists (audit §7.1)
-----------------------------------
A git worktree isolates FILES. It isolates nothing else. Wave 4 runs three
worktrees (``p2/chunking``, ``p2/sparse``, ``p2/graph-ontology``) concurrently
against one Qdrant cluster, one ChromaDB server and one Redis, and
``cfg.qdrant_collection`` / ``cfg.chroma_collection`` / the ``qcache:`` key
prefix are ONE name each for all of them. Two worktrees indexing at once
corrupt each other's collection, and a stale Redis hit does not error — it
returns someone else's answer and the benchmark records it as yours.

The derivation, and why it is automatic
---------------------------------------
Isolation that depends on a worker remembering an environment variable is
isolation the third parallel worker forgets. So the suffix is DERIVED, from the
workspace the running code is checked out into:

* :func:`_workspace_root` is ``mao/``'s own parent — the root of the checkout
  this interpreter imported, not of some other tree. A worktree that forgets to
  set anything still gets its own name, because its files are what it is.
* Identity of that root is taken from ``(st_dev, st_ino)`` where the filesystem
  supplies them — a genuine identity comparison rather than string equality.
  Measured against a real linked worktree on this box, every one of these
  spellings of it collapses to ONE id: a trailing separator, a ``..`` detour, a
  differently cased spelling, an extended-length ``\\\\?\\E:\\x`` path, the UNC
  ``\\\\localhost\\E$\\x`` form, an NTFS junction to it, and a ``subst`` drive
  mapped onto it. A symlink collapses too, because ``Path.stat()`` follows it.
  What does NOT collapse is a MALFORMED prefix — ``\\?\\E:\\x`` with one
  backslash rather than two. That is not an alias at all: Windows reads it as
  the drive-relative ``E:x``, a different directory, so its ``.git`` is not
  found and it resolves to ``primary[unsuffixed]`` — the bare production name,
  the dangerous direction. It is unreachable from the derivation, which builds
  its path from ``__file__`` and resolves it; reaching it needs such a string
  passed to ``root=`` by hand. The normalised path string is the fallback, and
  it is not a fail-open one: two worktrees still get two different ids from it.
  It is weaker only against aliases of the SAME tree.

Why the primary worktree is deliberately UNSUFFIXED
---------------------------------------------------
``mao_knowledge`` already exists and already holds the served corpus. Suffixing
every workspace would point production, this box and Task 9's incumbent baseline
at three empty collections, which is a worse failure than the one being fixed.
So exactly one workspace — the primary checkout — keeps the bare name, and every
LINKED worktree gets its own. A repository has exactly one primary worktree, so
no two workspaces can claim the bare name.

A linked worktree is detected without invoking git: its ``.git`` is a FILE
containing ``gitdir: ...``, where the primary worktree's is a DIRECTORY. That is
a documented, stable property, and it costs one ``stat`` rather than a
subprocess on the import path. A checkout with no ``.git`` at all (a deployed
Space, an sdist) is primary, which is the behaviour that keeps deployment
working.

Escape hatches, both explicit and both logged
---------------------------------------------
* ``MAO_WORKSPACE_ID`` overrides the derived id outright — for a container that
  has no ``.git`` but is still a second consumer of one cluster.
* ``MAO_RUN_ID`` adds a per-RUN Redis namespace on top of the per-workspace one.
  See :func:`cache_namespace` for why the Redis decision is per-run rather than
  per-worktree.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

#: Overrides the DERIVED workspace id. For a deployment that shares a cluster
#: but has no git metadata to derive from.
WORKSPACE_ID_ENV = "MAO_WORKSPACE_ID"

#: Adds a per-run Redis key namespace on top of the per-workspace one.
RUN_ID_ENV = "MAO_RUN_ID"

#: The primary checkout keeps the bare collection name. See the module docstring.
PRIMARY = "primary"
#: A linked git worktree — ``.git`` is a file, not a directory.
LINKED_WORKTREE = "linked-worktree"
#: ``MAO_WORKSPACE_ID`` was set; the derivation was not used.
DECLARED = "declared"

#: Separator between the base collection name and the workspace suffix. Legal in
#: both a Qdrant collection name and a ChromaDB one, and visibly not part of a
#: hand-written name.
SUFFIX_PREFIX = "_wt_"

#: What a declared id is allowed to contain. A workspace id lands inside a
#: collection name and inside a Redis key; an unconstrained one would mangle
#: both silently, so an illegal value raises instead.
_LEGAL_ID = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

#: How many hex characters of the identity digest the suffix carries. 8 hex
#: digits over the handful of worktrees one machine holds is collision-free by a
#: wide margin, and a collision is detectable rather than silent: two worktrees
#: that collided would resolve the SAME name, which the §7.1 guard asserts against.
_ID_LENGTH = 8

#: The word :func:`describe_invocation` prints when the imported code and the
#: shell disagree. Wave-4 workers are told to look for exactly this.
INVOCATION_MISMATCH = "WARNING"
#: The word it prints when they agree.
INVOCATION_OK = "ok"
#: The word it prints when it CANNOT tell — the shell's working directory is not
#: inside any checkout, so there is no shell-side checkout to compare the imported
#: code against. Folding that into ``ok`` would be an all-clear this function has
#: no evidence for, which is the one thing a self-check may not do.
INVOCATION_UNKNOWN = "cannot tell"


class WorkspaceError(RuntimeError):
    """The workspace identity cannot be established, or was declared illegally."""


@dataclass(frozen=True)
class Workspace:
    """The identity of one checkout, and how that identity was arrived at.

    ``how`` is carried because the fallback matters: ``"inode"`` is an identity
    comparison and survives every spelling of the same directory, ``"path"``
    is string equality and does not. A reader of a log line or of ``GET /health``
    can tell which one is in force without reading this module.
    """

    root: Path
    kind: str
    how: str
    workspace_id: str

    @property
    def is_isolated(self) -> bool:
        """Does this workspace get names of its own?"""
        return bool(self.workspace_id)

    @property
    def suffix(self) -> str:
        """What is appended to a shared resource name. Empty for the primary."""
        return f"{SUFFIX_PREFIX}{self.workspace_id}" if self.workspace_id else ""

    def __str__(self) -> str:
        return f"{self.kind}[{self.workspace_id or 'unsuffixed'}] via {self.how} at {self.root}"


def _workspace_root() -> Path:
    """The checkout this interpreter imported ``mao`` from.

    Deliberately derived from ``__file__`` rather than from the process working
    directory: a worker that runs ``pytest`` from anywhere still gets the tree
    whose code is executing, which is the tree whose index it is about to write.
    """
    return Path(__file__).resolve().parents[2]


def _identity(root: Path) -> tuple[str, str]:
    """A stable, spelling-independent identity for ``root``, and how it was taken."""
    try:
        status = root.stat()
    except OSError:
        # Not fail-open: the path fallback below still gives two worktrees two
        # different ids. It is weaker only at recognising two SPELLINGS of one
        # tree as one tree.
        return os.path.normcase(str(root)), "path"
    if status.st_ino and status.st_dev:
        return f"{status.st_dev}:{status.st_ino}", "inode"
    return os.path.normcase(str(root)), "path"


def _digest(identity: str) -> str:
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:_ID_LENGTH]


def _is_linked_worktree(root: Path) -> bool:
    """A linked worktree's ``.git`` is a file (``gitdir: ...``); the primary's is a dir."""
    try:
        return (root / ".git").is_file()
    except OSError:  # pragma: no cover - an unreadable root is treated as primary
        return False


@lru_cache(maxsize=None)
def _derive(root_key: str) -> Workspace:
    """The derivation, cached per root. A checkout cannot move under a process."""
    root = Path(root_key)
    if not _is_linked_worktree(root):
        resolved = Workspace(root=root, kind=PRIMARY, how="git-dir", workspace_id="")
    else:
        identity, how = _identity(root)
        resolved = Workspace(
            root=root, kind=LINKED_WORKTREE, how=how, workspace_id=_digest(identity)
        )
    # Logged once per distinct root per process, which is the "log it once at
    # startup" §7.1 asks for: the resolution is cached, so this line cannot
    # repeat for the workspace the process actually runs in.
    logger.info("Workspace resolved: %s", resolved)
    return resolved


def describe_workspace(root: Path | None = None) -> Workspace:
    """The workspace ``root`` (default: this checkout) belongs to.

    ``root`` is a parameter so two workspaces can be resolved in one process and
    compared — which is the only way to TEST that two worktrees get two names,
    and the guard §7.1 requires.
    """
    declared = os.getenv(WORKSPACE_ID_ENV, "").strip()
    base = _derive(str(root if root is not None else _workspace_root()))
    if not declared:
        return base
    if not _LEGAL_ID.match(declared):
        raise WorkspaceError(
            f"{WORKSPACE_ID_ENV}={declared!r} is not a legal workspace id. It is "
            "appended to a vector collection name and to a Redis key, so it must "
            "match [A-Za-z0-9_-]{1,32}. Refusing rather than mangling both names."
        )
    return replace(base, kind=DECLARED, how="declared", workspace_id=declared)


def _same_directory(left: Path, right: Path) -> bool:
    """Identity comparison, not string equality — the same test the suffix uses."""
    return _identity(left) == _identity(right)


def _enclosing_checkout(start: Path) -> Path | None:
    """The nearest ancestor of ``start`` holding a ``.git`` entry, or ``None``."""
    try:
        current = Path(start).resolve()
    except OSError:  # pragma: no cover - an unresolvable cwd has no checkout
        return None
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def describe_invocation(cwd: Path | None = None) -> str:
    """The self-check a Wave-4 worker runs: does the CODE agree with the SHELL?

    ISOLATION FOLLOWS THE CODE, NOT THE SHELL. Every name in this module derives
    from :func:`_workspace_root`, which is where the imported ``mao`` package
    lives — not where the worker is standing. So a worker sitting in
    ``E:\\project.worktrees\\p2-chunking`` who runs
    ``python E:\\project\\scripts\\x.py``, or who editable-installs the primary
    checkout into the shared venv, imports the PRIMARY ``mao``, resolves
    ``primary[unsuffixed]`` and writes the production collection — while
    believing the worktree isolates them.

    :func:`describe_workspace` alone CANNOT see that: run as a ``-c`` one-liner it
    puts the cwd on ``sys.path``, imports the worktree's own ``mao``, and prints a
    correct-looking ``linked-worktree[...]`` — a FALSE ALL-CLEAR for exactly the
    invocation that is unsafe. This function is the check that can see it: it
    reports where the imported package actually came from and compares it, by
    identity, against the checkout containing the shell's working directory.

    A guard that cannot detect the failure it exists to prevent is the same shape
    as a guard that passes with the feature removed, so the mismatch line is the
    load-bearing half: it is asserted by
    ``tests/core/test_worktrees_do_not_share_services.py``.

    There are THREE verdicts, not two. If the shell's working directory is not
    inside any checkout there is nothing to compare the imported code against,
    and the last line says :data:`INVOCATION_UNKNOWN` rather than
    :data:`INVOCATION_OK`: an all-clear this function has no evidence for would
    be the same fail-open it exists to catch.
    """
    here = Path(cwd) if cwd is not None else Path.cwd()
    code_root = _workspace_root()
    shell_root = _enclosing_checkout(here)
    lines = [
        f"workspace (derived from the imported code): {describe_workspace()}",
        f"imported mao package lives in:              {code_root}",
        f"shell working directory:                    {here}",
        "checkout containing that directory:         "
        f"{shell_root if shell_root is not None else '<none found>'}",
    ]
    if shell_root is None:
        lines.append(
            f"{INVOCATION_UNKNOWN}: your working directory {here} is not inside any "
            "checkout, so there is no shell-side checkout to compare against and "
            "this check cannot clear you. What is certain is that the process "
            f"imported mao from {code_root}, so the names above are THAT checkout's "
            "— run from inside the checkout whose index you mean to write."
        )
    elif not _same_directory(shell_root, code_root):
        lines.append(
            f"{INVOCATION_MISMATCH}: you are standing in {shell_root} but this "
            f"process imported mao from {code_root}. Isolation follows the CODE, "
            "so the names above belong to that other checkout: writing now would "
            "write ITS collection, not yours. Usual causes: an absolute-path "
            "script out of another checkout, an IDE run-config still pointing at "
            "it, or `pip install -e` of it into the shared venv."
        )
    else:
        lines.append(
            f"{INVOCATION_OK}: the imported code and this shell are the same checkout."
        )
    return "\n".join(lines)


def collection_suffix(root: Path | None = None) -> str:
    """The per-workspace suffix for a shared collection name. ``""`` for the primary."""
    return describe_workspace(root).suffix


def qualify_collection(base: str, root: Path | None = None) -> str:
    """``base``, made distinct per workspace.

    The one place a shared collection name becomes a per-workspace one.

    Its only production callers are the two field factories in
    :mod:`mao.core.config` that build ``cfg.qdrant_collection`` and
    ``cfg.chroma_collection``. Qualifying there rather than in
    :func:`mao.rag.vector_store.collection_name` keeps that function a pure
    selection between two ALREADY-qualified ``cfg`` fields, so the suffix reaches
    every read site and every write site — including the readers of
    ``cfg.*_collection`` that do not go through ``collection_name`` at all (the
    health probe, ``mirror_to_qdrant``, the eval audit) — while
    ``vector_store`` remains the single owner of the backend->collection MAPPING.
    """
    return f"{base}{collection_suffix(root)}"


def cache_namespace(root: Path | None = None) -> str:
    """The Redis key namespace for this workspace and this run. ``""`` for none.

    THE DECISION (audit §7.1 accepts "a per-run key namespace, or disabled in
    benchmarks"; this is the per-run namespace, and the reasoning is recorded
    here because the audit asks for it to be stated):

    * *Disabling the cache in benchmarks* was rejected because it is a thing a
      worker must REMEMBER. The failure it guards against is the one the audit
      calls the worst kind — a stale hit does not raise, it returns someone
      else's answer and the run records it as a measurement. A control that has
      to be remembered is not a control against being forgotten.
    * *Per-worktree only* was rejected because it closes cross-worktree
      collisions but not the stale-within-one-worktree case: the same worktree
      re-running a benchmark after a re-ingest or a ranking change would still
      hit its own previous answers. ``MAO_RUN_ID`` closes that too.
    * *A per-process random namespace* was rejected outright: it would give each
      gunicorn worker a private cache, which is defect P2-6 that
      ``_context_fingerprint`` was written to fix. The namespace is stable
      within a run by construction — it is derived, not generated.

    The primary workspace with no ``MAO_RUN_ID`` resolves to ``""``, so the
    production key prefix is byte-identical to what it was and entries written
    before this module existed remain addressable. Isolation is added where
    there is something to isolate from, and nowhere else.
    """
    run_id = os.getenv(RUN_ID_ENV, "").strip()
    if run_id and not _LEGAL_ID.match(run_id):
        raise WorkspaceError(
            f"{RUN_ID_ENV}={run_id!r} is not a legal run id; it becomes part of a "
            "Redis key and must match [A-Za-z0-9_-]{1,32}."
        )
    workspace_id = describe_workspace(root).workspace_id
    parts = [part for part in (workspace_id, run_id) if part]
    return ".".join(parts)
