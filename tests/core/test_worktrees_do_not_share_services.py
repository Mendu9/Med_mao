"""Audit §7.1 — a git worktree isolates files. It isolates nothing else.

Wave 4 runs three worktrees (``p2/chunking``, ``p2/sparse``, ``p2/graph-ontology``)
concurrently against one Qdrant cluster, one ChromaDB server and one Redis. The
two failures that costs are not the same shape:

* **Two worktrees indexing at once corrupt each other's collection.** Loud
  eventually, and recoverable by re-ingesting.
* **A stale Redis hit returns another workspace's answer.** It does not raise.
  It looks exactly like a correct result, and the benchmark records it as one.

So neither isolation may be conventional. This file asserts that two simulated
worktrees resolve DIFFERENT names on both services without either of them having
set an environment variable, and that the primary checkout is the single
workspace that keeps the bare names — because pointing production, this box and
the incumbent baseline at three empty collections is a worse failure than the
one being fixed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import mao
from mao.core import workspace
from mao.core.config import MAOConfig
from mao.core.query_cache import QueryCache
from mao.core.workspace import (
    LINKED_WORKTREE,
    PRIMARY,
    RUN_ID_ENV,
    SUFFIX_PREFIX,
    WORKSPACE_ID_ENV,
    WorkspaceError,
    cache_namespace,
    collection_suffix,
    describe_workspace,
    qualify_collection,
)


@pytest.fixture(autouse=True)
def _no_ambient_declaration(monkeypatch) -> None:
    """Neither escape hatch may be set by the environment running this suite.

    Both are read from the real environment on every call, so a value inherited
    from a shell would make every assertion below describe something other than
    the derivation under test.
    """
    monkeypatch.delenv(WORKSPACE_ID_ENV, raising=False)
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    workspace._derive.cache_clear()


def _make_worktree(root: Path, gitdir: str) -> Path:
    """A directory with the on-disk shape of a LINKED git worktree.

    A linked worktree's ``.git`` is a FILE holding ``gitdir: <path>``; the
    primary worktree's is a directory. That is what the derivation reads, so
    this fixture reproduces the thing it reads rather than mocking the answer.
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    return root


def _make_primary(root: Path) -> Path:
    """A directory with the on-disk shape of a PRIMARY checkout: ``.git`` is a dir."""
    (root / ".git").mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture()
def ambient_primary(monkeypatch, tmp_path: Path) -> Path:
    """Pin the AMBIENT workspace — the one resolved with no ``root`` — to a primary.

    Anything that namespaces by ``describe_workspace()`` with no argument (the
    Redis key, ``cfg.*_collection``) answers for the checkout the running code
    was imported from. A test that asserts an un-namespaced literal against that
    is really asserting "this suite is being run from the primary checkout",
    which is false for all three Wave-4 workers. Pinning the root makes the test
    assert the primary PROPERTY in whatever checkout the suite runs from, without
    deriving the expectation from the function under test.
    """
    primary = _make_primary(tmp_path / "ambient-primary")
    monkeypatch.setattr(workspace, "_workspace_root", lambda: primary)
    workspace._derive.cache_clear()
    return primary


# ---------------------------------------------------------------------------
# 1. The collection suffix — Qdrant and ChromaDB
# ---------------------------------------------------------------------------


class TestTwoWorktreesResolveTwoCollections:
    def test_two_simulated_worktrees_get_different_collection_names(
        self, tmp_path: Path
    ) -> None:
        """The property Wave 4 depends on, stated at its smallest.

        Neither worktree declared anything. If this ever passes by returning the
        same name for both, two Wave-4 workers index one collection.
        """
        chunking = _make_worktree(tmp_path / "p2-chunking", "/repo/.git/worktrees/chunking")
        sparse = _make_worktree(tmp_path / "p2-sparse", "/repo/.git/worktrees/sparse")

        first = qualify_collection("mao_knowledge", root=chunking)
        second = qualify_collection("mao_knowledge", root=sparse)

        assert first != second, (
            f"two worktrees resolved ONE collection name ({first!r}). Two Wave-4 "
            "workers indexing at once would corrupt each other's collection."
        )
        assert first.startswith("mao_knowledge" + SUFFIX_PREFIX)
        assert second.startswith("mao_knowledge" + SUFFIX_PREFIX)

    def test_a_worktree_that_declared_nothing_is_still_isolated(
        self, tmp_path: Path
    ) -> None:
        """Isolation that needs an env var is isolation the third worker forgets."""
        assert not os.getenv(WORKSPACE_ID_ENV)
        wt = _make_worktree(tmp_path / "p2-graph-ontology", "/repo/.git/worktrees/graph")
        resolved = describe_workspace(wt)
        assert resolved.kind == LINKED_WORKTREE
        assert resolved.is_isolated
        assert collection_suffix(wt) != ""

    def test_the_primary_checkout_keeps_the_bare_name(self, tmp_path: Path) -> None:
        """Exactly one workspace is unsuffixed, and it is the one holding the corpus.

        Suffixing every workspace would point production, this box and Task 9's
        incumbent baseline at three empty collections — a worse failure than the
        one §7.1 is about. A repository has exactly one primary worktree, so the
        bare name cannot be claimed twice.
        """
        primary = _make_primary(tmp_path / "main")
        assert describe_workspace(primary).kind == PRIMARY
        assert qualify_collection("mao_knowledge", root=primary) == "mao_knowledge"

    def test_a_checkout_with_no_git_at_all_is_primary(self, tmp_path: Path) -> None:
        """A deployed Space or an sdist has no ``.git``. It must not be suffixed."""
        plain = tmp_path / "deployed"
        plain.mkdir()
        assert describe_workspace(plain).kind == PRIMARY
        assert qualify_collection("mao_knowledge", root=plain) == "mao_knowledge"

    def test_a_worktree_name_differs_from_the_primary_name(self, tmp_path: Path) -> None:
        primary = _make_primary(tmp_path / "main")
        wt = _make_worktree(tmp_path / "wt", "/repo/.git/worktrees/wt")
        assert qualify_collection("mao_knowledge", root=wt) != qualify_collection(
            "mao_knowledge", root=primary
        )

    def test_one_worktree_spelled_two_ways_is_one_workspace(self, tmp_path: Path) -> None:
        """Identity, not string equality (Task 7's N1, not repeated here).

        ``E:\\wt`` and ``E:\\wt\\pkg\\..`` are the same directory and must resolve
        to the same collection, or a worker who invoked the same tree by a
        different spelling would silently index a second collection. The identity
        comes from ``(st_dev, st_ino)``; string equality would fail this.
        """
        wt = _make_worktree(tmp_path / "wt", "/repo/.git/worktrees/wt")
        (wt / "pkg").mkdir()
        if workspace._identity(wt)[1] != "inode":
            pytest.skip("filesystem supplies no st_ino; the path fallback is in force")
        aliased = wt / "pkg" / ".."
        assert os.path.normcase(str(aliased)) != os.path.normcase(str(wt))
        assert qualify_collection("m", root=aliased) == qualify_collection("m", root=wt)
        if os.name == "nt":
            # The extended-length prefix is the spelling the module docstring
            # names; it is a WELL-FORMED alias (two backslashes) and must collapse.
            extended = Path("\\\\?\\" + str(wt))
            assert os.path.normcase(str(extended)) != os.path.normcase(str(wt))
            assert qualify_collection("m", root=extended) == qualify_collection(
                "m", root=wt
            )

    def test_the_suffix_is_stable_across_repeated_resolutions(self, tmp_path: Path) -> None:
        """A suffix that moved between processes would orphan an index every run."""
        wt = _make_worktree(tmp_path / "wt", "/repo/.git/worktrees/wt")
        first = collection_suffix(wt)
        workspace._derive.cache_clear()
        assert collection_suffix(wt) == first


class TestTheProductionConfigCarriesTheSuffix:
    """The Task-7 lesson: a mutation only proves a path the mutation shares.

    Everything above resolves a workspace by an explicit ``root``. These assert
    the PRODUCTION call site — ``MAOConfig()``'s own field factories, which is
    how ``cfg.qdrant_collection`` and ``cfg.chroma_collection`` are built — goes
    through the same function. A guard that only proved the helper would leave
    config free to stop calling it.
    """

    def test_a_declared_workspace_reaches_both_collection_names(self, monkeypatch) -> None:
        monkeypatch.setenv(WORKSPACE_ID_ENV, "wave4probe")
        workspace._derive.cache_clear()
        rebuilt = MAOConfig()
        assert rebuilt.qdrant_collection.endswith(f"{SUFFIX_PREFIX}wave4probe")
        assert rebuilt.chroma_collection.endswith(f"{SUFFIX_PREFIX}wave4probe")

    def test_the_vector_store_reads_the_qualified_name(self, monkeypatch) -> None:
        """`collection_name()` selects between two already-qualified cfg fields."""
        from mao.rag import vector_store

        monkeypatch.setenv(WORKSPACE_ID_ENV, "wave4probe")
        workspace._derive.cache_clear()
        monkeypatch.setattr(vector_store, "cfg", MAOConfig())
        assert vector_store.collection_name(vector_store.QDRANT).endswith(
            f"{SUFFIX_PREFIX}wave4probe"
        )
        assert vector_store.collection_name(vector_store.CHROMADB).endswith(
            f"{SUFFIX_PREFIX}wave4probe"
        )

    def test_an_illegal_declared_id_is_refused_rather_than_mangled(
        self, monkeypatch
    ) -> None:
        """It lands inside a collection name and a Redis key. Refuse, do not sanitise."""
        monkeypatch.setenv(WORKSPACE_ID_ENV, "wave 4/probe")
        workspace._derive.cache_clear()
        with pytest.raises(WorkspaceError, match="legal workspace id"):
            describe_workspace()


# ---------------------------------------------------------------------------
# 2. The Redis namespace — the failure that does not announce itself
# ---------------------------------------------------------------------------


class FakeRedis:
    """One Redis, as two workspaces would actually see it: a shared keyspace."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value


@pytest.fixture()
def shared_redis(monkeypatch) -> FakeRedis:
    """Bind every QueryCache in a test to ONE Redis, which is the real hazard."""
    fake = FakeRedis()
    monkeypatch.setattr(QueryCache, "_get_redis", lambda self: fake)
    return fake


class TestAStaleHitCannotCrossARun:
    def test_one_run_cannot_read_another_runs_entry(self, monkeypatch, shared_redis) -> None:
        """The audit's worst case: no error, someone else's answer, recorded as yours."""
        monkeypatch.setenv(RUN_ID_ENV, "runA")
        QueryCache(ttl=60).set("k", {"docs": ["A's answer"]})

        monkeypatch.setenv(RUN_ID_ENV, "runB")
        assert QueryCache(ttl=60).get("k") is None, (
            "run B read run A's cached answer through a shared Redis key. A stale "
            "hit does not error — it fabricates a benchmark result."
        )

    def test_the_same_run_still_hits(self, monkeypatch, shared_redis) -> None:
        """Namespacing must not become disabling: within one run the cache works."""
        monkeypatch.setenv(RUN_ID_ENV, "runA")
        QueryCache(ttl=60).set("k", {"docs": ["mine"]})
        assert QueryCache(ttl=60).get("k") == {"docs": ["mine"]}

    def test_two_worktrees_do_not_share_a_key_without_declaring_anything(
        self, monkeypatch, shared_redis, tmp_path: Path
    ) -> None:
        """The same automatic isolation as the collection, on the cache key."""
        a = _make_worktree(tmp_path / "a", "/repo/.git/worktrees/a")
        b = _make_worktree(tmp_path / "b", "/repo/.git/worktrees/b")
        assert cache_namespace(a) != cache_namespace(b)
        assert cache_namespace(a) and cache_namespace(b)

    def test_the_primary_key_prefix_is_unchanged(
        self, monkeypatch, shared_redis, ambient_primary: Path
    ) -> None:
        """Production must keep addressing the keys it already wrote.

        A PRIMARY checkout with no ``MAO_RUN_ID`` resolves to no namespace, so
        the prefix is byte-identical to the pre-§7.1 one and multiple gunicorn
        workers still share a cache — which is defect P2-6, and must not be
        re-introduced by isolating too eagerly.

        The ambient workspace is pinned to a primary-shaped root rather than
        taken from wherever the suite happens to run: ``QueryCache`` namespaces
        by the AMBIENT workspace, so asserting these literals against the real
        one asserted "this suite is being run from the primary checkout", and
        went red for exactly the three Wave-4 workers this file exists to serve.
        The expectation is still a literal — deriving it from
        ``cache_namespace()`` would leave a mutation returning ``""`` green.
        """
        assert cache_namespace() == ""
        QueryCache(ttl=60).set("k", {"docs": []})
        assert list(shared_redis.store) == ["qcache:k"]

    def test_a_namespaced_key_is_visibly_namespaced(
        self, monkeypatch, shared_redis, ambient_primary: Path
    ) -> None:
        """An operator must be able to see, and scan, which run owns a key."""
        monkeypatch.setenv(RUN_ID_ENV, "runA")
        QueryCache(ttl=60).set("k", {"docs": []})
        assert list(shared_redis.store) == ["qcache:runA:k"]

    def test_a_namespaced_key_is_distinct_from_the_primary_one(
        self, monkeypatch, shared_redis, ambient_primary: Path
    ) -> None:
        """The property both tests above are literal instances of.

        Stated separately so it is checked in whatever checkout the suite runs
        from, and so the two literal assertions are not the only thing standing
        between a Wave-4 worker and a shared key.
        """
        QueryCache(ttl=60).set("k", {"docs": []})
        (unnamespaced,) = shared_redis.store
        shared_redis.store.clear()
        monkeypatch.setenv(RUN_ID_ENV, "runA")
        QueryCache(ttl=60).set("k", {"docs": []})
        (namespaced,) = shared_redis.store
        assert namespaced != unnamespaced
        assert namespaced.startswith("qcache:")
        assert "runA" in namespaced and "runA" not in unnamespaced

    def test_an_illegal_run_id_is_refused(self, monkeypatch) -> None:
        monkeypatch.setenv(RUN_ID_ENV, "run A")
        with pytest.raises(WorkspaceError, match="legal run id"):
            cache_namespace()

    def test_a_worktree_and_a_run_id_compose(self, monkeypatch, tmp_path: Path) -> None:
        """Per-worktree closes cross-worktree; per-run closes stale-within-one.

        They are different failures, so the namespace carries both rather than
        letting one stand in for the other.
        """
        wt = _make_worktree(tmp_path / "wt", "/repo/.git/worktrees/wt")
        bare = cache_namespace(wt)
        monkeypatch.setenv(RUN_ID_ENV, "runA")
        assert cache_namespace(wt) == f"{bare}.runA"


# ---------------------------------------------------------------------------
# 3. The self-check itself — isolation follows the CODE, not the shell
# ---------------------------------------------------------------------------


class TestTheSelfCheckSeesTheMismatchItExistsToPrevent:
    """The one silent defeat a Wave-4 worker reaches in good faith.

    Every name in :mod:`mao.core.workspace` derives from where the imported
    ``mao`` LIVES, not from where the worker is standing. A worker in their own
    worktree who runs ``python E:\\project\\scripts\\x.py``, or who
    editable-installs the primary checkout into the shared venv, imports the
    PRIMARY ``mao``, resolves ``primary[unsuffixed]`` and writes production —
    while ``describe_workspace()`` run as a ``-c`` one-liner in that same shell
    prints ``linked-worktree[...]`` and gives a false all-clear.

    So the self-check must be able to report the mismatch. A check that cannot
    detect the failure it exists to prevent is the same shape as a guard that
    passes with the feature removed.
    """

    def test_primary_code_run_from_a_worktree_shell_warns(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        primary = _make_primary(tmp_path / "primary")
        wt = _make_worktree(tmp_path / "wt", "/repo/.git/worktrees/wt")
        monkeypatch.setattr(workspace, "_workspace_root", lambda: primary)
        workspace._derive.cache_clear()

        report = workspace.describe_invocation(cwd=wt)

        assert workspace.INVOCATION_MISMATCH in report, (
            "the self-check gave an ALL-CLEAR for a shell standing in a worktree "
            "while the process imported the primary checkout's mao — the exact "
            "invocation that silently writes the production collection.\n" + report
        )
        assert str(primary) in report and str(wt) in report

    def test_the_matching_case_is_not_warned_about(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """A check that warns always is a check that is ignored always."""
        wt = _make_worktree(tmp_path / "wt", "/repo/.git/worktrees/wt")
        monkeypatch.setattr(workspace, "_workspace_root", lambda: wt)
        workspace._derive.cache_clear()

        report = workspace.describe_invocation(cwd=wt)

        assert workspace.INVOCATION_MISMATCH not in report
        assert workspace.INVOCATION_OK in report

    def test_a_subdirectory_of_the_same_checkout_is_not_a_mismatch(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """Workers run from ``mao/`` and from ``tests/``, not only from the root."""
        wt = _make_worktree(tmp_path / "wt", "/repo/.git/worktrees/wt")
        inner = wt / "mao" / "rag"
        inner.mkdir(parents=True)
        monkeypatch.setattr(workspace, "_workspace_root", lambda: wt)
        workspace._derive.cache_clear()

        assert workspace.INVOCATION_MISMATCH not in workspace.describe_invocation(cwd=inner)

    def test_the_report_names_where_the_imported_package_came_from(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """The fact ``describe_workspace()`` alone never shows a worker."""
        primary = _make_primary(tmp_path / "primary")
        monkeypatch.setattr(workspace, "_workspace_root", lambda: primary)
        workspace._derive.cache_clear()

        report = workspace.describe_invocation(cwd=primary)

        assert "imported mao package lives in" in report
        assert str(primary) in report

    def test_a_shell_outside_any_checkout_is_not_given_an_all_clear(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """No checkout around the shell means no evidence, so no ``ok:``.

        §11.2 tells a Wave-4 worker to read exactly one line and accept ``ok:``.
        When ``_enclosing_checkout`` finds nothing there is no shell-side
        checkout to compare the imported code against — the check knows nothing,
        and saying ``ok`` there is the same fail-open shape it exists to catch.
        """
        primary = _make_primary(tmp_path / "code")
        outside = tmp_path / "nowhere"
        outside.mkdir()
        monkeypatch.setattr(workspace, "_workspace_root", lambda: primary)
        workspace._derive.cache_clear()
        assert workspace._enclosing_checkout(outside) is None, (
            "this test needs a directory with no .git ancestor; tmp_path has one"
        )

        report = workspace.describe_invocation(cwd=outside)

        assert workspace.INVOCATION_UNKNOWN in report, (
            "the self-check reached a verdict it has no evidence for.\n" + report
        )
        assert workspace.INVOCATION_OK not in report
        assert str(primary) in report


# ---------------------------------------------------------------------------
# 4. The AMBIENT binding — which checkout a running process derives names from
# ---------------------------------------------------------------------------


class TestTheAmbientBindingIsTheCheckoutTheCodeLivesIn:
    """The half of the mechanism every other test in this file bypasses.

    Every assertion above resolves its workspace through an explicit ``root=``
    or through a monkeypatched ``_workspace_root``. That is correct for testing
    the DERIVATION, but it leaves the AMBIENT BINDING — the function that decides
    WHICH checkout the running process's names come from — evaluated nowhere. A
    ``_workspace_root`` hardcoded to the primary checkout would make all three
    Wave-4 worktrees write the production ``mao_knowledge`` and share the bare
    ``qcache:`` prefix, and every other test in this file would still pass.

    These assertions are POSITION-INDEPENDENT: they are true from the primary
    checkout and from a linked worktree, because they compare the ambient answer
    against where the imported ``mao`` package physically is rather than against
    a literal name. From the primary they are quiet (the correct and the broken
    answer are both ``primary[unsuffixed]``); from a worktree they are the only
    thing that goes red.
    """

    @staticmethod
    def _imported_package_root() -> Path:
        """The checkout ``mao`` was imported from, found without asking the module.

        ``mao.__file__`` is ``<root>/mao/__init__.py``, so ``parents[1]`` is the
        root. Derived from the import system, not from ``_workspace_root``, which
        is the function under test.
        """
        assert mao.__file__ is not None
        return Path(mao.__file__).resolve().parents[1]

    def test_the_ambient_root_is_the_checkout_the_imported_mao_lives_in(self) -> None:
        expected = self._imported_package_root()
        actual = workspace._workspace_root()
        assert os.path.normcase(str(actual)) == os.path.normcase(str(expected)), (
            "the ambient workspace root is no longer derived from the running "
            f"code's own location: mao is imported from {expected} but the "
            f"derivation answers {actual}. Every collection name and Redis key "
            "this process writes belongs to that other checkout."
        )

    def test_the_ambient_workspace_is_the_one_that_root_resolves_to(self) -> None:
        """One level down: the NAMES follow, not just the path."""
        root = self._imported_package_root()
        assert str(describe_workspace()) == str(describe_workspace(root))
        assert collection_suffix() == collection_suffix(root)
        assert qualify_collection("mao_knowledge") == qualify_collection(
            "mao_knowledge", root=root
        )
