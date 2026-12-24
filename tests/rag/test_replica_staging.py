"""D-03 HA s.3.1/3.3 (T-34): staged from a read-only image copy, verified there first, re-verified, latched."""
from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mao.rag.retrieval import hybrid as hybrid_leg
from mao.rag.retrieval import pipeline, replica, replica_identity
from mao.rag.retrieval.replica_identity import ReplicaRefused
from tests.rag.local_replica import replica_env


def test_qdrant_opens_the_working_copy_and_never_the_image(tmp_path) -> None:
    with replica_env(tmp_path) as r:
        replica.replica_search("amyloid", r.package, 10)
        assert r.opened and all(Path(o.path) == r.work / "store" for o in r.opened)
        assert not (r.image / "store" / ".lock").exists()
        assert r.work.name == str(os.getpid())
        assert [p.name for p in r.work.parent.iterdir()] == [r.work.name]  # no staging directory is left


def test_it_is_verified_before_the_first_query(tmp_path) -> None:
    with replica_env(tmp_path) as r:
        assert len(r.opened) == 1 and r.queried == [] and replica._handle is not None


def test_a_previous_working_copy_is_replaced(tmp_path) -> None:
    stale = tmp_path / "work" / str(os.getpid())
    stale.mkdir(parents=True)
    (stale / "left-over").write_text("x")
    with replica_env(tmp_path) as r:
        assert not (r.work / "left-over").exists() and replica._latched is False


def test_staging_twice_in_one_process_works(tmp_path) -> None:
    """The in-process API can be started again after a shutdown: the open working copy is closed first."""
    with replica_env(tmp_path) as r:
        replica.stage_replica()
        assert replica._latched is False and len(r.opened) == 2
        assert replica.replica_search("amyloid", r.package, 10)


def test_a_restart_in_the_same_process_does_not_clear_the_latch(tmp_path) -> None:
    with replica_env(tmp_path) as r:
        r.mp.setattr(replica, "_latched", True)
        replica.stage_replica()
        assert replica._latched is True and len(r.opened) == 1


def test_a_partial_copy_is_never_at_the_final_path(tmp_path) -> None:
    def full(a: Any, b: Any) -> None:
        raise OSError("disk")

    with replica_env(tmp_path, stage=False) as r:
        r.mp.setattr(replica.os, "replace", full)
        replica.stage_replica()
        assert replica._latched is True and r.opened == []
        assert not r.work.exists() and list(r.work.parent.iterdir()) == []


def test_the_working_copy_is_writable_even_from_a_read_only_image(tmp_path) -> None:
    with replica_env(tmp_path, stage=False) as r:
        files = [p for p in r.image.rglob("*") if p.is_file()]
        for path in files:
            os.chmod(path, 0o444)
        try:
            replica.stage_replica()
            assert replica._latched is False and replica.replica_search("amyloid", r.package, 10)
        finally:
            for path in files:
                os.chmod(path, 0o644)


class TestTheImageMustBeReadOnly:  # C-8
    def test_a_writable_image_latches_and_nothing_is_copied(self, tmp_path, caplog) -> None:
        with replica_env(tmp_path, stage=False) as r:
            r.mp.setattr(replica, "_writable", lambda path: path.name == "storage.sqlite")
            replica.stage_replica()
            assert replica._latched is True and r.opened == [] and not r.work.exists()
        assert "image copy is writable" in caplog.text

    def test_the_parent_directory_counts(self, tmp_path) -> None:
        """A process that can write the parent can rename a directory of its own into place."""
        with replica_env(tmp_path, stage=False) as r:
            r.mp.setattr(replica, "_writable", lambda path: path == r.image.parent)
            replica.stage_replica()
            assert replica._latched is True

    @pytest.mark.skipif(not hasattr(os, "geteuid"), reason="POSIX ownership; proven in the built image on Linux")
    def test_the_real_probe(self, tmp_path) -> None:  # pragma: no cover - POSIX
        mine = tmp_path / "f"
        mine.write_text("x")
        mine.chmod(0o444)
        assert replica._writable(mine) is True  # read-only, but its owner could chmod it
        assert os.geteuid() == 0 or replica._writable(Path("/usr/bin")) is False


def _delete_row(work: Path, package: Any) -> None:
    db = sqlite3.connect(work / "store" / "collection" / package.collection / "storage.sqlite")
    db.execute("DELETE FROM points WHERE rowid = 1")
    db.commit()
    db.close()


def _plant_journal(work: Path, package: Any) -> None:
    (work / "store" / "collection" / package.collection / "storage.sqlite-journal").write_bytes(b"planted")


class TestAChangedWorkingCopy:  # C-7
    @pytest.mark.parametrize("change", [
        pytest.param(_delete_row, id="row-deleted"),
        pytest.param(lambda w, p: (w / "store" / "meta.json").write_text("{}"), id="meta"),
        pytest.param(_plant_journal, id="extra-file"),
        pytest.param(lambda w, p: (w / replica_identity.IDENTITY_FILE).unlink(), id="identity-removed"),
    ])
    def test_the_next_reverification_latches_before_opening_it(self, change, tmp_path) -> None:
        with replica_env(tmp_path) as r:
            change(r.work, r.package)
            now = replica._clock()
            r.mp.setattr(replica, "_clock", lambda: now + 301)
            with pytest.raises(hybrid_leg.PackageUnavailable):
                pipeline.retrieve("amyloid", top_k=3)
            assert replica._latched is True
            assert len(r.opened) == 1, "a changed store was opened, so unpickled, before it was rejected"
            for _ in range(2):  # and it stays refused: no query, no re-stage, until a restart
                with pytest.raises(ReplicaRefused, match="latched"):
                    replica.replica_search("amyloid", r.package, 10)
            assert r.queried == []

    def test_inside_the_accepted_window_it_still_serves_the_verified_rows(self, tmp_path) -> None:
        """Local mode loads every row when it opens, so a change to the file is not served meanwhile."""
        with replica_env(tmp_path) as r:
            _delete_row(r.work, r.package)
            assert len(replica.replica_search("amyloid", r.package, 10)) == 6


class TestTheWindow:
    @pytest.mark.parametrize("raw, expected", [("", 300.0), ("60", 60.0), ("1e9", 300.0), ("0", 300.0), ("-1", 300.0),
                                               ("nan", 300.0), ("inf", 300.0), ("x", 300.0)])
    def test_the_ttl_cannot_exceed_300_seconds(self, raw, expected, monkeypatch) -> None:
        monkeypatch.setenv(replica.RECHECK_TTL_ENV, raw)
        assert replica.recheck_ttl() == expected

    def test_it_is_not_the_cloud_legs_unbounded_ttl(self, monkeypatch) -> None:
        monkeypatch.setenv(hybrid_leg.SERVING_RECHECK_TTL_ENV, "1000000")
        assert replica.recheck_ttl() == 300.0

    @pytest.mark.parametrize("raw, expected", [("", 10.0), ("5", 5.0), ("999", 30.0), ("0", 10.0), ("nan", 10.0)])
    def test_the_wait_is_bounded(self, raw, expected, monkeypatch) -> None:
        monkeypatch.setenv(replica.WAIT_ENV, raw)
        assert replica.wait_s() == expected

    def test_another_package_digest_is_stale(self, tmp_path) -> None:
        with replica_env(tmp_path) as r:
            assert replica._stale(r.package) is False
            assert replica._stale(dataclasses.replace(r.package, digest="other")) is True


class TestStartup:
    def test_unconfigured_staging_does_nothing(self, monkeypatch) -> None:
        monkeypatch.delenv(replica.IMAGE_PATH_ENV, raising=False)
        monkeypatch.delenv(replica.WORK_PATH_ENV, raising=False)
        monkeypatch.setattr(replica, "_latched", False)
        replica.stage_replica()
        assert replica._latched is False

    def test_a_staging_failure_never_raises(self, tmp_path) -> None:
        with replica_env(tmp_path, stage=False) as r:
            shutil.rmtree(r.image)
            replica.stage_replica()
            assert replica._latched is True

    def test_the_warm_up_stages_after_the_embedder_and_before_requests(self) -> None:
        source = (Path(replica.__file__).resolve().parents[2] / "api" / "main.py").read_text(encoding="utf-8")
        warm, embed = source.index("def _warm_all"), source.index('_embed_query("warm-up")')
        stage, awaited = source.index("stage_replica()"), source.index("run_in_executor(get_executor(), _warm_all)")
        assert warm < embed < stage < awaited

    def test_no_log_line_names_a_path(self, tmp_path, caplog) -> None:
        caplog.set_level(logging.DEBUG)
        with replica_env(tmp_path, pin="f" * 64):
            pass
        lines = [r.getMessage() for r in caplog.records if r.name.startswith("mao.rag.retrieval.replica")]
        assert lines and str(tmp_path) not in "\n".join(lines)
