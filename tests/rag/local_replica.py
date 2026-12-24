"""A small REAL replica for tests: a Qdrant local-mode store on disk, staged and verified by production code.

It passes verification because the CONSTANTS the checks compare against (the pin, the point count, the
dimension) and the encoder revision are set to the test store's. The verifier, the staging, the file
comparison, the lock and the query are all the production ones (condition C-5).
"""
from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from qdrant_client import models
from qdrant_client.qdrant_client import QdrantClient as RealQdrantClient  # the class no fixture has replaced

from mao.rag.local_qdrant import local_qdrant_client
from mao.rag.payload_fields import HYBRID_PAYLOAD_FIELDS
from mao.rag.retrieval import hybrid as hybrid_leg
from mao.rag.retrieval import replica, replica_identity
from mao.rag.vector_topology import HybridCollectionContract, create_hybrid_collection
from tests.rag.reachable_package import fake_package, reachable_package
from tests.rag.test_promoted_retrieval import _FakeClient

POINTS = 6
TEXT = "Donepezil and amyloid plaque evidence, replica document {row}."


def payload(row: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    body = {"chunk_id": f"rc{row}", "doc_id": f"RPMC{row}", "source": f"RPMC{row}", "text": TEXT.format(row=row),
            "chunker_id": "whole-document@1.0.0", "doc_sha256": "0" * 64, "span_start": 0, "span_end": 50 + row,
            "section": "", "index_identity": "e" * 64, "row": row, "hybrid_identity": "h" * 64}
    assert set(body) == set(HYBRID_PAYLOAD_FIELDS)
    return {**body, **(overrides or {})}


def points(**first_payload: Any) -> list[models.PointStruct]:
    return [models.PointStruct(id=row, vector={"dense": [1.0, 0.1 * row],
                                               "bm25": models.SparseVector(indices=[0, 1 + row % 2],
                                                                           values=[1.0, 0.5 + row])},
                               payload=payload(row, first_payload if row == 0 else None))
            for row in range(POINTS)]


def build_image(root: Path, package: Any, *, rows: list[models.PointStruct] | None = None,
                identity: dict[str, Any] | None = None,
                create: Callable[[Any, str], None] | None = None) -> str:
    """Write an image copy under *root*. Returns the content digest of what it holds."""
    root.mkdir(parents=True, exist_ok=True)
    client = RealQdrantClient(path=str(root / "store"))
    contract = HybridCollectionContract(hybrid_identity="h" * 64, dense_identity="e" * 64, dimension=2)
    if create is None:
        create_hybrid_collection(client, package.collection, contract)
    else:
        create(client, package.collection)
    client.upsert(package.collection, points=rows if rows is not None else points())
    client.close()
    # Reopened, as the runtime sees it: the WRITING client re-normalises cosine vectors in memory, so
    # its digest is not the stored one.
    client = RealQdrantClient(path=str(root / "store"))
    try:
        digest = replica_identity.content_digest(client, package.collection)
    except replica_identity.ReplicaRefused:
        digest = "unbindable"
    client.close()
    (root / "store" / ".lock").unlink(missing_ok=True)
    (root / replica_identity.IDENTITY_FILE).write_text(json.dumps(identity or {
        "schema": replica_identity.IDENTITY_SCHEMA, "package_digest": package.digest,
        "collection": package.collection}), encoding="utf-8")
    return digest


class CloudDown(_FakeClient):
    """The cluster, unreachable: a deterministic fault, so no retry and no sleep."""

    def get_aliases(self) -> Any:
        raise ConnectionError("cluster suspended")


@contextlib.contextmanager
def replica_env(tmp_path: Path, *, client: Any | None = None, stage: bool = True, pin: str | None = "built",
                image: Callable[[Path, Any], str] | None = None) -> Iterator[SimpleNamespace]:
    """A reachable package whose cloud leg is *client* (default: down), with a replica configured.

    Yields ``(package, client, cache, mp, image, work, digest, opened, queried)``.
    """
    package = fake_package()
    image_root, work_root = tmp_path / "image" / "replica", tmp_path / "work"
    digest = (image or build_image)(image_root, package)
    with reachable_package(client if client is not None else CloudDown(package.collection), package=package) as r:
        mp = r.mp
        # A hermetic module replaces QdrantClient with a :memory: one; the replica needs its directory.
        mp.setattr("qdrant_client.QdrantClient", RealQdrantClient)
        opened: list[Any] = []
        queried: list[Any] = []

        def spying(path: Any = None, **kwargs: Any) -> Any:
            real = local_qdrant_client(path, **kwargs)
            query = real.query_points
            real.query_points = lambda **kw: queried.append(kw) or query(**kw)
            opened.append(SimpleNamespace(path=str(path), client=real))
            return real

        mp.setattr(replica, "local_qdrant_client", spying)
        mp.setenv(replica.IMAGE_PATH_ENV, str(image_root))
        mp.setenv(replica.WORK_PATH_ENV, str(work_root))
        mp.setattr(replica, "_writable", lambda path: False)  # C-8: POSIX only; proven in the built image
        mp.setattr(replica, "_handle", None)
        mp.setattr(replica, "_latched", False)
        mp.setattr(replica_identity, "EXPECTED_CONTENT_DIGEST", digest if pin == "built" else pin)
        mp.setattr(replica_identity, "EXPECTED_POINTS", POINTS)
        mp.setattr(replica_identity, "EXPECTED_DIMENSION", 2)
        mp.setattr(replica_identity, "pinned_model_revision", lambda: package.components["dense"]["model_revision"])
        mp.setattr(hybrid_leg, "_sleep", lambda seconds: None)
        try:
            if stage:
                replica.stage_replica()
            work = replica._paths()[1]  # type: ignore[index]
            yield SimpleNamespace(package=package, client=r.client, cache=r.cache, mp=mp, image=image_root, work=work,
                                  digest=digest, opened=opened, queried=queried)
        finally:
            replica._close_handle()
