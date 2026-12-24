"""Build the in-image copy of the promoted retrieval package (D-03 HA, tier 2). Offline: no cluster.

    python -m scripts.build_retrieval_replica                 # writes build/retrieval_replica
    python -m scripts.build_retrieval_replica --output DIR

The inputs are the package's own (the pinned corpus and dense artifact), replayed into a Qdrant
local-mode store by the code that built the cluster's collection. The result is checked exactly as
the running process will check it, then written with ``replica_identity.json``. It refuses rather
than emit a store that is not the package, does not match a pinned digest, or is over the size
budget, and it never overwrites an existing output.

The printed content digest is NOT a pin: run ``scripts.check_replica_equivalence --pass gate`` first.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from mao.rag.retrieval.replica import STORE_DIR  # noqa: E402
from mao.rag.retrieval.replica_identity import IDENTITY_FILE, IDENTITY_SCHEMA  # noqa: E402

DEFAULT_OUTPUT = _REPO_ROOT / "build" / "retrieval_replica"
#: The store measured 2026-12-10 (584 documents) and the budget frozen from it: plus 25% (design s.8).
MEASURED_SIZE_BYTES = 41_030_852
REPLICA_SIZE_BUDGET_BYTES = MEASURED_SIZE_BYTES * 5 // 4


def size_of(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def require_within_budget(root: Path) -> int:
    """The size of *root* in bytes, or ``SystemExit``: a larger corpus is the owner's D-07 decision."""
    size = size_of(root)
    if size > REPLICA_SIZE_BUDGET_BYTES:
        raise SystemExit(f"replica is {size} bytes, over the budget of {REPLICA_SIZE_BUDGET_BYTES}; refusing")
    return size


def built_with() -> dict[str, str]:
    """What the digest's float32 normalisation could depend on (T-26)."""
    return {"numpy": importlib.metadata.version("numpy"), "qdrant_client": importlib.metadata.version("qdrant-client"),
            "python": platform.python_version(), "platform": f"{platform.system()}-{platform.machine()}"}


def environment_differs() -> list[str]:
    """How this environment differs from the image's lock. Empty in the image; build and gate 3 belong there."""
    lock = (_REPO_ROOT / "requirements.lock.txt").read_text(encoding="utf-8")
    here = built_with()
    pins = {name: re.search(rf"^{name}==(\S+)", lock, flags=re.MULTILINE) for name in ("numpy", "qdrant-client")}
    out = [f"{name} {here[name.replace('-', '_')]} here, {pin.group(1) if pin else 'absent'} in the lock"
           for name, pin in pins.items() if not pin or pin.group(1) != here[name.replace("-", "_")]]
    if not here["python"].startswith("3.12."):
        out.append(f"python {here['python']} here, 3.12 in the image")
    return out


def _fill(store: Path, package: Any) -> None:
    from mao.rag.local_qdrant import local_qdrant_client
    from mao.rag.vector_topology import hybrid_collection_name, replay_hybrid
    from scripts.promote_retrieval_package import hybrid_inputs

    artifact, _, identity, vectors, text_for = hybrid_inputs()
    name = hybrid_collection_name(identity.digest, base="mao_knowledge")
    if name != package.collection:
        raise SystemExit(f"re-derived collection {name} is not the package's {package.collection}; refusing")
    client = local_qdrant_client(store)
    try:
        replay_hybrid(artifact, identity.digest, vectors, client, name, text_for, sample=artifact.n_rows)
    finally:
        client.close()


def _seal(root: Path, package: Any) -> dict[str, Any]:
    """Verify the store as the runtime would, reopened, and write the identity file beside it."""
    from mao.core.config import cfg
    from mao.rag.embedder import pinned_model_revision
    from mao.rag.local_qdrant import local_qdrant_client
    from mao.rag.retrieval.replica_identity import EXPECTED_POINTS, verify_replica

    identity: dict[str, Any] = {
        "schema": IDENTITY_SCHEMA, "package_digest": package.digest, "collection": package.collection,
        "points_count": EXPECTED_POINTS, "vocabulary_sha256": package.sparse_parameters.get("vocabulary_sha256"),
        "embedder": {"model_id": cfg.embed_model, "revision": pinned_model_revision()}, "built_with": built_with()}
    client = local_qdrant_client(root / STORE_DIR)
    try:
        identity["content_digest"] = verify_replica(client, package, identity, require_pinned_digest=False)
    finally:
        client.close()
    (root / STORE_DIR / ".lock").unlink(missing_ok=True)
    (root / IDENTITY_FILE).write_text(json.dumps(identity, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                      newline="\n")
    return identity


def build(output: Path) -> dict[str, Any]:
    """Build the replica at *output*. Nothing is left there unless every check passed."""
    from mao.rag.retrieval.pipeline import promoted_package

    if output.exists():
        raise SystemExit(f"{output} already exists; remove it to rebuild")
    output.parent.mkdir(parents=True, exist_ok=True)
    package = promoted_package()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f"{output.name}.building-",
                                     ignore_cleanup_errors=True) as scratch:
        root = Path(scratch) / "replica"
        root.mkdir()
        _fill(root / STORE_DIR, package)
        identity = _seal(root, package)
        size = require_within_budget(root)
        os.replace(root, output)
    return {**identity, "size_bytes": size, "budget_bytes": REPLICA_SIZE_BUDGET_BYTES}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    for difference in environment_differs():
        print(f"WARNING: not the image's environment: {difference}", file=sys.stderr)
    print(json.dumps(build(parser.parse_args(argv).output), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - operator entry point
    raise SystemExit(main())
