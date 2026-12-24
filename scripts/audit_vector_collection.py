"""P2-7: read-only audit of a vector collection against the identity its manifest declares.

Run from the PRIMARY checkout for the served collection (R-52: only the primary
addresses ``mao_knowledge``). Reads payloads and config; fetches no vectors and
writes nothing. The report states, with counts, whether the collection is the
index ``manifests/index.manifest.json`` describes.

Usage::

    python -m scripts.audit_vector_collection --out reports/w5/vector/served_collection_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from mao.artifacts.index_manifest import shipped_index_manifest  # noqa: E402
from mao.rag.vector_store import QDRANT, build_qdrant_client, collection_name, describe_target  # noqa: E402
from mao.rag.vector_topology import CollectionContract, audit_collection, compare_config  # noqa: E402

DEFAULT_OUT = _REPO_ROOT / "reports" / "w5" / "vector" / "served_collection_audit.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    from mao.core.workspace import describe_workspace
    from mao.corpus.source import load_corpus_documents

    def refuse(**kwargs: object) -> None:
        raise RuntimeError(f"attempted to download the corpus ({kwargs})")

    manifest = shipped_index_manifest("vector")
    chunk = shipped_index_manifest("chunk")
    admitted = [d.pmcid for d in load_corpus_documents(fetch=refuse)]
    name = collection_name(QDRANT)
    client = build_qdrant_client()
    declared = {
        "manifest_id": manifest.manifest_id,
        "chunker_id": manifest.chunker_id,
        "corpus_revision": manifest.source.revision,
        "model_id": manifest.model.model_id if manifest.model else None,
        "model_revision": manifest.model.revision if manifest.model else None,
        "dimension": manifest.model.dimension if manifest.model else None,
        "chunk_items": chunk.output.item_count,
        "documents_admitted": len(admitted),
    }
    audit = audit_collection(client, name, admitted_doc_ids=admitted, declared=declared)
    # the incumbent topology, compared with the contract a replay declares
    contract = CollectionContract(identity_digest="0" * 64, dimension=declared["dimension"] or 0)
    mismatches, unreported = compare_config(contract, audit["observed_config"])
    report = {
        "schema": "mao.reports.w5.collection_audit/1.0.0",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "task": "MAO-P2-W5B B2 served-collection audit (read-only; no write, no vectors fetched)",
        "target": str(describe_target(QDRANT)).split(" @ ")[0],
        "workspace": str(describe_workspace()),
        "topology_vs_contract": {"mismatches": mismatches, "unreported": unreported,
                                 "note": "payload indexes differ by design: the served collection indexes "
                                         "entities/domain (legacy payload), a replay indexes doc_id/index_identity"},
        **audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                        encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("points", "distinct_documents", "documents_in_pinned_corpus",
                                             "c2_chunk_id_points", "matches_declared_identity", "findings")}, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
