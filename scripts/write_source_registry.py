"""Generate the R7 source registry from the PMC text tree, before it leaves Git.

    python -m scripts.write_source_registry --text-root mao/rag/data/pmc
    python -m scripts.write_source_registry --check          # verify, write nothing

Three inputs, none of them new:

* ``mao/data/pmc_manifest.json`` — the id list, already the corpus's id list;
* the pinned corpus artifact's ``provenance.json`` — the authoritative NCBI
  licence metadata :mod:`mao.corpus.provenance` defines. Resolved through the
  pin, so the licences in the registry are the reviewed ones;
* the ``.txt`` files themselves — for the one field neither of the above carries,
  the SHA-256 of the source text.

**Build-time only, and expected to be run rarely.** After the text leaves Git a
fresh clone cannot re-run this, which is correct: the registry is the committed
record of what the text WAS, and regenerating it is something you do when
preparing a new corpus version with the sources locally present.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mao.corpus.registry import (
    SOURCE_REGISTRY_PATH,
    SOURCE_REGISTRY_SCHEMA,
    load_source_registry,
    parse_source_registry,
)
from mao.corpus.source import resolve_corpus_artifact

logger = logging.getLogger("write_source_registry")

REPO = Path(__file__).resolve().parents[1]
PMC_MANIFEST = REPO / "mao" / "data" / "pmc_manifest.json"
PROVENANCE_FILE = "provenance.json"

#: Recorded when the pinned provenance has no licence for a candidate. An empty
#: string would read as "no restrictions"; this reads as what it is.
UNKNOWN_LICENSE = "UNKNOWN"


def _licences(cache_root: str | Path | None) -> dict[str, str]:
    """``pmcid -> license_id`` from the pinned corpus artifact's provenance."""
    resolved = resolve_corpus_artifact(cache_root=cache_root)
    payload = json.loads(Path(resolved.file(PROVENANCE_FILE)).read_text(encoding="utf-8"))
    return {
        pmcid: (record.get("license_id") or UNKNOWN_LICENSE)
        for pmcid, record in payload["documents"].items()
    }


def build_registry(text_root: Path, cache_root: str | Path | None = None) -> dict[str, Any]:
    """The registry payload, derived from the id list, the pin and the text."""
    candidates = json.loads(PMC_MANIFEST.read_text(encoding="utf-8"))
    licences = _licences(cache_root)
    logger.info("id list: %d candidates; pinned provenance: %d licences",
                len(candidates), len(licences))

    rows: list[dict[str, Any]] = []
    absent: list[str] = []
    for entry in candidates:
        doc_id = entry["pmcid"]
        category = entry["category"]
        location = text_root / category / f"{doc_id}.txt"
        if not location.is_file():
            absent.append(doc_id)
            continue
        raw = location.read_bytes()
        rows.append({
            "doc_id": doc_id,
            "source_url": entry.get("pmc_url")
            or f"https://www.ncbi.nlm.nih.gov/pmc/articles/{doc_id}/",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "license_id": licences.get(doc_id, UNKNOWN_LICENSE),
            "category": category,
            "bytes": len(raw),
            "char_count": len(raw.decode("utf-8", errors="replace")),
        })

    if absent:
        logger.warning("%d candidate(s) had no text under %s, e.g. %s",
                       len(absent), text_root, absent[:5])
    if not rows:
        raise SystemExit(
            f"no source text found under {text_root}. The registry records what the text "
            "WAS; generating it from nothing would record an empty corpus as the truth."
        )

    rows.sort(key=lambda row: str(row["doc_id"]))
    return {
        "schema": SOURCE_REGISTRY_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "id_list": "mao/data/pmc_manifest.json",
        "license_source": "pinned corpus artifact provenance.json",
        "notes": (
            "The source text these rows describe is deliberately NOT in Git "
            "(corpus_scaling_contract V2; 00_RULES 'Repository Data and Artifact Rules'). "
            "Each row carries the sha256 of the text so a re-fetch can be verified rather "
            "than trusted. Set MAO_PMC_TEXT_ROOT to a root holding <category>/<doc_id>.txt."
        ),
        "documents": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0] or None)
    parser.add_argument("--text-root", default="mao/rag/data/pmc")
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--check", action="store_true",
                        help="verify the committed registry against the text; write nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    root = Path(args.text_root)
    if not root.is_dir():
        logger.error("text root %s does not exist", root)
        return 2

    payload = build_registry(root, args.cache_root)
    parse_source_registry(payload)  # never write something that will not parse

    if args.check:
        committed = load_source_registry()
        fresh = parse_source_registry(payload)
        drifted = sorted(
            doc_id for doc_id, record in fresh.records.items()
            if committed.get(doc_id) is None or committed.records[doc_id].sha256 != record.sha256
        )
        if drifted:
            logger.error("%d document(s) disagree with the committed registry: %s",
                         len(drifted), drifted[:10])
            return 1
        logger.info("registry is current: %d documents verified", len(fresh))
        return 0

    SOURCE_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_REGISTRY_PATH.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("wrote %s (%d documents, %.1f KB)", SOURCE_REGISTRY_PATH,
                len(payload["documents"]), SOURCE_REGISTRY_PATH.stat().st_size / 1024)
    return 0


if __name__ == "__main__":  # pragma: no cover - entry point
    sys.exit(main())
