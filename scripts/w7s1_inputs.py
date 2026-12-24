"""W7-S1 (S10): pinned evaluation/graph inputs and the passage export, into the artifact cache.

``fetch``   PrimeKG v2.1 ``nodes.tab`` (Dataverse datafile 6180617, md5 pinned, CC0 1.0) and MONDO
            release v2026-09-01 ``mondo.obo`` (CC-BY-4.0); verified, sha256 recorded.
``export``  the 18,581 section-aware@1.0.0 passages (doc_id, chunk_id, section, span, text) and the
            584 document titles, each passage cut from the canonical document text (doc_sha256
            verified) - Corpus V1 text stays out of Git.
``verify``  re-hash everything against ``manifests/candidates/w7s1.inputs.manifest.json``.

Build-time only; nothing here is reachable from the request path (R-18).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

CACHE = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1"
MANIFEST = _REPO_ROOT / "manifests" / "candidates" / "w7s1.inputs.manifest.json"
SECTION_AWARE = "dx_9b2c6e5ac06763af7fd410fd572c1412eed1fa4532b367d1a1912131e4112c85"
SECTION_AWARE_DIGEST = "6d32d5e29f69ce82c2e91873becc316d56d9d20fec99834d106a87472a236e44"

SOURCES: dict[str, dict[str, Any]] = {
    "primekg_nodes": {
        "url": "https://dataverse.harvard.edu/api/access/datafile/6180617?format=original",
        "file": "primekg_nodes.tab",
        "md5": "7f9ab4109c54049e819ecd14e15a6038",
        "version": "PrimeKG doi:10.7910/DVN/IXA7BM v2.1, datafile 6180617 (nodes.tab)",
        "license": "CC0 1.0 (Dataverse dataset record, read 2026-09-26)",
    },
    "mondo": {
        "url": "https://github.com/monarch-initiative/mondo/releases/download/v2026-09-01/mondo.obo",
        "file": "mondo-v2026-09-01.obo",
        "version": "MONDO release v2026-09-01",
        "license": "CC-BY-4.0 (https://github.com/monarch-initiative/mondo/blob/master/LICENSE)",
    },
}


def _hash(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {
        "schema": "mao.w7s1.inputs/1.0.0", "cache": "~/.cache/mao/artifacts/w7s1", "inputs": {}}


def _save_manifest(manifest: dict[str, Any]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def fetch() -> dict[str, Any]:
    manifest = _load_manifest()
    CACHE.mkdir(parents=True, exist_ok=True)
    for key, source in SOURCES.items():
        target = CACHE / source["file"]
        if not target.exists():
            tmp = target.with_suffix(target.suffix + ".part")
            request = urllib.request.Request(source["url"], headers={"User-Agent": "mao-w7s1-inputs/1.0"})
            with urllib.request.urlopen(request, timeout=600) as response, tmp.open("wb") as out:  # noqa: S310
                for block in iter(lambda: response.read(1 << 20), b""):
                    out.write(block)
            tmp.replace(target)
        if "md5" in source and _hash(target, "md5") != source["md5"]:
            target.unlink()
            raise SystemExit(f"{key}: md5 mismatch against the pinned {source['md5']}; refused and deleted")
        sha = _hash(target, "sha256")
        pinned = manifest["inputs"].get(key, {}).get("sha256")
        if pinned is not None and pinned != sha:
            raise SystemExit(f"{key}: sha256 {sha} is not the pinned {pinned}")
        manifest["inputs"][key] = {**{k: v for k, v in source.items() if k != "url"}, "url": source["url"],
                                   "sha256": sha, "bytes": target.stat().st_size}
    _save_manifest(manifest)
    return manifest


def export() -> dict[str, Any]:
    from mao.artifacts.index_manifest import digest_of_items
    from mao.rag.dense_index import load_artifact
    from scripts.run_sparse_benchmark import load_whole_document_corpus

    artifact = load_artifact(Path.home() / ".cache" / "mao" / "artifacts" / "mao-dense" / SECTION_AWARE)
    if artifact.identity.chunks.chunk_digest != SECTION_AWARE_DIGEST:
        raise SystemExit("section-aware artifact chunk digest moved; refusing")
    corpus = load_whole_document_corpus()
    text_of = dict(zip(corpus.doc_ids, corpus.texts, strict=True))
    CACHE.mkdir(parents=True, exist_ok=True)
    passages = CACHE / "passages.jsonl"
    with passages.open("w", encoding="utf-8", newline="\n") as out:
        for ref in artifact.refs:
            out.write(json.dumps({"chunk_id": ref.chunk_id, "doc_id": ref.doc_id, "section": ref.section,
                                  "span": list(ref.span), "text": ref.text_from(text_of[ref.doc_id])},
                                 ensure_ascii=False) + "\n")
    if digest_of_items(tuple(sorted(r.chunk_id for r in artifact.refs))) != SECTION_AWARE_DIGEST:
        raise SystemExit("exported chunk ids do not re-derive the section-aware digest")
    sparse = json.loads((_REPO_ROOT / "mao" / "data" / "corpus_v1_sparse.json").read_text(encoding="utf-8"))
    titles = CACHE / "titles.tsv"
    with titles.open("w", encoding="utf-8", newline="\n") as out:
        for meta in sparse["metadata"]:
            out.write(f"{meta['doc_id']}\t{' '.join(str(meta.get('title', '')).split())}\n")
    manifest = _load_manifest()
    manifest["exports"] = {
        "passages": {"file": "passages.jsonl", "sha256": _hash(passages, "sha256"), "rows": artifact.n_rows,
                     "chunk_ids_digest": SECTION_AWARE_DIGEST, "chunker_id": artifact.identity.chunks.chunker_id},
        "titles": {"file": "titles.tsv", "sha256": _hash(titles, "sha256"), "rows": len(sparse["metadata"])},
    }
    manifest["generated_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    _save_manifest(manifest)
    return manifest


def verify() -> dict[str, Any]:
    manifest = _load_manifest()
    problems = []
    for key, entry in {**manifest["inputs"], **manifest.get("exports", {})}.items():
        path = CACHE / entry["file"]
        if not path.exists() or _hash(path, "sha256") != entry["sha256"]:
            problems.append(key)
    if problems:
        raise SystemExit(f"inputs do not verify: {problems}")
    return {"verified": sorted({**manifest["inputs"], **manifest.get("exports", {})})}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fetch", "export", "verify"))
    args = parser.parse_args(argv)
    result = {"fetch": fetch, "export": export, "verify": verify}[args.step]()
    print(json.dumps(result, indent=1, sort_keys=True)[:3000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
