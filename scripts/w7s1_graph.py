"""W7-S1 (S1G): build the provenance-clean graph candidate and check its provenance.

``build``   lexicon (pinned PrimeKG + MONDO) -> NER + dictionary extraction and linking over the 18,581
            passages -> typed nodes and sentence-evidenced edges -> identity; files into the artifact
            cache (graph/<identity[:12]>/), manifest to manifests/candidates/graph.w7s1.manifest.json
            with --write-manifest.
``check``   provenance over ALL edges: every evidence sentence lies in its passage and contains a
            linked mention of both endpoints (completeness, unsupported-edge rate).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

CACHE = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1"
MANIFEST = _REPO_ROOT / "manifests" / "candidates" / "graph.w7s1.manifest.json"
INPUTS = _REPO_ROOT / "manifests" / "candidates" / "w7s1.inputs.manifest.json"
FILES = ("mentions.jsonl.gz", "nodes.jsonl.gz", "edges.jsonl.gz")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_passages() -> list[dict[str, Any]]:
    return [json.loads(line) for line in (CACHE / "passages.jsonl").read_text(encoding="utf-8").splitlines()]


def load_lexicon() -> tuple[Any, dict[str, Any]]:
    from mao.rag.graph_w7s1.lexicon import build_lexicon

    inputs = json.loads(INPUTS.read_text(encoding="utf-8"))
    for key, entry in {**inputs["inputs"], **inputs["exports"]}.items():
        if _sha(CACHE / entry["file"]) != entry["sha256"]:
            raise SystemExit(f"input {key} does not verify; refusing")
    lexicon = build_lexicon(CACHE / inputs["inputs"]["primekg_nodes"]["file"], CACHE / inputs["inputs"]["mondo"]["file"])
    return lexicon, inputs


def _write_gz(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    # mtime=0: the gzip header carries no timestamp, so identical content gives identical bytes.
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for row in rows:
            gz.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))


def build(write_manifest: bool) -> dict[str, Any]:
    import spacy

    from mao.rag.graph_w7s1.build import BUILD_VERSION, build_graph
    from mao.rag.graph_w7s1.extract import EXTRACTOR_VERSION, NER_MODEL, extract, ner_model, ner_spans_for
    from mao.rag.graph_w7s1.lexicon import LEXICON_VERSION

    started = time.perf_counter()
    passages = load_passages()
    lexicon, inputs = load_lexicon()
    nlp = ner_model()
    spans = ner_spans_for(nlp, [p["text"] for p in passages])
    mentions = {p["chunk_id"]: extract(p["text"], lexicon, s) for p, s in zip(passages, spans, strict=True)}
    graph = build_graph(passages, mentions, {cid: e.label for cid, e in lexicon.labels.items()})
    pins = {
        "inputs": {k: v["sha256"] for k, v in {**inputs["inputs"], **inputs["exports"]}.items()},
        "lexicon": {"version": LEXICON_VERSION, "digest": lexicon.digest()},
        "extractor": {"version": EXTRACTOR_VERSION, "ner_model": NER_MODEL,
                      "ner_model_version": nlp.meta.get("version"), "spacy": spacy.__version__},
        "build": BUILD_VERSION,
    }
    identity = graph.identity(pins)
    out = CACHE / "graph" / identity[:12]
    out.mkdir(parents=True, exist_ok=True)
    _write_gz(out / "mentions.jsonl.gz", [{"chunk_id": p["chunk_id"], "doc_id": p["doc_id"], **m.as_dict()}
                                          for p in passages for m in mentions[p["chunk_id"]]])
    _write_gz(out / "nodes.jsonl.gz", graph.node_records())
    edge_records = graph.edge_records()
    _write_gz(out / "edges.jsonl.gz", edge_records)
    all_mentions = [m for ms in mentions.values() for m in ms]
    stats = {
        "passages": len(passages), "mentions": len(all_mentions),
        "linked_mentions": sum(1 for m in all_mentions if m.canonical_id),
        "ambiguous_mentions": sum(1 for m in all_mentions if m.ambiguous),
        "mentions_by_source": dict(Counter(m.source for m in all_mentions)),
        "nodes": len(graph.nodes), "nodes_by_type": dict(Counter(n["type"] for n in graph.nodes.values())),
        "edges": len(edge_records), "edges_by_type": dict(Counter(r["type"] for r in edge_records)),
        "edges_with_trigger": sum(1 for r in edge_records if r["trigger_labels"]),
        "evidence_locations": sum(len(v) for v in graph.edges.values()),
    }
    record = {"schema": "mao.w7s1.graph_manifest/1.0.0", "identity": identity, "pins": pins, "stats": stats,
              "files": {name: _sha(out / name) for name in FILES},
              "cache_dir": f"~/.cache/mao/artifacts/w7s1/graph/{identity[:12]}",
              "trust": "edges are evidence-location (co_mention) edges; trigger labels are lexical candidates, "
                       "never trusted relations; no external KB edge",
              "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "<unset>"),
              "build_seconds": round(time.perf_counter() - started, 1),
              "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat()}
    if write_manifest:
        MANIFEST.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return record


def load_graph() -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    """The built graph from the cache, refused unless its files hash to the committed manifest."""
    from mao.rag.graph_w7s1.build import Evidence, Graph

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = CACHE / "graph" / manifest["identity"][:12]
    for name, sha in manifest["files"].items():
        if _sha(out / name) != sha:
            raise SystemExit(f"{name} does not verify against the graph manifest")
    nodes = {r.pop("id"): r for r in map(json.loads, gzip.open(out / "nodes.jsonl.gz", "rt", encoding="utf-8"))}
    edges: dict[tuple[str, str], list[Any]] = {}
    for r in map(json.loads, gzip.open(out / "edges.jsonl.gz", "rt", encoding="utf-8")):
        edges[(r["source"], r["target"])] = [Evidence(e[0], e[1], e[2], e[3], tuple(e[4])) for e in r["evidence"]]
    mentions = [json.loads(line) for line in gzip.open(out / "mentions.jsonl.gz", "rt", encoding="utf-8")]
    entity_passages: dict[str, set[str]] = defaultdict(set)
    passage_doc = {p["chunk_id"]: p["doc_id"] for p in load_passages()}
    for m in mentions:
        if m["canonical_id"]:
            entity_passages[m["canonical_id"]].add(m["chunk_id"])
    return Graph(nodes, edges, dict(entity_passages), passage_doc), mentions, manifest


def check() -> dict[str, Any]:
    graph, mentions, manifest = load_graph()
    passages = {p["chunk_id"]: p for p in load_passages()}
    linked: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for m in mentions:
        if m["canonical_id"]:
            linked[m["chunk_id"]].append((m["start"], m["end"], m["canonical_id"]))
    complete = unsupported = total = 0
    for (a, b), evidence in graph.edges.items():
        ok_edge = bool(evidence)
        for e in evidence:
            total += 1
            passage = passages.get(e.chunk_id)
            if passage is None or passage["doc_id"] != e.doc_id or not (0 <= e.sentence_start < e.sentence_end <= len(passage["text"])):
                ok_edge = False
                continue
            in_sentence = {cid for s, t, cid in linked.get(e.chunk_id, []) if e.sentence_start <= s and t <= e.sentence_end}
            if not {a, b} <= in_sentence:
                unsupported += 1
                ok_edge = False
        complete += ok_edge
    n = len(graph.edges)
    return {"identity": manifest["identity"], "edges": n, "evidence_locations": total,
            "provenance_completeness": complete / n if n else 1.0,
            "unsupported_evidence_locations": unsupported,
            "unsupported_edge_rate": (n - complete) / n if n else 0.0}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("build", "check"))
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args(argv)
    result = build(args.write_manifest) if args.step == "build" else check()
    print(json.dumps({k: v for k, v in result.items() if k != "pins"}, indent=1, sort_keys=True)[:4000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
