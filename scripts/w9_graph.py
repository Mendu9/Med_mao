"""W9 / R_GRAPH: one bounded rebuild of the GraphRAG candidate (mao.rag.graph_w9) and its evaluation.

``build``       pinned W7-S1 inputs -> W9 lexicon -> per-document extraction/linking -> relation-typed graph ->
                identity; files to ~/.cache/mao/artifacts/w9/graph/<id12>/, manifest to
                reports/w9/residuals/graph/manifest.json (``--write-manifest``).
``rebuild``     a second, independent build in a fresh process with another PYTHONHASHSEED; byte-identical?
``check``       provenance over ALL edges (W7-S1 rule): every evidence sentence lies in its passage and holds a
                linked mention of both endpoints.
``ner``         NER / linking against the W7-S1 independent gold (scripts.w7s1_components.ner, reused).
``edge-sample`` a seeded, type-stratified sample of 150 edges for the BLIND edge-precision judge.
``edge-score``  judged edge precision overall / per type / per traversed relation (Wilson 95% CIs).
``paths``       path coverage of the W9 relation questions (funnel, W7-S1 METRICS rule).
``lists``       arms D (1-hop) and E (bounded 2-hop) over graph_w9 fused with A by weighted RRF, seeds from the
                graph_w9 linker on the QUESTION text only, for --set w9|w7s1.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w9_common import OUT, w7s1_set, w9_set, write_json  # noqa: E402

W7S1_CACHE = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1"
CACHE = Path.home() / ".cache" / "mao" / "artifacts" / "w9" / "graph"
DIR = OUT / "graph"
MANIFEST = DIR / "manifest.json"
INPUTS = _REPO_ROOT / "manifests" / "candidates" / "w7s1.inputs.manifest.json"
FILES = ("mentions.jsonl.gz", "nodes.jsonl.gz", "edges.jsonl.gz")
EDGE_SAMPLE_K = 150
SEED = 20261003


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_passages() -> list[dict[str, Any]]:
    return [json.loads(line) for line in (W7S1_CACHE / "passages.jsonl").read_text(encoding="utf-8").splitlines()]


def load_lexicon() -> tuple[Any, dict[str, Any]]:
    from mao.rag.graph_w9.lexicon import build_lexicon

    inputs = json.loads(INPUTS.read_text(encoding="utf-8"))
    for key, entry in {**inputs["inputs"], **inputs["exports"]}.items():
        if _sha(W7S1_CACHE / entry["file"]) != entry["sha256"]:
            raise SystemExit(f"input {key} does not verify; refusing")
    return build_lexicon(W7S1_CACHE / inputs["inputs"]["primekg_nodes"]["file"],
                         W7S1_CACHE / inputs["inputs"]["mondo"]["file"]), inputs


def _write_gz(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for row in rows:
            gz.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))


def build(write_manifest: bool, out_root: Path = CACHE) -> dict[str, Any]:
    import spacy

    from mao.rag.graph_w9.build import BUILD_VERSION, MAX_DIGIT_SHARE, MAX_GAP_TOKENS, build_graph
    from mao.rag.graph_w9.extract import EXTRACTOR_VERSION, NER_MODEL, extract_document, ner_model, ner_spans_for
    from mao.rag.graph_w9.lexicon import LEXICON_VERSION

    started = time.perf_counter()
    passages = load_passages()
    lexicon, inputs = load_lexicon()
    nlp = ner_model()
    spans = dict(zip([p["chunk_id"] for p in passages], ner_spans_for(nlp, [p["text"] for p in passages]),
                     strict=True))
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in passages:
        by_doc[p["doc_id"]].append(p)
    mentions: dict[str, list[Any]] = {}
    for doc in sorted(by_doc):
        mentions.update(extract_document(by_doc[doc], lexicon, spans))
    graph = build_graph(passages, mentions, {cid: e.label for cid, e in lexicon.labels.items()})
    pins = {"inputs": {k: v["sha256"] for k, v in {**inputs["inputs"], **inputs["exports"]}.items()},
            "lexicon": {"version": LEXICON_VERSION, "digest": lexicon.digest()},
            "extractor": {"version": EXTRACTOR_VERSION, "ner_model": NER_MODEL,
                          "ner_model_version": nlp.meta.get("version"), "spacy": spacy.__version__},
            "build": {"version": BUILD_VERSION, "max_gap_tokens": MAX_GAP_TOKENS, "max_digit_share": MAX_DIGIT_SHARE}}
    identity = graph.identity(pins)
    out = out_root / identity[:12]
    out.mkdir(parents=True, exist_ok=True)
    _write_gz(out / "mentions.jsonl.gz", [{"chunk_id": p["chunk_id"], "doc_id": p["doc_id"], **m.as_dict()}
                                          for p in passages for m in mentions[p["chunk_id"]]])
    _write_gz(out / "nodes.jsonl.gz", graph.node_records())
    edge_records = graph.edge_records()
    _write_gz(out / "edges.jsonl.gz", edge_records)
    allm = [m for ms in mentions.values() for m in ms]
    stats = {"passages": len(passages), "documents": len(by_doc), "mentions": len(allm),
             "linked_mentions": sum(1 for m in allm if m.canonical_id),
             "ambiguous_mentions": sum(1 for m in allm if m.ambiguous),
             "mentions_by_source": dict(Counter(m.source for m in allm)),
             "nodes": len(graph.nodes), "nodes_by_type": dict(Counter(n["type"] for n in graph.nodes.values())),
             "edges": len(edge_records), "edges_by_type": dict(Counter(r["type"] for r in edge_records)),
             "edges_by_relation": dict(Counter(r["relation"] for r in edge_records)),
             "evidence_locations": sum(len(v) for v in graph.edges.values())}
    record = {"schema": "mao.w9.graph_manifest/1.0.0", "identity": identity, "pins": pins, "stats": stats,
              "files": {name: _sha(out / name) for name in FILES},
              "cache_dir": f"~/.cache/mao/artifacts/w9/graph/{identity[:12]}",
              "trust": "relation edges are lexical-trigger candidates with sentence evidence; never trusted "
                       "clinical assertions; no external KB edge; off the request path",
              "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "<unset>"),
              "build_seconds_untimed_trace": round(time.perf_counter() - started, 1)}
    if write_manifest:
        write_json(MANIFEST, record)
    return record


def rebuild() -> dict[str, Any]:
    """Second build in a fresh process (different hash seed) into a scratch root; compare identity and files."""
    first = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scratch = CACHE.parent / "graph_rebuild"
    env = {**os.environ, "PYTHONHASHSEED": "4242"}
    code = ("import json,sys; sys.path.insert(0, r'%s'); from pathlib import Path; from scripts.w9_graph import build; "
            "r=build(False, Path(r'%s')); print(json.dumps({'identity': r['identity'], 'files': r['files']}))"
            % (_REPO_ROOT, scratch))
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    second = json.loads(proc.stdout.strip().splitlines()[-1])
    result = {"first": {"identity": first["identity"], "files": first["files"], "PYTHONHASHSEED": first["PYTHONHASHSEED"]},
              "second": {**second, "PYTHONHASHSEED": "4242"},
              "byte_identical": first["identity"] == second["identity"] and first["files"] == second["files"]}
    write_json(DIR / "rebuild.json", result)
    return result


def load_graph() -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    from mao.rag.graph_w7s1.build import Evidence
    from mao.rag.graph_w9.build import RelationGraph

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = CACHE / manifest["identity"][:12]
    for name, sha in manifest["files"].items():
        if _sha(out / name) != sha:
            raise SystemExit(f"{name} does not verify against the graph manifest")
    nodes = {r.pop("id"): r for r in map(json.loads, gzip.open(out / "nodes.jsonl.gz", "rt", encoding="utf-8"))}
    edges: dict[tuple[str, str], list[Any]] = {}
    for r in map(json.loads, gzip.open(out / "edges.jsonl.gz", "rt", encoding="utf-8")):
        edges[(r["source"], r["target"])] = [Evidence(e[0], e[1], e[2], e[3], tuple(e[4])) for e in r["evidence"]]
    mentions = [json.loads(line) for line in gzip.open(out / "mentions.jsonl.gz", "rt", encoding="utf-8")]
    entity_passages: dict[str, set[str]] = defaultdict(set)
    for m in mentions:
        if m["canonical_id"]:
            entity_passages[m["canonical_id"]].add(m["chunk_id"])
    passage_doc = {p["chunk_id"]: p["doc_id"] for p in load_passages()}
    return RelationGraph(nodes, edges, dict(entity_passages), passage_doc), mentions, manifest


def check() -> dict[str, Any]:
    graph, mentions, manifest = load_graph()
    passages = {p["chunk_id"]: p for p in load_passages()}
    linked: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for m in mentions:
        if m["canonical_id"]:
            linked[m["chunk_id"]].append((m["start"], m["end"], m["canonical_id"]))
    complete = unsupported = total = 0
    for (a, b), evidence in graph.edges.items():
        ok = bool(evidence)
        for e in evidence:
            total += 1
            p = passages.get(e.chunk_id)
            if p is None or p["doc_id"] != e.doc_id or not (0 <= e.sentence_start < e.sentence_end <= len(p["text"])):
                ok = False
                continue
            inside = {cid for s, t, cid in linked.get(e.chunk_id, []) if e.sentence_start <= s and t <= e.sentence_end}
            if not {a, b} <= inside:
                unsupported += 1
                ok = False
        complete += ok
    n = len(graph.edges)
    result = {"identity": manifest["identity"], "edges": n, "evidence_locations": total,
              "provenance_completeness": complete / n if n else 1.0, "unsupported_evidence_locations": unsupported,
              "unsupported_edges": n - complete}
    write_json(DIR / "provenance.json", result)
    return result


def ner() -> dict[str, Any]:
    from scripts.w7s1_components import ner as w7s1_ner

    _, mentions, manifest = load_graph()
    lexicon, _ = load_lexicon()
    passages = {p["chunk_id"]: p for p in load_passages()}
    result = {"graph_identity": manifest["identity"], "gold": "reports/w7s1/evalset/drafts/ner_N1.jsonl (W7-S1)",
              **w7s1_ner(mentions, passages, set(lexicon.labels))}
    write_json(DIR / "ner_linking_evaluation.json", result)
    return {k: result[k] for k in ("exact", "overlap", "linking")}


def edge_sample() -> dict[str, Any]:
    import random

    graph, _, manifest = load_graph()
    passages = {p["chunk_id"]: p for p in load_passages()}
    rng = random.Random(SEED)
    by_type: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (a, b) in sorted(graph.edges):
        by_type["~".join(sorted((graph.nodes[a]["type"], graph.nodes[b]["type"])))].append((a, b))
    total = sum(len(v) for v in by_type.values())
    sample = []
    for edge_type in sorted(by_type):
        keys = by_type[edge_type]
        take = max(3, round(EDGE_SAMPLE_K * len(keys) / total))
        for a, b in rng.sample(keys, min(take, len(keys))):
            ev = sorted(graph.edges[(a, b)], key=lambda e: (e.doc_id, e.chunk_id, e.sentence_start))
            e = ev[rng.randrange(len(ev))]
            sample.append({"edge_id": f"{a}|{b}", "type": edge_type, "relation": "+".join(e.triggers),
                           "entity_a": {"id": a, "label": graph.nodes[a].get("label", "")},
                           "entity_b": {"id": b, "label": graph.nodes[b].get("label", "")},
                           "chunk_id": e.chunk_id, "sentence": passages[e.chunk_id]["text"][e.sentence_start:e.sentence_end]})
    write_json(DIR / "edge_sample.json", {"graph_identity": manifest["identity"], "seed": SEED, "edges": sample})
    return {"sampled": len(sample), "by_type": dict(Counter(s["type"] for s in sample))}


def edge_score() -> dict[str, Any]:
    from scripts.w7s1_components import edge_score as w7s1_edge_score
    from scripts.w7s1_components import wilson

    sample = json.loads((DIR / "edge_sample.json").read_text(encoding="utf-8"))
    verdicts = [json.loads(line) for line in (DIR / "edge_judgments.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
    result = {"graph_identity": sample["graph_identity"], **w7s1_edge_score(sample["edges"], verdicts)}
    by_rel: dict[str, list[str]] = defaultdict(list)
    vmap = {v["edge_id"]: v["verdict"] for v in verdicts}
    for s in sample["edges"]:
        if s["edge_id"] in vmap:
            for rel in s["relation"].split("+"):
                by_rel[rel].append(vmap[s["edge_id"]])
    result["by_relation"] = {r: {"n": len(v), "supported": v.count("supported"),
                                 "ci95": [round(x, 4) for x in wilson(v.count("supported"), len(v))]}
                             for r, v in sorted(by_rel.items())}
    result["judged"] = len(vmap)
    write_json(DIR / "edge_precision.json", result)
    return result


class W9Linker:
    """graph_w9's own extractor + linker applied to a question (the same pipeline as the passages)."""

    def __init__(self) -> None:
        from mao.rag.graph_w9.extract import ner_model

        self.lexicon, _ = load_lexicon()
        self.nlp = ner_model()

    def link(self, text: str) -> list[str]:
        from mao.rag.graph_w9.extract import extract_document

        doc = self.nlp(text)
        spans = {"q": [(e.start_char, e.end_char, e.label_) for e in doc.ents]}
        mentions = extract_document([{"chunk_id": "q", "text": text, "section": "question"}], self.lexicon, spans)
        return sorted(dict.fromkeys(m.canonical_id for m in mentions["q"] if m.canonical_id))


def paths() -> dict[str, Any]:
    from scripts.w7s1_components import path_coverage

    graph, _, manifest = load_graph()
    data = w9_set()
    full = {"graph_identity": manifest["identity"], "evalset_sha256": data["evalset_sha256"],
            **path_coverage(graph, data["questions"], W9Linker().link)}
    write_json(DIR / "path_coverage.json", full)
    return {k: full[k] for k in ("all", "by_split")}


def lists(set_name: str) -> dict[str, Any]:
    from mao.rag.graph_w7s1.expand import GraphIndex, expand, rrf_fuse
    from scripts.w9_rules import ARMC_WEIGHTS

    graph, _, manifest = load_graph()
    index = GraphIndex(graph)
    linker = W9Linker()
    base = json.loads((OUT / "lists" / f"{set_name}.json").read_text(encoding="utf-8"))
    rows: dict[str, Any] = {}
    questions = (w9_set() if set_name == "w9" else w7s1_set())["questions"]
    for q in questions:
        a_docs = base["questions"][q["question_id"]]["A"]
        seeds = linker.link(q["question"])
        row: dict[str, Any] = {"seeds": seeds}
        for arm, mode in (("D", "hop1"), ("E", "hop2")):
            ex = expand(index, seeds, mode)
            row[f"{arm}_expansion"] = {"hop1": list(ex.hop1), "hop2": list(ex.hop2), "n_documents": len(ex.documents),
                                       "provenance": {d: list(v)[:10] for d, v in list(ex.provenance.items())[:50]}}
            for w in ARMC_WEIGHTS:
                row[f"{arm}@{w}"] = rrf_fuse(a_docs, ex.documents, weight=w)[:100]
        rows[q["question_id"]] = row
    payload = {"schema": "mao.w9.graph_lists/1.0.0", "set": set_name, "evalset_sha256": base["evalset_sha256"],
               "graph_identity": manifest["identity"], "weights": list(ARMC_WEIGHTS), "questions": rows,
               "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "<unset>")}
    write_json(OUT / "lists" / f"{set_name}_graph.json", payload)
    return {"set": set_name, "questions": len(rows), "with_seeds": sum(1 for r in rows.values() if r["seeds"])}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("build", "rebuild", "check", "ner", "edge-sample", "edge-score", "paths",
                                         "lists"))
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--set", choices=("w9", "w7s1"), default="w9")
    args = parser.parse_args(argv)
    steps = {"build": lambda: {k: v for k, v in build(args.write_manifest).items() if k != "pins"},
             "rebuild": rebuild, "check": check, "ner": ner, "edge-sample": edge_sample, "edge-score": edge_score,
             "paths": paths, "lists": lambda: lists(args.set)}
    print(json.dumps(steps[args.step](), indent=1, sort_keys=True, default=str)[:5000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
