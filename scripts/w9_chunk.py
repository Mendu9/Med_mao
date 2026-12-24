"""W9 / R_CHUNK: passage-level arms and the assigned retrieval residuals, on the W9 and W7-S1 sets.

``passage-lists``  arm P = section-aware@1.0.0 passages (the pinned W5 candidate dense artifact
                   dx_9b2c6e5a..., 18,581 rows) + native sparse vectors derived over the passage texts exactly as
                   the package derives its whole-document leg (INCUMBENT_BM25 tf saturation, server IDF), fused by
                   DBSF in an IN-PROCESS Qdrant local-mode collection (no server). Query: the package's query
                   path (``_expand_query`` -> ``embed_query`` + ``query_vector``), ``PASSAGE_DEPTH`` per leg.
                   Writes the passage ranking and the document ranking (first passage of each document = max).
``bm25-lists``     W4-A2-1 re-test: whole-document sparse-only BM25 rankings for the incumbent parameters
                   (lowercase-whitespace, k1 1.5, b 0.75) and the biomedical-stop tokenizer over the declared
                   k1 x b grid (scripts.w9_rules BM25_K1 x BM25_B), same expanded query.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w9_common import OUT, w7s1_set, w9_set, write_json  # noqa: E402
from scripts.w9_rules import BM25_B, BM25_K1  # noqa: E402

PASSAGE_ARTIFACT = Path.home() / ".cache" / "mao" / "artifacts" / "mao-dense" / \
    "dx_9b2c6e5ac06763af7fd410fd572c1412eed1fa4532b367d1a1912131e4112c85"
PASSAGES = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1" / "passages.jsonl"
PASSAGE_DEPTH = 400
DOC_DEPTH = 100
NAME = "w9_section_aware_hybrid_local"


def _sets() -> list[tuple[str, dict[str, Any]]]:
    return [("w9", w9_set()), ("w7s1", w7s1_set())]


class PassageHybrid:
    def __init__(self) -> None:
        from qdrant_client import models

        from mao.rag.dense_index import load_artifact
        from mao.rag.hybrid_index import average_length, document_vector, vocabulary
        from mao.rag.retrieval.sparse import INCUMBENT_BM25
        from mao.rag.retrieval.tokenize import get_tokenizer
        from mao.rag.vector_topology import local_qdrant_client

        self.artifact = load_artifact(PASSAGE_ARTIFACT)  # verifies identity, digests, ids, unit norms
        text = {json.loads(line)["chunk_id"]: json.loads(line)["text"]
                for line in PASSAGES.read_text(encoding="utf-8").splitlines()}
        texts = [text[ref.chunk_id] for ref in self.artifact.refs]
        p = INCUMBENT_BM25
        self.tokenizer_id = p.tokenizer_id
        self.vocab = vocabulary(texts, p.tokenizer_id)
        avgdl = average_length(texts, p.tokenizer_id)
        tok = get_tokenizer(p.tokenizer_id)
        self.client = local_qdrant_client()
        self.client.create_collection(NAME, vectors_config={"dense": models.VectorParams(
            size=self.artifact.vectors.shape[1], distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)})
        points = []
        for row, t in enumerate(texts):
            sv = document_vector(tok(t), self.vocab, avgdl=avgdl, k1=p.k1, b=p.b)
            points.append(models.PointStruct(id=row, vector={"dense": self.artifact.vectors[row].tolist(),
                                                             "sparse": models.SparseVector(indices=list(sv.indices),
                                                                                           values=list(sv.values))}))
        for start in range(0, len(points), 512):
            self.client.upsert(NAME, points=points[start:start + 512])
        self.meta = {"artifact": self.artifact.directory.name, "rows": len(texts), "avgdl": avgdl,
                     "sparse": {"tokenizer_id": p.tokenizer_id, "k1": p.k1, "b": p.b, "idf": "server modifier"}}

    def search(self, query: str) -> tuple[list[str], list[str]]:
        from qdrant_client import models

        from mao.rag.embedder import embed_query
        from mao.rag.hybrid_index import query_vector
        from mao.rag.retrieval.graph import _expand_query

        expanded = _expand_query(query)
        sv = query_vector(expanded, self.vocab, self.tokenizer_id)
        prefetch = [models.Prefetch(query=[float(x) for x in embed_query(expanded)], using="dense",
                                    limit=PASSAGE_DEPTH, params=models.SearchParams(exact=True))]
        if sv.indices:
            prefetch.append(models.Prefetch(query=models.SparseVector(indices=list(sv.indices), values=list(sv.values)),
                                            using="sparse", limit=PASSAGE_DEPTH))
        hits = self.client.query_points(NAME, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.DBSF),
                                        limit=PASSAGE_DEPTH).points
        ordered = sorted(hits, key=lambda h: (-float(h.score), int(h.id)))
        chunks = [self.artifact.refs[int(h.id)].chunk_id for h in ordered]
        docs = list(dict.fromkeys(self.artifact.refs[int(h.id)].doc_id for h in ordered))
        return chunks[:DOC_DEPTH], docs[:DOC_DEPTH]


def passage_lists() -> dict[str, Any]:
    index = PassageHybrid()
    out: dict[str, Any] = {}
    for set_name, data in _sets():
        rows = {}
        for q in data["questions"]:
            chunks, docs = index.search(q["question"])
            rows[q["question_id"]] = {"passages": chunks, "P": docs}
        payload = {"schema": "mao.w9.passage_lists/1.0.0", "set": set_name, "evalset_sha256": data["evalset_sha256"],
                   "index": index.meta, "fusion": "native DBSF (local mode)", "passage_depth": PASSAGE_DEPTH,
                   "questions": rows}
        write_json(OUT / "lists" / f"{set_name}_passage.json", payload)
        out[set_name] = len(rows)
    return out


def bm25_lists() -> dict[str, Any]:
    from mao.rag.retrieval.graph import _expand_query
    from mao.rag.retrieval.sparse import INCUMBENT_BM25, BM25Parameters, bm25_scores, build_bm25_index
    from mao.rag.retrieval.tokenize import BIOMEDICAL_STOP_TOKENIZER_ID
    from scripts.fusion_legs import load_common_identity

    corpus = load_common_identity().corpus
    configs = {"incumbent": INCUMBENT_BM25}
    for k1 in BM25_K1:
        for b in BM25_B:
            configs[f"bstop|k1={k1}|b={b}"] = BM25Parameters(tokenizer_id=BIOMEDICAL_STOP_TOKENIZER_ID, k1=k1, b=b)
    indexes = {key: build_bm25_index(list(corpus.texts), params) for key, params in configs.items()}
    out = {}
    for set_name, data in _sets():
        rows: dict[str, Any] = {}
        for q in data["questions"]:
            expanded = _expand_query(q["question"])
            row = {}
            for key, params in configs.items():
                scores = bm25_scores(indexes[key], expanded, params)
                order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
                row[key] = list(dict.fromkeys(corpus.doc_ids[i] for i in order))[:DOC_DEPTH]
            rows[q["question_id"]] = row
        dup = [d for d, n in Counter(corpus.doc_ids).items() if n > 1]
        write_json(OUT / "lists" / f"{set_name}_bm25.json",
                   {"schema": "mao.w9.bm25_lists/1.0.0", "set": set_name, "evalset_sha256": data["evalset_sha256"],
                    "configs": {k: {"tokenizer_id": v.tokenizer_id, "k1": v.k1, "b": v.b} for k, v in configs.items()},
                    "documents": len(corpus.doc_ids), "multi_chunk_documents": len(dup), "questions": rows})
        out[set_name] = len(rows)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("passage-lists", "bm25-lists"))
    args = parser.parse_args(argv)
    result = passage_lists() if args.step == "passage-lists" else bm25_lists()
    print(json.dumps(result, indent=1, sort_keys=True, default=str)[:3000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
