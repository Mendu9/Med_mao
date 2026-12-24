"""W9 / R_RERANK: licence-verified, passage-aware MaxP reranking of the frozen control's top-20 documents.

``licence``  for every registered reranker (+ MedCPT, licence re-check only): the ``license`` field of the model
             card (README front matter) and any LICENSE file, read from the byte-verified local snapshot AT THE
             PINNED REVISION. Verified iff the card names an OSI licence that permits redistribution and use
             (apache-2.0 / mit / bsd*) and any LICENSE file is non-empty and consistent. Unverifiable ->
             excluded and recorded (never scored).
``score``    --model M --max-length L: for every answerable question of both sets, the control's top-20 documents;
             per document the P_MAX=8 passages ranked highest by the PACKAGE's sparse scorer (INCUMBENT_BM25,
             corpus-wide statistics over the section-aware passages) are scored by M truncated to L tokens.
             Checkpointed per (question, chunk) to the artifact cache; P=3 is the first 3 of the same ranking.
``lists``    for every (model, P in {3, 8}, L in {256, 512}): document score = max passage score (MaxP); the
             top-20 reordered (ties keep control order), ranks 21-100 unchanged.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w9_common import OUT, answerable, w7s1_set, w9_set, write_json  # noqa: E402
from scripts.w9_rules import RERANK_MAX_LENGTHS, RERANK_PASSAGES, RERANK_TOP_DOCS  # noqa: E402

DIR = OUT / "rerank"
SCORE_CACHE = Path.home() / ".cache" / "mao" / "artifacts" / "w9" / "rerank"
PASSAGES = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1" / "passages.jsonl"
P_MAX = max(RERANK_PASSAGES)
CANDIDATES = ("ettin-reranker-32m", "minilm-l6-msmarco", "bge-reranker-v2-m3")  # cheapest first
LICENCE_ONLY = ("medcpt-cross-encoder",)
PERMISSIVE = re.compile(r"\A(apache-2\.0|mit|bsd-[23]-clause|bsd)\Z", re.I)


def _rows(path: Path) -> list[dict[str, Any]]:
    """Checkpoint rows; a torn last line from an interrupted append is ignored (it is re-scored)."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _card_licence(snapshot: Path) -> tuple[str | None, int | None]:
    readme = snapshot / "README.md"
    licence = None
    if readme.is_file():
        text = readme.read_text(encoding="utf-8", errors="replace")
        front = text.split("---", 2)[1] if text.startswith("---") else ""
        m = re.search(r"^license:\s*([^\s#]+)", front, re.M)
        licence = m.group(1).strip().strip("'\"") if m else None
    lic_file = next((snapshot / n for n in ("LICENSE", "LICENSE.txt", "LICENSE.md") if (snapshot / n).is_file()), None)
    return licence, (lic_file.stat().st_size if lic_file else None)


def licence() -> dict[str, Any]:
    from mao.rag.embedding_registry import resolver_at
    from mao.rag.reranker_registry import get_spec, verified_reranker_snapshot
    from scripts.rerank_encoders import DEFAULT_HF_CACHE

    out: dict[str, Any] = {}
    for spec_id in CANDIDATES + LICENCE_ONLY:
        spec = get_spec(spec_id)
        snapshot = verified_reranker_snapshot(spec, resolver_at(DEFAULT_HF_CACHE))
        card, lic_bytes = _card_licence(snapshot)
        verified = bool(card and PERMISSIVE.match(card) and lic_bytes != 0)
        out[spec_id] = {"model_id": spec.model_id, "revision": spec.pin.revision, "weights_sha256": spec.pin.weights_sha256,
                        "card_license": card, "license_file_bytes": lic_bytes, "verified": verified,
                        "rule": "card front-matter licence is permissive (apache-2.0/mit/bsd) and any LICENSE file "
                                "is non-empty, read at the pinned revision from the byte-verified snapshot",
                        "scored": verified and spec_id in CANDIDATES}
    write_json(DIR / "licence.json", out)
    return out


def _load(spec_id: str, max_length: int) -> Any:
    from mao.rag.embedding_registry import resolver_at
    from mao.rag.reranker_registry import (
        LOADER_FLAG_RERANKER,
        LOADER_SEQUENCE_CLASSIFICATION,
        LOADER_ST_CROSS_ENCODER,
        get_spec,
        verified_reranker_snapshot,
    )
    from scripts import rerank_encoders as enc

    spec = dataclasses.replace(get_spec(spec_id), max_length=max_length)
    snapshot = verified_reranker_snapshot(spec, resolver_at(enc.DEFAULT_HF_CACHE))
    cls = {LOADER_FLAG_RERANKER: enc._FlagReranker, LOADER_SEQUENCE_CLASSIFICATION: enc._SequenceClassificationReranker,
           LOADER_ST_CROSS_ENCODER: enc._StCrossEncoderReranker}[spec.loader]
    return cls(spec, snapshot)


def _questions(scope: str = "all") -> list[tuple[str, dict[str, Any], list[str]]]:
    """``tuning``: W9 tuning answerable only (all that selection reads); ``all``: both sets, every answerable."""
    out = []
    for set_name, data in (("w9", w9_set()), ("w7s1", w7s1_set())):
        lists = json.loads((OUT / "lists" / f"{set_name}.json").read_text(encoding="utf-8"))["questions"]
        for q in answerable(data["questions"]):
            if scope == "tuning" and (set_name != "w9" or q["split"] != "tuning"):
                continue
            out.append((set_name, q, lists[q["question_id"]]["A"]))
    return out


def passage_choice() -> dict[str, dict[str, list[str]]]:
    """question_id -> doc_id -> its passages ranked by the package's sparse scorer (top P_MAX)."""
    path = DIR / "passage_choice.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["choice"]
    from mao.rag.retrieval.sparse import INCUMBENT_BM25, bm25_scores, build_bm25_index

    passages = [json.loads(line) for line in PASSAGES.read_text(encoding="utf-8").splitlines()]
    index = build_bm25_index([p["text"] for p in passages], INCUMBENT_BM25)
    by_doc: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(passages):
        by_doc[p["doc_id"]].append(i)
    choice: dict[str, dict[str, list[str]]] = {}
    for _, q, a_docs in _questions():
        scores = bm25_scores(index, q["question"], INCUMBENT_BM25)
        choice[q["question_id"]] = {
            d: [passages[i]["chunk_id"] for i in sorted(by_doc[d], key=lambda i: (-float(scores[i]), i))[:P_MAX]]
            for d in a_docs[:RERANK_TOP_DOCS]}
    write_json(path, {"rule": f"INCUMBENT_BM25 ({INCUMBENT_BM25}) corpus-wide over the section-aware passages; "
                              f"top {P_MAX} per document, ties by passage order", "choice": choice})
    return choice


def score(spec_id: str, max_length: int, threads: int, batch_size: int, scope: str = "tuning") -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch

    torch.set_num_threads(threads)
    lic = json.loads((DIR / "licence.json").read_text(encoding="utf-8"))
    if not lic[spec_id]["verified"]:
        raise SystemExit(f"{spec_id}: licence not verified; never scored")
    choice = passage_choice()
    text = {json.loads(line)["chunk_id"]: json.loads(line)["text"]
            for line in PASSAGES.read_text(encoding="utf-8").splitlines()}
    path = SCORE_CACHE / f"{spec_id}__{max_length}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["question_id"], r["chunk_id"]) for r in _rows(path)}
    model = _load(spec_id, max_length)
    n = 0
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for _, q, _ in _questions(scope):
            qid = q["question_id"]
            todo = [c for d, cs in choice[qid].items() for c in cs if (qid, c) not in done]
            if not todo:
                continue
            values = model.score(q["question"], [text[c] for c in todo], batch_size=batch_size)
            for c, v in zip(todo, values, strict=True):
                fh.write(json.dumps({"question_id": qid, "chunk_id": c, "score": v}) + "\n")
            fh.flush()
            n += len(todo)
    return {"model": spec_id, "max_length": max_length, "scope": scope, "scored_now": n, "file": str(path)}


def lists() -> dict[str, Any]:
    lic = json.loads((DIR / "licence.json").read_text(encoding="utf-8"))
    choice = passage_choice()
    out: dict[str, Any] = {}
    for spec_id in CANDIDATES:
        if not lic[spec_id]["verified"]:
            continue
        for length in RERANK_MAX_LENGTHS:
            path = SCORE_CACHE / f"{spec_id}__{length}.jsonl"
            if not path.exists():
                continue
            scores: dict[str, dict[str, float]] = defaultdict(dict)
            for r in _rows(path):
                scores[r["question_id"]][r["chunk_id"]] = float(r["score"])
            for p in RERANK_PASSAGES:
                key = f"{spec_id}|P{p}|L{length}"
                rows: dict[str, list[str]] = {}
                for _, q, a_docs in _questions():
                    qid = q["question_id"]
                    top = a_docs[:RERANK_TOP_DOCS]
                    if any(c not in scores[qid] for d in top for c in choice[qid][d][:p]):
                        continue  # not scored for this configuration (only the selected one is scored beyond tuning)
                    best = {d: max((scores[qid][c] for c in choice[qid][d][:p]), default=float("-inf")) for d in top}
                    rows[qid] = sorted(top, key=lambda d: (-best[d], top.index(d))) + a_docs[RERANK_TOP_DOCS:]
                out[key] = rows
    write_json(DIR / "lists.json", {"schema": "mao.w9.rerank_lists/1.0.0", "aggregation": "MaxP", "top_docs":
                                    RERANK_TOP_DOCS, "configs": sorted(out), "questions": out})
    return {"configs": sorted(out)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("licence", "choice", "score", "lists"))
    parser.add_argument("--model", choices=CANDIDATES)
    parser.add_argument("--max-length", type=int, choices=RERANK_MAX_LENGTHS)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--scope", choices=("tuning", "all"), default="tuning")
    args = parser.parse_args(argv)
    if args.step == "licence":
        result: Any = licence()
    elif args.step == "choice":
        result = {"questions": len(passage_choice())}
    elif args.step == "score":
        result = score(args.model, args.max_length, args.threads, args.batch_size, args.scope)
    else:
        result = lists()
    print(json.dumps(result, indent=1, sort_keys=True, default=str)[:4000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
