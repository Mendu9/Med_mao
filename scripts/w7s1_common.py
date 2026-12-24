"""W7-S1 shared evaluation core: the frozen control's lists, question linking, metrics, paired bootstrap.

Arm A is the FROZEN CONTROL exactly as served: ``retrieval.graph._expand_query`` then
``retrieval.hybrid.native_hybrid_search`` with the promoted package (read-only; the alias is checked).
Metrics are DOCUMENT-level: a document is relevant to a hop iff it holds a gold passage for that hop
or a blind judge found a supporting passage in it (METRICS rule).
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

OUT = _REPO_ROOT / "reports" / "w7s1"
SEED = 20260926
BOOTSTRAP = 2000


# --------------------------------------------------------------------------- evaluation set


def evalset() -> dict[str, Any]:
    from scripts.w7s1_evalset import load_frozen

    return load_frozen()


def answerable(questions: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [q for q in questions if q["category"] != "OOC"]


def gold_hop_docs(q: Mapping[str, Any]) -> list[set[str]]:
    return [{g["doc_id"] for g in hop["gold"]} for hop in q.get("hops") or []]


def load_judgments() -> dict[tuple[str, str], list[int]]:
    """(question_id, doc_id) -> hops the blind judge found supported (empty = judged not relevant)."""
    path = OUT / "judgments" / "judgments.jsonl"
    out: dict[tuple[str, str], list[int]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[(row["question_id"], row["doc_id"])] = sorted(int(h) for h in row.get("supports_hops") or [])
    return out


def hop_docs(q: Mapping[str, Any], judgments: Mapping[tuple[str, str], list[int]]) -> list[set[str]]:
    hops = gold_hop_docs(q)
    for (qid, doc), supported in judgments.items():
        if qid != q["question_id"]:
            continue
        for h in supported:
            if 1 <= h <= len(hops):
                hops[h - 1].add(doc)
    return hops


# --------------------------------------------------------------------------- metrics (one question)


def metrics(ranking: Sequence[str], q: Mapping[str, Any], judgments: Mapping[tuple[str, str], list[int]]) -> dict[str, float]:
    hops = hop_docs(q, judgments)
    gold = set().union(*gold_hop_docs(q)) if hops else set()
    relevant = set().union(*hops) if hops else set()
    grade = {d: (2 if d in gold else 1) for d in relevant}

    def dcg(docs: Sequence[str]) -> float:
        return sum(grade.get(d, 0) / math.log2(i + 2) for i, d in enumerate(docs))

    ideal = dcg(sorted(relevant, key=lambda d: -grade[d])[:10])
    first = next((i for i, d in enumerate(ranking[:10]) if d in relevant), None)
    out = {
        "ndcg_at_10": dcg(ranking[:10]) / ideal if ideal else 0.0,
        "mrr_at_10": 1.0 / (first + 1) if first is not None else 0.0,
        "recall_at_10": len(relevant & set(ranking[:10])) / len(relevant) if relevant else 0.0,
        "recall_at_50": len(relevant & set(ranking[:50])) / len(relevant) if relevant else 0.0,
    }
    for k in (5, 10):
        covered = [bool(h & set(ranking[:k])) for h in hops]
        out[f"hop_recall_at_{k}"] = sum(covered) / len(covered) if covered else 0.0
        out[f"multihop_success_at_{k}"] = float(all(covered)) if covered else 0.0
    return out


PRIMARY = ("ndcg_at_10", "hop_recall_at_5", "hop_recall_at_10")
DECIDING = ("hop_recall_at_10", "multihop_success_at_10")


def paired(base: Mapping[str, Mapping[str, float]], cand: Mapping[str, Mapping[str, float]], metric: str,
           qids: Sequence[str]) -> dict[str, Any]:
    """Seeded paired bootstrap of the mean per-question delta (BETTER / WORSE / INCONCLUSIVE)."""
    deltas = [cand[q][metric] - base[q][metric] for q in qids]
    if not deltas:
        return {"metric": metric, "n": 0}
    rng = random.Random(f"{SEED}:{metric}")
    means = sorted(sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas) for _ in range(BOOTSTRAP))
    low, high = means[int(0.025 * BOOTSTRAP)], means[int(0.975 * BOOTSTRAP) - 1]
    verdict = "better" if low > 0 else "worse" if high < 0 else "inconclusive"
    return {"metric": metric, "n": len(deltas), "base": round(sum(base[q][metric] for q in qids) / len(qids), 4),
            "candidate": round(sum(cand[q][metric] for q in qids) / len(qids), 4),
            "delta": round(sum(deltas) / len(deltas), 4), "ci95": [round(low, 4), round(high, 4)], "verdict": verdict,
            "improved": sum(d > 0 for d in deltas), "worse": sum(d < 0 for d in deltas)}


def mean(rows: Mapping[str, Mapping[str, float]], metric: str, qids: Sequence[str]) -> float:
    return round(sum(rows[q][metric] for q in qids) / len(qids), 4) if qids else 0.0


# --------------------------------------------------------------------------- the frozen control (arm A)


def control_retriever() -> Any:
    """(query text) -> (document ranking, per-document scores, seconds) through the served request path."""
    from mao.rag.retrieval import pipeline
    from mao.rag.retrieval.graph import _expand_query
    from mao.rag.retrieval.hybrid import native_hybrid_search

    package = pipeline.promoted_package()

    def run(query: str, extra_terms: str = "") -> tuple[list[str], list[float], float, list[dict[str, Any]]]:
        started = time.perf_counter()
        expanded = _expand_query(query)
        if extra_terms:
            expanded = f"{expanded} {extra_terms}"
        chunks = native_hybrid_search(expanded, package, depth=package.fusion.depth)
        elapsed = time.perf_counter() - started
        docs: list[str] = []
        scores: list[float] = []
        for c in chunks:
            if c["doc_id"] not in docs:
                docs.append(str(c["doc_id"]))
                scores.append(float(c["score"]))
        return docs, scores, elapsed, chunks

    return package, run


# --------------------------------------------------------------------------- question linking (arms B-E)


class QuestionLinker:
    """The graph candidate's own extractor + linker applied to a question (same pipeline as the passages)."""

    def __init__(self) -> None:
        from mao.rag.graph_w7s1.extract import ner_model
        from scripts.w7s1_graph import load_lexicon

        self.lexicon, _ = load_lexicon()
        self.nlp = ner_model()
        surfaces: dict[str, set[str]] = defaultdict(set)
        for table in (self.lexicon.folded, self.lexicon.exact):
            for surface, entries in table.items():
                for e in entries:
                    surfaces[e.canonical_id].add(surface)
        self.surfaces = surfaces

    def link(self, text: str) -> list[str]:
        from mao.rag.graph_w7s1.extract import extract

        doc = self.nlp(text)
        mentions = extract(text, self.lexicon, [(e.start_char, e.end_char, e.label_) for e in doc.ents])
        return sorted(dict.fromkeys(m.canonical_id for m in mentions if m.canonical_id))

    def normalisation_terms(self, text: str, ids: Sequence[str], limit: int = 5) -> str:
        """Canonical label + up to *limit* lexicon surfaces per linked id, minus words already in the query."""
        present = set(text.lower().split())
        terms: list[str] = []
        for cid in ids:
            label = self.lexicon.labels[cid].label if cid in self.lexicon.labels else ""
            options = [label, *sorted(self.surfaces.get(cid, set()), key=lambda s: (len(s), s))]
            for option in [o for o in dict.fromkeys(options) if o][: limit + 1]:
                if not set(option.lower().split()) <= present:
                    terms.append(option)
        return " ".join(dict.fromkeys(terms))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                    newline="\n")
