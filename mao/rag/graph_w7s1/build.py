"""W7-S1 graph candidate: typed nodes and passage-evidenced typed edges, with a reproducible identity.

An edge exists only because two DISTINCT linked entities occur in the same sentence of a passage;
it carries every such evidence location (doc_id, chunk_id, sentence span). Its relation is
``co_mention`` - an evidence-location edge, not a clinical assertion. A trigger label from a fixed
lexicon is attached when the trigger words occur between the two mentions ('lexical_trigger'
evidence: a candidate relation, never 'trusted'). No external knowledge-base edge enters the graph.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mao.rag.chunking import sentence_spans
from mao.rag.graph_w7s1.extract import Mention

BUILD_VERSION = "mao.w7s1.graph_build/1.0.0"
TRIGGERS: Mapping[str, re.Pattern[str]] = {
    "treats": re.compile(r"\b(treat\w*|therap\w*)\b", re.I),
    "inhibits": re.compile(r"\binhibit\w*\b", re.I),
    "increases_risk": re.compile(r"\bincreas\w*\s+(?:the\s+)?risk\b", re.I),
    "reduces_risk": re.compile(r"\b(reduc|lower|decreas)\w*\s+(?:the\s+)?risk\b", re.I),
    "contraindicated": re.compile(r"\bcontraindicat\w*\b", re.I),
    "associated_with": re.compile(r"\bassociat\w*\b", re.I),
    "biomarker_of": re.compile(r"\bbiomarker\w*\b", re.I),
}


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    chunk_id: str
    sentence_start: int
    sentence_end: int
    triggers: tuple[str, ...]


def _edge_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def passage_edges(chunk_id: str, doc_id: str, text: str, mentions: Sequence[Mention]) -> list[tuple[tuple[str, str], Evidence]]:
    sentences = sentence_spans(text)
    by_sentence: dict[int, list[Mention]] = defaultdict(list)
    for m in mentions:
        if m.canonical_id is not None:
            by_sentence[m.sentence].append(m)
    out: list[tuple[tuple[str, str], Evidence]] = []
    for index in sorted(by_sentence):
        linked = sorted(by_sentence[index], key=lambda m: (m.start, m.canonical_id or ""))
        seen: set[tuple[str, str]] = set()
        for i, left in enumerate(linked):
            for right in linked[i + 1:]:
                if left.canonical_id == right.canonical_id:
                    continue
                key = _edge_key(left.canonical_id or "", right.canonical_id or "")
                if key in seen:
                    continue
                seen.add(key)
                between = text[min(left.end, right.end):max(left.start, right.start)]
                triggers = tuple(sorted(name for name, pat in TRIGGERS.items() if pat.search(between)))
                s_start, s_end = sentences[index] if index < len(sentences) else (0, len(text))
                out.append((key, Evidence(doc_id, chunk_id, s_start, s_end, triggers)))
    return out


@dataclass
class Graph:
    nodes: dict[str, dict[str, Any]]
    edges: dict[tuple[str, str], list[Evidence]]
    entity_passages: dict[str, set[str]]
    passage_doc: dict[str, str]

    def node_records(self) -> list[dict[str, Any]]:
        return [{"id": k, **self.nodes[k]} for k in sorted(self.nodes)]

    def edge_records(self) -> list[dict[str, Any]]:
        records = []
        for (a, b) in sorted(self.edges):
            evidence = sorted(self.edges[(a, b)], key=lambda e: (e.doc_id, e.chunk_id, e.sentence_start))
            triggers = sorted({t for e in evidence for t in e.triggers})
            records.append({
                "source": a, "target": b,
                "type": "~".join(sorted((self.nodes[a]["type"], self.nodes[b]["type"]))),
                "relation": "co_mention", "trigger_labels": triggers,
                "trust": "evidence_location_only",
                "evidence": [[e.doc_id, e.chunk_id, e.sentence_start, e.sentence_end, list(e.triggers)] for e in evidence],
            })
        return records

    def identity(self, pins: Mapping[str, Any]) -> str:
        h = hashlib.sha256(BUILD_VERSION.encode())
        h.update(json.dumps(dict(pins), sort_keys=True).encode())
        for record in self.node_records():
            h.update(json.dumps(record, sort_keys=True).encode("utf-8"))
        for record in self.edge_records():
            h.update(json.dumps(record, sort_keys=True).encode("utf-8"))
        return h.hexdigest()


def build_graph(passages: Iterable[Mapping[str, Any]], mentions_by_chunk: Mapping[str, Sequence[Mention]],
                labels: Mapping[str, str] | None = None) -> Graph:
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str], list[Evidence]] = defaultdict(list)
    entity_passages: dict[str, set[str]] = defaultdict(set)
    passage_doc: dict[str, str] = {}
    for passage in passages:
        chunk_id, doc_id, text = passage["chunk_id"], passage["doc_id"], passage["text"]
        passage_doc[chunk_id] = doc_id
        mentions = mentions_by_chunk.get(chunk_id, ())
        for m in mentions:
            if m.canonical_id is None:
                continue
            node = nodes.setdefault(m.canonical_id, {"type": m.entity_type, "label": (labels or {}).get(m.canonical_id, ""),
                                                     "mentions": 0, "passages": 0})
            node["mentions"] += 1
            entity_passages[m.canonical_id].add(chunk_id)
        for key, evidence in passage_edges(chunk_id, doc_id, text, mentions):
            edges[key].append(evidence)
    for cid, chunks in entity_passages.items():
        nodes[cid]["passages"] = len(chunks)
    return Graph(nodes=nodes, edges=dict(edges), entity_passages=dict(entity_passages), passage_doc=passage_doc)


__all__ = ["BUILD_VERSION", "Evidence", "Graph", "TRIGGERS", "build_graph", "passage_edges"]
