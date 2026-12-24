"""W9 graph: typed nodes and RELATION-typed, sentence-evidenced edges, with a reproducible identity.

An edge between two DISTINCT linked entities exists only when, in one sentence of a body passage:

* the passage is not in a methods section (inclusion criteria and assay lists are not relations);
* the sentence is not a table row (digit share <= ``MAX_DIGIT_SHARE``) nor an ``Abbreviations`` list;
* a trigger of the declared lexicon (W7-S1 ``TRIGGERS``) occurs in the text BETWEEN the two mentions;
* at most ``MAX_GAP_TOKENS`` tokens separate the mentions.

Its relation is the set of trigger labels found - a lexical candidate relation with its evidence, never a
"trusted" clinical assertion. No external knowledge-base edge enters the graph.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from mao.rag.chunking import sentence_spans
from mao.rag.graph_w7s1.build import TRIGGERS, Evidence, Graph
from mao.rag.graph_w7s1.extract import Mention

BUILD_VERSION = "mao.w9.graph_build/1.0.0"
MAX_GAP_TOKENS = 30
MAX_DIGIT_SHARE = 0.25
METHODS_SECTION = re.compile(r"method|material", re.I)
_ABBREV_LIST = re.compile(r"^\s*Abbreviations?\b", re.I)


def edge_sentence_ok(sentence: str) -> bool:
    chars = [c for c in sentence if not c.isspace()]
    digits = sum(c.isdigit() for c in chars)
    return bool(chars) and digits / len(chars) <= MAX_DIGIT_SHARE and not _ABBREV_LIST.match(sentence)


def passage_edges(chunk_id: str, doc_id: str, text: str, section: str, mentions: Sequence[Mention]
                  ) -> list[tuple[tuple[str, str], Evidence]]:
    if METHODS_SECTION.search(section or ""):
        return []
    sentences = sentence_spans(text)
    by_sentence: dict[int, list[Mention]] = defaultdict(list)
    for m in mentions:
        if m.canonical_id is not None:
            by_sentence[m.sentence].append(m)
    out: list[tuple[tuple[str, str], Evidence]] = []
    for index in sorted(by_sentence):
        s_start, s_end = sentences[index] if index < len(sentences) else (0, len(text))
        if not edge_sentence_ok(text[s_start:s_end]):
            continue
        linked = sorted(by_sentence[index], key=lambda m: (m.start, m.canonical_id or ""))
        seen: set[tuple[str, str]] = set()
        for i, left in enumerate(linked):
            for right in linked[i + 1:]:
                if left.canonical_id == right.canonical_id:
                    continue
                between = text[min(left.end, right.end):max(left.start, right.start)]
                if len(between.split()) > MAX_GAP_TOKENS:
                    continue
                triggers = tuple(sorted(name for name, pat in TRIGGERS.items() if pat.search(between)))
                if not triggers:
                    continue
                a, b = sorted((left.canonical_id or "", right.canonical_id or ""))
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                out.append(((a, b), Evidence(doc_id, chunk_id, s_start, s_end, triggers)))
    return out


class RelationGraph(Graph):
    """W7-S1 :class:`Graph` (same expansion index) whose edges are relation-typed by their trigger labels."""

    def edge_records(self) -> list[dict[str, Any]]:
        records = super().edge_records()
        for r in records:
            r["relation"] = "+".join(r["trigger_labels"])
            r["trust"] = "lexical_trigger_candidate"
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
                labels: Mapping[str, str] | None = None) -> RelationGraph:
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str], list[Evidence]] = defaultdict(list)
    entity_passages: dict[str, set[str]] = defaultdict(set)
    passage_doc: dict[str, str] = {}
    for passage in passages:
        chunk_id, doc_id = passage["chunk_id"], passage["doc_id"]
        passage_doc[chunk_id] = doc_id
        mentions = mentions_by_chunk.get(chunk_id, ())
        for m in mentions:
            if m.canonical_id is None:
                continue
            node = nodes.setdefault(m.canonical_id, {"type": m.entity_type,
                                                     "label": (labels or {}).get(m.canonical_id, ""),
                                                     "mentions": 0, "passages": 0})
            node["mentions"] += 1
            entity_passages[m.canonical_id].add(chunk_id)
        for key, evidence in passage_edges(chunk_id, doc_id, passage["text"], passage.get("section", ""), mentions):
            edges[key].append(evidence)
    for cid, chunks in entity_passages.items():
        nodes[cid]["passages"] = len(chunks)
    return RelationGraph(nodes=nodes, edges=dict(edges), entity_passages=dict(entity_passages),
                         passage_doc=passage_doc)


__all__ = ["BUILD_VERSION", "MAX_DIGIT_SHARE", "MAX_GAP_TOKENS", "RelationGraph", "build_graph", "edge_sentence_ok",
           "passage_edges"]
