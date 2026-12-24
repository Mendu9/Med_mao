"""W7-S1 (S1G): component evaluation of the graph candidate against independent gold.

``ner``          NER P/R/F1 (exact and overlapping spans; typed and untyped), linking accuracy on
                 gold-linked mentions (matched and end-to-end), system refusal/ambiguity rate, ontology
                 coverage of the gold links, and N1-vs-N2 agreement (token-level Cohen's kappa, span F1,
                 link agreement) - bootstrap 95% CIs over passages.
``edge-sample``  a seeded, type-stratified sample of 150 edges (with one evidence sentence each) for the
                 blind edge-precision judge.
``edge-score``   edge precision from the judge's verdicts, per edge type (Wilson 95% CIs).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

EVAL = _REPO_ROOT / "reports" / "w7s1" / "evalset"
OUT = _REPO_ROOT / "reports" / "w7s1" / "graph"
GOLD_TYPES: Mapping[str, frozenset[str]] = {
    "DISEASE": frozenset({"disease"}), "CHEMICAL/DRUG": frozenset({"drug"}), "GENE/PROTEIN": frozenset({"gene"}),
    "PHENOTYPE": frozenset({"phenotype"}), "PATHWAY/BIOLOGICAL_PROCESS": frozenset({"pathway", "biological_process"}),
}
NER_LABEL_TYPE = {"DISEASE": "disease", "CHEMICAL": "drug"}
SEED = 20260926


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def canonical_matches(gold_link: str, system_id: str | None) -> bool:
    """Gold links use PrimeKG ids (possibly grouped disease nodes) or MONDO ids; system ids are canonical."""
    if system_id is None:
        return False
    kind, _, ident = gold_link.partition(":")
    if gold_link.startswith("MONDO:"):
        return system_id == gold_link
    mapping = {"gene/protein": "NCBI", "drug": "DrugBank", "effect/phenotype": "HPO", "pathway": "REACTOME",
               "biological_process": "GO"}
    if kind in mapping:
        return system_id == f"{mapping[kind]}:{ident}"
    if kind == "disease":
        if not system_id.startswith("MONDO:"):
            return False
        number = str(int(system_id.split(":")[1]))
        return number in ident.split("_")
    return False


def _offsets(text: str, surface: str, occurrence: int) -> tuple[int, int] | None:
    start = -1
    for _ in range(max(1, int(occurrence))):
        start = text.find(surface, start + 1)
        if start < 0:
            return None
    return start, start + len(surface)


def load_gold(path: Path, passages: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    gold: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unplaced: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        gold.setdefault(row["chunk_id"], [])
        if row.get("text") is None:
            continue
        span = _offsets(passages[row["chunk_id"]]["text"], row["text"], row.get("occurrence", 1))
        if span is None:
            unplaced.append(f"{row['chunk_id'][:16]}:{row['text']}")
            continue
        gold[row["chunk_id"]].append({"start": span[0], "end": span[1], "type": row["type"], "link": row["link"]})
    return dict(gold), unplaced


def system_type(m: Mapping[str, Any]) -> str:
    return m["entity_type"] or NER_LABEL_TYPE.get(m.get("ner_label") or "", "unknown")


def _overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def ner_counts(gold: Sequence[Mapping[str, Any]], system: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    exact_g = {(g["start"], g["end"]) for g in gold}
    exact_s = {(s["start"], s["end"]) for s in system}
    typed_g = {(g["start"], g["end"], t) for g in gold for t in GOLD_TYPES.get(g["type"], {"?"})}
    typed_hit = sum(1 for s in system if (s["start"], s["end"], system_type(s)) in typed_g)
    return {
        "gold": len(gold), "system": len(system),
        "exact_tp": len(exact_g & exact_s), "typed_exact_tp": typed_hit,
        "overlap_gold_hit": sum(1 for g in gold if any(_overlap(g, s) for s in system)),
        "overlap_system_hit": sum(1 for s in system if any(_overlap(g, s) for g in gold)),
    }


def prf(tp_p: int, n_p: int, tp_r: int, n_r: int) -> dict[str, float]:
    p = tp_p / n_p if n_p else 0.0
    r = tp_r / n_r if n_r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def _bootstrap(per_passage: Sequence[Mapping[str, int]], stat: Any, n: int = 2000) -> tuple[float, float]:
    rng = random.Random(SEED)
    values = []
    for _ in range(n):
        sample = [per_passage[rng.randrange(len(per_passage))] for _ in per_passage]
        totals = Counter()
        for row in sample:
            totals.update(row)
        values.append(stat(totals))
    values.sort()
    return (round(values[int(0.025 * n)], 4), round(values[int(0.975 * n) - 1], 4))


def _token_labels(text: str, spans: Iterable[Mapping[str, Any]], label_of: Any) -> list[str]:
    import re

    tokens = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    labels = ["O"] * len(tokens)
    for span in spans:
        for i, (s, e) in enumerate(tokens):
            if s < span["end"] and span["start"] < e:
                labels[i] = label_of(span)
    return labels


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def ner(system_mentions: Sequence[Mapping[str, Any]], passages: Mapping[str, Mapping[str, Any]],
        lexicon_ids: set[str]) -> dict[str, Any]:
    gold, unplaced = load_gold(EVAL / "drafts" / "ner_N1.jsonl", passages)
    by_chunk: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for m in system_mentions:
        if m["chunk_id"] in gold:
            by_chunk[m["chunk_id"]].append(m)
    per_passage = [ner_counts(gold[c], by_chunk.get(c, [])) for c in sorted(gold)]
    totals: Counter[str] = Counter()
    for row in per_passage:
        totals.update(row)

    def f1_exact(t: Mapping[str, int]) -> float:
        return prf(t["exact_tp"], t["system"], t["exact_tp"], t["gold"])["f1"]

    def f1_overlap(t: Mapping[str, int]) -> float:
        return prf(t["overlap_system_hit"], t["system"], t["overlap_gold_hit"], t["gold"])["f1"]

    by_type = {}
    for gtype, stypes in GOLD_TYPES.items():
        g = sum(1 for c in gold for x in gold[c] if x["type"] == gtype)
        s_items = [m for c in gold for m in by_chunk.get(c, []) if system_type(m) in stypes]
        hit_g = sum(1 for c in gold for x in gold[c] if x["type"] == gtype
                    and any(_overlap(x, m) and system_type(m) in stypes for m in by_chunk.get(c, [])))
        hit_s = sum(1 for m in s_items if any(_overlap(x, m) and x["type"] == gtype for x in gold[m["chunk_id"]]))
        by_type[gtype] = {"gold": g, "system": len(s_items), **prf(hit_s, len(s_items), hit_g, g)}
    linked_gold = [(c, x) for c in gold for x in gold[c] if x["link"] not in ("NIL", "AMBIGUOUS")]
    matched = correct = end_to_end = 0
    for c, x in linked_gold:
        overlapping = [m for m in by_chunk.get(c, []) if _overlap(x, m)]
        if overlapping:
            matched += 1
            if any(canonical_matches(x["link"], m["canonical_id"]) for m in overlapping):
                correct += 1
                end_to_end += 1
    representable = sum(1 for _, x in linked_gold if any(
        canonical_matches(x["link"], cid) for cid in _candidate_ids(x["link"], lexicon_ids)))
    system_all = [m for c in gold for m in by_chunk.get(c, [])]
    result = {
        "passages": len(gold), "unplaced_gold_mentions": unplaced,
        "exact": {**prf(totals["exact_tp"], totals["system"], totals["exact_tp"], totals["gold"]),
                  "f1_ci95": _bootstrap(per_passage, f1_exact)},
        "overlap": {**prf(totals["overlap_system_hit"], totals["system"], totals["overlap_gold_hit"], totals["gold"]),
                    "f1_ci95": _bootstrap(per_passage, f1_overlap)},
        "typed_exact": prf(totals["typed_exact_tp"], totals["system"], totals["typed_exact_tp"], totals["gold"]),
        "by_gold_type_overlap_typed": by_type,
        "linking": {
            "gold_linked_mentions": len(linked_gold),
            "gold_nil_or_ambiguous": sum(1 for c in gold for x in gold[c] if x["link"] in ("NIL", "AMBIGUOUS")),
            "accuracy_on_matched": round(correct / matched, 4) if matched else 0.0,
            "accuracy_on_matched_ci95": [round(v, 4) for v in wilson(correct, matched)],
            "end_to_end_accuracy": round(end_to_end / len(linked_gold), 4) if linked_gold else 0.0,
            "end_to_end_ci95": [round(v, 4) for v in wilson(end_to_end, len(linked_gold))],
            "system_refusal_rate": round(sum(1 for m in system_all if m["canonical_id"] is None) / len(system_all), 4)
            if system_all else 0.0,
            "system_ambiguity_rate": round(sum(1 for m in system_all if m["ambiguous"]) / len(system_all), 4)
            if system_all else 0.0,
            "ontology_coverage": round(representable / len(linked_gold), 4) if linked_gold else 0.0,
        },
    }
    result["agreement"] = agreement(passages)
    return result


def _candidate_ids(gold_link: str, lexicon_ids: set[str]) -> list[str]:
    kind, _, ident = gold_link.partition(":")
    if gold_link.startswith("MONDO:"):
        return [gold_link] if gold_link in lexicon_ids else []
    mapping = {"gene/protein": "NCBI", "drug": "DrugBank", "effect/phenotype": "HPO", "pathway": "REACTOME",
               "biological_process": "GO"}
    if kind in mapping:
        cid = f"{mapping[kind]}:{ident}"
        return [cid] if cid in lexicon_ids else []
    if kind == "disease":
        return [f"MONDO:{int(n):07d}" for n in ident.split("_") if n.isdigit() and f"MONDO:{int(n):07d}" in lexicon_ids]
    return []


def agreement(passages: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    g1, _ = load_gold(EVAL / "drafts" / "ner_N1.jsonl", passages)
    g2, _ = load_gold(EVAL / "drafts" / "ner_N2.jsonl", passages)
    shared = sorted(set(g1) & set(g2))
    a_labels: list[str] = []
    b_labels: list[str] = []
    tp = n1 = n2 = link_same = link_both = 0
    for c in shared:
        text = passages[c]["text"]
        a_labels += _token_labels(text, g1[c], lambda s: s["type"])
        b_labels += _token_labels(text, g2[c], lambda s: s["type"])
        spans1 = {(x["start"], x["end"]): x for x in g1[c]}
        spans2 = {(x["start"], x["end"]): x for x in g2[c]}
        n1 += len(spans1)
        n2 += len(spans2)
        for key in spans1.keys() & spans2.keys():
            tp += 1
            link_both += 1
            link_same += spans1[key]["link"] == spans2[key]["link"]
    return {"passages": len(shared), "token_cohen_kappa": round(cohen_kappa(a_labels, b_labels), 4) if a_labels else None,
            "exact_span_f1": prf(tp, n2, tp, n1)["f1"], "link_agreement_on_shared_spans": round(link_same / link_both, 4)
            if link_both else None, "n1_mentions": n1, "n2_mentions": n2}


def edge_sample(graph: Any, passages: Mapping[str, Mapping[str, Any]], k: int = 150) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    by_type: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (a, b) in sorted(graph.edges):
        by_type["~".join(sorted((graph.nodes[a]["type"], graph.nodes[b]["type"])))].append((a, b))
    total = sum(len(v) for v in by_type.values())
    sample: list[dict[str, Any]] = []
    for edge_type in sorted(by_type):
        keys = by_type[edge_type]
        take = max(3, round(k * len(keys) / total))
        for a, b in rng.sample(keys, min(take, len(keys))):
            ev = sorted(graph.edges[(a, b)], key=lambda e: (e.doc_id, e.chunk_id, e.sentence_start))
            e = ev[rng.randrange(len(ev))]
            sample.append({"edge_id": f"{a}|{b}", "type": edge_type,
                           "entity_a": {"id": a, "label": graph.nodes[a].get("label", "")},
                           "entity_b": {"id": b, "label": graph.nodes[b].get("label", "")},
                           "trigger_labels": list(e.triggers), "chunk_id": e.chunk_id,
                           "sentence": passages[e.chunk_id]["text"][e.sentence_start:e.sentence_end]})
    return sample


def edge_score(sample: Sequence[Mapping[str, Any]], verdicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_id = {v["edge_id"]: v for v in verdicts}
    rows: dict[str, list[str]] = defaultdict(list)
    for s in sample:
        v = by_id.get(s["edge_id"])
        if v is not None:
            rows[s["type"]].append(v["verdict"])
    def summary(vs: Sequence[str]) -> dict[str, Any]:
        k = sum(1 for v in vs if v == "supported")
        lo, hi = wilson(k, len(vs))
        return {"n": len(vs), "supported": k, "precision": round(k / len(vs), 4) if vs else None,
                "ci95": [round(lo, 4), round(hi, 4)],
                "entity_errors": sum(1 for v in vs if v == "entity_error"),
                "unrelated": sum(1 for v in vs if v == "unrelated")}
    everything = [v for vs in rows.values() for v in vs]
    return {"overall": summary(everything), "by_type": {t: summary(v) for t, v in sorted(rows.items())}}


RELATION = ("C-DPD", "C-GPT", "C-BDI", "C-MDC", "C-MH")


def path_coverage(graph: Any, questions: Sequence[Mapping[str, Any]], link: Any) -> dict[str, Any]:
    """Share of relation questions whose gold bridge is present as a graph path (METRICS rule), as a funnel.

    q_linked: the question links to >= 1 node; bridge_linked: the author's bridge entity links to a node;
    bridge_in_hop1 / bridge_in_later_hop: that node is mentioned in a hop-1 / a later-hop gold passage;
    question_bridge_edge: an edge joins a question node to the bridge node; path: all of the above.
    """
    steps = ("q_linked", "bridge_linked", "bridge_in_hop1", "bridge_in_later_hop", "question_bridge_edge", "path")
    rows = {}
    for q in questions:
        if q["category"] not in RELATION:
            continue
        q_ids = [c for c in link(q["question"]) if c in graph.nodes]
        b_ids = [c for c in link(q.get("bridge_entity") or "") if c in graph.nodes]
        hop1 = {g["chunk_id"] for g in q["hops"][0]["gold"]}
        later = {g["chunk_id"] for h in q["hops"][1:] for g in h["gold"]}
        in1 = [b for b in b_ids if graph.entity_passages.get(b, set()) & hop1]
        in2 = [b for b in b_ids if graph.entity_passages.get(b, set()) & later]
        edge = [b for b in b_ids if any(tuple(sorted((a, b))) in graph.edges for a in q_ids if a != b)]
        row = {"q_linked": bool(q_ids), "bridge_linked": bool(b_ids), "bridge_in_hop1": bool(in1),
               "bridge_in_later_hop": bool(in2), "question_bridge_edge": bool(edge),
               "path": bool(set(in1) & set(in2) & set(edge))}
        rows[q["question_id"]] = {"split": q["split"], "category": q["category"], "bridge": q.get("bridge_entity"),
                                  "question_ids": q_ids, "bridge_ids": b_ids, **row}

    def share(ids: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(ids)}
        for s in steps:
            k = sum(rows[i][s] for i in ids)
            lo, hi = wilson(k, len(ids))
            out[s] = {"k": k, "rate": round(k / len(ids), 4) if ids else None, "ci95": [round(lo, 4), round(hi, 4)]}
        return out

    return {"funnel": steps, "all": share(list(rows)),
            "by_split": {s: share([i for i, r in rows.items() if r["split"] == s]) for s in ("tuning", "held_out")},
            "by_category": {c: share([i for i, r in rows.items() if r["category"] == c]) for c in RELATION},
            "questions": rows}


def main(argv: Sequence[str] | None = None) -> int:
    from scripts.w7s1_graph import load_graph, load_lexicon, load_passages

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("ner", "edge-sample", "edge-score", "paths"))
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    passages = {p["chunk_id"]: p for p in load_passages()}
    if args.step == "ner":
        graph, mentions, manifest = load_graph()
        lexicon, _ = load_lexicon()
        result = {"graph_identity": manifest["identity"], **ner(mentions, passages, set(lexicon.labels))}
        (OUT / "ner_linking_evaluation.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n",
                                                         encoding="utf-8", newline="\n")
    elif args.step == "edge-sample":
        graph, _, manifest = load_graph()
        sample = edge_sample(graph, passages)
        (OUT / "edge_sample.json").write_text(json.dumps({"graph_identity": manifest["identity"], "seed": SEED,
                                                          "edges": sample}, indent=1, ensure_ascii=False) + "\n",
                                              encoding="utf-8", newline="\n")
        result = {"sampled": len(sample), "by_type": dict(Counter(s["type"] for s in sample))}
    elif args.step == "paths":
        from scripts.w7s1_common import QuestionLinker, evalset

        graph, _, manifest = load_graph()
        data = evalset()
        full = {"graph_identity": manifest["identity"], "evalset_sha256": data["evalset_sha256"],
                **path_coverage(graph, data["questions"], QuestionLinker().link)}
        (OUT / "path_coverage.json").write_text(json.dumps(full, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                                encoding="utf-8", newline="\n")
        result = {k: full[k] for k in ("all", "by_split")}
    else:
        sample = json.loads((OUT / "edge_sample.json").read_text(encoding="utf-8"))["edges"]
        verdicts = [json.loads(line) for line in (OUT / "edge_judgments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        result = edge_score(sample, verdicts)
        (OUT / "edge_precision.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                                 newline="\n")
    print(json.dumps(result, indent=1, sort_keys=True)[:5000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
