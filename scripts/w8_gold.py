"""W8 / M8G: build, validate, split and digest the W8 gold sets (MAO-P2-W8D2@1.0.0, resolution roles).

``python -m scripts.w8_gold derived``  builds EXTRACT, EVIDENCE and VERIFY mechanically from the
                                      frozen W7-S1 gold, NER annotations, judgments and passage export.
``python -m scripts.w8_gold route``    assembles ROUTE from the independent author drafts, the blind
                                      verifier and the adjudicator (reports/w8/gold/drafts/).
``python -m scripts.w8_gold digests``  validates every gold set and writes reports/w8/gold/DIGESTS.json.

Every construction rule below is DECLARED here, before any arm scores any item. Items are split
by sha256(item_id) parity (even -> tuning, odd -> held_out). Any candidate item in which the
deterministic de-identifier (mao.core.pii_scrubber.scrub_with_report) finds an identifier is
excluded and counted, never edited. Tracked gold carries public literature text (W7-S1 corpus,
open-access PMC) and synthetic queries only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

GOLD = _REPO_ROOT / "reports" / "w8" / "gold"
DRAFTS = GOLD / "drafts"
W7S1 = _REPO_ROOT / "reports" / "w7s1"
PASSAGES = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1" / "passages.jsonl"
PASSAGE_EXPORT_SHA256 = "50bc3e4c406b744b61fd1f199b82df177fc74a8be951531177f81b6d384ceae0"
EVALSET_SHA256 = "435b668f634a27e2e23facb957a560d4ad957c79eaf54aeafacfa9063a770811"
SEED = 20260927
VERSION = "1.0.0"
SCHEMA = "mao.w8.gold/1.0.0"
ROLES = ("ROUTE", "EXTRACT", "EVIDENCE", "VERIFY")
ROUTE_LABELS = ("summarize", "graphrag", "tool", "multimodal", "critic", "clinical", "fallback", "chitchat")
EXTRACT_TYPES = ("DISEASE", "CHEMICAL/DRUG", "GENE/PROTEIN", "PHENOTYPE", "PATHWAY/BIOLOGICAL_PROCESS")
ROUTE_AUTHORS = ("A", "B", "C")
ROUTE_MIN_PER_INTENT = 20


def split_of(item_id: str) -> str:
    return "tuning" if int(hashlib.sha256(item_id.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "held_out"


def canonical_sha256(items: Sequence[Mapping[str, Any]]) -> str:
    body = json.dumps(sorted(items, key=lambda i: i["item_id"]), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _rng(*parts: object) -> random.Random:
    return random.Random(":".join(str(p) for p in (SEED, *parts)))


# --------------------------------------------------------------------------- identifiers (m8g_no_patient_content)


def identifier_kinds(*texts: str) -> tuple[str, ...]:
    """Identifier kinds the production de-identifier would remove from any of *texts* (empty = clean)."""
    from mao.core.pii_scrubber import scrub_with_report

    kinds: set[str] = set()
    for text in texts:
        kinds.update(scrub_with_report(text).kinds())
    return tuple(sorted(kinds))


# --------------------------------------------------------------------------- sentences (declared splitter)

_ABBREV = ("e.g.", "i.e.", "et al.", "Fig.", "Figs.", "vs.", "approx.", "ca.", "cf.", "Dr.", "No.", "Ref.",
           "Refs.", "Eq.", "resp.", "Inc.", "Ltd.", "St.", "Suppl.", "Tab.")
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9Α-Ω])")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Declared sentence splitter: a boundary is [.!?] (+ optional closing quote/bracket) followed by
    whitespace and an upper-case letter, digit or opening bracket, unless the text before it ends in a
    listed abbreviation or a single capital initial. Spans are trimmed of surrounding whitespace."""
    cuts = [0]
    for match in _BOUNDARY.finditer(text):
        before = text[: match.start()].rstrip()
        if before.endswith(_ABBREV) or re.search(r"(?:^|\s)[A-Z]\.$", before):
            continue
        cuts.append(match.end())
    cuts.append(len(text))
    spans: list[tuple[int, int]] = []
    for left, right in pairwise(cuts):
        chunk = text[left:right]
        start = left + (len(chunk) - len(chunk.lstrip()))
        end = left + len(chunk.rstrip())
        if end > start:
            spans.append((start, end))
    return spans


def covering(spans: Sequence[tuple[int, int]], start: int, end: int) -> list[int]:
    return [i for i, (s, e) in enumerate(spans) if s < end and start < e]


# --------------------------------------------------------------------------- inputs (frozen W7-S1)


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_inputs() -> dict[str, Any]:
    if _sha_file(PASSAGES) != PASSAGE_EXPORT_SHA256:
        raise SystemExit(f"passage export {PASSAGES} does not hash to the W7-S1 pin {PASSAGE_EXPORT_SHA256}")
    evalset = json.loads((W7S1 / "evalset" / "evalset.json").read_text(encoding="utf-8"))
    if evalset["evalset_sha256"] != EVALSET_SHA256:
        raise SystemExit("W7-S1 evalset digest mismatch")
    passages = {p["chunk_id"]: p for p in map(json.loads, PASSAGES.read_text(encoding="utf-8").splitlines())}
    by_doc: dict[str, list[str]] = defaultdict(list)
    for chunk_id, p in passages.items():
        by_doc[p["doc_id"]].append(chunk_id)
    judgments = [json.loads(line) for line in
                 (W7S1 / "judgments" / "judgments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    pool = json.loads((W7S1 / "judgments" / "pool.json").read_text(encoding="utf-8"))["items"]
    return {"questions": evalset["questions"], "passages": passages, "by_doc": dict(by_doc),
            "judgments": judgments, "pool": pool}


# --------------------------------------------------------------------------- EXTRACT


def _offsets(text: str, surface: str, occurrence: int) -> tuple[int, int] | None:
    """W7-S1's own rule (scripts/w7s1_components._offsets): the occurrence-th substring match."""
    start = -1
    for _ in range(max(1, int(occurrence))):
        start = text.find(surface, start + 1)
        if start < 0:
            return None
    return start, start + len(surface)


def build_extract(inputs: Mapping[str, Any], rejections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    passages = inputs["passages"]
    sample = json.loads((W7S1 / "evalset" / "ner_sample.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (W7S1 / "evalset" / "drafts" / "ner_N1.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    spans: dict[str, set[tuple[int, int, str]]] = {p["chunk_id"]: set() for p in sample["passages"]}
    for row in rows:
        if row.get("text") is None:
            continue
        span = _offsets(passages[row["chunk_id"]]["text"], row["text"], row.get("occurrence", 1))
        if span is None or row["type"] not in EXTRACT_TYPES:
            rejections.append({"role": "EXTRACT", "item_id": row["chunk_id"], "reason": "unplaced_or_untyped_mention",
                               "detail": f"{row['text']}#{row.get('occurrence', 1)}"})
            continue
        spans[row["chunk_id"]].add((span[0], span[1], row["type"]))
    items = []
    for chunk_id in sorted(spans):
        text = passages[chunk_id]["text"]
        kinds = identifier_kinds(text)
        if kinds:
            rejections.append({"role": "EXTRACT", "item_id": chunk_id, "reason": "identifier_found", "detail": kinds})
            continue
        items.append({"item_id": chunk_id, "split": split_of(chunk_id), "doc_id": passages[chunk_id]["doc_id"],
                      "text": text, "gold": [list(s) for s in sorted(spans[chunk_id])],
                      "double_annotated": chunk_id in set(sample["double_annotated"])})
    return items


# --------------------------------------------------------------------------- EVIDENCE


def _gold_by_question(questions: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, list[tuple[int, str]]]]:
    """question_id -> chunk_id -> [(hop, quote)] for answerable questions."""
    out: dict[str, dict[str, list[tuple[int, str]]]] = {}
    for q in questions:
        if not q["hops"]:
            continue
        per: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for hop in q["hops"]:
            for g in hop["gold"]:
                per[g["chunk_id"]].append((hop["hop"], g["quote"]))
        out[q["question_id"]] = dict(per)
    return out


def _supporting(judgments: Iterable[Mapping[str, Any]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for j in judgments:
        out[j["question_id"]].update(j.get("supporting_chunk_ids") or [])
    return out


def _not_relevant_docs(judgments: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """question_id -> doc_ids judged to support NO hop, in any round, and never judged supporting."""
    neg: dict[str, set[str]] = defaultdict(set)
    pos: dict[str, set[str]] = defaultdict(set)
    for j in judgments:
        (pos if j["supports_hops"] else neg)[j["question_id"]].add(j["doc_id"])
    return {q: sorted(neg[q] - pos[q]) for q in neg}


def _evidence_item(item_id: str, kind: str, q: Mapping[str, Any], chunk_id: str, text: str,
                   gold: list[int]) -> dict[str, Any]:
    return {"item_id": item_id, "split": split_of(item_id), "kind": kind, "question_id": q["question_id"],
            "category": q["category"], "question": q["question"], "chunk_id": chunk_id, "passage": text,
            "sentences": [list(s) for s in sentence_spans(text)], "gold": gold}


def build_evidence(inputs: Mapping[str, Any], rejections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Positives: every (answerable question, gold chunk); gold = sentences overlapping a gold quote.
    Negatives (gold = []), one each per answerable question, seeded:
      same_document - a chunk of one of the question's gold documents that holds no gold quote of the
                      question and was never judged supporting it;
      judged_not_relevant - one of the three pooled candidate passages of a (question, document) pair
                      judged to support no hop (W7-S1 judgments)."""
    passages, by_doc = inputs["passages"], inputs["by_doc"]
    questions = {q["question_id"]: q for q in inputs["questions"]}
    gold = _gold_by_question(inputs["questions"])
    supporting = _supporting(inputs["judgments"])
    not_relevant = _not_relevant_docs(inputs["judgments"])
    pool = {(p["question_id"], p["doc_id"]): p for p in inputs["pool"]}
    items: list[dict[str, Any]] = []
    for qid in sorted(gold):
        q = questions[qid]
        gold_chunks = gold[qid]
        for chunk_id in sorted(gold_chunks):
            text = passages[chunk_id]["text"]
            spans = sentence_spans(text)
            chosen: set[int] = set()
            for _, quote in gold_chunks[chunk_id]:
                at = text.find(quote)
                chosen.update(covering(spans, at, at + len(quote)))
            items.append(_evidence_item(f"EV-{qid}-P-{chunk_id[3:15]}", "positive", q, chunk_id, text, sorted(chosen)))
        rng = _rng("evidence", qid)
        gold_docs = sorted({passages[c]["doc_id"] for c in gold_chunks})
        same_doc = sorted(c for d in gold_docs for c in by_doc[d]
                          if c not in gold_chunks and c not in supporting[qid])
        if same_doc:
            chunk_id = rng.choice(same_doc)
            items.append(_evidence_item(f"EV-{qid}-S-{chunk_id[3:15]}", "same_document", q, chunk_id,
                                        passages[chunk_id]["text"], []))
        else:
            rejections.append({"role": "EVIDENCE", "item_id": qid, "reason": "no_same_document_negative"})
        docs = [d for d in not_relevant.get(qid, []) if (qid, d) in pool]
        if docs:
            doc = rng.choice(docs)
            cands = [c for c in pool[(qid, doc)]["candidate_passages"] if c["chunk_id"] not in supporting[qid]]
            cand = rng.choice(cands)
            items.append(_evidence_item(f"EV-{qid}-J-{cand['chunk_id'][3:15]}", "judged_not_relevant", q,
                                        cand["chunk_id"], cand["text"], []))
        else:
            rejections.append({"role": "EVIDENCE", "item_id": qid, "reason": "no_judged_not_relevant_negative"})
    kept = []
    for item in items:
        kinds = identifier_kinds(item["question"], item["passage"])
        if kinds:
            rejections.append({"role": "EVIDENCE", "item_id": item["item_id"], "reason": "identifier_found",
                               "detail": kinds})
            continue
        kept.append(item)
    return kept


# --------------------------------------------------------------------------- VERIFY


def build_verify(inputs: Mapping[str, Any], rejections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Positives: (hop claim, the sentence(s) covering the hop's gold quote) for every hop whose gold is
    exactly ONE quote (so the sentence alone carries the hop); multi-quote hops are excluded and counted.
    Negatives, one each per positive, seeded:
      mismatch - the claim with a positive sentence of a DIFFERENT question of the SAME category whose
                 gold chunks share no chunk with this question;
      judged_not_supporting - the claim with a seeded sentence of a pooled candidate passage of a
                 (question, document) pair judged to support no hop."""
    passages = inputs["passages"]
    supporting = _supporting(inputs["judgments"])
    not_relevant = _not_relevant_docs(inputs["judgments"])
    pool = {(p["question_id"], p["doc_id"]): p for p in inputs["pool"]}
    positives: list[dict[str, Any]] = []
    for q in inputs["questions"]:
        for hop in q["hops"]:
            if len(hop["gold"]) != 1:
                rejections.append({"role": "VERIFY", "item_id": f"{q['question_id']}-h{hop['hop']}",
                                   "reason": "multi_quote_hop_not_a_single_sentence_positive"})
                continue
            g = hop["gold"][0]
            text = passages[g["chunk_id"]]["text"]
            spans = sentence_spans(text)
            at = text.find(g["quote"])
            idx = covering(spans, at, at + len(g["quote"]))
            sentence = text[spans[idx[0]][0]: spans[idx[-1]][1]]
            positives.append({"question_id": q["question_id"], "category": q["category"], "hop": hop["hop"],
                              "claim": hop["claim"], "sentence": sentence, "chunk_id": g["chunk_id"]})
    chunks_of: dict[str, set[str]] = defaultdict(set)
    for q in inputs["questions"]:
        for hop in q["hops"]:
            chunks_of[q["question_id"]].update(g["chunk_id"] for g in hop["gold"])
    items: list[dict[str, Any]] = []
    for pos in positives:
        qid, hop = pos["question_id"], pos["hop"]
        base = {"question_id": qid, "category": pos["category"], "hop": hop, "claim": pos["claim"]}
        pid = f"VF-{qid}-h{hop}-P"
        items.append({**base, "item_id": pid, "split": split_of(pid), "kind": "positive",
                      "sentence": pos["sentence"], "source_chunk_id": pos["chunk_id"], "gold": "yes"})
        rng = _rng("verify", qid, hop)
        others = [o for o in positives if o["category"] == pos["category"] and o["question_id"] != qid
                  and not (chunks_of[o["question_id"]] & chunks_of[qid])]
        if others:
            other = rng.choice(others)
            mid = f"VF-{qid}-h{hop}-M"
            items.append({**base, "item_id": mid, "split": split_of(mid), "kind": "mismatch",
                          "sentence": other["sentence"], "source_chunk_id": other["chunk_id"], "gold": "no"})
        else:
            rejections.append({"role": "VERIFY", "item_id": pid, "reason": "no_same_category_mismatch"})
        docs = [d for d in not_relevant.get(qid, []) if (qid, d) in pool]
        cands = [c for d in docs for c in pool[(qid, d)]["candidate_passages"] if c["chunk_id"] not in supporting[qid]]
        if cands:
            cand = cands[rng.randrange(len(cands))]
            spans = sentence_spans(cand["text"])
            s, e = spans[rng.randrange(len(spans))]
            jid = f"VF-{qid}-h{hop}-J"
            items.append({**base, "item_id": jid, "split": split_of(jid), "kind": "judged_not_supporting",
                          "sentence": cand["text"][s:e], "source_chunk_id": cand["chunk_id"], "gold": "no"})
        else:
            rejections.append({"role": "VERIFY", "item_id": pid, "reason": "no_judged_not_supporting_negative"})
    kept = []
    for item in items:
        kinds = identifier_kinds(item["claim"], item["sentence"])
        if kinds:
            rejections.append({"role": "VERIFY", "item_id": item["item_id"], "reason": "identifier_found",
                               "detail": kinds})
            continue
        kept.append(item)
    return kept


# --------------------------------------------------------------------------- ROUTE (independent agents)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm_query(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def route_pool() -> list[dict[str, Any]]:
    """Every authored query with a stable item id, de-duplicated across authors (first author wins)."""
    seen: set[str] = set()
    out = []
    for author in ROUTE_AUTHORS:
        for row in _jsonl(DRAFTS / f"route_author_{author}.jsonl"):
            item_id = f"RT-{author}{int(row['n']):02d}"
            out.append({"item_id": item_id, "author": author, "query": row["query"],
                        "author_label": row["label"], "boundary": row.get("boundary"),
                        "duplicate": _norm_query(row["query"]) in seen})
            seen.add(_norm_query(row["query"]))
    return out


def build_route(rejections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gold = the author label when BOTH blind verifiers agree with it (verifier 1: same model family as
    the authors; verifier 2: a different model family, added because verifier 1 agreed on every item);
    otherwise the adjudicator's choice among the candidate labels; an item the adjudicator marks
    'no_agreement' (or a label nobody proposed) is dropped and counted."""
    verifier = {r["item_id"]: r["label"] for r in _jsonl(DRAFTS / "route_verifier.jsonl")}
    verifier_2 = {r["item_id"]: r["label"] for r in _jsonl(DRAFTS / "route_verifier_2.jsonl")}
    adjudicated = {r["item_id"]: r for r in _jsonl(DRAFTS / "route_adjudication.jsonl")} \
        if (DRAFTS / "route_adjudication.jsonl").exists() else {}
    items = []
    for row in route_pool():
        item_id = row["item_id"]
        if row["duplicate"]:
            rejections.append({"role": "ROUTE", "item_id": item_id, "reason": "duplicate_query_across_authors"})
            continue
        if row["author_label"] not in ROUTE_LABELS:
            rejections.append({"role": "ROUTE", "item_id": item_id, "reason": "author_label_outside_set"})
            continue
        v, v2 = verifier.get(item_id), verifier_2.get(item_id)
        if v == v2 == row["author_label"]:
            gold, how = v, "author_verifier_agree"
        else:
            decision = adjudicated.get(item_id)
            if decision is None:
                raise SystemExit(f"{item_id}: disagreement without an adjudication record")
            if decision["label"] not in (row["author_label"], v, v2):
                rejections.append({"role": "ROUTE", "item_id": item_id, "reason": "no_agreement",
                                   "detail": f"author={row['author_label']} verifier={v} verifier_2={v2}"})
                continue
            gold, how = decision["label"], "adjudicated"
        kinds = identifier_kinds(row["query"])
        if kinds:
            rejections.append({"role": "ROUTE", "item_id": item_id, "reason": "identifier_found", "detail": kinds})
            continue
        items.append({"item_id": item_id, "split": split_of(item_id), "query": row["query"], "gold": gold,
                      "author": row["author"], "author_label": row["author_label"], "verifier_label": v,
                      "verifier_2_label": v2, "agreement": how, "boundary": row["boundary"]})
    return items


# --------------------------------------------------------------------------- validation and digests


def validate(role: str, items: Sequence[Mapping[str, Any]]) -> list[str]:
    problems: list[str] = []
    ids = [i["item_id"] for i in items]
    if len(ids) != len(set(ids)):
        problems.append("duplicate item ids")
    for item in items:
        if item["split"] != split_of(item["item_id"]):
            problems.append(f"{item['item_id']}: split is not sha256(item_id) parity")
    if role == "ROUTE":
        counts = Counter(i["gold"] for i in items)
        short = {lab: counts[lab] for lab in ROUTE_LABELS if counts[lab] < ROUTE_MIN_PER_INTENT}
        if short:
            problems.append(f"intents below {ROUTE_MIN_PER_INTENT}: {short}")
    if role == "EXTRACT":
        for item in items:
            for s, e, t in item["gold"]:
                if not (0 <= s < e <= len(item["text"])) or t not in EXTRACT_TYPES:
                    problems.append(f"{item['item_id']}: bad span {s},{e},{t}")
    if role == "EVIDENCE":
        for item in items:
            if any(g >= len(item["sentences"]) for g in item["gold"]):
                problems.append(f"{item['item_id']}: gold sentence index out of range")
            if item["kind"] == "positive" and not item["gold"]:
                problems.append(f"{item['item_id']}: positive without a gold sentence")
    if role == "VERIFY":
        if {i["gold"] for i in items} - {"yes", "no"}:
            problems.append("VERIFY gold outside yes/no")
    return problems


def _write(path: Path, body: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                    newline="\n")


def _gold_file(role: str, items: list[dict[str, Any]], construction: Mapping[str, Any]) -> dict[str, Any]:
    return {"schema": SCHEMA, "role": role, "version": VERSION, "split_rule": "sha256(item_id) parity: even -> tuning, "
            "odd -> held_out", "construction": dict(construction), "items": sorted(items, key=lambda i: i["item_id"])}


def summary(role: str, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(items), "by_split": dict(Counter(i["split"] for i in items))}
    if role in ("ROUTE", "VERIFY"):
        out["by_gold"] = dict(sorted(Counter(i["gold"] for i in items).items()))
        out["by_split_gold"] = {s: dict(sorted(Counter(i["gold"] for i in items if i["split"] == s).items()))
                                for s in ("tuning", "held_out")}
    if role in ("EVIDENCE", "VERIFY"):
        out["by_kind"] = dict(sorted(Counter(i["kind"] for i in items).items()))
    if role == "EXTRACT":
        out["mentions"] = sum(len(i["gold"]) for i in items)
        out["by_type"] = dict(sorted(Counter(t for i in items for _, _, t in i["gold"]).items()))
    if role == "ROUTE":
        out["by_agreement"] = dict(Counter(i["agreement"] for i in items))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("derived", "route", "digests"))
    args = parser.parse_args(argv)
    if args.step == "derived":
        inputs = load_inputs()
        rejections: list[dict[str, Any]] = []
        source = {"w7s1_evalset_sha256": EVALSET_SHA256, "passage_export_sha256": PASSAGE_EXPORT_SHA256,
                  "seed": SEED, "builder": "scripts/w8_gold.py"}
        for role, build in (("EXTRACT", build_extract), ("EVIDENCE", build_evidence), ("VERIFY", build_verify)):
            items = build(inputs, rejections)
            problems = validate(role, items)
            if problems:
                raise SystemExit(f"{role}: {problems[:5]}")
            _write(GOLD / f"{role.lower()}.json", _gold_file(role, items, {**source, "doc": build.__doc__ or ""}))
            print(role, json.dumps(summary(role, items)))
        _write(GOLD / "rejections_derived.json", rejections)
        print("rejections", dict(Counter((r["role"], r["reason"]) for r in rejections)))
    elif args.step == "route":
        rejections = []
        items = build_route(rejections)
        problems = validate("ROUTE", items)
        if problems:
            print("ROUTE problems:", problems)
        _write(GOLD / "route.json", _gold_file("ROUTE", items, {"authors": list(ROUTE_AUTHORS),
                                                                 "doc": build_route.__doc__ or ""}))
        _write(GOLD / "rejections_route.json", rejections)
        print("ROUTE", json.dumps(summary("ROUTE", items)))
        print("rejections", dict(Counter(r["reason"] for r in rejections)))
        return 1 if problems else 0
    else:
        digests = {}
        for role in ROLES:
            body = json.loads((GOLD / f"{role.lower()}.json").read_text(encoding="utf-8"))
            problems = validate(role, body["items"])
            if problems:
                raise SystemExit(f"{role}: {problems[:5]}")
            sha = canonical_sha256(body["items"])
            digests[role] = {"file": f"reports/w8/gold/{role.lower()}.json", "canonical_sha256": sha,
                             "dataset_identity": f"dataset:w8-{role.lower()}-gold@{VERSION}#{sha}",
                             **summary(role, body["items"])}
        digests["REWRITE"] = {"file": "reports/w7s1/evalset/evalset.json", "canonical_sha256": EVALSET_SHA256,
                              "dataset_identity": f"dataset:w7s1-evalset@1.0.0#{EVALSET_SHA256}",
                              "note": "reused unchanged (resolution roles.REWRITE)"}
        _write(GOLD / "DIGESTS.json", {"schema": "mao.w8.gold_digests/1.0.0", "canonicalisation":
                                       "sha256 of json.dumps(items sorted by item_id, sort_keys, compact, utf-8)",
                                       "sets": digests})
        print(json.dumps(digests, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
