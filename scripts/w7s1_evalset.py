"""W7-S1 (S1E): validate the independent evaluation set, apply the verifier's verdicts, split and freeze it.

``validate``  mechanical checks on author drafts: schema, category codes, every quote an exact
              substring of its cited passage (and the passage in the cited document), relation
              categories span >= 2 documents, question/title content-token Jaccard <= 0.5, OOC has
              an absence search. Writes a validation report.
``freeze``    merges drafts with the verifier's verdicts (accept only), applies recorded quote fixes,
              re-validates, assigns the deterministic split (sha256(question_id) parity: even ->
              tuning, odd -> held_out), writes ``evalset.json`` and prints its sha256 - committed before any arm runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

CACHE = Path.home() / ".cache" / "mao" / "artifacts" / "w7s1"
EVALSET_DIR = _REPO_ROOT / "reports" / "w7s1" / "evalset"
DRAFTS = EVALSET_DIR / "drafts"
SCHEMA = "mao.w7s1.evalset/1.0.0"
CATEGORIES = {"C-DPD": "DPD", "C-GPT": "GPT", "C-BDI": "BDI", "C-MDC": "MDC", "C-SYN": "SYN", "C-MH": "MH",
              "C-AB": "AB", "OOC": "OOC"}
RELATION_CATEGORIES = frozenset({"C-DPD", "C-GPT", "C-BDI", "C-MDC", "C-MH"})
TITLE_JACCARD_MAX = 0.5
STOPWORDS = frozenset("""a an and are as at be by can do does for from has have how in into is it its of on or
that the their there these this to was were what when which who why will with within without than than
patients patient study studies""".split())


def content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def load_passages() -> dict[str, dict[str, Any]]:
    return {p["chunk_id"]: p for p in map(json.loads, (CACHE / "passages.jsonl").read_text(encoding="utf-8").splitlines())}


def load_titles() -> dict[str, str]:
    return dict(line.split("\t", 1) for line in (CACHE / "titles.tsv").read_text(encoding="utf-8").splitlines())


def check_question(q: Mapping[str, Any], passages: Mapping[str, Mapping[str, Any]],
                   title_tokens: Mapping[str, set[str]]) -> list[str]:
    """Every mechanical problem with one question (empty list = passes)."""
    problems: list[str] = []
    category = q.get("category")
    if category not in CATEGORIES:
        return [f"unknown category {category!r}"]
    if not str(q.get("question_id", "")).startswith(CATEGORIES[category] + "-"):
        problems.append("question_id does not carry the category code")
    text = str(q.get("question") or "").strip()
    if not text:
        problems.append("empty question")
    worst = max((jaccard(content_tokens(text), t) for t in title_tokens.values()), default=0.0)
    if worst > TITLE_JACCARD_MAX:
        problems.append(f"question/title content-token Jaccard {worst:.2f} > {TITLE_JACCARD_MAX}")
    hops = q.get("hops") or []
    if category == "OOC":
        if hops:
            problems.append("OOC question carries hops")
        if not q.get("absence_search"):
            problems.append("OOC question has no absence_search")
        return problems
    if not hops:
        problems.append("no hops")
    docs: set[str] = set()
    for hop in hops:
        gold = hop.get("gold") or []
        if not gold:
            problems.append(f"hop {hop.get('hop')} has no gold passage")
        for g in gold:
            passage = passages.get(g.get("chunk_id", ""))
            if passage is None:
                problems.append(f"hop {hop.get('hop')}: unknown chunk_id {str(g.get('chunk_id'))[:20]}")
                continue
            if passage["doc_id"] != g.get("doc_id"):
                problems.append(f"hop {hop.get('hop')}: chunk belongs to {passage['doc_id']}, not {g.get('doc_id')}")
            quote = str(g.get("quote") or "")
            if not quote or quote not in passage["text"]:
                problems.append(f"hop {hop.get('hop')}: quote is not an exact substring of {g['chunk_id'][:16]}")
            docs.add(passage["doc_id"])
    if category in RELATION_CATEGORIES:
        if len(hops) < 2:
            problems.append("relation category needs >= 2 hops")
        hop_docs = [{g.get("doc_id") for g in hop.get("gold") or []} for hop in hops]
        if len(docs) < 2:
            problems.append("relation category needs >= 2 distinct documents")
        elif hop_docs and set.intersection(*hop_docs):
            problems.append("a single document is gold for every hop, so one document answers the chain")
    return problems


def split_of(question_id: str) -> str:
    return "tuning" if int(hashlib.sha256(question_id.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "held_out"


def _drafts(pattern: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(DRAFTS.glob(pattern)):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append({**json.loads(line), "_source": path.name})
    return rows


def validate() -> dict[str, Any]:
    passages, titles = load_passages(), load_titles()
    title_tokens = {d: content_tokens(t) for d, t in titles.items()}
    questions = _drafts("author_*.jsonl")
    report = {"questions": len(questions), "by_category": dict(Counter(q.get("category") for q in questions)),
              "problems": {q.get("question_id", f"#{i}"): p for i, q in enumerate(questions)
                           if (p := check_question(q, passages, title_tokens))}}
    dup = [k for k, n in Counter(q.get("question_id") for q in questions).items() if n > 1]
    if dup:
        report["duplicate_ids"] = dup
    (EVALSET_DIR / "validation.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n",
                                                 encoding="utf-8", newline="\n")
    return report


def freeze() -> dict[str, Any]:
    passages, titles = load_passages(), load_titles()
    title_tokens = {d: content_tokens(t) for d, t in titles.items()}
    questions = {q["question_id"]: q for q in _drafts("author_*.jsonl")}
    verdicts = {v["question_id"]: v for v in _drafts("verifier*.jsonl")}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for qid, q in sorted(questions.items()):
        verdict = verdicts.get(qid)
        if verdict is None or verdict.get("verdict") != "accept":
            rejected.append({"question_id": qid, "category": q.get("category"),
                             "reason": "not verified" if verdict is None else verdict.get("reasons")})
            continue
        fixed = dict(q)
        for fix in verdict.get("quote_fixes") or []:
            for hop in fixed.get("hops") or []:
                for g in hop.get("gold") or []:
                    if g.get("chunk_id") == fix.get("chunk_id") and g.get("quote") == fix.get("old"):
                        g["quote"] = fix.get("new")
        drops = [d if isinstance(d, dict) else {"chunk_id": d} for d in verdict.get("drop_gold") or []]
        for hop in fixed.get("hops") or []:
            dropped = {d["chunk_id"] for d in drops if d.get("hop") in (None, hop.get("hop"))}
            hop["gold"] = [g for g in hop.get("gold") or [] if g.get("chunk_id") not in dropped]
        problems = check_question(fixed, passages, title_tokens)
        if problems:
            rejected.append({"question_id": qid, "category": q.get("category"), "reason": problems})
            continue
        fixed.pop("_source", None)
        fixed["split"] = split_of(qid)
        accepted.append(fixed)
    body = {"schema": SCHEMA, "passage_export_sha256": json.loads(
                (_REPO_ROOT / "manifests" / "candidates" / "w7s1.inputs.manifest.json").read_text(encoding="utf-8"))
                ["exports"]["passages"]["sha256"],
            "split_rule": "sha256(question_id) parity: even -> tuning, odd -> held_out",
            "questions": accepted}
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    (EVALSET_DIR / "evalset.json").write_text(json.dumps({**body, "evalset_sha256": digest}, indent=1,
                                                         sort_keys=True, ensure_ascii=False) + "\n",
                                              encoding="utf-8", newline="\n")
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for q in accepted:
        counts[q["category"]][q["split"]] += 1
    summary = {"evalset_sha256": digest, "accepted": len(accepted), "rejected": len(rejected),
               "by_category_split": {c: dict(v) for c, v in sorted(counts.items())}}
    (EVALSET_DIR / "rejections.json").write_text(json.dumps(rejected, indent=1, ensure_ascii=False) + "\n",
                                                 encoding="utf-8", newline="\n")
    return summary


def load_frozen(path: Path = EVALSET_DIR / "evalset.json") -> dict[str, Any]:
    """The frozen set, refused if its recorded digest is not the digest of its content."""
    data = json.loads(path.read_text(encoding="utf-8"))
    recorded = data.pop("evalset_sha256")
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != recorded:
        raise SystemExit("evalset.json does not hash to its recorded digest; refusing")
    data["evalset_sha256"] = recorded
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("validate", "freeze"))
    args = parser.parse_args(argv)
    print(json.dumps(validate() if args.step == "validate" else freeze(), indent=1, sort_keys=True)[:6000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
