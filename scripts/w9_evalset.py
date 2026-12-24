"""W9 / L9E: status, mechanical validation and freeze of the independent W9 evaluation set (w9-evalset@1.0.0).

``status``  per author file and category: authored, verified accept / reject, unverified; category accepted
            counts against the declared targets (GUIDELINES.md) and the replacement-round trigger (< 80 %).
``freeze``  refuses while any authored question has no verdict (or more than one). Otherwise: accept-only,
            verifier quote fixes / gold drops applied, the declared mechanical checks re-run (REUSED from
            scripts/w7s1_evalset.py: quote exactness, document membership, relation categories span >= 2
            documents with no document gold for every hop, question/title content-token Jaccard <= 0.5, OOC
            absence search), then W9's own: content-token Jaccard <= 0.5 with every W7-S1 question, and
            within the set a pair above 0.5 rejects the lexicographically later question_id. Split:
            sha256(question_id) parity. Writes reports/w9/evalset/{evalset.json, rejections.json,
            construction.json, drafts/*} and prints the canonical sha256 - committed before any arm or
            signal is computed.

The annotation sandbox (drafts, passage copy) lives in the artifact cache: ~/.cache/mao/artifacts/w9/annot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w7s1_evalset import check_question, content_tokens, jaccard, split_of  # noqa: E402

ANNOT = Path.home() / ".cache" / "mao" / "artifacts" / "w9" / "annot"
EVALSET_DIR = _REPO_ROOT / "reports" / "w9" / "evalset"
W7S1_EVALSET = _REPO_ROOT / "reports" / "w7s1" / "evalset" / "evalset.json"
SCHEMA = "mao.w9.evalset/1.0.0"
PASSAGE_EXPORT_SHA256 = "50bc3e4c406b744b61fd1f199b82df177fc74a8be951531177f81b6d384ceae0"
DISJOINT_JACCARD_MAX = 0.5
#: declared targets (GUIDELINES.md, committed c049b91 before any annotation)
TARGETS: dict[str, int] = {"C-AB": 60, "C-DPD": 10, "C-MDC": 10, "C-GPT": 10, "C-BDI": 10, "C-MH": 20,
                           "C-SYN": 40, "OOC": 80}
MULTIHOP = ("C-DPD", "C-MDC", "C-GPT", "C-BDI", "C-MH")
MULTIHOP_TARGET = 60
REPLACEMENT_TRIGGER = 0.8


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load(annot: Path = ANNOT) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    questions: dict[str, dict[str, Any]] = {}
    for path in sorted((annot / "out").glob("author_*.jsonl")):
        for q in _jsonl(path):
            if q["question_id"] in questions:
                raise SystemExit(f"duplicate question_id {q['question_id']} ({path.name})")
            questions[q["question_id"]] = {**q, "_source": path.name}
    verdicts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted((annot / "out").glob("verifier_*.jsonl")):
        for v in _jsonl(path):
            verdicts[v["question_id"]].append({**v, "_source": path.name})
    return questions, dict(verdicts)


def _accepted_by_category(questions: dict[str, Any], verdicts: dict[str, Any]) -> Counter[str]:
    return Counter(q["category"] for qid, q in questions.items()
                   if [v["verdict"] for v in verdicts.get(qid, [])] == ["accept"])


def status(annot: Path = ANNOT) -> dict[str, Any]:
    questions, verdicts = load(annot)
    by_file: dict[str, Counter[str]] = defaultdict(Counter)
    for qid, q in questions.items():
        vs = verdicts.get(qid, [])
        key = "unverified" if not vs else ("multiple_verdicts" if len(vs) > 1 else vs[0]["verdict"])
        by_file[q["_source"]][key] += 1
    accepted = _accepted_by_category(questions, verdicts)
    cats = {c: {"target": t, "accepted": accepted.get(c, 0),
                "below_replacement_trigger": accepted.get(c, 0) < REPLACEMENT_TRIGGER * t} for c, t in TARGETS.items()}
    orphan = sorted(set(verdicts) - set(questions))
    return {"authored": len(questions), "verdicts": sum(map(len, verdicts.values())), "orphan_verdicts": orphan,
            "by_file": {k: dict(v) for k, v in sorted(by_file.items())}, "by_category": cats,
            "multihop": {"target": MULTIHOP_TARGET, "accepted": sum(accepted.get(c, 0) for c in MULTIHOP)}}


def apply_verdict(q: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    fixed = json.loads(json.dumps(q))
    for fix in verdict.get("quote_fixes") or []:
        for hop in fixed.get("hops") or []:
            for g in hop.get("gold") or []:
                if g.get("chunk_id") == fix.get("chunk_id") and g.get("quote") == fix.get("old"):
                    g["quote"] = fix.get("new")
    drops = [d if isinstance(d, dict) else {"chunk_id": d} for d in verdict.get("drop_gold") or []]
    for hop in fixed.get("hops") or []:
        dropped = {d["chunk_id"] for d in drops if d.get("hop") in (None, hop.get("hop"))}
        hop["gold"] = [g for g in hop.get("gold") or [] if g.get("chunk_id") not in dropped]
    fixed.pop("_source", None)
    return fixed


def select(questions: dict[str, dict[str, Any]], verdicts: dict[str, list[dict[str, Any]]],
           passages: dict[str, Any], titles: dict[str, str], w7s1_questions: Sequence[str]
           ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Accepted questions that pass every mechanical check, and every rejection with its reason."""
    title_tokens = {d: content_tokens(t) for d, t in titles.items()}
    w7s1_tokens = [content_tokens(t) for t in w7s1_questions]
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for qid in sorted(questions):
        q = questions[qid]
        (verdict,) = verdicts[qid]
        if verdict["verdict"] != "accept":
            rejected.append({"question_id": qid, "category": q["category"], "stage": "verifier",
                             "reason": verdict.get("reasons"), "verifier": verdict["_source"]})
            continue
        fixed = apply_verdict(q, verdict)
        problems = check_question(fixed, passages, title_tokens)
        tokens = content_tokens(fixed["question"])
        worst = max((jaccard(tokens, t) for t in w7s1_tokens), default=0.0)
        if worst > DISJOINT_JACCARD_MAX:
            problems.append(f"content-token Jaccard {worst:.2f} > {DISJOINT_JACCARD_MAX} with a W7-S1 question")
        twin = next((k["question_id"] for k in kept
                     if jaccard(tokens, content_tokens(k["question"])) > DISJOINT_JACCARD_MAX), None)
        if twin is not None:  # sorted order: the kept one is the lexicographically earlier id
            problems.append(f"near-duplicate of {twin} (content-token Jaccard > {DISJOINT_JACCARD_MAX})")
        if problems:
            rejected.append({"question_id": qid, "category": q["category"], "stage": "mechanical", "reason": problems})
            continue
        fixed["split"] = split_of(qid)
        kept.append(fixed)
    return kept, rejected


def owed_rounds(accepted: dict[str, int], plan: dict[str, Any]) -> list[str]:
    """Categories below the replacement trigger whose ONE declared replacement round has not been run."""
    run = {plan["replacement_round"]["category"]} if "replacement_round" in plan else set()
    return [c for c, t in TARGETS.items() if accepted.get(c, 0) < REPLACEMENT_TRIGGER * t and c not in run]


def freeze(annot: Path = ANNOT, out_dir: Path = EVALSET_DIR) -> dict[str, Any]:
    questions, verdicts = load(annot)
    missing = sorted(q for q in questions if len(verdicts.get(q, [])) != 1)
    orphan = sorted(set(verdicts) - set(questions))
    if missing or orphan:
        raise SystemExit(f"refusing to freeze: {len(missing)} questions without exactly one verdict "
                         f"(e.g. {missing[:5]}), {len(orphan)} orphan verdicts")
    if hashlib.sha256((annot / "passages.jsonl").read_bytes()).hexdigest() != PASSAGE_EXPORT_SHA256:
        raise SystemExit("the sandbox passage copy is not the pinned W7-S1 export; refusing")
    passages = {p["chunk_id"]: p for p in _jsonl(annot / "passages.jsonl")}
    titles = dict(line.split("\t", 1) for line in (annot / "titles.tsv").read_text(encoding="utf-8").splitlines())
    w7s1 = [q["question"] for q in json.loads(W7S1_EVALSET.read_text(encoding="utf-8"))["questions"]]
    kept, rejected = select(questions, verdicts, passages, titles, w7s1)

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for q in kept:
        counts[q["category"]][q["split"]] += 1
    plan = json.loads((annot / "SUCCESSOR_PLAN.json").read_text(encoding="utf-8"))
    owed = owed_rounds({c: sum(v.values()) for c, v in counts.items()}, plan)
    if owed:
        raise SystemExit(f"refusing to freeze: {owed} below {REPLACEMENT_TRIGGER:.0%} of target without the declared "
                         "replacement round")
    shortfalls ={c: {"target": t, "accepted": sum(counts[c].values()), "short_by": t - sum(counts[c].values())}
                  for c, t in TARGETS.items() if sum(counts[c].values()) < t}
    body = {
        "schema": SCHEMA, "frozen": True, "passage_export_sha256": PASSAGE_EXPORT_SHA256,
        "split_rule": "sha256(question_id) parity within category: even -> tuning, odd -> held_out",
        "construction": "reports/w9/evalset/CONSTRUCTION.md (+ construction.json)",
        "limitations": [
            "authors and verifiers are AI agents, not clinicians; gold states only what the quoted passages say",
            "independence enforced by instruction and sandbox location (agents technically had a shell)",
            "replacement authors' seed slices were declared in the successor plan; the lost originals' slices "
            "were not recorded",
            "Corpus V1 is dementia/neurology-heavy with cardiology and hepatology",
        ] + ([f"category shortfalls recorded in construction.json: {sorted(shortfalls)}"] if shortfalls else []),
        "questions": kept,
    }
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    drafts = out_dir / "drafts"
    drafts.mkdir(exist_ok=True)
    for path in sorted((annot / "out").glob("*.jsonl")):
        shutil.copyfile(path, drafts / path.name)
    shutil.copyfile(annot / "SUCCESSOR_PLAN.json", drafts / "SUCCESSOR_PLAN.json")

    def write(name: str, obj: Any) -> None:
        (out_dir / name).write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                    encoding="utf-8", newline="\n")

    write("evalset.json", {**body, "evalset_sha256": digest})
    write("rejections.json", rejected)
    construction = {
        "evalset_sha256": digest, "authored": len(questions), "accepted": len(kept), "rejected": len(rejected),
        "rejected_by_stage": dict(Counter(r["stage"] for r in rejected)),
        "by_category_split": {c: dict(v) for c, v in sorted(counts.items())},
        "targets": TARGETS, "multihop": {"target": MULTIHOP_TARGET,
                                         "accepted": sum(sum(counts[c].values()) for c in MULTIHOP)},
        "shortfalls": shortfalls,
        "replacement_round_rule": f"a category below {REPLACEMENT_TRIGGER:.0%} of target after verification gets ONE "
                                  "replacement round of at most ceil(1.25 x shortfall) questions (GUIDELINES.md)",
        "below_replacement_trigger_at_freeze": {c: math.ceil(1.25 * s["short_by"]) for c, s in shortfalls.items()
                                                if s["accepted"] < REPLACEMENT_TRIGGER * s["target"]},
        "replacement_rounds_run": [plan["replacement_round"]["category"]] if "replacement_round" in plan else [],
        "drafts_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(drafts.glob("*.jsonl"))},
        "successor_plan": {k: plan[k] for k in ("authority", "infra_retry_pool", "authors", "slice_note", "verifiers",
                                                "incidents", "replacement_round") if k in plan},
    }
    write("construction.json", construction)
    return construction


def load_frozen(path: Path = EVALSET_DIR / "evalset.json") -> dict[str, Any]:
    """The frozen set, refused if its recorded digest is not the digest of its content."""
    data = json.loads(path.read_text(encoding="utf-8"))
    recorded = data.pop("evalset_sha256")
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != recorded:
        raise SystemExit("w9 evalset.json does not hash to its recorded digest; refusing")
    data["evalset_sha256"] = recorded
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("status", "freeze"))
    args = parser.parse_args(argv)
    out = status() if args.step == "status" else freeze()
    print(json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False)[:8000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
