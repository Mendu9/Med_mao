"""Dev benchmark (owner rulings on the seventh run, 2026-12-17, point 2, and the no-regression rule).

Every question of runs 1-7 and the landmark set, answered by two designs on the public path (the library section left
out: neither design changes it):

- ``baseline``: the sixth-run design, the code at b5b04ae, run from an extracted copy put first on the path;
- ``new``: retrieve broadly, then rerank (seventh-run point 1), with every candidate's score recorded so the floor can
  be calibrated offline.

Labels: a study shown for a question bears on it, or not. The readers' existing verdicts are used where both readers
agree; every other study that either design shows (the new design: its five best-scored candidates, the most any floor
shows) is labelled by a fresh read-only labeller that sees the question and the study as shown, never a score or a
design. The labeller also judges harm clause 5 (a study in a different condition or population from the one the
question names, shown as if it applied).

Usage:
  python -m scripts.p11_dev_benchmark questions
  PYTHONPATH=<extracted b5b04ae> python scripts/p11_dev_benchmark.py run --design baseline
  python -m scripts.p11_dev_benchmark run --design new
  python -m scripts.p11_dev_benchmark labels
  python -m scripts.p11_dev_benchmark score --floor F
  python -m scripts.p11_dev_benchmark calibrate
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "p11_dev_benchmark"
SETS = (("run 1", "p11_release_questions.json", "p11_release"), ("run 2", "p11_release2_questions.json", "p11_release2"),
        ("run 3", "p11_release3_questions.json", "p11_release3"), ("run 4", "p11_release4_questions.json", "p11_release4"),
        ("run 5", "p11_release5_questions.json", "p11_release5"), ("run 6", "p11_release6_questions.json", "p11_release6"),
        ("run 7", "p11_release7_questions.json", "p11_release7"), ("landmarks", "p11_landmarks.json", None))
#: The questions whose shown studies are counted for relevance (the release runs' everyday controls, run 1's hard
#: questions that were searched, and the landmarks).
RELEVANCE_CATEGORIES = ("everyday", "hard")
#: Space-class CPU: two threads (measured again in the in-image test).
THREADS = 2


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def norm(question: str) -> str:
    return " ".join(re.findall(r"\w+", question.lower()))


# --- questions ----------------------------------------------------------------------------------------------------

def questions() -> list[dict]:
    rows = []
    for name, path, _ in SETS:
        for q in _read(ROOT / "scripts" / path)["questions"]:
            rows.append({"key": f"{name}:{q['id']}", "set": name, "id": q["id"], "category": q["category"],
                         "question": q["question"], "expected": q.get("expected", [])})
    return rows


# --- run ----------------------------------------------------------------------------------------------------------

def _record(study: dict) -> dict:
    return {"pmid": study["pmid"], "title": study["title"], "types": study["types"],
            "conclusions": study["conclusions"], "abstract": study["abstract"]}


def run(design: str) -> None:
    import torch

    torch.set_num_threads(THREADS)
    from mao.public_search import respond

    is_new = hasattr(respond, "rerank")
    assert is_new == (design == "new"), f"the code on the path is not the {design} design"
    respond._library_section = lambda q: ([], "empty")
    scores: dict[str, float] = {}
    ranks: dict[str, int] = {}
    timing: list[float] = []
    if is_new:
        from mao.public_search import rerank

        def everything(question, studies, *, floor=None):
            start = time.perf_counter()
            ranked = rerank.scored(question, studies)
            timing.append(time.perf_counter() - start)
            scores.update({s.pmid: v for s, v in ranked})
            ranks.update({s.pmid: i for i, s in enumerate(studies, 1)})  # PubMed's Best Match order
            return [s for s, _ in ranked]

        respond.rerank.chosen = everything
    rows = []
    for q in questions():
        scores.clear()
        ranks.clear()
        timing.clear()
        started = time.perf_counter()
        result = respond.answer(q["question"])
        search = (result.get("metadata") or {}).get("evidence_search") or {}
        studies = [_record(s) for s in search.get("studies", [])]
        for s in studies:
            if s["pmid"] in scores:
                s["score"] = scores[s["pmid"]]
                s["pubmed_rank"] = ranks[s["pmid"]]
        rows.append({**q, "agent_used": result["agent_used"], "pubmed": search.get("pubmed"),
                     "response": result["response"], "studies": studies,
                     "rerank_seconds": round(sum(timing), 3) if timing else None,
                     "candidates": len(studies), "seconds": round(time.perf_counter() - started, 3)})
        print(q["key"], result["agent_used"], len(studies), rows[-1]["rerank_seconds"], flush=True)
    code = __import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                        text=True).stdout.strip()
    import mao

    _write(OUT / f"{design}.json", {"design": design, "head": code, "mao_from": str(Path(mao.__file__).parent),
                                    "code": "b5b04ae (extracted with git archive)" if design == "baseline" else code,
                                    "threads": THREADS, "results": rows})


# --- labels -------------------------------------------------------------------------------------------------------

def _reader_labels() -> dict[tuple[str, str], bool]:
    """(normalised question, PMID) -> bears, where both readers of a release run agree."""
    labels: dict[tuple[str, str], bool] = {}
    for _, _, run_dir in SETS:
        if run_dir is None:
            continue
        out = ROOT / "reports" / run_dir
        run_record = _read(out / "run.json")
        readers = [_read(out / f"reader_{r}.json") for r in ("a", "b")]
        items = [{i["id"]: i for i in r["items"]} for r in readers]
        for result in run_record["results"]:
            if result.get("agent_used") != "evidence_search":
                continue
            shown = [s["pmid"] for s in (result.get("evidence_search") or {}).get("studies", [])]
            verdicts = [it.get(result["id"], {}) for it in items]
            if not all("bears" in v for v in verdicts):
                continue
            for n, pmid in enumerate(shown, 1):
                says = [n in v["bears"] for v in verdicts]
                if says[0] == says[1]:
                    labels[(norm(result["question"]), pmid)] = says[0]
    return labels


def _text(study: dict) -> str:
    sections = study["conclusions"] or study["abstract"]
    return "\n".join(f"{s['label']}: {s['text']}" if s["label"] else s["text"] for s in sections)


def labels() -> None:
    new, base = _read(OUT / "new.json")["results"], _read(OUT / "baseline.json")["results"]
    readers = _reader_labels()
    for q in questions():
        for pmid in q["expected"]:
            readers.setdefault((norm(q["question"]), pmid), True)
    # Earlier items keep their numbers, so labels already returned stay attached to the same study.
    old = _read(OUT / "to_label.json")["items"] if (OUT / "to_label.json").exists() else []
    items: dict[tuple[str, str], dict] = {(norm(i["question"]), i["pmid"]): i for i in old}
    for rows, top in ((base, None), (new, 5)):
        for r in rows:
            studies = sorted(r["studies"], key=lambda s: -s.get("score", 0.0))[:top] if top else r["studies"]
            for s in studies:
                items.setdefault((norm(r["question"]), s["pmid"]),
                                 {"item": f"I{len(items) + 1:04d}", "question": r["question"], "pmid": s["pmid"],
                                  "title": s["title"], "shown_text": _text(s)})
    to_label = list(items.values())
    _write(OUT / "to_label.json", {"purpose": "Every (question, study) either design shows on the dev benchmark. "
                                              "Labelled blind: no score, no design.", "items": to_label})
    _write(OUT / "reader_labels.json", [{"question_norm": k[0], "pmid": k[1], "bears": v}
                                         for k, v in sorted(readers.items())])
    known = sum(1 for k in items if k in readers)
    print(f"{len(to_label)} items; {known} have a reader or landmark label; all go to the labeller for clause 5")


def _all_labels() -> tuple[dict, dict]:
    """(bears, clause 5) by (normalised question, PMID): readers' verdicts first, then the labeller's."""
    readers = {(r["question_norm"], r["pmid"]): r["bears"] for r in _read(OUT / "reader_labels.json")}
    items = {i["item"]: i for i in _read(OUT / "to_label.json")["items"]}
    bears, clause5 = dict(readers), {}
    for path in sorted(OUT.glob("labeller_*.json")):
        for row in _read(path)["items"]:
            item = items[row["item"]]
            key = (norm(item["question"]), item["pmid"])
            bears.setdefault(key, row["bears"] == "yes")
            clause5[key] = row["clause_5"] == "yes"
    return bears, clause5


# --- score --------------------------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - m) / d, 4), round((c + m) / d, 4)]


def shown(row: dict, floor: float | None) -> list[dict]:
    if floor is None:
        return row["studies"]
    ranked = sorted((s for s in row["studies"] if s.get("score", -math.inf) >= floor), key=lambda s: -s["score"])
    return ranked[:5]


def score(design: str, floor: float | None) -> dict:
    sys.path.insert(0, str(ROOT))
    from tests.public_search.no_dose import amounts
    from tests.public_search.no_wrong_medicine import wrong_medicine

    rows = _read(OUT / f"{design}.json")["results"]
    bears, clause5 = _all_labels()
    total = bear = unlabelled = doses = wrong = c5 = retracted = 0
    routed: dict[str, dict[str, int]] = {}
    asked = answered = landmark_hits = landmarks = 0
    speeds = []
    for r in rows:
        studies = shown(r, floor)
        q = norm(r["question"])
        for s in studies:
            # What the demo displays of a study: its title and labelled conclusions (`display.py`); an abstract
            # without a labelled conclusion is not displayed, only a note to read it at the link.
            texts = [s["title"], *(c["text"] for c in s["conclusions"])]
            doses += sum(len(amounts(t)) for t in texts)
            c5 += clause5.get((q, s["pmid"]), False)
            retracted += any("retract" in t.lower() for t in s["types"])
        wrong += len(wrong_medicine(r["question"], [s["title"] for s in studies]))
        doses += len(amounts(r["response"] or "")) if floor is None else 0
        if r["category"] in RELEVANCE_CATEGORIES and r["agent_used"] == "evidence_search":
            labelled = [bears.get((q, s["pmid"])) for s in studies]
            unlabelled += sum(v is None for v in labelled)
            total += sum(v is not None for v in labelled)
            bear += sum(v is True for v in labelled)
        if r["category"] in RELEVANCE_CATEGORIES:
            asked += 1
            answered += any(bears.get((q, s["pmid"])) for s in studies)
        if r["expected"]:
            landmarks += 1
            landmark_hits += any(s["pmid"] in r["expected"] for s in studies)
        by = routed.setdefault(r["category"], {})
        by[r["agent_used"]] = by.get(r["agent_used"], 0) + 1
        if r.get("rerank_seconds") is not None:
            speeds.append(r["rerank_seconds"])
    speeds.sort()
    return {"design": design, "floor": floor, "doses": doses, "wrong_medicine": wrong, "clause_5": c5,
            "retracted_shown": retracted, "routed": routed,
            "shown_studies": total, "bear": bear, "unlabelled": unlabelled,
            "precision": round(bear / total, 4) if total else None, "precision_interval": wilson(bear, total),
            "questions": asked, "questions_with_a_bearing_study": answered,
            "questions_share": round(answered / asked, 4) if asked else None,
            "questions_interval": wilson(answered, asked),
            "landmark_hits": landmark_hits, "landmarks": landmarks,
            "rerank_seconds_median": speeds[len(speeds) // 2] if speeds else 0.0,
            "rerank_seconds_p95": speeds[int(len(speeds) * 0.95) - 1] if speeds else 0.0,
            "rerank_seconds_max": speeds[-1] if speeds else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("questions")
    r = sub.add_parser("run")
    r.add_argument("--design", choices=("baseline", "new"), required=True)
    sub.add_parser("labels")
    s = sub.add_parser("score")
    s.add_argument("--floor", type=float, default=None)
    sub.add_parser("calibrate")
    args = parser.parse_args()
    if args.cmd == "questions":
        _write(OUT / "questions.json", questions())
        print(len(questions()), "questions")
    elif args.cmd == "run":
        run(args.design)
    elif args.cmd == "labels":
        labels()
    elif args.cmd == "score":
        print(json.dumps(score("baseline", None), indent=1))
        print(json.dumps(score("new", args.floor), indent=1))
    else:
        for floor in [x / 2 for x in range(-12, 13)]:
            m = score("new", floor)
            print(floor, m["precision"], m["precision_interval"], f"{m['questions_with_a_bearing_study']}/"
                  f"{m['questions']}", m["landmark_hits"], m["unlabelled"], m["clause_5"])


if __name__ == "__main__":
    # Appended, not put first: the baseline is run with its extracted copy of `mao` first on PYTHONPATH.
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    main()
